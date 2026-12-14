"""Verify Lightning scan storage, autograd edges and reverse history addressing."""

import pytest
import torch

from halo.kernels import mamba_input_scaling, mamba_scan_norm, mamba_stream


class _Probe:
    def __init__(self, calls):
        self.calls = calls

    def __getitem__(self, grid):
        def apply(*args, **_kwargs):
            self.calls.append((grid, args))

        return apply


@pytest.mark.parametrize("batch", [1, 2, 4, 9, 17])
@pytest.mark.parametrize("history", [False, True])
@pytest.mark.parametrize("compact", [False, True])
def test_stream_buffers(monkeypatch, batch, history, compact):
    calls = []
    monkeypatch.setattr(mamba_stream, "_stream_state", _Probe(calls))
    left = torch.empty((batch * 16, 512, 128), device="meta", dtype=torch.bfloat16)
    basis = left.new_empty((batch * 16, 128, 128))
    decay = left.new_empty((batch, 64, 2, 128), dtype=torch.float32)[..., -1]
    off, carried, packed = mamba_stream.emit(left, basis, basis, decay, history, (32, 1, 4, 2), compact=compact)
    grid, args = calls.pop()
    assert grid == (batch * 128,)
    assert args[4] is carried and args[5] is packed and args[6] is off
    assert off.dtype == (torch.bfloat16 if compact else torch.float32)
    assert (carried is not None) == (history and not compact)
    assert (packed is not None) == history
    if compact and history:
        assert packed.dtype == torch.bfloat16 and packed.shape == (16 * batch, 128, 512)
        monkeypatch.setattr(mamba_stream, "_reverse_stream", _Probe(calls))
        mamba_stream._state_cotangents(off, basis, decay, packed, 32)
        assert calls.pop()[1][3] is packed
        with pytest.raises(ValueError, match="history"):
            mamba_stream._state_cotangents(off, basis, decay, packed.transpose(-1, -2), 32)


@pytest.mark.parametrize("compact", [False, True])
def test_scan_edges(monkeypatch, compact):
    dtype = torch.bfloat16 if compact else torch.float32
    hidden = torch.zeros(1, 128, 64, 64, dtype=torch.bfloat16, requires_grad=True)
    b, c = (hidden.new_zeros((1, 128, 8, 128), requires_grad=True) for _ in range(2))
    dt = torch.ones(1, 128, 64, requires_grad=True)
    decay = torch.ones(1, 64, 1, 128, requires_grad=True)
    scale = torch.ones(64)

    def prepare(*_args, inline_summary):
        assert inline_summary is False
        return hidden.new_empty(1), hidden.new_empty((8, 512, 128)), b.detach(), c.detach()

    def merged(values, _rates, state, diag, h, step, residual, _scale, basis):
        assert values is None and basis is not None
        assert state.dtype == torch.bfloat16 and diag.dtype == residual.dtype == dtype
        return torch.ones_like(h), torch.ones_like(step), torch.ones_like(decay)

    monkeypatch.setattr(mamba_input_scaling, "_prepare_scan", prepare)
    monkeypatch.setattr(mamba_input_scaling, "mamba_state_input_vjp", merged)
    outputs = mamba_input_scaling.prepare_mamba_scan(hidden, dt, decay, scale, b, c, compact=compact)
    assert all(edge.untyped_storage().nbytes() == edge.element_size() for edge in outputs[:5])
    assert outputs[0].dtype == outputs[1].dtype == dtype
    assert outputs[3].dtype == outputs[4].dtype == torch.float32
    grads = torch.autograd.grad(outputs[:5], (hidden, dt, decay, b, c), tuple(torch.ones_like(x) for x in outputs[:5]))
    assert all(torch.equal(g, torch.ones_like(g)) for g in grads)


@pytest.mark.parametrize("compact", [False, True])
def test_norm_uses_fp32_statistics(monkeypatch, compact):
    dtype = torch.bfloat16 if compact else torch.float32
    monkeypatch.setattr(mamba_scan_norm, "_warmed_scan_norm", set())
    calls = []
    monkeypatch.setattr(mamba_scan_norm, "_direct_d_scale", _Probe(calls))

    def launch(inputs, output, rms, _up, _gate, weights, _off, rates, _eps, *, backward, need_weight):
        assert rms.dtype == rates.dtype == inputs[2].dtype == torch.float32
        assert inputs[0].dtype == inputs[1].dtype == dtype
        if backward:
            assert output.dtype == dtype
            if need_weight:
                assert weights.dtype == torch.float32

    monkeypatch.setattr(mamba_scan_norm, "_launch", launch)
    warm = mamba_scan_norm.warm_mamba_scan_gated_norm
    warm.cache_clear()
    try:
        warm(torch.device("cpu"), torch.float32, bf16_off_adjoint=True, compact=compact)
    finally:
        warm.cache_clear()
    assert len(calls) == 2
    assert all(args[2].dtype == torch.float32 for _, args in calls)
    assert (torch.device("cpu"), torch.float32, True, dtype) in mamba_scan_norm._warmed_scan_norm


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
