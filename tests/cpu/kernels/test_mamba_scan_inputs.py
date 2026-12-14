"""Test scan-input admission and the original state product orientation."""

import pytest
import torch

from halo.kernels import mamba_stream as stream


def _data():
    h = torch.zeros(2, 256, 6144, dtype=torch.bfloat16)[..., :4096].unflatten(-1, (64, 64))
    dt = torch.ones(2, 256, 64)
    decay = torch.ones(2, 64, 2, 128)
    return h, dt, decay


def test_scan_inputs_share_storage(monkeypatch):
    x, dt, d = _data()
    x.requires_grad_(True)
    monkeypatch.setattr(stream, "SCAN_INPUTS", False)
    assert stream.scan_inputs(x, dt, d) is None
    monkeypatch.setattr(stream, "SCAN_INPUTS", True)
    with torch.no_grad():
        assert stream.scan_inputs(x, dt, d) is None
    refs = stream.scan_inputs(x, dt, d)
    for src, val in zip((x, dt, d), refs, strict=True):
        assert not val.requires_grad and val.data_ptr() == src.data_ptr() and val.stride() == src.stride()
    with torch.no_grad():
        x.add_(1)
    assert refs[0]._version == x._version


@pytest.mark.parametrize("kind", ["contiguous", "step", "rate", "dtype", "alignment", "length", "width", "batch"])
def test_invalid_scan_inputs(monkeypatch, kind):
    monkeypatch.setattr(stream, "SCAN_INPUTS", True)
    x, dt, d = _data()
    if kind == "contiguous":
        x = x.contiguous()
    elif kind == "step":
        dt = dt.transpose(0, 1).contiguous().transpose(0, 1)
    elif kind == "rate":
        d = d.transpose(1, 2).contiguous().transpose(1, 2)
    elif kind == "dtype":
        dt = dt.bfloat16()
    elif kind == "alignment":
        dt = torch.zeros(dt.numel() + 1)[1:].view_as(dt)
    elif kind == "length":
        x = x[:, :-1]
    elif kind == "width":
        x = x[..., :32]
    else:
        x = x[:1].expand_as(x)
    with pytest.raises(ValueError, match="original Lightning"):
        stream.scan_inputs(x, dt, d)


def test_inline_summary_layout(monkeypatch):
    hidden, step, decay = _data()
    grad = torch.zeros((2, 2, 64, 64, 128), dtype=hidden.dtype)

    class Probe:
        def __getitem__(self, grid):
            assert grid == (32,)

            def call(x, t, d, g, out, *args, **kw):
                assert x is hidden and t is step and d is decay and g is grad
                assert args == (2, 128, 128)
                assert kw == {"num_warps": 4, "num_stages": 2, "enable_fp_fusion": False}
                out.copy_(torch.arange(128)[None, :, None])

            return call

    monkeypatch.setattr(stream, "_live_summary_gradient", Probe())
    db, ds = stream._inline_basis((hidden, step, decay), grad)
    assert db.shape == (2, 2, 128, 8, 128) and db.dtype == torch.float32
    assert torch.equal(db[0, 1, :, 2, 1], torch.arange(128))
    assert ds.shape == (32, 512, 128) and ds.data_ptr() == grad.data_ptr()
    with pytest.raises(ValueError, match="compact state cotangent"):
        stream._inline_basis((hidden, step, decay), grad.transpose(2, 3))


def test_missing_summary_input_is_an_error(monkeypatch):
    monkeypatch.setattr(stream, "SCAN_INPUTS", True)
    with pytest.raises(RuntimeError, match="policy"):
        stream.mamba_stream_state(None, None, None, torch.empty(2, 64, 3), None, None, None, compact=True)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
