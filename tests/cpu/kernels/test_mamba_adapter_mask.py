"""Bound the native RNG reservation and mask ownership to the admitted Mamba rows."""

import pytest
import torch

from halo.kernels import mamba_adapter_mask as masks
from halo.kernels import mamba_lora_residual as residual
from halo.kernels.lowp import mamba_fp8


@pytest.mark.parametrize("rows", [1024, 2048, 4096, 8192, 16384, 17408, 18432, 32768])
@pytest.mark.parametrize("width", [2688, 4096])
def test_mamba_mask_reserves_exact_words(monkeypatch, rows, width):
    x = torch.empty((rows, width), dtype=torch.bfloat16, device="meta")
    value = object()
    marker = object()
    n = 132 * 2048
    calls = []
    monkeypatch.setattr(masks, "_warmed", {(x.device, width): (n, marker)})

    def reserve(reserve_fn, idx, amount):
        calls.append((reserve_fn, idx, amount))
        return 13, 84, None

    def launch(data, threads, seed, offset, intra):
        assert data is x and (threads, seed, offset, intra) == (n, 13, 84, None)
        return value

    monkeypatch.setattr(masks, "reserve_graph_philox", reserve)
    monkeypatch.setattr(masks, "_launch", launch)
    assert masks.dense_dropout(x) is value
    assert calls == [(marker, None, 4 * ((x.numel() + 4 * n - 1) // (4 * n)))]


def test_mamba_mask_layout_errors_precede_reservation(monkeypatch):
    x = torch.zeros(128, 2688, dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="warmed"):
        masks.dense_dropout(x)
    monkeypatch.setattr(masks, "_warmed", {(x.device, 2688): (132 * 2048, object())})

    def fail(*args):
        raise AssertionError("Unexpected generator mutation")

    monkeypatch.setattr(masks, "reserve_graph_philox", fail)
    for t in (
        x.double(),
        x[:127],
        x[:, ::2],
        x.reshape(64, 2, 2688),
        torch.zeros(128 * 2688 + 1, dtype=x.dtype)[1:].view_as(x),
    ):
        with pytest.raises(ValueError, match="warmed"):
            masks.dense_dropout(t)
    monkeypatch.setattr(residual, "_DENSE_MASK", True)
    for mask in (x.bool(), x.byte(), x[:, :336].byte().t(), x[:, :336].bool()):
        with pytest.raises(ValueError, match="eight"):
            residual._lora_input_adjoint(x, None, None, mask)


@pytest.mark.parametrize("width", [2688, 4096])
@pytest.mark.parametrize("total", [16384, 17408, 18432, 32768])
def test_checkpoint_dropout_consumes_one_reservation(monkeypatch, width, total):
    x = torch.empty(1, total, width, dtype=torch.bfloat16, device="meta")
    a = x.new_empty(32, width)
    threads = 132 * 2048
    calls = []
    token = object()

    def reserve(owner, device, advance):
        calls.append((owner, device, advance))
        return 73, 24, None

    def project(data, weight, count, seed, offset):
        assert data.shape == (total, width) and weight is a
        assert (count, seed, offset) == (threads, 73, 24)
        return data.new_empty(total, 32)

    monkeypatch.setattr(masks, "COLD_MAMBA", True)
    monkeypatch.setattr(masks, "_warmed", {(x.device, width): (threads, token)})
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(masks, "reserve_graph_philox", reserve)
    monkeypatch.setattr(masks, "_project", project)
    with pytest.raises(ValueError, match="no-grad"):
        masks.cold_adapter(x, a)
    with torch.no_grad():
        out = masks.cold_adapter(x, a)
        assert out.shape == (1, total, 32)
        with pytest.raises(ValueError, match="no-grad"):
            masks.cold_adapter(x[:, :1024], a)
        with pytest.raises(ValueError, match="no-grad"):
            masks.cold_adapter(x, a[:16])
        monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
        with pytest.raises(ValueError, match="no-grad"):
            masks.cold_adapter(x, a)
    assert calls == [(token, None, 4 * ((total * width + 4 * threads - 1) // (4 * threads)))]


def test_attention_output_uses_its_own_bf16_weight(monkeypatch):
    # The output shape is also a Mamba geometry. A wrong dispatch would access an absent FP8 bank.
    monkeypatch.setattr(residual, "ATTENTION_MASK", True)
    monkeypatch.setattr(residual, "_DENSE_MASK", True)
    monkeypatch.setattr(residual, "dense_dropout", lambda x: (x, x.new_ones(x.shape, dtype=torch.bool)))
    monkeypatch.setattr(residual, "_lora_input_adjoint", lambda base, latent, a, mask: base + latent @ a)

    class NoBank:
        def get(self, _key):
            raise AssertionError("Used a frozen bank for BF16 attention")

    monkeypatch.setattr(mamba_fp8, "ATTENTION_QO", False)
    monkeypatch.setattr(mamba_fp8, "enabled_mamba_product", lambda _shape: True)
    monkeypatch.setattr(mamba_fp8, "_owners", NoBank())
    a = torch.zeros((32, 4096), dtype=torch.bfloat16, requires_grad=True)
    x = torch.ones((2, 4096), dtype=torch.bfloat16, requires_grad=True)
    w = torch.zeros((2688, 4096), dtype=torch.bfloat16)
    w[0, 0] = 3
    y, z = residual.AttentionLoraInputAdjoint.apply(x.new_zeros((2, 2688)), x, w, a)
    (y.sum() + z.sum()).backward()
    assert (x.grad[:, 0] == 3).all() and x.grad[:, 1:].count_nonzero() == 0
    assert (a.grad == 2).all()


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
