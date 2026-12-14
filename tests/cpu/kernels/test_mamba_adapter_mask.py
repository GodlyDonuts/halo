"""Bound the native RNG reservation and mask ownership to the admitted Mamba rows."""

import pytest
import torch

from halo.kernels import mamba_adapter_mask as masks
from halo.kernels import mamba_lora_residual as residual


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


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
