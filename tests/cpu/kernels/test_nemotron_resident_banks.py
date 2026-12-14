"""Prove that aliasing existing QAT codes preserves both operands and queue order."""

import weakref

import pytest
import torch
from torch import nn

from halo.kernels.lowp import frozen_lightning as fp8
from halo.kernels.lowp import mamba_fp8


@pytest.mark.parametrize("role", ["Mamba", "shared"])
def test_frozen_storage(monkeypatch, role):
    def encode(w, _):
        return w.to(torch.float8_e4m3fn), torch.ones(1)

    def product(x, codes, *_args, **_kwargs):
        return x @ codes.bfloat16().T

    monkeypatch.setattr(mamba_fp8, "encode", encode)
    monkeypatch.setattr(mamba_fp8, "contraction", product)
    monkeypatch.setattr(mamba_fp8, "DENSE_DTYPE", torch.float8_e4m3fn)
    layer = nn.Linear(64, 80, bias=False, dtype=torch.bfloat16).requires_grad_(False)
    old = weakref.ref(layer.weight)
    q = mamba_fp8._FrozenProduct(layer.weight, 32, role)
    raw = q.normal.view(torch.uint8).clone()
    fw = q.normal.data_ptr()
    bw = q.adjoint.data_ptr()
    q.promote(layer)
    assert old() is None and not layer.weight.requires_grad
    assert list(layer.parameters()) == [q.normal]
    assert q.normal.data_ptr() == fw and q.adjoint.data_ptr() == bw
    assert torch.equal(raw, layer.weight.view(torch.uint8))
    assert torch.equal(raw.T, q.adjoint.view(torch.uint8))
    for dx in (False, True):
        a = torch.randn(32, 80 if dx else 64, dtype=torch.bfloat16)
        want = raw.view(torch.float8_e4m3fn).bfloat16()
        torch.testing.assert_close(q.apply(a, layer.weight.detach(), dx), a @ (want if dx else want.T), atol=0, rtol=0)
    with pytest.raises(RuntimeError, match="Only the original"):
        q.promote(layer)
    layer.weight.view(torch.uint8).zero_()
    with pytest.raises(RuntimeError, match="modified"):
        q.apply(a, layer.weight, True)


@pytest.mark.parametrize("pairs", [1, 5, 10, 22, 23])
def test_resident_reverse_queue(monkeypatch, pairs):
    def transpose(a):
        return a.transpose(1, 2).contiguous()

    monkeypatch.setattr(fp8, "BANK_DTYPE", torch.float8_e4m3fn)
    monkeypatch.setattr(fp8, "transpose_bank", transpose)
    layers = nn.ModuleList(nn.Module() for _ in range(23))
    for layer in layers:
        for name, k in (("up_proj", 16), ("down_proj", 32)):
            setattr(layer, name, nn.Parameter(torch.randn(2, k, 512 // k, dtype=torch.bfloat16), requires_grad=False))
            fp8.install_bank(layer, name)
    for invalid in (-1, 24):
        with pytest.raises(ValueError, match="reverse queue"):
            fp8.install_backward_banks(layers, prefetch=True, resident_pairs=invalid)
    with pytest.raises(ValueError, match="reverse queue"):
        fp8.install_backward_banks(layers, prefetch=False, resident_pairs=pairs)

    seen = []

    def make_schedule(banks):
        seen.extend(b.data_ptr() for b in banks)
        return seen

    monkeypatch.setattr(fp8, "_BackwardBanks", make_schedule)
    fp8.install_backward_banks(layers, prefetch=True, resident_pairs=pairs)
    assert seen == [b.data_ptr() for layer in reversed(layers[pairs:]) for b in (layer.down_proj, layer.up_proj)]
    for i, layer in enumerate(layers):
        for bank in (layer.up_proj, layer.down_proj):
            if i < pairs:
                assert bank._halo_dx_schedule is None
                assert torch.equal(fp8.bank_dx(bank.detach()).view(torch.uint8), bank.view(torch.uint8))
            else:
                assert bank._halo_dx_schedule is seen and not hasattr(bank, "_halo_dx_codes")


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
