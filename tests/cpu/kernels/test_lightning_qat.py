"""Storage, alias and admission invariants for frozen Lightning banks."""

import weakref

import pytest
import torch
from torch import nn

from halo.kernels.lowp import frozen_lightning as fp8
from halo.kernels.lowp import mamba_fp8


def test_single_copy(monkeypatch):
    monkeypatch.setattr(fp8, "QAT_FP8", True)
    monkeypatch.setattr(fp8, "BANK_DTYPE", torch.float8_e4m3fn)
    monkeypatch.setattr(fp8, "transpose_bank", lambda codes: codes.transpose(1, 2).contiguous())
    layer = nn.Module()
    weight = torch.randn(17, 32, 64, dtype=torch.bfloat16)
    weight[0].zero_()
    weight[1].mul_(500)
    layer.up_proj = nn.Parameter(weight.clone(), requires_grad=False)
    old = weakref.ref(layer.up_proj)
    fp8.install_bank(layer, "up_proj")
    assert old() is None
    assert fp8.bank_contiguous(layer.up_proj)
    assert fp8.bank_forward(layer.up_proj).is_contiguous()
    assert torch.equal(fp8.bank_dx(layer.up_proj).view(torch.uint8), layer.up_proj.view(torch.uint8))
    assert not layer.up_proj.requires_grad and layer.up_proj.dtype == torch.float8_e4m3fn
    assert list(layer.state_dict()) == ["up_proj"]
    scales = fp8.bank_scale(layer.up_proj.detach())
    assert scales is layer.up_proj_fp8_scale and scales.size() == (17,)
    assert scales[0] == 1 and scales[1] > scales[2]
    ideal = weight.float().abs().amax((1, 2)).div(448)
    torch.testing.assert_close(scales[1:], ideal[1:], rtol=0, atol=0)
    codes = (weight.float() / scales[:, None, None]).to(torch.float8_e4m3fn)
    assert torch.equal(layer.up_proj.view(torch.uint8), codes.view(torch.uint8))
    with pytest.raises(RuntimeError, match="Lost"):
        fp8.bank_scale(layer.up_proj.clone())


def test_unsafe_bank():
    weight = torch.zeros(3, 8, 16, dtype=torch.bfloat16)
    for invalid in (weight.float(), weight.transpose(1, 2), weight[0], weight.clone().requires_grad_()):
        with pytest.raises(ValueError, match="frozen"):
            fp8.encode_frozen_bank(invalid)
    weight[1, 0, 0] = float("inf")
    with pytest.raises(ValueError, match="Nonfinite"):
        fp8.encode_frozen_bank(weight)


@pytest.mark.parametrize("pairs", (5, 11, 16, 17, 23))
@pytest.mark.parametrize("inline", (False, True))
def test_graph_backward_banks(monkeypatch, pairs, inline):
    transposes = []

    def transpose(codes):
        transposes.append(codes.data_ptr())
        return codes.transpose(1, 2).contiguous()

    monkeypatch.setattr(fp8, "transpose_bank", transpose)
    layers = nn.ModuleList(nn.Module() for _ in range(23))
    for layer in layers:
        for name, width in (("down_proj", 16), ("up_proj", 32)):
            base = torch.randn(2, width, 512 // width, dtype=torch.bfloat16)
            setattr(layer, name, nn.Parameter(base, requires_grad=False))
            fp8.install_bank(layer, name)
    fp8.install_backward_banks(layers, prefetch=False)
    banks = [bank for layer in layers for bank in (layer.down_proj, layer.up_proj)]
    transposes.clear()
    with pytest.raises(RuntimeError, match="distinct"):
        fp8.retain_backward_banks([layers[0]] * 23, pairs)
    fp8.retain_backward_banks(layers, pairs, inline_tail=inline)
    assert len(layers.state_dict()) == 46
    assert len(transposes) == 2 * pairs
    for bank in (*reversed(banks), *banks):
        panel = fp8.bank_dx(bank.detach())
        assert panel.is_contiguous()
        if inline and not hasattr(bank, "_halo_dx_codes"):
            assert panel.data_ptr() == bank.data_ptr()
            assert panel.shape == bank.transpose(1, 2).shape
            panel = panel.transpose(1, 2)
        assert torch.equal(panel.view(torch.uint8), bank.view(torch.uint8))
        fp8.bank_consumed(bank.detach())
    assert len(transposes) == 2 * pairs + (0 if inline else 2 * (46 - 2 * pairs))
    if inline and pairs < 23:
        banks[-1]._halo_dx_codes = banks[-1]
        with pytest.raises(RuntimeError, match="cannot share"):
            fp8.bank_dx(banks[-1].detach())
    with pytest.raises(RuntimeError, match="distinct"):
        fp8.retain_backward_banks(layers, pairs)


@pytest.mark.parametrize("mask", [0, 1, 2, 3])
def test_mamba_bank_admission(monkeypatch, mask):
    monkeypatch.setattr(mamba_fp8, "FP8_MAMBA", mask)
    assert mamba_fp8.enabled_mamba_product((10304, 2688)) == bool(mask & 1)
    assert mamba_fp8.enabled_mamba_product((2688, 4096)) == bool(mask & 2)
    assert not mamba_fp8.enabled_mamba_product((2688, 10304))
    x = torch.randn(3, 7)
    w = torch.randn(7, 2)
    torch.testing.assert_close(mamba_fp8.mamba_input_gradient(x, w), x @ w)
    if mask & 1:
        with pytest.raises(RuntimeError, match="Lost frozen"):
            mamba_fp8.mamba_input_gradient(torch.empty(1, 10304), torch.empty(1).expand(10304, 2688))


class _ProductOracle:
    def __init__(self, rows, up):
        self.rows, self.up = rows, up
        self.calls = []

    def apply(self, x, weight, dx, *, projected=None):
        self.calls.append(dx)
        assert (projected is not None) == (dx and self.up)
        if not dx and not self.up:
            x = torch.relu(x).square()
        if projected is not None:
            x = torch.where(projected > 0, projected * 2 * x, 0)
        return x @ weight if dx else nn.functional.linear(x, weight)


@pytest.mark.parametrize("batch", [1, 2])
@pytest.mark.parametrize("mode", ["materialize", "recompute", "retain"])
def test_shared_gradient(batch, mode):
    torch.manual_seed(275)
    shared = nn.Module()
    shared.up_proj = nn.Linear(2688, 16, bias=False, dtype=torch.bfloat16)
    shared.down_proj = nn.Linear(16, 2688, bias=False, dtype=torch.bfloat16)
    shared.requires_grad_(False)
    pair = (_ProductOracle(16, True), _ProductOracle(16, False))
    x = torch.randn((batch, 16 // batch, 2688), dtype=torch.bfloat16, requires_grad=True)
    grad = torch.randn((batch, 2688, 16 // batch), dtype=x.dtype).transpose(1, 2)
    reference = shared.up_proj(x)
    expected = shared.down_proj(reference.relu().square())
    (target,) = torch.autograd.grad(expected, x, grad)
    flat = reference.detach().view(16, 16)
    out, raw = mamba_fp8.shared_products(
        x, shared, pair, replay=mode != "materialize", raw=flat if mode == "retain" else None
    )
    assert torch.equal(out, expected if mode == "materialize" else x)
    assert not raw.requires_grad and torch.equal(raw, flat)
    (actual,) = torch.autograd.grad(out, x, grad)
    assert torch.equal(actual, target)
    assert pair[0].calls == ([True] if mode == "retain" else [False, True])
    assert pair[1].calls == ([False, True] if mode == "materialize" else [True])
    assert all(p.grad is None for p in shared.parameters())


def test_shared_tape_safety():
    shared = nn.Module()
    shared.up_proj = nn.Linear(2688, 16, bias=False, dtype=torch.bfloat16)
    shared.down_proj = nn.Linear(16, 2688, bias=False, dtype=torch.bfloat16)
    shared.requires_grad_(False)
    pair = (_ProductOracle(16, True), _ProductOracle(16, False))
    x = torch.randn((16, 2688), dtype=torch.bfloat16, requires_grad=True)
    flat = x.new_zeros((16, 16))
    for value in (flat[:-1], flat.t(), flat.float(), flat.clone().requires_grad_()):
        with pytest.raises(RuntimeError, match="Invalid retained"):
            mamba_fp8.shared_products(x, shared, pair, replay=True, raw=value)
    with pytest.raises(RuntimeError, match="Invalid retained"):
        mamba_fp8.shared_products(x, shared, pair, raw=flat)
    with pytest.raises(RuntimeError, match="training input"):
        mamba_fp8.shared_products(x.detach(), shared, pair, replay=True, raw=flat)
    out, _ = mamba_fp8.shared_products(x, shared, pair, replay=True, raw=flat)
    flat.zero_()
    with pytest.raises(RuntimeError, match="modified"):
        out.sum().backward()


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
