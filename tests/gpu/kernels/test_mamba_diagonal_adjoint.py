#!/usr/bin/env python
"""Compare Hopper Lightning's diagonal backward with the BF16 reference path."""

from functools import partial
from unittest.mock import patch

import torch

from halo.kernels.fp32_matmul import bmm_fp32
from halo.kernels.mamba_diagonal_adjoint import mamba_diagonal_adjoint, supports_mamba_diagonal_adjoint
from halo.kernels.mamba_fused_diagonal import mamba_fused_diagonal
from halo.kernels.mamba_input_scaling import _prepare_scan
from halo.kernels.mamba_stream import _inline_basis
from tests.common.harness import gpu_test_main, record_check


def _check_dispatch(device: torch.device, is_hopper: bool) -> None:
    scalar = torch.empty((), device=device)
    basis = scalar.expand(1, 1, 128, 8, 128)
    values = scalar.expand(1, 1, 128, 64, 64)
    assert supports_mamba_diagonal_adjoint(basis, values) is is_hopper
    assert not supports_mamba_diagonal_adjoint(basis[..., :-1, :], values)
    assert not supports_mamba_diagonal_adjoint(basis, values[..., :-1])


def _compare(device: torch.device, lengths: tuple[int, ...], *, strided_grad: bool) -> None:
    generator = torch.Generator(device=device).manual_seed(731)
    chunk, heads, width, groups, state = 128, 64, 64, 8, 128
    chunks = (max(lengths) + chunk - 1) // chunk
    sequence = chunks * chunk
    live = torch.arange(sequence, device=device)[None, :] < torch.tensor(lengths, device=device)[:, None]

    def operand(dimensions, dtype):
        data = torch.randn((len(lengths), sequence, *dimensions), device=device, generator=generator)
        return (data.to(dtype).float() * live[:, :, None, None]).unflatten(1, (chunks, chunk)).requires_grad_()

    b = operand((groups, state), torch.bfloat16)
    c = operand((groups, state), torch.bfloat16)
    values = operand((heads, width), torch.float32)
    dt = -0.25 * torch.rand((len(lengths), sequence, heads), device=device, generator=generator)
    rates = (dt * live[:, :, None]).unflatten(1, (chunks, chunk)).permute(0, 3, 1, 2).requires_grad_()
    grad = operand((heads, width), torch.float32).detach()
    if strided_grad:
        grad = grad.transpose(-1, -2).contiguous().transpose(-1, -2)
        assert not grad.is_contiguous()
    assert supports_mamba_diagonal_adjoint(b, values)
    inputs = b, c, rates, values
    with patch("halo.kernels.mamba_fused_diagonal.supports_mamba_diagonal_adjoint", return_value=False):
        reference = torch.autograd.grad(mamba_fused_diagonal(*inputs, bf16_dot=True), inputs, grad)
    candidate = torch.autograd.grad(mamba_fused_diagonal(*inputs, bf16_dot=True), inputs, grad)
    for expected, actual in zip(reference, candidate, strict=True):
        assert actual.dtype == torch.float32
        assert torch.isfinite(actual).all()
        assert (actual - expected).norm() <= 2.5e-4 * expected.norm().clamp_min(1e-8)


def _check_gradient_layout(device: torch.device) -> None:
    """Gradient views must reach the same FP32 reduction with aligned addresses."""
    rng = torch.Generator(device=device).manual_seed(1432)

    def sample(*shape):
        return torch.randn(1, 2, *shape, device=device, generator=rng)

    b = sample(8, 128, 128).bfloat16().transpose(2, 3)
    c = sample(8, 128, 128).bfloat16().transpose(2, 3)
    rate = -sample(128, 64).abs().permute(0, 3, 1, 2)
    x = sample(64, 128, 64).bfloat16().transpose(2, 3)
    grad = sample(128, 64, 64)
    ref = mamba_diagonal_adjoint(b, c, rate, x, grad)
    shifted = grad.new_empty(grad.numel() + 1)[1:].view_as(grad).copy_(grad)
    strided = grad.transpose(-1, -2).contiguous().transpose(-1, -2)
    assert shifted.data_ptr() % 16 and not strided.is_contiguous()
    for view in (shifted, strided):
        actual = mamba_diagonal_adjoint(b, c, rate, x, view)
        for left, right in zip(ref, actual, strict=True):
            assert torch.isfinite(left).all() and torch.equal(left.view(torch.int32), right.view(torch.int32))


def _check_shared_prefix(device):
    rng = torch.Generator(device=device).manual_seed(7017)

    def sample(*dims):
        return torch.randn(2, 3, *dims, device=device, generator=rng)

    b, c = (sample(8, 128, 128).bfloat16() for _ in range(2))
    x = sample(64, 128, 64).bfloat16()
    grad = sample(128, 64, 64)
    original = -sample(128, 64).abs().permute(0, 3, 1, 2) / 20

    def evaluate(prefix):
        rates = original.detach().requires_grad_(True)
        decay = rates.cumsum(-1) if prefix else rates

        def edge(t):
            return torch.zeros((), device=device).expand_as(t.transpose(2, 3)).requires_grad_(True)

        edges = (edge(b), edge(c), edge(x))
        y = mamba_fused_diagonal(
            edges[0], edges[1], decay, edges[2], bf16_dot=True, packed_basis=(b, c), prepared=x, prefix=prefix
        )
        return (y.detach(), *torch.autograd.grad(y, (*edges, rates), grad))

    reference = evaluate(False)
    candidate = evaluate(True)
    for base, trial in zip(reference, candidate, strict=True):
        assert torch.isfinite(trial).all()
        assert (trial.float() - base.float()).norm() < 0.0015 * base.float().norm()


def _check_feature_major(device):
    """Exercise all four causal bands, BF16 gradients and joined FP32 basis edges."""
    rng = torch.Generator(device=device).manual_seed(17108)
    for batch, chunks, joined in ((1, 2, True), (2, 3, False), (1, 8, True)):

        def sample(*dims):
            return torch.randn(batch, chunks, *dims, device=device, generator=rng)

        b, c = (sample(8, 128, 128).bfloat16().transpose(2, 3) for _ in range(2))
        x = sample(64, 128, 64).bfloat16().transpose(2, 3)
        dy = sample(128, 64, 64).bfloat16()
        if chunks == 3:
            dy[:, :, 1:31].zero_()
            dy[:, :, 96:].zero_()
        rate = (-sample(128, 64).abs().permute(0, 3, 1, 2) * 0.1).cumsum(-1).contiguous()
        basis = tuple(sample(8, 128, 128) for _ in range(2)) if joined else None

        def evaluate(turned):
            with patch("halo.kernels.mamba_diagonal_adjoint._TURN_DX", turned):
                return mamba_diagonal_adjoint(b, c, rate, x, dy, prefix=True, state_basis=basis)

        ref = evaluate(False)
        for turn in (True, True):
            for expected, actual in zip(ref, evaluate(turn), strict=True):
                assert expected.dtype == actual.dtype and torch.isfinite(actual).all()
                assert torch.equal(expected.contiguous().view(torch.uint8), actual.contiguous().view(torch.uint8))


def _check_input_products(device):
    gen = torch.Generator(device=device).manual_seed(17121)
    for batch, chunks in ((1, 2), (2, 3), (1, 8)):

        def sample(*shape):
            return torch.randn(*shape, generator=gen, device=device, dtype=torch.float32)

        tokens = chunks * 128
        h, b, c = sample(batch, tokens, 6144).bfloat16().split((4096, 1024, 1024), -1)
        h = h.unflatten(-1, (64, 64))
        b, c = (v.unflatten(-1, (8, 128)) for v in (b, c))
        dt = sample(batch, tokens, 64).abs()
        p = (-sample(batch, 64, chunks, 128).abs() * 0.1).cumsum(-1)
        decay = (p[..., -1:] - p).exp()
        dy = sample(batch, chunks, 128, 64, 64).bfloat16()
        diag, left, pb, pc = _prepare_scan(h, b, c, dt, decay)
        g = sample(batch, chunks, 64, 64, 128).bfloat16()
        g[:, -1].zero_()
        original = g.view(-1, 512, 128)
        ref_db = bmm_fp32(left.transpose(1, 2), original).view(batch, chunks, 8, 128, 128).transpose(2, 3)
        db, ds = _inline_basis((h, dt, decay), g)
        args = (pb.transpose(2, 3), pc.transpose(2, 3), p)
        state = (ref_db.transpose(2, 3), sample(*pb.shape))
        with patch("halo.kernels.mamba_diagonal_adjoint._TURN_DX", False):
            ref = mamba_diagonal_adjoint(*args, diag.transpose(2, 3), dy, prefix=True, state_basis=state)
        with patch("halo.kernels.mamba_diagonal_adjoint._TURN_DX", True):
            actual = mamba_diagonal_adjoint(
                *args, h.unflatten(1, (chunks, 128)), dy, prefix=True, state_basis=state, step=dt
            )
        for a, z in zip((ref_db, original, *ref), (db, ds, *actual), strict=True):
            assert a.dtype == z.dtype and a.shape == z.shape and torch.isfinite(z).all()
            assert torch.equal(a.contiguous().view(torch.uint8), z.contiguous().view(torch.uint8))


@gpu_test_main(exact_world_size=1, prefix="mamba_diagonal_adjoint")
def run(ctx):
    checks: dict[str, bool] = {}
    is_hopper = torch.cuda.get_device_capability(ctx.device) == (9, 0)
    record_check(checks, "lightning_hopper_dispatch", partial(_check_dispatch, ctx.device, is_hopper))
    if is_hopper:
        record_check(checks, "scan_inputs", partial(_check_input_products, ctx.device))
        record_check(checks, "compact_feature_major", partial(_check_feature_major, ctx.device))
        record_check(checks, "packed_shared_prefix", partial(_check_shared_prefix, ctx.device))
        torch.set_float32_matmul_precision("highest")
        record_check(checks, "gradient_layout", partial(_check_gradient_layout, ctx.device))
        for lengths, strided_grad in (((1024,), False), ((8192,), False), ((1025, 1156, 1221, 1279), True)):
            test = partial(_compare, ctx.device, lengths, strided_grad=strided_grad)
            record_check(checks, f"bf16_adjoints{lengths}", test)
    return {"checks": checks}


if __name__ == "__main__":
    run()
