#!/usr/bin/env python
"""Compare Hopper Lightning's diagonal backward with the BF16 reference path."""

from functools import partial
from unittest.mock import patch

import torch

from halo.kernels.mamba_diagonal_adjoint import mamba_diagonal_adjoint, supports_mamba_diagonal_adjoint
from halo.kernels.mamba_fused_diagonal import mamba_fused_diagonal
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


@gpu_test_main(exact_world_size=1, prefix="mamba_diagonal_adjoint")
def run(ctx):
    checks: dict[str, bool] = {}
    is_hopper = torch.cuda.get_device_capability(ctx.device) == (9, 0)
    record_check(checks, "lightning_hopper_dispatch", partial(_check_dispatch, ctx.device, is_hopper))
    if is_hopper:
        record_check(checks, "packed_shared_prefix", partial(_check_shared_prefix, ctx.device))
        torch.set_float32_matmul_precision("highest")
        record_check(checks, "gradient_layout", partial(_check_gradient_layout, ctx.device))
        for lengths, strided_grad in (((1024,), False), ((8192,), False), ((1025, 1156, 1221, 1279), True)):
            test = partial(_compare, ctx.device, lengths, strided_grad=strided_grad)
            record_check(checks, f"bf16_adjoints{lengths}", test)
    return {"checks": checks}


if __name__ == "__main__":
    run()
