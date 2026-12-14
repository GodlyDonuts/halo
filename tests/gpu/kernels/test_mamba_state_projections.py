#!/usr/bin/env python
"""Mamba state projections and adjoints against FP64 contractions of the rounded operands."""

from functools import partial

import pytest
import torch

from halo.kernels.mamba_scan import (
    mamba_interchunk_with_summary_adjoint,
    mamba_scan_interchunk,
    warm_mamba_summary_adjoint,
)
from halo.kernels.mamba_state_projections import mamba_off_projection, mamba_state_summary
from tests.common.harness import gpu_test_main, record_check

_GEOMETRIES = (
    (1, 2, 128, 64, 8, 64, 128),
    (2, 3, 97, 8, 2, 7, 19),
    (2, 3, 97, 8, 1, 7, 19),
    (1, 2, 32, 4, 2, 72, 32),
)
_SHARED_BASIS_GRAD = 0.03125


def _rounded(tensor):
    return tensor.to(torch.bfloat16).double()


def _summary_reference(basis, values, decay, grad):
    batch, chunks, tokens, heads, head_dim = values.shape
    groups, state_size = basis.shape[3:]
    decay_layout = decay.permute(0, 2, 3, 1)[..., None]
    basis = _rounded(basis)
    scaled = _rounded((values * decay_layout).reshape(batch, chunks, tokens, groups, heads // groups, head_dim))
    grad = _rounded(grad.reshape(batch, chunks, groups, heads // groups, head_dim, state_size))
    output = torch.einsum("bclgn,bclgqp->bcgqpn", basis, scaled).reshape(batch, chunks, heads, head_dim, state_size)
    grad_basis = torch.einsum("bclgqp,bcgqpn->bclgn", scaled, grad).float()
    grad_scaled = torch.einsum("bclgn,bcgqpn->bclgqp", basis, grad).reshape(values.shape).float()
    return output.float(), grad_basis, grad_scaled * decay_layout, (grad_scaled * values).sum(-1).permute(0, 3, 1, 2)


def _off_reference(basis, states, grad):
    batch, chunks, _, groups, state_size = basis.shape
    heads, head_dim = states.shape[2:4]
    basis = _rounded(basis)
    states = _rounded(states.reshape(batch, chunks, groups, heads // groups, head_dim, state_size))
    grad = _rounded(grad)
    output = torch.einsum("bclgn,bcgqpn->bclgqp", basis, states)
    grad_basis = torch.einsum("bclgqp,bcgqpn->bclgn", grad, states)
    grad_states = torch.einsum("bclgn,bclgqp->bcgqpn", basis, grad)
    return output.float(), grad_basis.float(), grad_states.reshape(batch, chunks, heads, head_dim, state_size).float()


def _check(actual, expected):
    for got, want in zip(actual, expected, strict=True):
        assert got.dtype == torch.float32
        assert torch.isfinite(got).all()
        torch.testing.assert_close(got, want)


def _test_summary(device: torch.device, geometry: tuple[int, ...]):
    batch, chunks, tokens, heads, groups, head_dim, state_size = geometry
    rng = torch.Generator(device=device).manual_seed(827)
    basis = 0.125 * torch.randn(batch, chunks, groups, tokens, state_size, device=device, generator=rng)
    basis = basis.transpose(2, 3).requires_grad_()
    values = 0.125 * torch.randn(batch, chunks, tokens, head_dim, heads + 1, device=device, generator=rng)
    values = values[..., 1:].transpose(-2, -1).requires_grad_()
    decay = torch.rand(batch, heads, chunks, 2 * tokens + 1, device=device, generator=rng)[..., 1::2]
    decay[..., 0] = 0
    decay.requires_grad_()
    grad = 0.125 * torch.randn(batch, chunks, heads, state_size, head_dim, device=device, generator=rng)
    grad = grad.transpose(-2, -1)
    output = mamba_state_summary(basis, values, decay)
    shared = basis.sum() * _SHARED_BASIS_GRAD
    grads = torch.autograd.grad((output, shared), (basis, values, decay), (grad, shared.new_ones(())))
    expected, grad_basis, grad_values, grad_decay = _summary_reference(
        basis.detach(), values.detach(), decay.detach(), grad
    )
    _check((output, *grads), (expected, grad_basis + _SHARED_BASIS_GRAD, grad_values, grad_decay))


def _test_off(device: torch.device, geometry: tuple[int, ...]):
    batch, chunks, tokens, heads, groups, head_dim, state_size = geometry
    rng = torch.Generator(device=device).manual_seed(829)
    basis = 0.125 * torch.randn(batch, chunks, groups, tokens, state_size, device=device, generator=rng)
    basis = basis.transpose(2, 3).requires_grad_()
    states = 0.125 * torch.randn(batch, chunks, heads, state_size, head_dim, device=device, generator=rng)
    states = states.transpose(-2, -1).requires_grad_()
    grad = 0.125 * torch.randn(batch, chunks, groups, tokens, heads // groups, head_dim, device=device, generator=rng)
    grad = grad.transpose(2, 3)
    output = mamba_off_projection(basis, states)
    assert output.transpose(2, 3).is_contiguous()
    shared = basis.sum() * _SHARED_BASIS_GRAD
    grads = torch.autograd.grad((output, shared), (basis, states), (grad, shared.new_ones(())))
    assert grads[1].is_contiguous()
    expected, grad_basis, grad_states = _off_reference(basis.detach(), states.detach(), grad)
    _check((output, *grads), (expected, grad_basis + _SHARED_BASIS_GRAD, grad_states))


def _test_bf16_summary_relay(device: torch.device):
    generator = torch.Generator(device=device).manual_seed(831)

    def sample(shape):
        return 0.03125 * torch.randn(shape, device=device, generator=generator)

    basis = sample((1, 64, 128, 8, 128)).requires_grad_()
    values = sample((1, 64, 128, 64, 64)).requires_grad_()
    decay = sample((1, 64, 64, 128)).sigmoid().requires_grad_()
    chunk_decay = sample((1, 64, 64, 128))[..., -1].requires_grad_()
    initial = sample((1, 1, 64, 64, 128)).requires_grad_()
    upstream = sample((1, 64, 64, 64, 128))
    leaves = (basis, values, decay, initial, chunk_decay)

    native_summary = mamba_state_summary(basis, values, decay)
    native_scan = mamba_scan_interchunk(initial, native_summary, chunk_decay)
    expected = torch.autograd.grad(native_scan[:, :-1], leaves, upstream)

    warm_mamba_summary_adjoint(device)
    summary, adjoint = mamba_state_summary(basis, values, decay, bf16_adjoint=True)
    history, final = mamba_interchunk_with_summary_adjoint(initial, summary, chunk_decay, adjoint)
    actual = torch.autograd.grad(history, leaves, upstream)
    assert torch.equal(history, native_scan[:, :-1])
    assert torch.equal(final, native_scan[:, -1])
    assert all(torch.equal(got, want) for got, want in zip(actual, expected, strict=True))


def _test_basis_requires_fp32(device: torch.device):
    basis = torch.ones((1, 1, 8, 1, 8), device=device, dtype=torch.bfloat16)
    values = torch.ones((1, 1, 8, 1, 8), device=device)
    decay = torch.ones((1, 1, 1, 8), device=device)
    states = torch.ones((1, 1, 1, 8, 8), device=device)
    with pytest.raises(ValueError, match="use FP32"):
        mamba_state_summary(basis, values, decay)
    with pytest.raises(ValueError, match="use FP32"):
        mamba_off_projection(basis, states)


@gpu_test_main(exact_world_size=1, prefix="mamba_state_projections")
def run(ctx):
    checks: dict[str, bool] = {}
    for geometry in _GEOMETRIES:
        record_check(checks, f"summary[{geometry}]", partial(_test_summary, ctx.device, geometry))
        record_check(checks, f"off_projection[{geometry}]", partial(_test_off, ctx.device, geometry))
    record_check(checks, "shared_basis_requires_fp32", partial(_test_basis_requires_fp32, ctx.device))
    if torch.cuda.get_device_capability(ctx.device) == (9, 0):
        record_check(checks, "lightning_8k_bf16_summary_relay", partial(_test_bf16_summary_relay, ctx.device))
    return {"checks": checks}


if __name__ == "__main__":
    run()
