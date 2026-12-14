#!/usr/bin/env python
"""Mamba scan primitives agree with the FP64 equations for outputs and every first gradient."""

from collections.abc import Callable
from functools import partial

import torch

from halo.kernels import mamba_scan as kernels
from halo.kernels.mamba_fused_diagonal import mamba_fused_diagonal
from halo.kernels.mamba_scan import mamba_scan_diagonal, mamba_scan_interchunk
from tests.common.harness import gpu_test_main, record_check
from tests.common.numerics import fro_rel_err

_RELATIVE_ERROR = 1e-5
_DIAGONAL_CASES = ((1, 2, 128, 64, 8, 64), (2, 1, 37, 8, 2, 48), (2, 3, 97, 8, 2, 33))
_STATE_CASES = ((1, 2, 64, 64, 128), (2, 1, 8, 13, 23), (2, 13, 8, 13, 23))


def _assert_matches(
    kernel: Callable, reference: Callable, inputs: tuple[torch.Tensor, ...], cotangent: torch.Tensor
) -> None:
    live = tuple(tensor.detach().requires_grad_() for tensor in inputs)
    output = kernel(*live)
    gradients = torch.autograd.grad(output, live, cotangent)
    wide = tuple(tensor.detach().double().requires_grad_() for tensor in inputs)
    expected = reference(*wide)
    expected_gradients = torch.autograd.grad(expected, wide, cotangent.double())
    names = ("output", "first gradient", "second gradient", "third gradient")
    for name, actual, target in zip(names, (output, *gradients), (expected, *expected_gradients), strict=True):
        error = fro_rel_err(actual, target.float())
        assert error <= _RELATIVE_ERROR, (name, error)


def _eager_diagonal(affinities, decay, values, heads_per_group):
    prefix = decay.cumsum(dim=-1)
    causal = torch.ones(affinities.shape[-3:-1], dtype=torch.bool, device=affinities.device).tril()
    log_weights = (prefix[..., :, None] - prefix[..., None, :]).masked_fill(~causal, -torch.inf)
    weights = log_weights.exp().permute(0, 2, 3, 4, 1) * affinities.repeat_interleave(heads_per_group, dim=-1)
    return torch.einsum("bclsh,bcshp->bclhp", weights, values)


def _test_diagonal(device: torch.device, case: tuple[int, ...]) -> None:
    batch, chunks, tokens, heads, groups, features = case
    rng = torch.Generator(device=device).manual_seed(617)
    affinities = torch.randn(batch, chunks, groups, tokens, tokens, device=device, generator=rng).permute(
        0, 1, 3, 4, 2
    )
    decay = -torch.rand(batch, chunks, tokens, heads, device=device, generator=rng).permute(0, 3, 1, 2)
    values = torch.randn(batch, chunks, tokens, heads, features, device=device, generator=rng)
    cotangent = torch.randn(batch, chunks, tokens, features, heads, device=device, generator=rng).transpose(-2, -1)
    heads_per_group = heads // groups
    _assert_matches(
        partial(mamba_scan_diagonal, heads_per_group=heads_per_group),
        partial(_eager_diagonal, heads_per_group=heads_per_group),
        (affinities, decay, values),
        cotangent,
    )


def _test_bf16_diagonal_oracle(device: torch.device) -> None:
    batch, chunks, tokens, heads, groups, features, state = 1, 2, 64, 4, 2, 64, 32
    rng = torch.Generator(device=device).manual_seed(713)
    basis_shape = (batch, chunks, tokens, groups, state)
    b, c = (
        (torch.randn(basis_shape, device=device, generator=rng).bfloat16().float() / 8).requires_grad_()
        for _ in range(2)
    )
    rates = (-torch.rand(batch, heads, chunks, tokens, device=device, generator=rng) / 4).requires_grad_()
    x = (torch.randn(batch, chunks, tokens, heads, features, device=device, generator=rng) / 8).requires_grad_()
    dy = torch.randn(x.shape, device=device, generator=rng) / 8
    actual = mamba_fused_diagonal(b, c, rates, x, bf16_dot=True)
    gradients = torch.autograd.grad(actual, (b, c, rates, x), dy)

    # Form the reference products in FP64 after rounding exactly the contracted operands to BF16.
    affinity = torch.einsum("bclgn,bcsgn->bclsg", c.detach().double(), b.detach().double()).float()
    affinity = affinity.repeat_interleave(heads // groups, dim=-1)
    prefix = rates.detach().double().requires_grad_().cumsum(dim=-1)
    causal = torch.ones(tokens, tokens, device=device, dtype=torch.bool).tril()
    weights = (prefix[..., :, None] - prefix[..., None, :]).masked_fill(~causal, -torch.inf).exp()
    weights = weights.permute(0, 2, 3, 4, 1)
    dot_weights = (affinity * weights.float()).bfloat16().double()
    dot_x, dot_dy = x.detach().bfloat16().double(), dy.bfloat16().double()
    out = torch.einsum("bclsh,bcshp->bclhp", dot_weights, dot_x)
    d_values = torch.einsum("bclsh,bclhp->bcshp", dot_weights, dot_dy)
    d_weight = torch.einsum("bclhp,bcshp->bclsh", dot_dy, dot_x)
    d_affinity = (d_weight * weights.detach()).unflatten(-1, (groups, heads // groups)).sum(-1)
    d_b = torch.einsum("bclsg,bclgn->bcsgn", d_affinity, c.detach().double())
    d_c = torch.einsum("bclsg,bcsgn->bclgn", d_affinity, b.detach().double())
    (rate_grad,) = torch.autograd.grad((d_weight * affinity * weights).sum(), prefix)
    d_rates = rate_grad.flip(-1).cumsum(-1).flip(-1)
    for got, want in zip((actual, *gradients), (out, d_b, d_c, d_rates, d_values), strict=True):
        torch.testing.assert_close(got, want.float())


def _eager_interchunk(initial, summaries, decay):
    states = [initial[:, 0]]
    for summary, rate in zip(summaries.unbind(dim=1), decay.unbind(dim=-1), strict=True):
        states.append(states[-1] * rate.exp()[..., None, None] + summary)
    return torch.stack(states, dim=1)


def _test_interchunk(device: torch.device, case: tuple[int, ...]) -> None:
    batch, chunks, heads, features, state_size = case
    rng = torch.Generator(device=device).manual_seed(619)
    initial = torch.randn(batch, 1, heads, features, state_size, device=device, generator=rng)
    summaries = torch.randn(batch, chunks, heads, state_size, features, device=device, generator=rng).transpose(-2, -1)
    decay = -torch.rand(batch, heads, chunks, device=device, generator=rng)
    cotangent = torch.randn(batch, chunks + 1, heads, state_size, features, device=device, generator=rng).transpose(
        -2, -1
    )
    _assert_matches(mamba_scan_interchunk, _eager_interchunk, (initial, summaries, decay), cotangent)


def _test_warmed_kernels_accept_new_batches_and_chunk_counts(device: torch.device) -> None:
    compiled_kernels = (
        kernels._contract_tiles_kernel,
        kernels._tile_gradients_kernel,
        kernels._reduce_causal_partials,
        kernels._state_scan_kernel,
        kernels._state_scan_backward_kernel,
    )
    device_index = torch.cuda.current_device()
    _test_diagonal(device, (1, 2, 128, 8, 2, 64))
    _test_interchunk(device, (1, 2, 8, 64, 128))
    warm = [len(kernel.device_caches[device_index][0]) for kernel in compiled_kernels]
    _test_diagonal(device, (3, 1, 128, 8, 2, 64))
    _test_interchunk(device, (3, 1, 8, 64, 128))
    assert [len(kernel.device_caches[device_index][0]) for kernel in compiled_kernels] == warm


@gpu_test_main(exact_world_size=1, prefix="mamba_scan")
def run(ctx):
    checks: dict[str, bool] = {}
    for case in _DIAGONAL_CASES:
        record_check(checks, f"diagonal[{case}]", partial(_test_diagonal, ctx.device, case))
    if torch.cuda.get_device_capability(ctx.device) == (9, 0):
        record_check(checks, "bf16_diagonal_quantized_oracle", partial(_test_bf16_diagonal_oracle, ctx.device))
    for case in _STATE_CASES:
        record_check(checks, f"interchunk[{case}]", partial(_test_interchunk, ctx.device, case))
    record_check(
        checks,
        "warmed_kernels_accept_new_batches_and_chunk_counts",
        partial(_test_warmed_kernels_accept_new_batches_and_chunk_counts, ctx.device),
    )
    return {"checks": checks}


if __name__ == "__main__":
    run()
