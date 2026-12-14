"""Fuse the frozen Lightning shared-expert down adjoint and ReLU-squared backward on Hopper."""

import logging
from functools import cache

import torch
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable
from torch.nn.functional import linear
from triton.tools.tensor_descriptor import TensorDescriptor

from halo.kernels.relu_squared import relu_squared, warm_relu_squared

TOKENS = 8192
HIDDEN = 2688
INTERMEDIATE = 3712
_TOKEN_TILE = 128
_INTERMEDIATE_TILE = 128
_HIDDEN_TILE = 64


@cache
def _note_training_backward(device: torch.device) -> None:
    logging.getLogger(__name__).info("Ran the first frozen shared expert TMA adjoint during Lightning training.")


@triton.jit
def _down_adjoint(
    gradient,
    weight,
    preactivation,
    result,
    hidden: tl.constexpr,
    intermediate: tl.constexpr,
    block_rows: tl.constexpr,
    block_cols: tl.constexpr,
    block_inner: tl.constexpr,
):
    tile = tl.program_id(0)
    tiles_n: tl.constexpr = intermediate // block_cols
    row_start = tile // tiles_n * block_rows
    col_start = tile % tiles_n * block_cols
    accumulated = tl.zeros((block_rows, block_cols), tl.float32)
    for index in tl.range(tl.cdiv(hidden, block_inner), num_stages=3):
        inner_start = index * block_inner
        values = gradient.load([row_start, inner_start])
        weights = weight.load([inner_start, col_start])
        accumulated = tl.dot(values, weights, acc=accumulated)
    rows = row_start + tl.arange(0, block_rows)
    cols = col_start + tl.arange(0, block_cols)
    activation = tl.load(preactivation + rows[:, None] * intermediate + cols[None, :]).to(tl.float32)
    # Round each intermediate at the same boundary as the native BF16 GEMM and square backward.
    grad = accumulated.to(tl.bfloat16).to(tl.float32)
    scaled = (2.0 * activation).to(tl.bfloat16).to(tl.float32)
    adjoint = tl.where(activation <= 0, 0.0, grad * scaled)
    result.store([row_start, col_start], adjoint.to(tl.bfloat16))


class _FrozenSharedExpert(torch.autograd.Function):
    @staticmethod
    def forward(ctx, value, up, down, report_backward):
        projected = linear(value, up)
        ctx.save_for_backward(projected, up, down)
        ctx.report_backward = report_backward
        return linear(relu_squared(projected), down)

    @staticmethod
    @once_differentiable
    def backward(ctx, output_gradient):
        preactivation, up, down = ctx.saved_tensors
        gradient = output_gradient.contiguous()
        adjoint = torch.empty_like(preactivation)
        tiles = (gradient.shape[0] // _TOKEN_TILE) * (INTERMEDIATE // _INTERMEDIATE_TILE)
        _down_adjoint[(tiles,)](
            TensorDescriptor.from_tensor(gradient, [_TOKEN_TILE, _HIDDEN_TILE]),
            TensorDescriptor.from_tensor(down, [_HIDDEN_TILE, _INTERMEDIATE_TILE]),
            preactivation,
            TensorDescriptor.from_tensor(adjoint, [_TOKEN_TILE, _INTERMEDIATE_TILE]),
            HIDDEN,
            INTERMEDIATE,
            _TOKEN_TILE,
            _INTERMEDIATE_TILE,
            _HIDDEN_TILE,
            num_warps=4,
            num_stages=3,
            enable_fp_fusion=False,
        )
        if ctx.report_backward:
            _note_training_backward(gradient.device)
        return linear(adjoint, up.t()), None, None, None


def frozen_shared_expert(value: torch.Tensor, up: torch.Tensor, down: torch.Tensor) -> torch.Tensor:
    """Run the profiled frozen shared expert, preserving its BF16 forward rounding."""
    return _FrozenSharedExpert.apply(value.view(TOKENS, HIDDEN), up, down, True).view_as(value)


def warm_frozen_shared_expert(up: torch.Tensor, down: torch.Tensor) -> None:
    device = up.device
    warm_relu_squared(device)
    with torch.cuda.device(device), torch.enable_grad(), torch.autocast("cuda", enabled=False):
        value = torch.zeros((TOKENS, HIDDEN), device=device, dtype=torch.bfloat16, requires_grad=True)
        output = _FrozenSharedExpert.apply(value, up, down, False)
        torch.autograd.grad(output, value, torch.ones_like(output))
