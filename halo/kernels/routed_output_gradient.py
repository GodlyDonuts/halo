"""Fuse Lightning's weighted-unpermute adjoint with both BF16 down-projection cotangents."""

from __future__ import annotations

import logging
from typing import NamedTuple

import torch
import triton
import triton.language as tl

from halo.kernels.moe_permute import MoEWeightedUnpermute, gather_reduce_rows
from halo.kernels.nemotron_grouped_lora import NEMOTRON_LIGHTNING_DOWN_SHAPE, is_hopper_grouped_lora_device

logger = logging.getLogger(__name__)

LIGHTNING_WEIGHTED_TOKENS = 8192
_TOP_K = 6
_ROUTES_PER_CTA = 3
_HIDDEN = NEMOTRON_LIGHTNING_DOWN_SHAPE[2]
_REDUCTION_TILE = 1024
_RUNTIME_ARGS = ("grad_stride",)
_warmed_weighted_devices: set[torch.device] = set()
_reported_weighted_devices: set[torch.device] = set()


class RoutedDownGradientEdges(NamedTuple):
    """The normal down result and a storage alias for the separately scaled LoRA cotangent."""

    value: torch.Tensor
    scale_edge: torch.Tensor


@triton.jit(do_not_specialize=_RUNTIME_ARGS, do_not_specialize_on_alignment=_RUNTIME_ARGS)
def _weighted_down_backward(
    grad_output,
    expert_output,
    route_weights,
    inverse,
    grad_expert,
    grad_weights,
    grad_scaled,
    hidden,
    grad_stride,
    reduction_tile: tl.constexpr,
    routes_per_cta: tl.constexpr,
    top_k: tl.constexpr,
):
    token = tl.program_id(0).to(tl.int64)
    first = tl.program_id(1) * routes_per_cta
    rows = ()
    weights = ()
    dots = ()
    for route in tl.static_range(routes_per_cta):
        row = tl.load(inverse + token * top_k + first + route).to(tl.int64)
        rows += (row,)
        weights += (tl.load(route_weights + row).to(tl.float32),)
        dots += (tl.zeros((reduction_tile,), dtype=tl.float32),)
    lane = tl.arange(0, reduction_tile)
    for start in range(0, hidden, reduction_tile):
        cols = start + lane
        live = cols < hidden
        gradient = tl.load(grad_output + token * grad_stride + cols, live, 0).to(tl.float32)
        updated = ()
        for route in tl.static_range(routes_per_cta):
            index = rows[route] * hidden + cols
            weighted = (gradient * weights[route]).to(tl.bfloat16)
            tl.store(grad_expert + index, weighted, live)
            # The ordinary BF16 cotangent crosses a BF16 rounding before the LoRA multiply.
            tl.store(grad_scaled + index, weighted.to(tl.float32) * 2.0, live)
            value = tl.load(expert_output + index, live, 0).to(tl.float32)
            updated += (dots[route] + gradient * value,)
        dots = updated
    for route in tl.static_range(routes_per_cta):
        tl.store(grad_weights + rows[route], tl.sum(dots[route], 0))


def _weighted_down_gradients(grad_output, value, weights, inverse):
    if grad_output.stride(-1) != 1:
        grad_output = grad_output.contiguous()
    grad_expert = torch.empty_like(value)
    grad_scaled = torch.empty_like(value)
    grad_weights = torch.empty_like(weights, dtype=torch.float32)
    _weighted_down_backward[(grad_output.shape[0], _TOP_K // _ROUTES_PER_CTA)](
        grad_output,
        value,
        weights,
        inverse,
        grad_expert,
        grad_weights,
        grad_scaled,
        value.shape[1],
        grad_output.stride(0),
        _REDUCTION_TILE,
        _ROUTES_PER_CTA,
        _TOP_K,
        num_warps=4,
    )
    return grad_expert, grad_scaled, grad_weights


def warm_weighted_down_gradient(device: torch.device) -> None:
    """Warm the three-route BF16 adjoint for contiguous and padded upstream rows."""
    if not is_hopper_grouped_lora_device(device) or device in _warmed_weighted_devices:
        return
    with torch.cuda.device(device):
        value = torch.zeros((_TOP_K, _HIDDEN), device=device, dtype=torch.bfloat16)
        weights = value.new_zeros((_TOP_K,))
        inverse = torch.arange(_TOP_K, device=device).view(1, _TOP_K)
        _weighted_down_gradients(value[:1], value, weights, inverse)
    _warmed_weighted_devices.add(device)


class _WeightedDownUnpermute(torch.autograd.Function):
    @staticmethod
    def forward(ctx, value, scale_edge, weights, inverse):
        ctx.save_for_backward(value, weights, inverse)
        return gather_reduce_rows(value, inverse, weights)

    @staticmethod
    def backward(ctx, grad_output):
        value, weights, inverse = ctx.saved_tensors
        ordinary, scaled, grad_weights = _weighted_down_gradients(grad_output, value, weights, inverse)
        if value.device not in _reported_weighted_devices:
            logger.info("Nemotron fused weighted routed-down backward ran on Lightning.")
            _reported_weighted_devices.add(value.device)
        return ordinary, scaled, grad_weights.to(weights.dtype), None


def weighted_routed_down_unpermute(
    output: RoutedDownGradientEdges,
    weights: torch.Tensor,
    sorted_token: torch.Tensor,
    inverse: torch.Tensor,
) -> torch.Tensor:
    """Combine exact top-6 EP1 routes and send both cotangents to the paired down projection."""
    value, scale_edge = output
    if not torch.is_grad_enabled() or not weights.requires_grad:
        return MoEWeightedUnpermute.apply(value, weights, sorted_token, inverse)
    rows = LIGHTNING_WEIGHTED_TOKENS * _TOP_K
    if (
        value.shape != (rows, _HIDDEN)
        or scale_edge.shape != value.shape
        or weights.shape != (rows,)
        or sorted_token.shape != (rows,)
        or inverse.shape != (LIGHTNING_WEIGHTED_TOKENS, _TOP_K)
        or any(t.dtype != torch.bfloat16 for t in (value, scale_edge, weights))
        or sorted_token.dtype != torch.int64
        or inverse.dtype != torch.int64
        or any(
            t.device != value.device or not t.is_contiguous()
            for t in (value, scale_edge, weights, sorted_token, inverse)
        )
        or scale_edge.data_ptr() != value.data_ptr()
    ):
        raise ValueError("Expected the contiguous 8K BF16 Lightning EP1 weighted-down layout.")
    if value.device not in _warmed_weighted_devices:
        raise RuntimeError("Weighted down gradient was not warmed at model load.")
    return _WeightedDownUnpermute.apply(value, scale_edge, weights, inverse)
