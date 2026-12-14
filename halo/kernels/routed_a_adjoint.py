"""Reconstruct Lightning checkpoint dropout inside the expert LoRA A gradient."""

import logging
from functools import cache

import torch
import triton
import triton.language as tl

from halo.kernels.lowp.frozen_lightning import QAT_GRAPH_A
from halo.kernels.routed_gather_dropout import SCALE
from halo.kernels.routed_up_b_adjoint import routed_row_tile_ends

_TILE = 64
_STAGES = 3
_warmed = set()


@triton.jit
def _direct_a(
    source,
    ordered,
    mask,
    latent_grad,
    offsets,
    schedule,
    output,
    width: tl.constexpr,
    experts: tl.constexpr,
    tile: tl.constexpr,
    depth: tl.constexpr,
    stages: tl.constexpr,
    scale: tl.constexpr,
):
    # One owner per feature tile. Visit each expert's routed rows in native reduction order.
    pid = tl.program_id(0)
    blocks: tl.constexpr = width // tile
    expert = tl.load(schedule + experts + pid // blocks)
    first = tl.load(offsets + expert - 1, expert > 0, 0)
    end = tl.load(offsets + expert)
    feature = (pid % blocks) * tile + tl.arange(0, tile)
    byte = (pid % blocks) * (tile // 8) + tl.arange(0, tile // 8)
    rank = tl.arange(0, 32)
    acc = tl.zeros((tile, 32), tl.float32)
    for step in tl.range(tl.cdiv(end - first, depth), num_stages=stages):
        row = first + step * depth + tl.arange(0, depth)
        live = row < end
        if ordered is None:  # noqa: SIM108
            token = row
        else:
            token = tl.load(ordered + row, live, 0)
        bits = tl.load(mask + row[:, None] * (width // 8) + byte[None, :], live[:, None], 0)
        x = tl.load(source + token[:, None] * width + feature[None, :], live[:, None], 0)
        grad = tl.load(latent_grad + row[:, None] * 32 + rank[None, :], live[:, None], 0)
        keep = tl.reshape((bits.to(tl.uint32)[:, :, None] >> tl.arange(0, 8)[None, None, :]) & 1, (depth, tile))
        if ordered is None and width == 1856:
            positive = tl.where(x.to(tl.float32) <= 0.0, 0.0, x.to(tl.float32))
            x = (positive * positive).to(tl.bfloat16)
        operand = ((x.to(tl.float32) * keep.to(tl.float32)) * scale).to(tl.bfloat16)
        acc = tl.dot(operand.T, grad, acc=acc)
    tl.store(output + (expert * width + feature[:, None]) * 32 + rank[None, :], acc.to(tl.bfloat16))


def _launch(source, ordered, mask, grad, offsets, schedule=None):
    experts = offsets.numel()
    width = source.size(1)
    if schedule is None:
        schedule = routed_row_tile_ends(offsets, sorted_experts=True)
    result = source.new_empty((experts, width, 32))
    _direct_a[(experts * (width // _TILE),)](
        source,
        ordered,
        mask,
        grad,
        offsets,
        schedule,
        result,
        width,
        experts,
        _TILE,
        64,
        _STAGES,
        SCALE,
        num_warps=4,
        num_stages=_STAGES,
        enable_fp_fusion=False,
    )
    return result


def warm_direct_a(device, *, up, down):
    """Compile the indexed and local stages using the same prefix as the wide B gradient."""
    with torch.cuda.device(device):
        for enabled, width in ((up, 2688), (down, 1856)):
            if not enabled or (device, width) in _warmed:
                continue
            offsets = torch.full((128,), 64, device=device, dtype=torch.int32)
            ordered = torch.zeros(64, device=device, dtype=torch.int64) if width == 2688 else None
            value = torch.zeros((64, width), device=device, dtype=torch.bfloat16)
            grad = torch.zeros((64, 32), device=device, dtype=torch.bfloat16)
            mask = torch.zeros((64, width // 8), device=device, dtype=torch.uint8)
            _launch(value, ordered, mask, grad, offsets)
            _warmed.add((device, width))


@cache
def _report(device, width):
    logging.getLogger(__name__).info("Reconstructed the routed LoRA A gradient operand at width %d on Hopper.", width)


def direct_a_gradient(source, ordered, mask, grad, offsets, *, schedule=None):
    """Form the BF16 A gradient without saving a dense dropped checkpoint operand."""
    device = grad.device
    rows = grad.size(0)
    width = 2688 if ordered is not None else 1856
    if (
        (device, width) not in _warmed
        or (schedule is not None) != QAT_GRAPH_A
        or (
            schedule is not None
            and (
                schedule.device != device
                or schedule.shape != (256,)
                or schedule.dtype != torch.int32
                or not schedule.is_contiguous()
                or schedule.data_ptr() % 16
            )
        )
        or rows not in ((12288, 24576) if QAT_GRAPH_A else (24576, 49152, 98304, 104448, 110592, 196608))
        or grad.shape != (rows, 32)
        or grad.dtype != torch.bfloat16
        or source.shape != (rows // 6 if ordered is not None else rows, width)
        or source.dtype != torch.bfloat16
        or (ordered is not None and (ordered.shape != (rows,) or ordered.dtype != torch.int64))
        or offsets.shape != (128,)
        or offsets.dtype != torch.int32
        or mask.shape != (rows, width // 8)
        or mask.dtype != torch.uint8
        or any(
            t.device != device or not t.is_contiguous() or t.data_ptr() % 16
            for t in (source, ordered, mask, grad, offsets)
            if t is not None
        )
    ):
        raise ValueError("Expected warmed rank-32 Lightning operands and a matching packed dropout mask.")
    result = _launch(source, ordered, mask, grad, offsets, schedule)
    _report(device, width)
    return result


def local_adapter_a_gradient(source, mask, grad, offsets, schedule):
    """Rebuild dropped tiles in registers using the forward Philox bits, including W2 ReLU²."""
    rows, width = source.shape
    if (
        width not in (1856, 2688)
        or offsets.shape != (16,)
        or schedule.shape != (32,)
        or mask.shape != (rows, width // 8)
        or grad.shape != (rows, 32)
        or mask.dtype != torch.uint8
    ):
        raise RuntimeError("Invalid Lightning rank-local A operands.")
    return _launch(source, None, mask, grad, offsets, schedule)
