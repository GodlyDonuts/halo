"""Compute Lightning's routed rank-32 LoRA B adjoints from ordinary BF16 dY."""

import logging

import torch
import triton
import triton.language as tl

from halo.env import env_flag
from halo.kernels.lowp.frozen_lightning import QAT_GRAPH_A
from halo.kernels.nemotron_grouped_lora import (
    NEMOTRON_LIGHTNING_DOWN_SHAPE,
    NEMOTRON_LIGHTNING_UP_SHAPE,
    is_hopper_grouped_lora_device,
    routed_gradient_tile,
)
from halo.kernels.routed_up_cache import NEMOTRON_LIGHTNING_CHECKPOINT_TOKENS

logger = logging.getLogger(__name__)

_EXPERTS, _, _WIDTH = NEMOTRON_LIGHTNING_UP_SHAPE
_RANK = 32
_ROWS = NEMOTRON_LIGHTNING_CHECKPOINT_TOKENS * 6
_WIDE_ROWS = (24_576, 49_152, 98_304, 104_448, 110_592, 196_608)
_WIDE_WIDTHS = (_WIDTH, NEMOTRON_LIGHTNING_DOWN_SHAPE[2])
WIDE_ROUTED_B_ADJOINT = env_flag("HALO_NEMOTRON_FUSED_WIDE_ROUTED_B_ADJOINT")
_SHORT_ADAPTER = WIDE_ROUTED_B_ADJOINT and not env_flag("HALO_NEMOTRON_PACKED_ROUTED_DROPOUT")
_SHORT_ROWS = (6_144, 12_288, 24_576) if env_flag("HALO_NEMOTRON_RESIDENT_MAMBA") else (6_144, 12_288)
_ROW_TILE, _WIDTH_TILE, _K_TILE = 64, 64, 64
_WARPS, _STAGES, _CTAS_PER_SM = 4, 3, 4
_warmed_grids: dict[torch.device, int] = {}
_reported_layouts: set[tuple[torch.device, int, bool, bool]] = set()


@triton.jit
def _row_tile_ends(offsets, row_tiles, experts: tl.constexpr, bm: tl.constexpr, sorted_experts: tl.constexpr):
    expert = tl.arange(0, experts)
    end = tl.load(offsets + expert)
    begin = tl.load(offsets + expert - 1, expert > 0, 0)
    counts = end - begin
    tl.store(row_tiles + expert, tl.cumsum(tl.cdiv(counts, bm)))
    if sorted_experts:
        # Stable descending lengths spread expensive dB tasks across programs before assigning the short groups.
        key = counts * experts + (experts - 1 - expert)
        ordered = tl.sort(key, descending=True)
        tl.store(row_tiles + experts + expert, experts - 1 - ordered % experts)


@triton.jit
def _bf16_cotangent(gradient):
    # Match aten's BF16 multiply before the native matrix products consume dY.
    return (gradient.to(tl.float32) * 2.0).to(tl.bfloat16)


@triton.jit
def _hidden_tile(
    dy,
    tokens,
    gates,
    adapter,
    dx,
    begin,
    end,
    expert,
    width: tl.constexpr,
    bm: tl.constexpr,
    bk: tl.constexpr,
    rank: tl.constexpr,
    stages: tl.constexpr,
):
    row = begin + tl.arange(0, bm)
    feature = tl.arange(0, bk)
    latent = tl.arange(0, rank)
    acc = tl.zeros((bm, rank), tl.float32)
    for step in tl.range(width // bk, num_stages=stages):
        column = step * bk + feature
        g = routed_gradient_tile(dy, tokens, gates, row, column, end, width)
        b = tl.load(adapter + (expert * rank + latent[None, :]) * width + column[:, None])
        acc = tl.dot(_bf16_cotangent(g), b, acc)
    tl.store(
        dx + row[:, None] * rank + latent[None, :],
        acc.to(tl.bfloat16),
        row[:, None] < end,
    )


@triton.jit
def _adapter_tile(
    dy,
    tokens,
    gates,
    hidden,
    dw,
    begin,
    end,
    expert,
    n0,
    width: tl.constexpr,
    bn: tl.constexpr,
    bk: tl.constexpr,
    rank: tl.constexpr,
    stages: tl.constexpr,
):
    column = n0 + tl.arange(0, bn)
    step_row = tl.arange(0, bk)
    latent = tl.arange(0, rank)
    acc = tl.zeros((bn, rank), tl.float32)
    for step in tl.range(tl.cdiv(end - begin, bk), num_stages=stages):
        row = begin + step * bk + step_row
        live = row[:, None] < end
        g = routed_gradient_tile(dy, tokens, gates, row, column, end, width)
        h = tl.load(hidden + row[:, None] * rank + latent[None, :], live, 0)
        # The register operand is dY.T, so dB.T is accumulated here and transposed at the store.
        acc = tl.dot(_bf16_cotangent(g).T, h, acc)
    tl.store(
        dw + (expert * rank + latent[None, :]) * width + column[:, None],
        acc.to(tl.bfloat16),
    )


@triton.jit
def _persistent_b_vjp(
    dy,
    tokens,
    gates,
    adapter,
    hidden,
    offsets,
    row_tiles,
    dx,
    dw,
    width: tl.constexpr,
    experts: tl.constexpr,
    rank: tl.constexpr,
    bm: tl.constexpr,
    bn: tl.constexpr,
    bk: tl.constexpr,
    stages: tl.constexpr,
    sorted_experts: tl.constexpr,
):
    prefix = tl.load(row_tiles + tl.arange(0, experts))
    split = tl.load(row_tiles + experts - 1)
    tasks = split + experts * (width // bn)
    for task in range(tl.program_id(0), tasks, tl.num_programs(0)):
        if task < split:
            expert = tl.sum((prefix <= task).to(tl.int32))
            first = tl.load(offsets + expert - 1, expert > 0, 0)
            end = tl.load(offsets + expert)
            previous = tl.load(row_tiles + expert - 1, expert > 0, 0)
            row = first + (task - previous) * bm
            _hidden_tile(
                dy,
                tokens,
                gates,
                adapter,
                dx,
                row,
                end,
                expert,
                width,
                bm,
                bk,
                rank,
                stages,
            )
        else:
            tile = task - split
            if sorted_experts:
                tiles_per_expert: tl.constexpr = width // bn
                expert = tl.load(row_tiles + experts + tile // tiles_per_expert)
                n0 = tile % tiles_per_expert * bn
            else:
                expert = tile % experts
                n0 = tile // experts * bn
            begin = tl.load(offsets + expert - 1, expert > 0, 0)
            end = tl.load(offsets + expert)
            _adapter_tile(
                dy,
                tokens,
                gates,
                hidden,
                dw,
                begin,
                end,
                expert,
                n0,
                width,
                bn,
                bk,
                rank,
                stages,
            )


def routed_row_tile_ends(offsets, *, sorted_experts=False):
    """Map the common 64-row tiles to Lightning experts including empty groups."""
    rows = offsets.numel() * (2 if sorted_experts else 1)
    row_tiles = torch.empty(rows, dtype=offsets.dtype, device=offsets.device)
    _row_tile_ends[(1,)](offsets, row_tiles, offsets.numel(), _ROW_TILE, sorted_experts)
    return row_tiles


@triton.jit
def _short_a(source, latent_grad, offsets, schedule, result, width: tl.constexpr):
    pid = tl.program_id(0)
    blocks: tl.constexpr = width // 64
    expert = tl.load(schedule + 128 + pid // blocks)
    first = tl.load(offsets + expert - 1, expert > 0, 0)
    end = tl.load(offsets + expert)
    feature = (pid % blocks) * 64 + tl.arange(0, 64)
    rank = tl.arange(0, 32)
    acc = tl.zeros((64, 32), tl.float32)
    for step in tl.range(tl.cdiv(end - first, 64), num_stages=3):
        row = first + step * 64 + tl.arange(0, 64)
        live = row[:, None] < end
        x = tl.load(source + row[:, None] * width + feature[None, :], live, 0)
        grad = tl.load(latent_grad + row[:, None] * 32 + rank[None, :], live, 0)
        acc = tl.dot(x.T, grad, acc)
    tl.store(result + (expert * width + feature[:, None]) * 32 + rank[None, :], acc.to(tl.bfloat16))


def _short_a_weight(source, grad, offsets, schedule):
    width = source.size(1)
    result = source.new_empty((128, width, 32))
    _short_a[(128 * (width // 64),)](
        source, grad, offsets, schedule, result, width, num_warps=4, num_stages=3, enable_fp_fusion=False
    )
    return result


def _launch(dy, adapter, hidden, offsets, ctas, *, sorted_experts=False, tokens=None, gates=None, dropped=None, row_tiles=None):
    if row_tiles is None:
        row_tiles = routed_row_tile_ends(offsets, sorted_experts=sorted_experts)
    grad_hidden = torch.empty_like(hidden)
    grad_adapter = torch.empty_like(adapter)
    _persistent_b_vjp[(ctas,)](
        dy,
        tokens,
        gates,
        adapter,
        hidden,
        offsets,
        row_tiles,
        grad_hidden,
        grad_adapter,
        dy.size(1),
        offsets.numel(),
        _RANK,
        _ROW_TILE,
        _WIDTH_TILE,
        _K_TILE,
        _STAGES,
        sorted_experts,
        num_warps=_WARPS,
        num_stages=_STAGES,
        enable_fp_fusion=False,
    )
    if QAT_GRAPH_A and sorted_experts and offsets.numel() == _EXPERTS:
        return grad_hidden, grad_adapter, row_tiles
    if dropped is not None:
        return grad_hidden, grad_adapter, _short_a_weight(dropped, grad_hidden, offsets, row_tiles)
    return grad_hidden, grad_adapter


def use_short_routed_adjoint(dy):
    """Reuse the B scheduler for the A weight gradient on the fully retained short rows."""
    return _SHORT_ADAPTER and dy.ndim == 2 and dy.size(0) in _SHORT_ROWS and dy.size(1) in _WIDE_WIDTHS


def use_wide_routed_b_adjoint(dy):
    """Select the wide W1 and W2 cotangents admitted for this Hopper path."""
    return (
        WIDE_ROUTED_B_ADJOINT
        and dy.ndim == 2
        and dy.size(0) in _WIDE_ROWS
        and dy.size(1) in _WIDE_WIDTHS
        and not use_short_routed_adjoint(dy)
    )


def supports_routed_up_b_adjoint(dy, adapter, hidden, offsets):
    """Check the exact BF16 layout before dispatching the persistent adjoint."""
    return (
        (dy.shape == (_ROWS, _WIDTH) or use_wide_routed_b_adjoint(dy) or use_short_routed_adjoint(dy))
        and adapter.shape == (_EXPERTS, _RANK, dy.size(1))
        and hidden.shape == (dy.size(0), _RANK)
        and offsets.shape == (_EXPERTS,)
        and offsets.dtype == torch.int32
        and is_hopper_grouped_lora_device(dy.device)
        and all(t.dtype == torch.bfloat16 for t in (dy, adapter, hidden))
        and all(
            t.device == dy.device and t.is_contiguous() and t.data_ptr() % 16 == 0
            for t in (dy, adapter, hidden, offsets)
        )
    )


def routed_up_b_adjoint(dy, adapter, hidden, offsets, *, dropped=None):
    """Launch the warmed rank-32 operator on expert-sorted BF16 gradients."""
    if dy.device not in _warmed_grids:
        raise RuntimeError("Routed-up LoRA B adjoint was not warmed. Load the model through Halo.")
    wide = use_wide_routed_b_adjoint(dy)
    short = use_short_routed_adjoint(dy)
    if QAT_GRAPH_A:
        if not short or dropped is not None or dy.size(0) not in (12288, 24576):
            raise ValueError("Graph adapters require a packed mask on the retained short route.")
    elif short:
        if (
            dropped is None
            or dropped.shape != (dy.size(0), sum(_WIDE_WIDTHS) - dy.size(1))
            or dropped.device != dy.device
            or dropped.dtype != torch.bfloat16
            or not dropped.is_contiguous()
            or dropped.data_ptr() % 16
        ):
            raise ValueError("Expected the aligned native BF16 dropout operand for both short adapter gradients.")
    elif dropped is not None:
        raise ValueError("Only short routed rows accept a saved A operand.")
    result = _launch(
        dy, adapter, hidden, offsets, _warmed_grids[dy.device], sorted_experts=wide or short, dropped=dropped
    )
    identity = (dy.device, dy.size(1), wide, short)
    if identity not in _reported_layouts:
        if short:
            logger.info(
                "Nemotron shared the short rank-32 A and B gradient schedule at width %d on Hopper.", dy.size(1)
            )
        elif wide:
            logger.info("Nemotron fused the wide routed rank-32 LoRA B adjoint at width %d on Hopper.", dy.size(1))
        else:
            logger.info("Nemotron fused the routed-up rank-32 LoRA B adjoint on Hopper.")
        _reported_layouts.add(identity)
    return result


def implicit_down_b(grad, adapter, hidden, offsets, tokens, gates):
    """Use token-local gradients in both rank-32 products."""
    return _launch(
        grad, adapter, hidden, offsets, _warmed_grids[grad.device], sorted_experts=True, tokens=tokens, gates=gates
    )


def warm_routed_up_b_adjoint(device):
    """Compile the fixed-layout kernel using runtime expert offsets."""
    if not is_hopper_grouped_lora_device(device):
        return
    if device.index is None:
        device = torch.device(device.type, torch.cuda.current_device())
    if device in _warmed_grids:
        return
    with torch.cuda.device(device):
        kwargs = {"device": device, "dtype": torch.bfloat16}
        hidden = torch.zeros((_ROW_TILE, _RANK), **kwargs)
        offsets = torch.full((_EXPERTS,), _ROW_TILE, device=device, dtype=torch.int32)
        ctas = _CTAS_PER_SM * torch.cuda.get_device_properties(device).multi_processor_count
        layouts = [(_WIDTH, False)]
        if WIDE_ROUTED_B_ADJOINT:
            layouts.extend((width, True) for width in _WIDE_WIDTHS)
        for width, sorted_experts in layouts:
            dy = torch.zeros((_ROW_TILE, width), **kwargs)
            adapter = torch.zeros((_EXPERTS, _RANK, width), **kwargs)
            dropped = None
            if sorted_experts and _SHORT_ADAPTER:
                dropped = torch.zeros((_ROW_TILE, sum(_WIDE_WIDTHS) - width), **kwargs)
            _launch(dy, adapter, hidden, offsets, ctas, sorted_experts=sorted_experts, dropped=dropped)
    _warmed_grids[device] = ctas


def local_adapter_b_gradients(dy, adapter, hidden, offsets, schedule):
    """Share the forward row prefix and consume unscaled dY for both rank-local B products."""
    if (
        dy.ndim != 2
        or dy.size(1) not in _WIDE_WIDTHS
        or adapter.shape != (16, 32, dy.size(1))
        or hidden.shape != (dy.size(0), 32)
        or schedule.shape != (32,)
        or offsets.shape != (16,)
        or dy.dtype != torch.bfloat16
        or not dy.is_contiguous()
    ):
        raise RuntimeError("Invalid Lightning rank-local B operands.")
    return _launch(dy, adapter, hidden, offsets, 132 * _CTAS_PER_SM, sorted_experts=True, row_tiles=schedule)
