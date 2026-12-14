"""Fuse the BF16 input adjoint for pinned Lightning routed-down replay."""

import logging
from functools import cache

import torch
import triton
import triton.language as tl

from halo.env import env_flag
from halo.kernels.routed_up_b_adjoint import routed_row_tile_ends

PACKED_W2_ADJOINT = env_flag("HALO_NEMOTRON_PACKED_W2_ADJOINT")
_BLOCK = 512
_WIDTH = 1856
_warm = set()
_reported = set()
logger = logging.getLogger(__name__)


@triton.jit(do_not_specialize=["n"])
def _activation_adjoint(base, adapter, mask, preactivation, output, n, BLOCK: tl.constexpr, PACKED: tl.constexpr):
    index = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    live = index < n
    x = tl.load(preactivation + index, live, other=0).to(tl.float32)
    grad_base = tl.load(base + index, live, other=0).to(tl.float32)
    grad_adapter = tl.load(adapter + index, live, other=0).to(tl.float32)
    if PACKED:
        group = tl.program_id(0) * (BLOCK // 8) + tl.arange(0, BLOCK // 8)
        bits = tl.load(mask + group, group * 8 < n, other=0).to(tl.uint32)
        kept = tl.reshape((bits[:, None] >> tl.arange(0, 8)[None, :]) & 1, (BLOCK,)).to(tl.float32)
    else:
        kept = tl.load(mask + index, live, other=0).to(tl.float32)
    # Native dropout, the gradient sum and SquareBackward each round to BF16.
    dropout = ((kept * grad_adapter) * (1.0 / (1.0 - 0.05))).to(tl.bfloat16).to(tl.float32)
    merged = (grad_base + dropout).to(tl.bfloat16).to(tl.float32)
    twice_relu = (x * 2.0).to(tl.bfloat16).to(tl.float32)
    tl.store(output + index, tl.where(x <= 0.0, 0.0, twice_relu * merged), live)


def pinned_down_activation_adjoint(
    base: torch.Tensor, adapter: torch.Tensor, mask: torch.Tensor, preactivation: torch.Tensor
) -> torch.Tensor:
    """Return the routed-up gradient from two BF16 down gradients and the native dropout mask."""
    packed = mask.dtype == torch.uint8
    if (
        not base.is_cuda
        or base.dtype != torch.bfloat16
        or adapter.dtype != torch.bfloat16
        or preactivation.dtype != torch.bfloat16
        or mask.device != base.device
        or not mask.is_contiguous()
        or (packed and (base.ndim != 2 or base.size(1) % 8 or mask.shape != (base.size(0), base.size(1) // 8)))
        or (not packed and (mask.dtype != torch.bool or mask.shape != base.shape))
        or any(
            t.device != base.device or t.shape != base.shape or not t.is_contiguous()
            for t in (base, adapter, preactivation)
        )
    ):
        raise ValueError(
            "The pinned down activation adjoint requires matching contiguous BF16 inputs and a matching bool or packed mask."
        )
    output = torch.empty_like(base)
    n = output.numel()
    _activation_adjoint[(triton.cdiv(n, _BLOCK),)](
        base, adapter, mask, preactivation, output, n, BLOCK=_BLOCK, PACKED=packed, num_warps=4, enable_fp_fusion=False
    )
    return output


@cache
def warm_pinned_down_activation_adjoint(device: torch.device, *, packed: bool = False) -> None:
    """Compile the runtime-sized BF16 adjoint during arena setup."""
    with torch.cuda.device(device):
        gradient = torch.zeros((1, _BLOCK), device=device, dtype=torch.bfloat16)
        mask = (
            torch.full((1, _BLOCK // 8), 255, dtype=torch.uint8, device=device)
            if packed
            else torch.ones_like(gradient, dtype=torch.bool)
        )
        pinned_down_activation_adjoint(gradient, gradient, mask, gradient)

    if packed and PACKED_W2_ADJOINT:
        with torch.cuda.device(device):
            empty = torch.zeros((64, _WIDTH), dtype=torch.bfloat16, device=device)
            latent = torch.zeros((64, 32), dtype=torch.bfloat16, device=device)
            a = torch.zeros((128, _WIDTH, 32), dtype=torch.bfloat16, device=device)
            bits = torch.full((64, _WIDTH // 8), 255, dtype=torch.uint8, device=device)
            offsets = torch.full((128,), 64, dtype=torch.int32, device=device)
            _launch_w2(empty, latent, a, bits, torch.zeros_like(empty), offsets)
            _warm.add(device)


@triton.jit
def _adapter_input_activation(
    hidden_gradient,
    adapter_a,
    base_gradient,
    mask,
    preactivation,
    offsets,
    tile_ends,
    experts: tl.constexpr,
    width: tl.constexpr,
    rank: tl.constexpr,
    bm: tl.constexpr,
    bn: tl.constexpr,
):
    row_tile = tl.program_id(0)
    if row_tile < tl.load(tile_ends + experts - 1):
        prefix = tl.load(tile_ends + tl.arange(0, experts))
        expert = tl.sum((prefix <= row_tile).to(tl.int32))
        prev_tile = tl.load(tile_ends + expert - 1, expert > 0, 0)
        start = tl.load(offsets + expert - 1, expert > 0, 0)
        end = tl.load(offsets + expert)
        row = start + (row_tile - prev_tile) * bm + tl.arange(0, bm)
        col = tl.program_id(1) * bn + tl.arange(0, bn)
        latent = tl.arange(0, rank)
        rows_live = row[:, None] < end
        d_hidden = tl.load(hidden_gradient + row[:, None] * rank + latent[None, :], rows_live, 0)
        a = tl.load(adapter_a + (expert * width + col[None, :]) * rank + latent[:, None])
        adapter_dx = tl.dot(d_hidden, a).to(tl.bfloat16).to(tl.float32)
        flat = row[:, None] * width + col[None, :]
        live = rows_live
        x = tl.load(preactivation + flat, live, 0).to(tl.float32)
        base = tl.load(base_gradient + flat, live, 0).to(tl.float32)
        # Each byte spans eight neighboring columns of the same routed row.
        byte = tl.program_id(1) * (bn // 8) + tl.arange(0, bn // 8)
        bits = tl.load(mask + row[:, None] * (width // 8) + byte[None, :], rows_live, 0).to(tl.uint32)
        kept = tl.reshape((bits[:, :, None] >> tl.arange(0, 8)[None, :]) & 1, (bm, bn)).to(tl.float32)
        dropout = ((kept * adapter_dx) * (1.0 / (1.0 - 0.05))).to(tl.bfloat16).to(tl.float32)
        total = (base + dropout).to(tl.bfloat16).to(tl.float32)
        twice_relu = (x * 2.0).to(tl.bfloat16).to(tl.float32)
        tl.store(base_gradient + flat, tl.where(x <= 0.0, 0.0, twice_relu * total), live)


def _launch_w2(base, hidden, a, mask, x, offsets):
    ends = routed_row_tile_ends(offsets)
    grid = (triton.cdiv(base.size(0), 64) + 127, _WIDTH // 64)
    _adapter_input_activation[grid](
        hidden, a, base, mask, x, offsets, ends, 128, _WIDTH, 32, 64, 64, num_warps=4, enable_fp_fusion=False
    )
    torch.autograd.graph.increment_version(base)


def packed_down_adjoint_(base, hidden, a, mask, x, offsets):
    """Consume the private frozen dX allocation. Each tile reads and replaces only its own elements."""
    rows = base.size(0)
    if (
        base.device not in _warm
        or not base.is_cuda
        or base.requires_grad
        or base._base is not None
        or rows not in (24576, 49152, 98304, 104448, 110592, 196608)
        or base.shape != (rows, _WIDTH)
        or x.shape != base.shape
        or hidden.shape != (rows, 32)
        or a.shape != (128, _WIDTH, 32)
        or offsets.shape != (128,)
        or offsets.dtype != torch.int32
        or mask.shape != (rows, _WIDTH // 8)
        or mask.dtype != torch.uint8
        or any(t.dtype != torch.bfloat16 for t in (base, hidden, a, x))
        or any(
            t.device != base.device or not t.is_contiguous() or t.data_ptr() % 16
            for t in (base, hidden, a, mask, x, offsets)
        )
    ):
        raise RuntimeError("Expected warmed packed Lightning W2 adjoint with a fresh BF16 frozen gradient.")
    _launch_w2(base, hidden, a, mask, x, offsets)
    if base.device not in _reported:
        logger.info("Nemotron fused packed W2 adapter and activation gradients in the frozen gradient buffer.")
        _reported.add(base.device)
    return base
