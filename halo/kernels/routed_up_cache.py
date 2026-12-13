"""Checkpoint storage for Lightning's routed up projection followed by fused ReLU²."""

from __future__ import annotations

from typing import NamedTuple

import torch
import triton
import triton.language as tl

from halo.kernels.nemotron_grouped_lora import NEMOTRON_LIGHTNING_UP_SHAPE

NEMOTRON_LIGHTNING_CHECKPOINT_TOKENS = 8192
_BLOCK = 1024
_RUNTIME_ARGS = ("size",)
_warmed_layouts: set[tuple[torch.device, tuple[int, int]]] = set()


@triton.jit(do_not_specialize=_RUNTIME_ARGS, do_not_specialize_on_alignment=_RUNTIME_ARGS)
def _count(values, mask, counts, size, block: tl.constexpr):
    pid = tl.program_id(0)
    lane = tl.arange(0, block)
    index = pid * block + lane
    valid = index < size
    x = tl.load(values + index, valid, 0).to(tl.bfloat16, bitcast=True).to(tl.float32)
    keep = valid & ~(x <= 0.0)
    bits = keep.to(tl.uint32) << (lane % 32)
    words = tl.sum(tl.reshape(bits, (block // 32, 32)), axis=1)
    tl.store(mask + pid * (block // 32) + tl.arange(0, block // 32), words)
    tl.store(counts + pid, tl.sum(keep.to(tl.int32), axis=0))


@triton.jit
def _positions(mask, prefix, pid, lane):
    begin = tl.load(prefix + pid - 1, pid > 0, 0)
    word = tl.load(mask + pid * (lane.shape[0] // 32) + lane // 32)
    keep = ((word >> (lane % 32)) & 1) == 1
    return begin + tl.cumsum(keep.to(tl.int32), axis=0) - 1, keep


@triton.jit(do_not_specialize=_RUNTIME_ARGS, do_not_specialize_on_alignment=_RUNTIME_ARGS)
def _pack(values, mask, prefix, payload, size, block: tl.constexpr):
    pid = tl.program_id(0)
    lane = tl.arange(0, block)
    index = pid * block + lane
    offset, keep = _positions(mask, prefix, pid, lane)
    bits = tl.load(values + index, keep & (index < size), 0)
    tl.store(payload + offset, bits, keep)


@triton.jit(do_not_specialize=_RUNTIME_ARGS, do_not_specialize_on_alignment=_RUNTIME_ARGS)
def _restore(payload, mask, prefix, values, size, block: tl.constexpr):
    pid = tl.program_id(0)
    lane = tl.arange(0, block)
    index = pid * block + lane
    offset, keep = _positions(mask, prefix, pid, lane)
    bits = tl.load(payload + offset, keep, 0)
    tl.store(values + index, bits, index < size)


class PackedRoutedUp(NamedTuple):
    payload: torch.Tensor
    mask: torch.Tensor
    prefix: torch.Tensor
    shape: torch.Size

    def restore(self) -> torch.Tensor:
        dense = self.payload.new_empty(self.shape)
        _restore[(self.prefix.numel(),)](
            self.payload, self.mask, self.prefix, dense, dense.numel(), _BLOCK, num_warps=4
        )
        return dense.view(torch.bfloat16)


def _encode(value: torch.Tensor) -> PackedRoutedUp | torch.Tensor:
    size = value.numel()
    blocks = triton.cdiv(size, _BLOCK)
    mask = torch.empty(blocks * (_BLOCK // 32), dtype=torch.uint32, device=value.device)
    counts = torch.empty(blocks, dtype=torch.int32, device=value.device)
    bits = value.view(torch.int16)
    _count[(blocks,)](bits, mask, counts, size, _BLOCK, num_warps=4)
    prefix = counts.cumsum(dim=0, dtype=torch.int32)
    # Size the payload exactly. A value that packs to more bytes can use the dense representation.
    kept = max(1, int(prefix[-1].item()))
    if kept * 2 + mask.nbytes + prefix.nbytes >= value.nbytes:
        return value
    payload = bits.new_empty(kept)
    _pack[(blocks,)](bits, mask, prefix, payload, size, _BLOCK, num_warps=4)
    return PackedRoutedUp(payload, mask, prefix, value.shape)


def pack_routed_up(value: torch.Tensor) -> PackedRoutedUp | torch.Tensor:
    """Save the bits of each value read by the following fused ReLU²."""
    if (value.device, value.shape) not in _warmed_layouts:
        raise RuntimeError("Routed-up compaction needs its layout warmed at model load.")
    if value.dtype != torch.bfloat16 or not value.is_contiguous():
        raise ValueError("Routed-up compaction requires contiguous BF16 preactivations.")
    return _encode(value)


def warm_compact_routed_up(device: torch.device, top_k: int) -> None:
    """Compile compact storage and restoration before the first checkpointed step."""
    shape = (NEMOTRON_LIGHTNING_CHECKPOINT_TOKENS * top_k, NEMOTRON_LIGHTNING_UP_SHAPE[2])
    key = (device, shape)
    if key in _warmed_layouts:
        return
    with torch.cuda.device(device):
        value = torch.full(shape, -1, device=device, dtype=torch.bfloat16)
        value[::2].fill_(1)
        packed = _encode(value)
        if not isinstance(packed, PackedRoutedUp):
            raise RuntimeError("The routed-up cache warmup must exercise compaction.")
        packed.restore()
    _warmed_layouts.add(key)
