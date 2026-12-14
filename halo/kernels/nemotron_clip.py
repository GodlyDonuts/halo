"""One guarded BF16 scaling launch for the local Lightning EP gradient list."""

from __future__ import annotations

import logging
from functools import cache

import torch
import triton
import triton.language as tl

from halo.env import env_flag

GUARDED_CLIP = env_flag("HALO_NEMOTRON_QAT_GUARDED_CLIP")
FOLD_NORM = env_flag("HALO_NEMOTRON_QAT_FOLD_NORM")
_ready = {}
if FOLD_NORM and not GUARDED_CLIP:
    raise ValueError("Lightning norm folding requires guarded clipping.")


@triton.jit
def _squares(table, partial, block: tl.constexpr):
    # One row of CTAs owns a shard. No atomics or cross-shard reduction order races.
    part = tl.program_id(0)
    count = tl.num_programs(0)
    i = tl.program_id(1)
    data = tl.load(table + 2 * i).to(tl.pointer_type(tl.bfloat16))
    size = tl.load(table + 2 * i + 1).to(tl.int32)
    total = tl.full((block,), 0, tl.float32)
    for start in tl.range(part * block, size, count * block, num_stages=2):
        pos = start + tl.arange(0, block)
        x = tl.load(tl.multiple_of(data, 8) + pos, pos < size, 0.0).to(tl.float32)
        total += x * x
    tl.store(partial + i * count + part, tl.sum(total, 0))


def _descriptor(shards, device):
    # Each gradient is fresh. The table expires with this call to the trainer.
    return torch.tensor(_check(shards, device), dtype=torch.int64, pin_memory=True).to(device, non_blocking=True)


def _norm(table, rows, *, partitions=128, block=2048):
    values = torch.empty((rows, partitions), device=table.device, dtype=torch.float32)
    _squares[(partitions, rows)](table, values, block, num_warps=4)
    return values.sum().sqrt()


def local_clip_norm(shards):
    """Return the FP32 norm and a row for each current, disjoint BF16 gradient."""
    if not FOLD_NORM or not shards or shards[0].device not in _ready:
        raise RuntimeError("Load Lightning QAT with local norm folding before measuring the gradient.")
    table = _descriptor(shards, shards[0].device)
    _fold_notice(len(shards), shards[0].device)
    return _norm(table, len(shards)), table


@cache
def _fold_notice(count, device):
    logging.getLogger(__name__).info("Lightning folded %d BF16 gradient norms on %s.", count, device)


@triton.jit
def _scale(table, coefficient, norm, round_scale: tl.constexpr, block: tl.constexpr):
    # Check the actual FP32 coefficient on the GPU, after Halo's clamp and NaN handling.
    # A NaN norm still follows the multiply path to preserve native NaN propagation.
    s = tl.load(coefficient)
    total = tl.load(norm)
    if (s != 1.0) | (total != total):
        i = tl.program_id(1)
        base = tl.load(table + 2 * i).to(tl.pointer_type(tl.bfloat16))
        size = tl.load(table + 2 * i + 1).to(tl.int32)
        factor = s.to(tl.bfloat16).to(tl.float32) if round_scale else s
        for start in range(tl.program_id(0) * block, size, tl.num_programs(0) * block):
            off = start + tl.arange(0, block)
            ptr = tl.multiple_of(base, 8) + off
            x = tl.load(ptr, off < size, 0.0)
            tl.store(ptr, x.to(tl.float32) * factor, off < size)


def _check(shards, device):
    records = []
    spans = []
    for grad in shards:
        if (
            grad.device != device
            or grad.dtype != torch.bfloat16
            or grad.layout != torch.strided
            or grad.requires_grad
            or grad.is_conj()
            or grad.is_neg()
            or not grad.is_contiguous()
            or not 0 < grad.numel() < (1 << 30)
            or grad.data_ptr() % 16
        ):
            raise ValueError("Expected aligned, contiguous BF16 Lightning gradients.")
        start = grad.data_ptr()
        records.extend((start, grad.numel()))
        spans.append((start, start + 2 * grad.numel()))
    spans.sort()
    if not 0 < len(spans) <= 65535 or any(lo < end for (_, end), (lo, _) in zip(spans, spans[1:], strict=False)):
        raise ValueError("Expected a nonempty list of disjoint Lightning gradients.")
    return records


def _round_scale(x, scalar):
    # PyTorch's scalar promotion depends on the dispatch implementation.
    expected = x.clone()
    torch._foreach_mul_([expected], scalar)
    direct = (x.float() * scalar).bfloat16()
    rounded = (x.float() * scalar.bfloat16().float()).bfloat16()
    matches = (torch.equal(direct, expected), torch.equal(rounded, expected))
    if matches[0] == matches[1]:
        raise RuntimeError("Could not distinguish native gradient scalar promotion.")
    return matches[1]


def _apply(shards, coefficient, norm, round_scale, table=None):
    if table is None:
        table = _descriptor(shards, coefficient.device)
    _scale[(32, len(shards))](table, coefficient, norm, round_scale, 4096, num_warps=4)
    torch.autograd.graph.increment_version(shards)


def warm_guarded_clip(device):
    if not GUARDED_CLIP or device in _ready:
        return
    if (
        not env_flag("HALO_NEMOTRON_QAT_FP8")
        or torch.cuda.device_count() != 1
        or torch.cuda.get_device_capability(device) != (9, 0)
    ):
        raise RuntimeError("Guarded clipping requires native Lightning QAT on one Hopper.")
    x = torch.arange(-4096, 4096, device=device, dtype=torch.float32).bfloat16()
    norm = torch.full((), 1.2818, device=device, dtype=torch.float32)
    scalar = norm.reciprocal()
    round_scale = _round_scale(x, scalar)
    if FOLD_NORM:
        reduced = _norm(_descriptor([x], device), 1)
        torch.testing.assert_close(reduced, torch.linalg.vector_norm(x, dtype=torch.float32), rtol=2e-6, atol=0)
    expected = x.clone()
    torch._foreach_mul_([expected], scalar)
    _apply([x], scalar, norm, round_scale)
    if not torch.equal(x.view(torch.int16), expected.view(torch.int16)):
        raise RuntimeError("The guarded Lightning clip differed from PyTorch at load.")
    _ready[device] = round_scale
    logging.getLogger(__name__).info("Warmed Lightning clip with BF16 scalar promotion=%s.", round_scale)


@cache
def _notice(count, elements, device):
    logging.getLogger(__name__).info(
        "Lightning guarded %d BF16 gradients with %d elements on %s.", count, elements, device
    )


def guard_clip(shards, coefficient, norm, *, table=None):
    if not GUARDED_CLIP or coefficient.device not in _ready:
        raise RuntimeError("Load the single-Hopper QAT model before using guarded clipping.")
    if (
        coefficient.device != norm.device
        or coefficient.dtype != torch.float32
        or norm.dtype != torch.float32
        or coefficient.ndim
        or norm.ndim
        or coefficient.data_ptr() % 16
        or norm.data_ptr() % 16
    ):
        raise ValueError("Expected aligned scalar FP32 norm and coefficient.")
    _apply(shards, coefficient, norm, _ready[coefficient.device], table)
    _notice(len(shards), sum(g.numel() for g in shards), coefficient.device)
