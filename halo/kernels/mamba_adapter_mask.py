"""Pack native BF16 Mamba adapter dropout on the single-H100 Lightning path."""

import logging
from functools import cache

import torch
import triton
import triton.language as tl

from halo.env import env_flag
from halo.kernels.native_philox import load_native_philox_reservation, reserve_graph_philox
from halo.kernels.routed_gather_dropout import (
    _COLD_RANDOM,
    _keep_pair,
    _native_threads,
    _pack_dropout_nibble,
    _paired_keep,
    _philox_origin,
    _signed_word,
    _stack_dropout_packets,
)

logger = logging.getLogger(__name__)
_GROUPS = 128
COLD_MAMBA = env_flag("HALO_NEMOTRON_QAT_COLD_MAMBA")
_warmed = {}


@triton.jit(do_not_specialize=_COLD_RANDOM, do_not_specialize_on_alignment=_COLD_RANDOM)
def _dense_dropout(
    x,
    dropped,
    mask,
    seed_low,
    seed_high,
    offset_low,
    offset_high,
    intragraph,
    threads: tl.constexpr,
    groups: tl.constexpr,
):
    seed, offset = _philox_origin(seed_low, seed_high, offset_low, offset_high, intragraph)
    group = tl.program_id(0) * groups + tl.arange(0, groups)
    index = group[:, None] * 8 + tl.arange(0, 8)[None, :]
    values = tl.load(x + index)
    first, second = _paired_keep(seed, offset, group, threads)
    bits = _pack_dropout_nibble(first) | (_pack_dropout_nibble(second) << 4)
    active = _stack_dropout_packets(first, second, groups)
    tl.store(mask + group, bits.to(tl.uint8))
    tl.store(dropped + index, _keep_pair(values, active))


def _launch(x, threads, seed, offset, intra):
    packet = offset // 4 if intra is None else offset
    mask = torch.empty((x.size(0), x.size(1) // 8), device=x.device, dtype=torch.uint8)
    dropped = torch.empty_like(x)
    _dense_dropout[(x.numel() // (8 * _GROUPS),)](
        x,
        dropped,
        mask,
        _signed_word(seed),
        _signed_word(seed >> 32),
        _signed_word(packet),
        _signed_word(packet >> 32),
        intra,
        threads,
        _GROUPS,
        num_warps=4,
        enable_fp_fusion=False,
    )
    return dropped, mask


@triton.jit(do_not_specialize=_COLD_RANDOM, do_not_specialize_on_alignment=_COLD_RANDOM)
def _cold_mm(
    x,
    a,
    result,
    seed_low,
    seed_high,
    offset_low,
    offset_high,
    threads: tl.constexpr,
    width: tl.constexpr,
    bm: tl.constexpr,
    bk: tl.constexpr,
):
    row = tl.program_id(0) * bm + tl.arange(0, bm)
    rank = tl.arange(0, 32)
    seed, off = _philox_origin(seed_low, seed_high, offset_low, offset_high, None)
    accum = tl.zeros((bm, 32), tl.float32)
    for step in tl.range(width // bk):
        col = step * bk + tl.arange(0, bk)
        src = tl.load(x + row[:, None] * width + col[None, :])
        weight = tl.load(a + col[:, None] + rank[None, :] * width)
        packet = step * (bk // 8) + tl.arange(0, bk // 8)
        group = tl.reshape(row[:, None] * (width // 8) + packet[None, :], (bm * bk // 8,))
        lo, hi = _paired_keep(seed, off, group, threads)
        keep = tl.reshape(_stack_dropout_packets(lo, hi, bm * bk // 8), (bm, bk))
        accum = tl.dot(_keep_pair(src, keep), weight, acc=accum)
    tl.store(result + row[:, None] * 32 + rank[None, :], accum.to(tl.bfloat16))


def _project(x, a, t, seed, offset):
    off = offset // 4
    result = x.new_empty((x.size(0), 32))
    _cold_mm[(x.size(0) // 64,)](
        x,
        a,
        result,
        _signed_word(seed),
        _signed_word(seed >> 32),
        _signed_word(off),
        _signed_word(off >> 32),
        t,
        x.size(1),
        64,
        64,
        num_warps=4,
        num_stages=3,
        enable_fp_fusion=False,
    )
    return result


@cache
def _note_cold(device):
    logger.info("Lightning fused eager Mamba dropout into the checkpoint rank projection.")


def cold_adapter(x, a, *, reference=None):
    """Compute A with the checkpoint's original RNG reservation. No mask survives this pass."""
    if (
        not COLD_MAMBA
        or torch.is_grad_enabled()
        or torch.cuda.is_current_stream_capturing()
        or x.ndim != 3
        or (x.device, x.size(2)) not in _warmed
        or x.shape[0] * x.shape[1] not in (16384, 17408, 18432, 32768)
        or a.shape != (32, x.size(2))
        or a.device != x.device
        or any(v.dtype != torch.bfloat16 or not v.is_contiguous() or v.data_ptr() % 16 for v in (x, a))
    ):
        raise ValueError("Expected a warmed, eager, no-grad Lightning adapter on complete BF16 rows.")
    threads, reserve = _warmed[x.device, x.size(2)]
    if reference is not None:
        # A new adapter must establish its arithmetic order and RNG advance on a real invocation.
        # Read the state without mutating it. Only the ordinary eager call reserves random numbers.
        rng = torch.cuda.default_generators[x.device.index]
        seed, offset = rng.initial_seed(), rng.get_offset()
        expected = reference()
        if rng.initial_seed() != seed or rng.get_offset() != offset + triton.cdiv(x.numel(), 4 * threads) * 4:
            raise RuntimeError("Unexpected RNG reservation during Lightning adapter validation.")
        comparison = _project(x.flatten(0, 1), a, threads, seed, offset).view_as(expected)
        if not torch.equal(comparison.view(torch.int16), expected.view(torch.int16)):
            raise RuntimeError("Lightning rank-32 projection differs from the native BF16 dropout product.")
        return expected
    seed, offset, intra = reserve_graph_philox(reserve, x.device.index, triton.cdiv(x.numel(), 4 * threads) * 4)
    if intra is not None:
        raise RuntimeError("Unexpected capture in a cold Mamba mixer.")
    _note_cold(x.device)
    return _project(x.flatten(0, 1), a, threads, seed, offset).view(*x.shape[:-1], 32)


def warm_dense_dropout(x):
    """Warm both RNG layouts before loading live adapter weights. Consume no random numbers."""
    threads = _native_threads(x.device)
    if (
        threads != 132 * 2048
        or x.ndim != 2
        or x.size(0) != 64
        or x.size(1) not in (2688, 4096)
        or not x.is_contiguous()
        or x.dtype != torch.bfloat16
        or x.data_ptr() % 16
    ):
        raise ValueError("Expected aligned H100 SXM Mamba warmup operands.")
    reserve = load_native_philox_reservation()
    words = torch.zeros(2, dtype=torch.int64, device=x.device)
    _launch(x, threads, 17, 8, None)
    _, mask = _launch(x, threads, words.data_ptr(), words[1:].data_ptr(), 0)
    if COLD_MAMBA:
        _project(x, x.new_zeros((32, x.size(1))), threads, 17, 8)
    _warmed[x.device, x.size(1)] = threads, reserve
    return mask


@cache
def _note_mask(device):
    logger.info("Lightning packed the Mamba adapter dropout mask on %s.", device)


def dense_dropout(x):
    """One Torch reservation per adapter. Offsets use words, Philox draws use packets of four."""
    if (
        x.ndim != 2
        or not 128 <= x.size(0) <= 32768
        or x.size(0) % 128
        or (x.device, x.size(1)) not in _warmed
        or x.dtype != torch.bfloat16
        or not x.is_contiguous()
        or x.data_ptr() % 16
        or x.numel() % (8 * _GROUPS)
    ):
        raise ValueError("Expected warmed, contiguous and aligned Lightning Mamba BF16 rows.")
    threads, reserve = _warmed[x.device, x.size(1)]
    advance = triton.cdiv(x.numel(), 4 * threads) * 4
    seed, offset, intra = reserve_graph_philox(reserve, x.device.index, advance)
    pair = _launch(x, threads, seed, offset, intra)
    _note_mask(x.device)
    return pair
