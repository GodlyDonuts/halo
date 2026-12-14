"""Pack native BF16 Mamba adapter dropout on the single-H100 Lightning path."""

import logging
from functools import cache

import torch
import triton
import triton.language as tl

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
