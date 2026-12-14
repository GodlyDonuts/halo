"""Gather Lightning expert inputs while generating the native BF16 dropout mask."""

from __future__ import annotations

import logging
import struct
from contextvars import ContextVar
from functools import cache

import torch
import triton
import triton.language as tl
from triton.language.random import philox

from halo.env import env_flag
from halo.kernels.lowp.lightning_rows import JOINED_ROWS
from halo.kernels.native_philox import load_native_philox_reservation, reserve_graph_philox, reserve_native_philox
from halo.kernels.nemotron_grouped_lora import INDIRECT_UP, NEMOTRON_LIGHTNING_DOWN_SHAPE, NEMOTRON_LIGHTNING_UP_SHAPE
from halo.kernels.routed_up_b_adjoint import routed_row_tile_ends
from halo.kernels.routed_up_cache import NEMOTRON_LIGHTNING_CHECKPOINT_TOKENS

logger = logging.getLogger(__name__)

_WIDTH = NEMOTRON_LIGHTNING_UP_SHAPE[1]
_TOKENS = NEMOTRON_LIGHTNING_CHECKPOINT_TOKENS
_TILE_GROUPS = 256
_PACKED_TILE_GROUPS = 128
PACKED_ROUTED_DROPOUT = env_flag("HALO_NEMOTRON_PACKED_ROUTED_DROPOUT")
EXPERT_TAPE = env_flag("HALO_NEMOTRON_EXPERT_TAPE")
expert_frame = ContextVar("lightning_expert_frame", default=None)
COLD_UP_A = env_flag("HALO_NEMOTRON_COLD_UP_A")
COLD_DOWN_A = env_flag("HALO_NEMOTRON_COLD_DOWN_A")
DIRECT_UP_A = env_flag("HALO_NEMOTRON_DIRECT_UP_A")
DIRECT_DOWN_A = env_flag("HALO_NEMOTRON_DIRECT_DOWN_A")
KEPT_PROBABILITY = struct.unpack("f", struct.pack("f", 0.95))[0]
SCALE = struct.unpack("f", struct.pack("f", 1 / KEPT_PROBABILITY))[0]
_WIDE_PACKET = env_flag("HALO_NEMOTRON_QAT_WIDE_PACKET")
if _WIDE_PACKET and not (
    env_flag("HALO_NEMOTRON_QAT_FP8")
    and (env_flag("HALO_NEMOTRON_QAT_GRAPH_A") or (COLD_UP_A and COLD_DOWN_A and EXPERT_TAPE))
):
    raise ValueError("Paired Lightning dropout requires both QAT adapter projections and their mask tape.")

_RANDOM_ARGUMENTS = ("seed_low", "seed_high", "offset_low", "offset_high")


@triton.jit
def _dropout_word_packets(seed, group, native_threads: tl.constexpr, offset):
    """Map each eight-element block to the two native Philox packets."""
    subsequence = (group % native_threads).to(tl.uint32)
    counter = offset + 2 * (group // native_threads).to(tl.uint64)
    words0 = philox(seed, counter.to(tl.uint32), (counter >> 32).to(tl.uint32), subsequence, 0)
    counter += 1
    words1 = philox(seed, counter.to(tl.uint32), (counter >> 32).to(tl.uint32), subsequence, 0)
    return words0, words1


@triton.jit
def _stack_dropout_packets(words0, words1, groups: tl.constexpr):
    packet0 = tl.join(tl.join(words0[0], words0[2]), tl.join(words0[1], words0[3]))
    packet1 = tl.join(tl.join(words1[0], words1[2]), tl.join(words1[1], words1[3]))
    words = tl.join(tl.reshape(packet0, (groups, 4)), tl.reshape(packet1, (groups, 4)))
    return tl.reshape(tl.permute(words, (0, 2, 1)), (groups, 8))


@triton.jit
def _dropout_values(seed, group, native_threads: tl.constexpr, offset, groups: tl.constexpr):
    words0, words1 = _dropout_word_packets(seed, group, native_threads, offset)
    return _stack_dropout_packets(words0, words1, groups)


@triton.jit
def _packet_keep(words, probability: tl.constexpr):
    return (
        _native_keep(words[0], probability),
        _native_keep(words[1], probability),
        _native_keep(words[2], probability),
        _native_keep(words[3], probability),
    )


@triton.jit
def _pack_dropout_nibble(keep):
    return (
        keep[0].to(tl.uint32)
        | (keep[1].to(tl.uint32) << 1)
        | (keep[2].to(tl.uint32) << 2)
        | (keep[3].to(tl.uint32) << 3)
    )


@triton.jit
def _native_keep(words, probability: tl.constexpr):
    return tl.fma(words.to(tl.float32), 2.3283064365386963e-10, 1.1641532182693481e-10) < probability


@triton.jit(do_not_specialize=_RANDOM_ARGUMENTS, do_not_specialize_on_alignment=_RANDOM_ARGUMENTS)
def _gather_dropout(
    source,
    token_index,
    sorted_x,
    dropped,
    mask,
    seed_low,
    seed_high,
    offset_low,
    offset_high,
    ELEMENTS: tl.constexpr,
    COLS: tl.constexpr,
    THREADS: tl.constexpr,
    GROUPS: tl.constexpr,
    KEEP: tl.constexpr,
    RESCALE: tl.constexpr,
    STORE_SORTED: tl.constexpr,
):
    group = tl.program_id(0) * GROUPS + tl.arange(0, GROUPS)
    linear = group[:, None] * 8 + tl.arange(0, 8)[None, :]
    active = linear < ELEMENTS
    # COLS is divisible by eight. A Philox packet cannot cross a routed row boundary.
    row = tl.load(token_index + ((group * 8) // COLS), group * 8 < ELEMENTS, 0)
    feature = linear % COLS
    gathered = tl.load(source + row[:, None] * COLS + feature, active, 0)
    seed = (seed_high.to(tl.uint32).to(tl.uint64) << 32) | seed_low.to(tl.uint32).to(tl.uint64)
    offset = (offset_high.to(tl.uint32).to(tl.uint64) << 32) | offset_low.to(tl.uint32).to(tl.uint64)
    words = _dropout_values(seed, group, THREADS, offset, GROUPS)
    keep = _native_keep(words, KEEP)
    values = (gathered.to(tl.float32) * keep.to(tl.float32)) * RESCALE
    if STORE_SORTED:
        tl.store(sorted_x + linear, gathered, active)
    tl.store(dropped + linear, values.to(tl.bfloat16), active)
    tl.store(mask + linear, keep, active)


def _signed_word(value):
    value &= (1 << 32) - 1
    return value - (1 << 32) if value >= (1 << 31) else value


class _RoutedGatherDropout:
    def __init__(self, device: torch.device, top_k: int, native_threads: int, reserve):
        self.device = device
        self.rows = _TOKENS * top_k
        self.elements = self.rows * _WIDTH
        self.native_threads = native_threads
        self.advance = triton.cdiv(self.elements, 4 * native_threads) * 4
        self.reserve = reserve
        self.reported_roles: set[bool] = set()

    def launch(self, source, index, clean, dropped, mask, seed, offset, *, store_clean, blocks):
        packet = offset // 4
        _gather_dropout[(blocks,)](
            source,
            index,
            clean,
            dropped,
            mask,
            _signed_word(seed),
            _signed_word(seed >> 32),
            _signed_word(packet),
            _signed_word(packet >> 32),
            self.elements,
            _WIDTH,
            self.native_threads,
            _TILE_GROUPS,
            KEPT_PROBABILITY,
            SCALE,
            store_clean,
            enable_fp_fusion=False,
        )

    def __call__(self, tokens, index, replay):
        dropped = tokens.new_empty((self.rows, _WIDTH))
        mask = torch.empty_like(dropped, dtype=torch.bool)
        clean = None if replay else torch.empty_like(dropped)
        seed, offset = reserve_native_philox(self.reserve, self.device.index, self.advance)
        self.launch(
            tokens,
            index,
            dropped if replay else clean,
            dropped,
            mask,
            seed,
            offset,
            store_clean=not replay,
            blocks=triton.cdiv(self.elements, _TILE_GROUPS * 8),
        )
        if replay not in self.reported_roles:
            if replay:
                logger.info("Nemotron routed gather dropout skipped the clean gather on its first retained replay.")
            else:
                logger.info("Nemotron routed gather dropout wrote the first clean and dropped operands.")
            self.reported_roles.add(replay)
        return clean, dropped, mask


_warmed_gather_dropout: dict[torch.device, _RoutedGatherDropout] = {}


def _native_threads(device: torch.device, *, packed: bool = False) -> int:
    if device.type != "cuda" or device.index is None or torch.cuda.device_count() != 1:
        raise ValueError("Nemotron routed gather dropout requires one visible H100.")
    properties = torch.cuda.get_device_properties(device)
    layout = properties.name, properties.multi_processor_count
    sxm = (not packed or PACKED_ROUTED_DROPOUT) and layout == ("NVIDIA H100 80GB HBM3", 132)
    if (
        torch.cuda.get_device_capability(device) != (9, 0)
        or (layout != ("NVIDIA H100 PCIe", 114) and not sxm)
        or properties.max_threads_per_multi_processor != 2048
        or triton.__version__ != "3.6.0"
    ):
        raise ValueError(
            "Nemotron routed gather dropout requires the pinned Hopper image and supported H100 CUDA layout."
        )
    return properties.multi_processor_count * properties.max_threads_per_multi_processor


def warm_routed_gather_dropout(device: torch.device, top_k: int) -> None:
    """Load the host shim and warm cold and replay kernels without reserving RNG words."""
    if device in _warmed_gather_dropout:
        return
    kernel = _RoutedGatherDropout(device, top_k, _native_threads(device), load_native_philox_reservation())
    with torch.cuda.device(device):
        source = torch.zeros((1, _WIDTH), dtype=torch.bfloat16, device=device)
        index = torch.zeros((1,), dtype=torch.int64, device=device)
        dropped = source.new_empty((_TILE_GROUPS * 8,))
        clean = torch.empty_like(dropped)
        mask = torch.empty_like(dropped, dtype=torch.bool)
        for store_clean in (True, False):
            kernel.launch(
                source,
                index,
                clean if store_clean else dropped,
                dropped,
                mask,
                17,
                4,
                store_clean=store_clean,
                blocks=1,
            )
    _warmed_gather_dropout[device] = kernel
    logger.info("Nemotron routed gather dropout warmed both Lightning output contracts.")


def routed_gather_dropout(tokens: torch.Tensor, index: torch.Tensor, *, replay: bool):
    """Gather expert inputs and reserve the native dropout mask in routed row order."""
    kernel = _warmed_gather_dropout.get(tokens.device)
    if kernel is None:
        raise RuntimeError("Nemotron routed gather dropout was not warmed. Load the model through Halo.")
    if (
        tokens.shape != (_TOKENS, _WIDTH)
        or tokens.dtype != torch.bfloat16
        or index.shape != (kernel.rows,)
        or index.dtype != torch.int64
        or index.device != tokens.device
        or any(not tensor.is_contiguous() or tensor.data_ptr() % 16 for tensor in (tokens, index))
    ):
        raise ValueError(
            "Nemotron routed gather dropout requires contiguous aligned Lightning tokens and route indices."
        )
    with torch.cuda.device(tokens.device):
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("Nemotron routed gather dropout requires eager CUDA execution.")
        return kernel(tokens, index, replay)


@triton.jit(
    do_not_specialize=(*_RANDOM_ARGUMENTS, "elements"),
    do_not_specialize_on_alignment=(*_RANDOM_ARGUMENTS, "elements"),
)
def _packed_dropout(
    source,
    token_index,
    clean,
    dropped,
    bits,
    seed_low,
    seed_high,
    offset_low,
    offset_high,
    elements,
    WIDTH: tl.constexpr,
    THREADS: tl.constexpr,
    GROUPS: tl.constexpr,
    KEEP: tl.constexpr,
    RESCALE: tl.constexpr,
    INDIRECT: tl.constexpr,
    STORE_CLEAN: tl.constexpr,
    REPLAY: tl.constexpr,
):
    group = tl.program_id(0) * GROUPS + tl.arange(0, GROUPS)
    shifts = tl.arange(0, 8)
    linear = group[:, None] * 8 + shifts[None, :]
    live = group * 8 < elements
    if STORE_CLEAN or dropped is not None:
        if INDIRECT:
            row = tl.load(token_index + (group * 8) // WIDTH, live, 0)
            source_index = row[:, None] * WIDTH + linear % WIDTH
        else:
            source_index = linear
        values = tl.load(source + source_index, live[:, None], 0)
        if REPLAY and not INDIRECT:
            # Replay supplies raw W1. Round the activation before applying the native dropout scale.
            x = values.to(tl.float32)
            relu = tl.where(x <= 0.0, 0.0, x)
            values = (relu * relu).to(tl.bfloat16)
    seed = (seed_high.to(tl.uint32).to(tl.uint64) << 32) | seed_low.to(tl.uint32).to(tl.uint64)
    offset = (offset_high.to(tl.uint32).to(tl.uint64) << 32) | offset_low.to(tl.uint32).to(tl.uint64)
    words0, words1 = _dropout_word_packets(seed, group, THREADS, offset)
    first = _packet_keep(words0, KEEP)
    second = _packet_keep(words1, KEEP)
    if STORE_CLEAN:
        tl.store(clean + linear, values, live[:, None])
    if dropped is not None:
        keep = _stack_dropout_packets(first, second, GROUPS)
        result = (values.to(tl.float32) * keep.to(tl.float32)) * RESCALE
        tl.store(dropped + linear, result.to(tl.bfloat16), live[:, None])
    if REPLAY:
        packed = _pack_dropout_nibble(first) | (_pack_dropout_nibble(second) << 4)
        tl.store(bits + group, packed.to(tl.uint8), live)


@triton.jit
def _philox_product(seed, counter, lane):
    # Philox4x32-10. Keep both halves of each unsigned wide multiply.
    lo, hi = seed.to(tl.uint32), (seed >> 32).to(tl.uint32)
    x, y = counter.to(tl.uint32), (counter >> 32).to(tl.uint32)
    z, w = lane, tl.full(lane.shape, 0, tl.uint32)
    for _ in tl.static_range(10):
        a = x.to(tl.uint64) * 0xD2511F53
        b = z.to(tl.uint64) * 0xCD9E8D57
        x = (b >> 32).to(tl.uint32) ^ y ^ lo
        z = (a >> 32).to(tl.uint32) ^ w ^ hi
        y, w = b.to(tl.uint32), a.to(tl.uint32)
        lo = tl.add(lo, 0x9E3779B9, sanitize_overflow=False)
        hi = tl.add(hi, 0xBB67AE85, sanitize_overflow=False)
    return x, y, z, w


@triton.jit
def _cutoff_keep(words):
    # The midpoint 0xf3333280 rounds down when a word is cast to FP32.
    # The following word rounds up to 0.95f after native uniform scaling.
    return (words[0] < 0xF3333281, words[1] < 0xF3333281, words[2] < 0xF3333281, words[3] < 0xF3333281)


@triton.jit
def _square_pair(x):
    return tl.inline_asm_elementwise(
        """{
            .reg .b32 a, zero;
            mov.b32 zero, 0;
            max.NaN.bf16x2 a, $1, zero;
            mul.rn.bf16x2 $0, a, a;
        }""",
        constraints="=r,r",
        args=[x],
        dtype=tl.bfloat16,
        is_pure=True,
        pack=2,
    )


@triton.jit
def _keep_pair(values, keep):
    # The BF16 rounding of x + x * 27/512 matches x * float32(1/0.95f)
    # for every finite BF16 input. Multiply first to preserve signed zeros.
    return tl.inline_asm_elementwise(
        """{
            .reg .b32 masked, factor;
            mov.b32 factor, 0x3d583d58;
            mul.rn.bf16x2 masked, $1, $2;
            fma.rn.bf16x2 $0, masked, factor, masked;
        }""",
        constraints="=r,r,r",
        args=[values, keep.to(tl.float32).to(tl.bfloat16)],
        dtype=tl.bfloat16,
        is_pure=True,
        pack=2,
    )


_COLD_RANDOM = (*_RANDOM_ARGUMENTS, "intragraph")


@triton.jit
def _philox_origin(seed_low, seed_high, offset_low, offset_high, intragraph):
    seed = (seed_high.to(tl.uint32).to(tl.uint64) << 32) | seed_low.to(tl.uint32).to(tl.uint64)
    offset = (offset_high.to(tl.uint32).to(tl.uint64) << 32) | offset_low.to(tl.uint32).to(tl.uint64)
    if intragraph is not None:
        # Reconstruct at::cuda::philox::unpack at execution time. Torch keeps
        # offsets in 32-bit words and Philox consumes four words per packet.
        seed = tl.load(seed.to(tl.pointer_type(tl.uint64)))
        base = tl.load(offset.to(tl.pointer_type(tl.uint64)))
        offset = (base + intragraph.to(tl.uint64)) >> 2
    return seed, offset


@triton.jit
def _paired_keep(seed, offset, group, threads: tl.constexpr):
    lane = (group % threads).to(tl.uint32)
    draw = offset + 2 * (group // threads).to(tl.uint64)
    low = _cutoff_keep(_philox_product(seed, draw, lane))
    high = _cutoff_keep(_philox_product(seed, draw + 1, lane))
    return low, high


@triton.jit(do_not_specialize=_COLD_RANDOM, do_not_specialize_on_alignment=_COLD_RANDOM)
def _cold_a_kernel(
    source,
    order,
    clean,
    weight,
    offsets,
    prefix,
    latent,
    archive,
    seed_low,
    seed_high,
    offset_low,
    offset_high,
    width: tl.constexpr,
    threads: tl.constexpr,
    keep: tl.constexpr,
    scale: tl.constexpr,
    bm: tl.constexpr,
    bk: tl.constexpr,
    experts: tl.constexpr,
    intragraph,
    activate: tl.constexpr = False,
    paired: tl.constexpr = False,
):
    if paired:
        tl.static_assert(keep == 0.949999988079071 and scale == 1.0526316165924072)
        tl.static_assert(archive is not None and width % bk == 0)
    pid = tl.program_id(0)
    if pid < tl.load(prefix + experts - 1):
        expert = tl.sum((tl.load(prefix + tl.arange(0, experts)) <= pid).to(tl.int32))
        first = tl.load(offsets + expert - 1, expert > 0, 0)
        tile = pid - tl.load(prefix + expert - 1, expert > 0, 0)
        row = first + tile * bm + tl.arange(0, bm)
        live = row < tl.load(offsets + expert)
        if order is None:  # noqa: SIM108
            token = row
        else:
            token = tl.load(order + row, live, 0)
        rank = tl.arange(0, 32)
        seed, offset = _philox_origin(seed_low, seed_high, offset_low, offset_high, intragraph)
        acc = tl.zeros((bm, 32), tl.float32)
        for step in tl.range(width // bk):
            col = step * bk + tl.arange(0, bk)
            a = tl.load(weight + (expert * width + col[:, None]) * 32 + rank[None, :])
            values = tl.load(source + token[:, None] * width + col[None, :], live[:, None], 0)
            if activate and paired:
                values = _square_pair(values)
            elif activate:
                pos = tl.where(values.to(tl.float32) <= 0, 0.0, values.to(tl.float32))
                values = (pos * pos).to(tl.bfloat16)
            if clean is not None:
                tl.store(clean + row[:, None] * width + col[None, :], values, live[:, None])
            # Native dropout numbers packets by the absolute routed row, including ragged expert starts.
            packet = step * (bk // 8) + tl.arange(0, bk // 8)
            group = tl.reshape(row[:, None] * (width // 8) + packet[None, :], (bm * bk // 8,))
            if paired:
                low, high = _paired_keep(seed, offset, group, threads)
            else:
                words0, words1 = _dropout_word_packets(seed, group, threads, offset)
                low, high = _packet_keep(words0, keep), _packet_keep(words1, keep)
            if archive is not None:
                saved = _pack_dropout_nibble(low) | (_pack_dropout_nibble(high) << 4)
                tl.store(
                    archive + group,
                    saved.to(tl.uint8),
                    tl.reshape(tl.broadcast_to(live[:, None], (bm, bk // 8)), (bm * bk // 8,)),
                )
            bits = _stack_dropout_packets(low, high, bm * bk // 8)
            active = tl.reshape(bits, (bm, bk))
            if paired:
                x = _keep_pair(values, active)
            else:
                x = ((values.to(tl.float32) * active.to(tl.float32)) * scale).to(tl.bfloat16)
            acc = tl.dot(x, a, acc=acc)
        tl.store(latent + row[:, None] * 32 + rank[None, :], acc.to(tl.bfloat16), live[:, None])


@cache
def _note_paired(device):
    logger.info("Lightning used paired BF16 adapter dropout with full Philox products on %s.", device)


def _launch_cold_a(source, order, clean, weight, offsets, threads, seed, offset, archive=None, *, intragraph=None, schedule=None):
    local = schedule is not None
    paired = _WIDE_PACKET or local
    rows = source.size(0) if order is None else order.numel()
    if paired and (archive is None or source.size(1) not in (1856, 2688) or threads != 132 * 2048):
        raise ValueError("Paired Lightning dropout requires an H100 SXM and packed rank-32 mask storage.")
    result = source.new_empty((rows, 32))
    prefix = schedule if local else routed_row_tile_ends(offsets)
    packet = offset // 4 if intragraph is None else offset
    _cold_a_kernel[(triton.cdiv(rows, 64) + offsets.numel() - 1,)](
        source,
        order,
        clean,
        weight,
        offsets,
        prefix,
        result,
        archive,
        _signed_word(seed),
        _signed_word(seed >> 32),
        _signed_word(packet),
        _signed_word(packet >> 32),
        source.size(1),
        threads,
        KEPT_PROBABILITY,
        SCALE,
        64,
        64 if paired else 32,
        offsets.numel(),
        intragraph,
        source.size(1) == 1856 if local else bool(JOINED_ROWS & 1 and order is None),
        paired,
        enable_fp_fusion=False,
        num_warps=4,
        num_stages=3,
    )
    if _WIDE_PACKET and rows > 64:
        _note_paired(source.device)
    return result


@cache
def _local_generator(device):
    props = torch.cuda.get_device_properties(device)
    if (
        (props.major, props.minor, props.multi_processor_count, props.max_threads_per_multi_processor)
        != (9, 0, 132, 2048)
        or "H100" not in props.name
        or triton.__version__ != "3.6.0"
    ):
        raise RuntimeError("Local packed dropout requires the pinned H100 SXM image.")
    logger.info("Using rank-local packed Philox and fused rank-32 adapter adjoints on %s.", device)
    return load_native_philox_reservation()


def local_adapter(source, weight, offsets):
    """Project sorted BF16 rows and archive one bit per element for both rank-local adjoints."""
    rows, width = source.shape
    if (
        width not in (2688, 1856)
        or not 0 < source.numel() < 1 << 31
        or weight.shape != (16, width, 32)
        or offsets.shape != (16,)
        or source.dtype != torch.bfloat16
        or weight.dtype != torch.bfloat16
        or offsets.dtype != torch.int32
        or source.device.type != "cuda"
        or any(t.device != source.device or not t.is_contiguous() or t.data_ptr() % 16 for t in (source, weight, offsets))
        or torch.cuda.is_current_stream_capturing()
    ):
        raise RuntimeError("Expected native sorted aligned BF16 Lightning rows on one eager EP8 rank.")
    reserve = _local_generator(source.device)
    threads = 132 * 2048
    # Before the grid saturates, each active lane owns a single eight-value packet.
    advance = triton.cdiv(source.numel(), 4 * threads) * 4
    schedule = routed_row_tile_ends(offsets, sorted_experts=True)
    bits = torch.empty((rows, width // 8), dtype=torch.uint8, device=source.device)
    activated = torch.empty_like(source) if width == 1856 else None
    seed, offset = reserve_native_philox(reserve, source.device.index, advance)
    hidden = _launch_cold_a(
        source, None, activated, weight, offsets, threads, seed, offset, bits, schedule=schedule
    )
    return source if activated is None else activated, hidden, bits, schedule


_graph_reservations = {}


def warm_graph_adapter(device):
    """Compile eager and captured dropout for both orientations without advancing training RNG."""
    if device in _graph_reservations:
        return
    threads = _native_threads(device)
    reserve = load_native_philox_reservation()
    with torch.cuda.device(device):
        words = torch.zeros(2, device=device, dtype=torch.int64)
        offsets = torch.full((128,), 64, device=device, dtype=torch.int32)
        for width in (2688, 1856):
            source = torch.zeros((64, width), device=device, dtype=torch.bfloat16)
            order = torch.arange(64, device=device) if width == 2688 else None
            clean = torch.empty_like(source) if order is not None else None
            weight = source.new_zeros((1, width, 32))
            bits = torch.empty((64, width // 8), device=device, dtype=torch.uint8)
            args = source, order, clean, weight, offsets, threads
            _launch_cold_a(*args, 17, 8, bits)
            _launch_cold_a(*args, words.data_ptr(), words[1:].data_ptr(), bits, intragraph=0)
    _graph_reservations[device] = threads, reserve


@cache
def _note_graph(device, rows, width, capture):
    logger.info("Lightning packed adapter A rows=%d width=%d captured=%s on %s.", rows, width, capture, device)


def graph_adapter(source, order, weight, offsets):
    """Store one mask bit per routed value and only the latent needed by LoRA B."""
    device = source.device
    rows = source.size(0) if order is None else order.numel()
    width = 1856 if order is None else 2688
    if (
        device not in _graph_reservations
        or rows not in (12288, 24576)
        or source.shape != (rows if order is None else rows // 6, width)
        or source.dtype != torch.bfloat16
        or weight.dtype != source.dtype
        or weight.shape != (128, width, 32)
        or offsets.shape != (128,)
        or offsets.dtype != torch.int32
        or (order is not None and (order.dtype != torch.int64 or order.shape != (rows,)))
        or any(
            t.device != device or not t.is_contiguous() or t.data_ptr() % 16
            for t in (source, order, weight, offsets)
            if t is not None
        )
    ):
        raise ValueError("Expected warmed short Lightning adapter inputs, rank 32 and six aligned routes.")
    threads, reserve = _graph_reservations[device]
    bits = torch.empty((rows, width // 8), device=device, dtype=torch.uint8)
    clean = source.new_empty((rows, width)) if order is not None else None
    advance = triton.cdiv(rows * width, 4 * threads) * 4
    seed, offset, intra = reserve_graph_philox(reserve, device.index, advance)
    _note_graph(device, rows, width, intra is not None)
    hidden = _launch_cold_a(source, order, clean, weight, offsets, threads, seed, offset, bits, intragraph=intra)
    return source if clean is None else clean, hidden, bits


@cache
def _note_cold_a(device, width):
    logger.info("Nemotron fused cold routed dropout and LoRA A at width %d on Hopper.", width)


class _PackedRoutedDropout:
    def __init__(self, device, top_k, threads, reserve):
        self.device = device
        self.top_k = top_k
        self.threads = threads
        self.reserve = reserve

    def launch(self, source, index, clean, dropped, bits, seed, offset, *, elements):
        indirect = index is not None
        packet = offset // 4
        replay = bits is not None
        if not replay:
            bits = dropped.view(torch.uint8)
        _packed_dropout[(triton.cdiv(elements, _PACKED_TILE_GROUPS * 8),)](
            source,
            index if indirect else bits,
            clean if clean is not None else dropped,
            dropped,
            bits,
            _signed_word(seed),
            _signed_word(seed >> 32),
            _signed_word(packet),
            _signed_word(packet >> 32),
            elements,
            source.size(1),
            self.threads,
            _PACKED_TILE_GROUPS,
            KEPT_PROBABILITY,
            SCALE,
            indirect,
            clean is not None,
            replay,
            enable_fp_fusion=False,
            num_warps=4,
        )

    def __call__(self, source, index, *, reuse_clean, replay, projection=None):
        indirect = index is not None
        width = _WIDTH if indirect else NEMOTRON_LIGHTNING_DOWN_SHAPE[1]
        rows = source.size(0) * self.top_k if indirect else source.size(0)
        elements = rows * width
        if (
            (reuse_clean and (not replay or not indirect))
            or rows not in (24576, 49152, 98304, 104448, 110592, 196608)
            or source.ndim != 2
            or source.shape[1] != width
            or source.dtype != torch.bfloat16
            or not source.is_contiguous()
            or source.data_ptr() % 16
            or not self.threads <= elements < 1 << 31
            or (
                indirect
                and (
                    index.shape != (rows,)
                    or index.dtype != torch.int64
                    or index.device != source.device
                    or not index.is_contiguous()
                    or index.data_ptr() % 16
                )
            )
        ):
            raise ValueError(
                "Packed routed dropout requires aligned BF16 Lightning operands and a saturated native grid."
            )
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("Packed routed dropout requires eager CUDA execution.")
        fused = not replay and (COLD_UP_A if indirect else COLD_DOWN_A)
        if fused != (projection is not None):
            raise RuntimeError("Cold expert A projection and packed dropout configuration disagree.")
        if fused:
            weight, offsets = projection
            if (
                weight.shape != (128, width, 32)
                or weight.dtype != torch.bfloat16
                or offsets.shape != (128,)
                or offsets.dtype != torch.int32
                or any(t.device != source.device or not t.is_contiguous() or t.data_ptr() % 16 for t in projection)
            ):
                raise ValueError("Cold routed A requires aligned contiguous BF16 weights and int32 expert offsets.")
        direct = replay and (DIRECT_UP_A if indirect else DIRECT_DOWN_A)
        dropped = None if direct or fused else source.new_empty((rows, width))
        bits = (
            torch.empty((rows, width // 8), dtype=torch.uint8, device=source.device)
            if replay and not EXPERT_TAPE
            else None
        )
        if indirect and INDIRECT_UP and not (COLD_UP_A and DIRECT_UP_A):
            raise RuntimeError("Indirect W1 requires fused cold A and direct replay A.")
        clean = source.new_empty((rows, width)) if indirect and not reuse_clean and not INDIRECT_UP else None
        advance = triton.cdiv(elements, 4 * self.threads) * 4
        seed, offset = reserve_native_philox(self.reserve, self.device.index, advance)
        packet = None
        if EXPERT_TAPE:
            frame = expert_frame.get()
            if frame is None or not (direct or fused):
                raise RuntimeError("Expert tape requires both cold A projections and direct gradients.")
            packet = frame.mask(indirect, replay, seed, offset, rows, width)
            if replay:
                # Restore the original bits. On W1 overflow only, the frozen product needs its clean input again.
                if clean is not None:
                    torch.index_select(source, 0, index, out=clean)
                return (clean if indirect else source), None, packet
        if fused:
            hidden = _launch_cold_a(source, index, clean, weight, offsets, self.threads, seed, offset, packet)
            _note_cold_a(source.device, width)
            return (clean if indirect else source), hidden, None
        self.launch(source, index, clean, dropped, bits, seed, offset, elements=elements)
        return (clean if indirect else source), dropped, bits


_packed_routed_dropout: dict[torch.device, _PackedRoutedDropout] = {}


def warm_packed_routed_dropout(device: torch.device, top_k: int) -> None:
    """Compile cold, replay and W1 miss contracts without touching the native generator."""
    if device in _packed_routed_dropout:
        if _packed_routed_dropout[device].top_k != top_k:
            raise ValueError("Packed routed dropout warmed with a different top-k.")
        return
    threads = _native_threads(device, packed=True)
    kernel = _PackedRoutedDropout(device, top_k, threads, load_native_philox_reservation())
    with torch.cuda.device(device):
        for indirect, write_clean, replay in (
            (True, True, False),
            (True, False, True),
            (True, True, True),
            (False, False, False),
            (False, False, True),
        ):
            width = _WIDTH if indirect else NEMOTRON_LIGHTNING_DOWN_SHAPE[1]
            source = torch.zeros((1, width), dtype=torch.bfloat16, device=device)
            index = torch.zeros(1, dtype=torch.int64, device=device) if indirect else None
            direct = replay and (DIRECT_UP_A if indirect else DIRECT_DOWN_A)
            dropped = None if direct else torch.empty_like(source)
            bits = torch.empty((1, width // 8), dtype=torch.uint8, device=device)
            clean = torch.empty_like(source) if write_clean else None
            kernel.launch(source, index, clean, dropped, bits if replay else None, 17, 4, elements=width)
            if not replay and (COLD_UP_A if indirect else COLD_DOWN_A):
                offsets = torch.ones(128, dtype=torch.int32, device=device)
                weight = torch.zeros((128, width, 32), dtype=torch.bfloat16, device=device)
                _launch_cold_a(
                    source,
                    index,
                    None if INDIRECT_UP else clean,
                    weight,
                    offsets,
                    threads,
                    17,
                    4,
                    bits if EXPERT_TAPE else None,
                )
    _packed_routed_dropout[device] = kernel


def packed_routed_dropout(
    source: torch.Tensor, index: torch.Tensor | None, *, reuse_clean: bool, replay: bool, projection=None
):
    """Return the clean input, dropped input or projected latent, and replay bits."""
    kernel = _packed_routed_dropout.get(source.device)
    if kernel is None:
        raise RuntimeError("Packed routed dropout was not warmed at model setup.")
    with torch.cuda.device(source.device):
        return kernel(source, index, reuse_clean=reuse_clean, replay=replay, projection=projection)
