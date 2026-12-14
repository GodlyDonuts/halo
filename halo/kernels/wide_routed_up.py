"""Bound the positive-only W1 checkpoint cache across the Lightning decoder."""

from __future__ import annotations

from dataclasses import dataclass, field

import torch
import triton
import triton.language as tl
from triton.language.extra.cuda.libdevice import popc

from halo.kernels.lowp.lightning_rows import JOINED_ROWS, current_rows, expert_rows
from halo.kernels.nemotron_fp8 import _encode_parameters, _encode_values

_TILE = 4096
_WARPS = 8


@dataclass
class Header:
    slots: int
    capacity: int
    max_count: int
    written: int = 0
    consumed: int = 0
    records: tuple[tuple[int, int], ...] | None = field(default=None, init=False)

    def next_slot(self):
        if self.written >= self.slots:
            raise RuntimeError("More routed-up saves than the admitted forward layout.")
        return self.written

    def publish(self, slot):
        if slot != self.next_slot():
            raise RuntimeError("Routed-up headers must publish in cold-forward order.")
        self.written += 1
        return self.written == self.slots

    def resolve(self, slot, read_header):
        if self.written != self.slots or slot != self.slots - self.consumed - 1 or slot < 0:
            raise RuntimeError("The checkpoint did not replay its complete routed-up roster in reverse order.")
        if self.records is None:
            self.records = self._validate(read_header())
        self.consumed += 1
        return self.records[slot]

    def _validate(self, records):
        if len(records) != self.slots:
            raise RuntimeError("The copied routed-up header has the wrong length.")
        end = 0
        for start, count in records:
            if not 0 <= count <= self.max_count:
                raise RuntimeError("A routed-up header reported an invalid packed count.")
            width = (max(count, 1) + 7) // 8 * 8
            fits = end + width <= self.capacity
            if (fits and start != end) or (not fits and start != -1):
                raise RuntimeError("A routed-up allocation overlaps or lies outside the bounded arena.")
            if fits:
                end += width
        return tuple(tuple(record) for record in records)


@triton.jit
def _positions(bitmap):
    live = popc(bitmap.to(tl.int32)).to(tl.int32)
    before = tl.cumsum(live, axis=0) - live
    below = (1 << tl.arange(0, 32)).to(tl.uint32) - 1
    rank = popc((bitmap[:, None] & below[None, :]).to(tl.int32)).to(tl.int32)
    return before[:, None] + rank


@triton.jit(do_not_specialize=["slot", "capacity"], do_not_specialize_on_alignment=["slot", "capacity"])
def _activate_pack(
    values, masks, starts, payload, cursor, records, slot, capacity, block: tl.constexpr, codes=None, scales=None
):
    pid = tl.program_id(0)
    lane = tl.arange(0, block)
    width: tl.constexpr = 1856 if codes is not None else block
    index = pid * width + lane
    bits = tl.load(values + index, lane < width, 0)
    x = bits.to(tl.bfloat16, bitcast=True).to(tl.float32)
    positive = tl.where(x <= 0.0, 0.0, x)
    squared = (positive * positive).to(tl.bfloat16)
    if codes is None:
        tl.store(values + index, squared.to(tl.int16, bitcast=True))
    else:
        # One CTA covers the exact row seen by the frozen W2 contraction.
        row = squared.to(tl.float32)
        peak = tl.max(tl.abs(row), axis=0)
        scale, lift, bot, inverse = _encode_parameters(peak)
        tl.store(codes + index, _encode_values(row, lift, bot, inverse), lane < width)
        tl.store(scales + pid, scale)
    keep = ~(x <= 0.0)
    flags = keep.to(tl.uint32) << (lane % 32)
    words = tl.sum(tl.reshape(flags, (block // 32, 32)), axis=1)
    tl.store(masks + pid * (block // 32) + tl.arange(0, block // 32), words)
    length = tl.sum(popc(words.to(tl.int32)).to(tl.int32), axis=0)
    base = tl.load(cursor)
    start = tl.atomic_add(records + 2 * slot + 1, length, sem="relaxed")
    tl.store(starts + pid, start)
    if start + length <= capacity - base:
        rank = tl.reshape(_positions(words), (block,))
        tl.store(payload + base + start + rank, bits, keep)


@triton.jit
def _unpack(payload, masks, starts, values, block: tl.constexpr, joined: tl.constexpr = False):
    pid = tl.program_id(0)
    lane = tl.arange(0, block)
    words = tl.load(masks + pid * (block // 32) + tl.arange(0, block // 32))
    keep = tl.reshape(((words[:, None] >> tl.arange(0, 32)[None, :]) & 1) != 0, (block,))
    rank = tl.reshape(_positions(words), (block,))
    start = tl.load(starts + pid)
    bits = tl.load(payload + start + rank, keep, 0)
    width: tl.constexpr = 1856 if joined else block
    tl.store(values + pid * width + lane, bits, lane < width)


@triton.jit(do_not_specialize=["slot", "capacity"], do_not_specialize_on_alignment=["slot", "capacity"])
def _commit_layer(cursor, records, slot, capacity):
    count = tl.load(records + 2 * slot + 1)
    base = tl.load(cursor)
    span = ((tl.maximum(count, 1) + 7) // 8) * 8
    fits = span <= capacity - base
    # Discard all tentative tile writes on a miss. The next layer can reclaim that region.
    tl.store(records + 2 * slot, tl.where(fits, base, -1))
    tl.store(cursor, tl.where(fits, base + span, base))


class _Frame:
    def __init__(self, device, slots, capacity, shape, transfer):
        self.shape = shape
        self.producer = torch.cuda.current_stream(device)
        self.transfer = transfer
        self.ready = torch.cuda.Event()
        self.payload = torch.empty(capacity, device=device, dtype=torch.int16)
        self.cursor = torch.zeros((), device=device, dtype=torch.int32)
        self.device_header = torch.zeros((slots, 2), device=device, dtype=torch.int32)
        self.host_header = torch.empty((slots, 2), device="cpu", dtype=torch.int32, pin_memory=True)
        self.header = Header(slots, capacity, shape[0] * shape[1])

    def _require_producer(self):
        if torch.cuda.current_stream(self.payload.device) != self.producer:
            raise RuntimeError("The routed-up arena producer and replay streams differ.")

    def pack(self, index, value):
        self._require_producer()
        if (
            index != self.header.next_slot()
            or tuple(value.shape) != self.shape
            or value.device != self.payload.device
            or value.dtype != torch.bfloat16
            or not value.is_contiguous()
        ):
            raise RuntimeError("The routed-up arena cold layer or tensor layout changed.")
        if value.numel() % _TILE or torch.is_grad_enabled() or value.requires_grad or value.storage_offset():
            raise RuntimeError("Fused W1 caching requires a complete, untracked cold projection.")
        joined = bool(JOINED_ROWS & 1)
        if joined and value.size(1) != 1856:
            raise ValueError("Joined W2 rows require Lightning width 1856.")
        blocks = value.size(0) if joined else value.numel() // _TILE
        tile = 2048 if joined else _TILE
        mask = torch.empty(blocks * (tile // 32), dtype=torch.uint32, device=value.device)
        starts = torch.empty(blocks, dtype=torch.int32, device=value.device)
        codes = torch.empty_like(value, dtype=torch.float8_e4m3fn) if joined else None
        scales = torch.empty(blocks, device=value.device, dtype=torch.float32) if joined else None
        _activate_pack[(blocks,)](
            value.view(torch.int16),
            mask,
            starts,
            self.payload,
            self.cursor,
            self.device_header,
            index,
            self.payload.numel(),
            tile,
            codes,
            scales,
            num_warps=4 if joined else _WARPS,
        )
        if joined:
            current_rows(False).publish(value, codes, scales)
        else:
            torch.autograd.graph.increment_version(value)
        _commit_layer[(1,)](self.cursor, self.device_header, index, self.payload.numel(), num_warps=1)
        if self.header.publish(index):
            self.transfer.wait_stream(self.producer)
            with torch.cuda.stream(self.transfer):
                self.host_header.copy_(self.device_header, non_blocking=True)
                self.device_header.record_stream(self.transfer)
                self.ready.record(self.transfer)
        return mask, starts

    def _read_header(self):
        self.ready.synchronize()
        return self.host_header.tolist()

    def restore(self, index, mask, starts):
        self._require_producer()
        start, count = self.header.resolve(index, self._read_header)
        if start < 0:
            return None
        view = self.payload.narrow(0, start, max(1, count))
        result = view.new_empty(self.shape)
        joined = bool(JOINED_ROWS & 1)
        _unpack[(starts.numel(),)](
            view, mask, starts, result, 2048 if joined else _TILE, joined, num_warps=4 if joined else _WARPS
        )
        return result.view(torch.bfloat16)


@dataclass
class WideRoutedUpActivation:
    arena: WideRoutedUpArena
    frame: _Frame
    index: int
    mask: torch.Tensor
    starts: torch.Tensor

    def restore(self) -> torch.Tensor | None:
        if self.arena.active is not self.frame:
            raise RuntimeError("A routed-up packet refers to a finished or different microbatch.")
        value = self.frame.restore(self.index, self.mask, self.starts)
        if self.index == 0:
            self.arena.complete(self.frame)
        return value


@dataclass(frozen=True)
class WideRoutedUpSlot:
    arena: WideRoutedUpArena
    index: int

    def activate(self, value, retention):
        """Pack W1 and expose either the activated result or its raw input for joined W2."""
        saved, *rest = retention["projection"]
        if saved.data_ptr() != value.data_ptr() or len(rest) != 4:
            raise RuntimeError("Wide W1 activation lost its checkpoint owner.")
        packet = self.arena.save(self.index, value)
        retention["projection"] = (packet, *rest)
        return value


class WideRoutedUpArena:
    """Share one arena across the checkpointed expert roster of one microbatch."""

    def __init__(self, device, slots, capacity, shape):
        if not 0 < capacity < (1 << 31) - 8 or not 0 < shape[0] * shape[1] < (1 << 31) - 8:
            raise ValueError("The routed-up arena indices must fit signed CUDA int32.")
        self.device, self.slots, self.capacity, self.shape = device, slots, capacity, shape
        self.transfer = torch.cuda.Stream(device=device)
        self.active = None
        self.updates = 0
        self.accepted = 0
        self.overflow = 0
        self.max_used_words = 0

    def save(self, index, value):
        if self.active is None:
            if index != 0:
                raise RuntimeError("The routed-up cold roster must begin with layer zero.")
            self.active = _Frame(self.device, self.slots, self.capacity, self.shape, self.transfer)
        mask, starts = self.active.pack(index, value)
        return WideRoutedUpActivation(self, self.active, index, mask, starts)

    def complete(self, frame):
        if frame.header.consumed != self.slots or frame.header.records is None:
            raise RuntimeError("The routed-up replay did not consume its complete roster.")
        spans = [start + (max(1, count) + 7) // 8 * 8 for start, count in frame.header.records if start >= 0]
        self.updates += 1
        self.accepted += len(spans)
        self.overflow += self.slots - len(spans)
        self.max_used_words = max(self.max_used_words, max(spans, default=0))
        self.active = None


def warm_wide_routed_up_arena(device: torch.device, width: int) -> None:
    """Compile every dynamic-size arena launch using an aligned minimum-size frame."""
    with torch.cuda.device(device), torch.no_grad():
        value = torch.full((64, width), -1, device=device, dtype=torch.bfloat16)
        value[:, ::8] = 1
        arena = WideRoutedUpArena(device, 1, value.numel(), value.shape)
        with expert_rows(False):
            result = arena.save(0, value).restore()
            if JOINED_ROWS & 1:
                current_rows(False).take(value)
        if result is None or arena.accepted != 1:
            raise RuntimeError("The wide routed-up arena did not warm its packed replay.")
        torch.cuda.current_stream(device).synchronize()
