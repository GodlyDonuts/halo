"""E4M3 storage for Halo's native frozen Lightning QAT path."""

from __future__ import annotations

from weakref import WeakValueDictionary

import torch
from torch import nn

from halo.env import env_flag
from halo.kernels.lowp.bank_transpose import transpose_bank

QAT_FP8 = env_flag("HALO_NEMOTRON_QAT_FP8")
QAT_GRAPH_A = env_flag("HALO_NEMOTRON_QAT_GRAPH_A")
if QAT_GRAPH_A and not QAT_FP8:
    raise ValueError("Graphed Lightning adapters require frozen E4M3 banks.")
QAT_RELU2_GATE = env_flag("HALO_NEMOTRON_QAT_RELU2_GATE")
if QAT_RELU2_GATE and not QAT_FP8:
    raise ValueError("The ReLU-squared gate VJP requires native Lightning FP8 QAT.")
QAT_SHARED_DY = env_flag("HALO_NEMOTRON_QAT_SHARED_DY")
if QAT_SHARED_DY and not QAT_RELU2_GATE:
    raise ValueError("Shared token gradients require the FP8 ReLU-squared adjoint.")
BANK_DTYPE = torch.float8_e4m3fn if QAT_FP8 else torch.bfloat16

# A saved tensor can be unpacked as a new Python object sharing the parameter's
# storage. A weak index preserves the module's sole ownership of both buffers.
_owners: WeakValueDictionary = WeakValueDictionary()


@torch.no_grad()
def encode_frozen_bank(weight):
    """One scale per expert. Bound temporaries independently of the number of experts."""
    if weight.requires_grad or weight.ndim != 3 or not weight.is_contiguous() or weight.dtype != torch.bfloat16:
        raise ValueError("Expected a contiguous frozen BF16 expert bank.")
    codes = torch.empty_like(weight, dtype=torch.float8_e4m3fn)
    # Reducing both extrema avoids a second BF16 copy of the entire bank.
    flat = weight.flatten(1)
    maxima = torch.maximum(flat.amax(1), -flat.amin(1)).float()
    if not torch.isfinite(maxima).all().item():
        raise ValueError("Nonfinite frozen Lightning expert weights.")
    scales = torch.where(maxima > 0, maxima / 448.0, 1.0)
    for block, target, scale in zip(weight.split(8), codes.split(8), scales.split(8), strict=True):
        target.copy_(block.float().div_(scale[:, None, None]).clamp_(-448.0, 448.0))
    return codes, scales


def install_bank(layer, name):
    """Replace one frozen model parameter without retaining its BF16 source."""
    codes, scales = encode_frozen_bank(getattr(layer, name))
    # Logical [E,K,N] is preserved, with contiguous [E,N,K] physical storage.
    bank = nn.Parameter(transpose_bank(codes).transpose(1, 2), requires_grad=False)
    setattr(layer, name, bank)
    layer.register_buffer(name + "_fp8_scale", scales, persistent=False)
    bank._halo_dx_schedule = None
    bank._halo_expert_scale = scales
    _owners[bank.data_ptr()] = bank


def bank_scale(bank):
    """Resolve views and checkpoint aliases. Reject unowned or moved storage."""
    if bank.dtype != BANK_DTYPE:
        raise ValueError("Expert storage does not match the active Lightning policy.")
    if not QAT_FP8:
        return None
    if bank.size(0) == 1:
        # The load-time warmup has all 128 offsets but activates expert zero only.
        return torch.ones(128, device=bank.device, dtype=torch.float32)
    owner = _owners.get(bank.data_ptr())
    if owner is None or owner.requires_grad or owner.shape != bank.shape or owner.device != bank.device:
        raise RuntimeError("Lost the frozen Lightning QAT bank or its scale.")
    return owner._halo_expert_scale


def bank_contiguous(bank):
    """Validate the storage order without changing the logical [E,K,N] parameter."""
    return (bank.transpose(1, 2) if bank.dtype == torch.float8_e4m3fn else bank).is_contiguous()


def bank_forward(bank):
    if bank.size(0) == 1:
        # Synthetic zero bank used by the existing shape-specific warmup.
        return bank.view(1, bank.size(2), bank.size(1))
    return bank.transpose(1, 2)


class _BackwardBanks:
    """Two event-protected, rank-local E4M3 slots in reverse decoder order."""

    def __init__(self, ordered, *, segment_panels=None):
        self.order = tuple(bank.data_ptr() for bank in ordered)
        lengths = range(2, 47, 2) if segment_panels is None else (4, 6, 8, 10)
        if len(self.order) not in lengths or len(set(self.order)) != len(self.order):
            raise RuntimeError("Expected distinct immutable Lightning banks in reverse order.")
        self.panels = segment_panels or _panels(ordered)
        # A segment owns its first down projection permanently. It can run
        # immediately while the worker prepares the next two projections.
        self.first = None if segment_panels is None else transpose_bank(bank_forward(ordered[0]))
        self.worker = torch.cuda.Stream(device=ordered[0].device)
        self.start = torch.cuda.Event()
        self.ready = (torch.cuda.Event(), torch.cuda.Event())
        self.release = (torch.cuda.Event(), torch.cuda.Event())
        self.cursor = 0
        self.consumer = None
        self.active = None

    def _fill(self, index):
        bank = _owners.get(self.order[index])
        slot = index % 2
        if bank is None or bank.shape != self.panels[slot].shape or bank.requires_grad:
            raise RuntimeError("Changed or missing immutable QAT bank during gradient prefetch.")
        transpose_bank(bank_forward(bank), self.panels[slot])
        self.ready[slot].record(self.worker)

    def acquire(self, bank):
        stream = torch.cuda.current_stream(bank.device)
        index = self.cursor
        if self.active is not None or self.order[index] != bank.data_ptr():
            raise RuntimeError(f"Unexpected frozen Lightning gradient bank at {index}.")
        if index == 0:
            self.consumer = stream
            self.start.record(stream)
            with torch.cuda.stream(self.worker):
                self.worker.wait_event(self.start)
                first = int(self.first is not None)
                self._fill(first)
                self._fill(first + 1)
        if self.consumer != stream:
            raise RuntimeError("One consumer stream is required per Lightning backward.")
        self.active = bank.data_ptr()
        if index == 0 and self.first is not None:
            return self.first
        stream.wait_event(self.ready[index % 2])
        return self.panels[index % 2]

    def consumed(self, bank):
        stream = torch.cuda.current_stream(bank.device)
        if self.active != bank.data_ptr() or self.consumer != stream:
            raise RuntimeError("Unpaired or cross-stream gradient panel release.")
        index = self.cursor
        if index + 2 < len(self.order) and (index or self.first is None):
            done = self.release[index % 2]
            done.record(stream)
            with torch.cuda.stream(self.worker):
                self.worker.wait_event(done)
                self._fill(index + 2)
        self.cursor = (index + 1) % len(self.order)
        self.active = None
        if not self.cursor:
            self.consumer = None


def _panels(ordered):
    return tuple(torch.empty_like(bank, memory_format=torch.contiguous_format) for bank in ordered[:2])


def install_backward_banks(layers, *, prefetch, resident_pairs=0):
    """Keep the first decoder pairs resident and stream only the contiguous reverse suffix."""
    if resident_pairs:
        if not prefetch or not 0 < resident_pairs <= 23:
            raise ValueError("A partial E4M3 bank cache requires the eager reverse queue.")
        retain_backward_banks(layers, resident_pairs)
        layers = layers[resident_pairs:]
        if not layers:
            return
    # Allocate after every BF16 source was released. The worker starts at
    # the first dX, never speculatively prepares the next optimizer step.
    banks = [bank for layer in reversed(layers) for bank in (layer.down_proj, layer.up_proj)]
    # The full reverse schedule is legal only for unsegmented eager execution.
    schedule = _BackwardBanks(banks) if prefetch else None
    for bank in banks:
        bank._halo_dx_schedule = schedule


def _owner(bank):
    owner = _owners.get(bank.data_ptr())
    if owner is None or owner.shape != bank.shape or owner.device != bank.device or owner.requires_grad:
        raise RuntimeError("Cannot resolve a frozen E4M3 bank for the current gradient.")
    return owner


def retain_backward_banks(layers, pairs, *, inline_tail=False):
    """Retain byte-exact dX panels after adapter setup, before any segmented capture."""
    banks = [bank for layer in layers for bank in (layer.down_proj, layer.up_proj)]
    if (
        len(banks) != 46
        or len({bank.data_ptr() for bank in banks}) != 46
        or not 0 < pairs <= 23
        or any(
            _owner(bank) is not bank or bank._halo_dx_schedule is not None or hasattr(bank, "_halo_dx_codes")
            for bank in banks
        )
    ):
        raise RuntimeError("Expected 46 distinct, immutable, unmirrored Lightning banks outside the eager schedule.")
    # Private, nonpersistent storage follows the frozen parameter's lifetime.
    for bank in banks[: 2 * pairs]:
        bank._halo_dx_codes = transpose_bank(bank_forward(bank))
    if inline_tail:
        for bank in banks[2 * pairs :]:
            bank._halo_inline_dx = True


def retain_segment_banks(layers):
    """Seven independent reverse queues. Each producer joins before the last dX of its own segment."""
    banks = [bank for layer in layers for bank in (layer.down_proj, layer.up_proj)]
    if (
        len({b.data_ptr() for b in banks}) != 46
        or len(banks) != 46
        or any(_owner(b) is not b or b._halo_dx_schedule is not None or hasattr(b, "_halo_dx_codes") for b in banks)
    ):
        raise RuntimeError("Expected 46 unique and idle Lightning banks for segmented dX.")
    panels = _panels(banks)
    # Attention boundaries in the 52-block Lightning decoder delimit capture.
    edges = (0, 2, 5, 8, 11, 14, 18, 23)
    for lo, hi in zip(edges[:-1], edges[1:], strict=True):
        ordered = [b for layer in reversed(layers[lo:hi]) for b in (layer.down_proj, layer.up_proj)]
        schedule = _BackwardBanks(ordered, segment_panels=panels)
        for bank in ordered:
            bank._halo_dx_schedule = schedule


def bank_dx(bank):
    if bank.size(0) == 1:
        return transpose_bank(bank_forward(bank))
    owner = _owner(bank)
    schedule = owner._halo_dx_schedule
    if getattr(owner, "_halo_inline_dx", False):
        if schedule is not None or hasattr(owner, "_halo_dx_codes"):
            raise RuntimeError("Inline E4M3 transpose cannot share a retained or prefetched panel.")
        return bank_forward(owner)
    if schedule is None:
        codes = getattr(owner, "_halo_dx_codes", None)
        return codes if codes is not None else transpose_bank(bank_forward(bank))
    if schedule.first is None and torch.cuda.is_current_stream_capturing():
        raise RuntimeError("Cross-layer prefetch cannot span separate CUDA graphs.")
    return schedule.acquire(bank)


def bank_consumed(bank):
    if bank.size(0) != 1 and (schedule := _owner(bank)._halo_dx_schedule) is not None:
        schedule.consumed(bank)
