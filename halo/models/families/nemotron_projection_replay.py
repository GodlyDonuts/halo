"""Hold BF16 Mamba input projections across a reentrant Lightning checkpoint."""

import logging

import torch

logger = logging.getLogger(__name__)


INPUT_COLUMNS = 10304
PROJECTION_SHAPES = frozenset(
    {(1, 8192), (17, 1024), (9, 2048), (4, 4096), (2, 8192), (1, 16384), (2, 16384), (1, 32768)}
)


def projection_roster(shape):
    """Align projection transfers with layers that skip W2 copies."""
    if shape not in PROJECTION_SHAPES:
        raise ValueError("Unknown projection replay layout.")
    if shape == (1, 8192):
        # Four copy windows precede the two resident projection results.
        return (0, 2, 7, 12, 16, 17)
    tokens = shape[0] * shape[1]
    if tokens == 16384:
        return (0, 2, 7, 12, 17, 21, 22)
    if tokens in (17408, 18432):
        return (*range(0, 21, 3), 21, 22)
    # At 32K total tokens, skip projection copies before the longest
    # shared W2 and checkpoint-input queues. The two tail mixers stay live.
    if shape == (1, 32768):
        return (0, 1, 3, 4, 6, 7, 9, 10, 13, 14, 16, 18, 19, 21, 22)
    return (0, 1, 4, 7, 10, 13, 14, 16, 18, 19, 21, 22)


def spill_indices(shape, layers):
    """Select thirteen writes and keep the last two mixers local for the initial reverse prefetch."""
    if shape not in ((1, 32768), (2, 16384)) or len(layers) != 23:
        raise ValueError("Scan packet exchange needs all 23 checkpointed Lightning projections at 32K tokens.")
    # Skip the two startup mixers. Place most writes around the six attention
    # gaps and leave a full interval every third mixer for the checkpoint ring.
    return tuple(i for i in range(2, len(layers) - 2) if i % 3 != 1)


class ProjectionReplay:
    """Hold selected projections on device or stage all but the final two on a copy stream."""

    def __init__(self, layers, shape, device, *, resident=False, live_scan=False, spill=False):
        if resident and not 1 <= len(layers) <= 23:
            raise ValueError("Resident Mamba projection replay needs a nonempty prefix of the 23 mixers.")
        if live_scan and (resident or not 3 <= len(layers) <= 23):
            raise ValueError("Live scans need one copy stream and at least three retained layers.")
        self.live_scan = live_scan
        expected = len(layers) if resident or live_scan else len(projection_roster(shape))
        if len(layers) != expected or tuple(sorted(set(layers))) != layers or shape not in PROJECTION_SHAPES:
            raise ValueError(
                "Mamba projection replay requires the scheduled ordered mixers at a supported packed layout."
            )
        self.layers = layers
        self.shape = (*shape, INPUT_COLUMNS)
        self.device = device
        self.stream = torch.cuda.current_stream(device)
        if spill and (not resident or live_scan):
            raise ValueError("Scan packet exchange needs the resident checkpoint queue.")
        # begin(i) fences i - 2. take(i) prepares exactly i - 1, including holes
        # in the CPU roster. The two final projections always stay on device.
        copies = spill_indices(shape, layers) if spill else range(0 if resident else len(layers) - 2)
        self.outward = torch.cuda.Stream(device=device) if copies else None
        self.inward = torch.cuda.Stream(device=device) if copies else None
        self.cpu = {i: torch.empty(self.shape, dtype=torch.bfloat16, device="cpu", pin_memory=True) for i in copies}
        self.events = {i: (torch.cuda.Event(), torch.cuda.Event()) for i in self.cpu}
        for pair in self.events.values():
            for event in pair:
                event.record(self.stream)
        self.index = 0
        self.step = 0
        self.pending = {}
        self.ready = {}

    def _enter(self, i, reverse):
        if (
            not 0 <= i < len(self.layers)
            or self.index != (2 * len(self.layers) - 1 - i if reverse else i)
            or torch.cuda.current_stream(self.device) != self.stream
        ):
            raise RuntimeError("Out-of-order Mamba projection or unexpected model stream.")

    def begin(self, i):
        self._enter(i, False)
        if i - 2 in self.cpu:
            self.stream.wait_event(self.events[i - 2][0])
            del self.pending[i - 2]

    def publish(self, i, value):
        self._enter(i, False)
        if (
            value.shape != self.shape
            or value.dtype != torch.bfloat16
            or value.device != self.device
            or not value.is_contiguous()
            or value.storage_offset() != 0
            or value.untyped_storage().nbytes() != value.nbytes
            or value.requires_grad
            or i in self.ready
            or i in self.pending
        ):
            raise RuntimeError("Invalid cold Mamba input projection.")
        if i in self.cpu:
            self.pending[i] = value.detach()
            self.events[i][1].record(self.stream)
            self.outward.wait_event(self.events[i][1])
            with torch.cuda.stream(self.outward):
                self.cpu[i].copy_(self.pending[i], non_blocking=True)
                self.events[i][0].record(self.outward)
        else:
            self.ready[i] = (value.detach(), value._version)
        self.index += 1

    def take(self, i):
        self._enter(i, True)
        if self.pending or i not in self.ready:
            raise RuntimeError("Mamba input projection was not prefetched.")
        value, version = self.ready.pop(i)
        if value._version != version:
            raise RuntimeError("Mamba input projection changed before replay.")
        if i in self.cpu:
            self.stream.wait_event(self.events[i][1])
        if i - 1 in self.cpu:
            # Allocate on the model stream. Fence reuse of that storage before the peer writes it.
            out = torch.empty_like(value)
            self.events[i - 1][1].record(self.stream)
            self.inward.wait_event(self.events[i - 1][1])
            with torch.cuda.stream(self.inward):
                self.inward.wait_event(self.events[i - 1][0])
                out.copy_(self.cpu[i - 1], non_blocking=True)
                self.events[i - 1][1].record(self.inward)
            self.ready[i - 1] = (out, out._version)
        self.index += 1
        if self.index == 2 * len(self.layers):
            if self.ready:
                raise RuntimeError("Undrained Mamba projection operands.")
            self.index = 0
            self.step += 1
            logger.info(
                "Restored %d live scan projections at update %d with %d bytes each way."
                if self.live_scan
                else "Restored %d Lightning Mamba input projections at update %d with %d bytes each way.",
                len(self.layers),
                self.step,
                len(self.cpu) * value.nbytes,
            )
        return value
