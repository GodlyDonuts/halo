"""Stage reentrant checkpoint inputs on pinned host memory with bounded CUDA copies."""

import logging

import torch
from torch.autograd.graph import save_on_cpu, saved_tensors_hooks
from torch.utils.checkpoint import CheckpointFunction

logger = logging.getLogger(__name__)

_SLOTS = 2


class _CheckpointWithRelease(CheckpointFunction):
    @staticmethod
    def forward(ctx, function, preserve_rng, arena, ticket, *args):
        ctx.copy_arena, ctx.copy_ticket = arena, ticket
        return CheckpointFunction.forward(ctx, function, preserve_rng, *args)

    @staticmethod
    def backward(ctx, *grad_outputs):
        native = CheckpointFunction.backward(ctx, *grad_outputs)
        # The native method has completed its nested autograd traversal and enqueued all CUDA reads.
        ctx.copy_arena.release(ctx.copy_ticket, native[2:])
        return (*native[:2], None, None, *native[2:])


class CheckpointInputOffload:
    def __init__(self, device, shape, layers, *, routed_replay=False, resident_tail=False, slots=_SLOTS):
        self.routed_replay = routed_replay
        self.transfer_probe = None
        self.device = torch.device(device)
        self.cuda = self.device.type == "cuda"
        self.shape = shape
        self.layers = layers
        if type(slots) is not int or not _SLOTS <= slots <= layers or (slots != _SLOTS and not resident_tail):
            raise ValueError("Additional staging buffers require a shared expert packet ring.")
        self.slots = slots
        # The final experts need no transfers when the forward and reverse rings are shared.
        host_layers = layers - self.slots if resident_tail else layers
        self.host = tuple(
            torch.empty(shape, device="cpu", dtype=torch.bfloat16, pin_memory=self.cuda) for _ in range(host_layers)
        )
        self.stage = tuple(torch.empty(shape, device=self.device, dtype=torch.bfloat16) for _ in range(self.slots))
        self.restore = self.stage if resident_tail else tuple(torch.empty_like(slot) for slot in self.stage)
        self.step = 0
        self.packed = self.taken = self.released = self.prefetched = 0
        self.active = {}
        self.stream = None
        if self.cuda:
            self.d2h = torch.cuda.Stream(device=self.device)
            self.h2d = torch.cuda.Stream(device=self.device)
            # Normal reuse is fenced explicitly. Register the peer streams for early arena destruction.
            for slot in self.stage:
                slot.record_stream(self.d2h)
            for slot in self.restore:
                slot.record_stream(self.h2d)
            self.produced, self.on_host, self.on_device, self.consumed = (
                tuple(torch.cuda.Event() for _ in range(layers)) for _ in range(4)
            )
            # Allocate CUDA event handles before measured training.
            for group in (self.produced, self.on_host, self.on_device, self.consumed):
                for event in group:
                    event.record(torch.cuda.current_stream(self.device))

    def _stream(self):
        stream = torch.cuda.current_stream(self.device)
        if self.stream is None:
            self.stream = stream.cuda_stream
        if self.stream != stream.cuda_stream or torch.cuda.is_current_stream_capturing():
            raise RuntimeError("Checkpoint copy arena requires one non-captured compute stream.")
        return stream

    def writable_stage(self, index):
        """Wait for the last D2H reader before a producer writes this stage in place."""
        if index != self.packed or self.taken or not 0 <= index < self.layers:
            raise RuntimeError("Staging write is out of forward order.")
        if self.cuda and index >= self.slots:
            self._stream().wait_event(self.on_host[index - self.slots])
        return self.stage[index % self.slots]

    def _publish(self, index, source):
        if self.packed != index or self.taken:
            raise RuntimeError("Checkpoint inputs must be packed in forward layer order.")
        stage = self.stage[index % self.slots]
        if self.cuda:
            stream = self._stream()
            probe = self.transfer_probe
            if probe is not None:
                probe.begin("input", index, stream)
            if index >= self.slots and stage is not source:
                stream.wait_event(self.on_host[index - self.slots])
            if probe is not None:
                probe.ready(stream)
        # Copy on the source's producing stream. The egress stream never reads the source's allocation.
        if stage is not source:
            stage.copy_(source)
        if index >= len(self.host):
            if self.restore is not self.stage or source is not stage or self.transfer_probe is not None:
                raise RuntimeError("Only in-place expert packets can remain resident.")
        elif self.cuda:
            if probe is not None:
                probe.publish(stream)
            self.produced[index].record(stream)
            with torch.cuda.stream(self.d2h):
                self.d2h.wait_event(self.produced[index])
                if probe is not None:
                    probe.transmit(self.d2h)
                self.host[index].copy_(stage, non_blocking=True)
                if probe is not None:
                    probe.finish(self.d2h)
                self.on_host[index].record(self.d2h)
        else:
            self.host[index].copy_(stage)
        self.packed += 1
        if self.packed == self.layers:
            for layer in range(self.layers - 1, self.layers - self.slots - 1, -1):
                self._prefetch(layer)

    def _prefetch(self, index):
        slot = index % self.slots
        if slot in self.active or index != self.layers - 1 - self.prefetched or index >= self.packed:
            raise RuntimeError("Checkpoint prefetch would overwrite a live or unavailable restore slot.")
        if index >= len(self.host):
            if self.restore is not self.stage:
                raise RuntimeError("Missing resident checkpoint tail.")
        elif self.cuda:
            with torch.cuda.stream(self.h2d):
                self.h2d.wait_event(self.on_host[index])
                if index + self.slots < self.layers:
                    self.h2d.wait_event(self.consumed[index + self.slots])
                self.restore[slot].copy_(self.host[index], non_blocking=True)
                self.on_device[index].record(self.h2d)
        else:
            self.restore[slot].copy_(self.host[index])
        self.active[slot] = index
        self.prefetched += 1

    def _take(self, ticket):
        step, index = ticket
        slot = index % self.slots
        if step != self.step or index != self.layers - 1 - self.taken or self.active.get(slot) != index:
            raise RuntimeError("Checkpoint restore was stale, duplicated or out of backward order.")
        if self.cuda and index < len(self.host):
            self._stream().wait_event(self.on_device[index])
        self.taken += 1
        return self.restore[slot].detach()

    def require_drained(self) -> None:
        """Raise if a checkpoint enable would replace in-flight copies."""
        if self.packed or self.active:
            raise RuntimeError("Finish the current backward before re-enabling checkpoint input offload.")

    def release(self, ticket, gradients):
        step, index = ticket
        slot = index % self.slots
        if (
            step != self.step
            or self.released >= self.taken
            or index != self.layers - 1 - self.released
            or self.active.get(slot) != index
        ):
            raise RuntimeError("Checkpoint restore was released without finishing its native backward.")
        storage = self.restore[slot].untyped_storage().data_ptr()
        if any(isinstance(grad, torch.Tensor) and grad.untyped_storage().data_ptr() == storage for grad in gradients):
            raise RuntimeError("A native checkpoint gradient still aliases its reusable restored input.")
        if self.cuda:
            self.consumed[index].record(self._stream())
        del self.active[slot]
        self.released += 1
        if index >= self.slots:
            self._prefetch(index - self.slots)
        if self.released == self.layers:
            if self.active or self.taken != self.prefetched or self.taken != self.layers:
                raise RuntimeError("Checkpoint backward ended with outstanding staging.")
            self.packed = self.taken = self.released = self.prefetched = 0
            self.step += 1
            if self.cuda and self.step == 1 and self.restore is not self.stage:
                logger.info(
                    "Completed the first asynchronous checkpoint-input backward across %d decoder blocks.", self.layers
                )

    def checkpoint(self, index, function, preserve_rng, args):
        hidden = args[0] if args else None
        if (
            not isinstance(hidden, torch.Tensor)
            or hidden.shape != self.shape
            or hidden.dtype != torch.bfloat16
            or hidden.device != self.device
            or not hidden.is_contiguous()
            or not hidden.requires_grad
            or not torch.is_grad_enabled()
        ):
            raise RuntimeError("Async checkpoint input must be the contiguous BF16 training hidden state.")
        pointer = hidden.data_ptr()
        ticket = (self.step, index)
        native = save_on_cpu(pin_memory=True, device_type="cuda")
        handled = False

        def pack(tensor):
            nonlocal handled
            if tensor.device == self.device and tensor.data_ptr() == pointer:
                if (
                    handled
                    or tensor.shape != self.shape
                    or tensor.dtype != torch.bfloat16
                    or not tensor.is_contiguous()
                ):
                    raise RuntimeError("Native checkpoint packed an unexpected hidden-state view.")
                handled = True
                self._publish(index, tensor.detach())
                return True, ticket
            if tensor.nbytes > 1024**2:
                raise RuntimeError("Async checkpoint found an additional large saved input.")
            return False, native.pack_hook(tensor)

        def unpack(frame):
            is_hidden, payload = frame
            return self._take(payload) if is_hidden else native.unpack_hook(payload)

        with saved_tensors_hooks(pack, unpack):
            result = _CheckpointWithRelease.apply(function, preserve_rng, self, ticket, *args)
        if not handled:
            raise RuntimeError("Native checkpoint did not pack the exact hidden-state input.")
        return result
