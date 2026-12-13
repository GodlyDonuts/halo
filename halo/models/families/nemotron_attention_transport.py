"""Use two native attention outputs for six reverse-ordered checkpoint reads."""

from functools import wraps

import torch


class AttentionOutputTransport:
    def __init__(self, checkpoint, layers, tokens):
        if len(layers) != 6 or len(set(layers)) != 6 or tuple(sorted(layers)) != layers:
            raise ValueError("Expected the six ordered checkpointed attention layers.")
        if checkpoint.packed or checkpoint.taken or checkpoint.released or "release" in vars(checkpoint):
            raise RuntimeError("Expected an unused native checkpoint-input arena.")
        self.checkpoint = checkpoint
        self.layers = layers
        self.ordinals = {layer: index for index, layer in enumerate(layers)}
        self.early = layers[:-2]
        self.shape = (tokens, 32, 128)
        self.host = {
            layer: torch.empty(self.shape, dtype=torch.bfloat16, device="cpu", pin_memory=checkpoint.cuda)
            for layer in self.early
        }
        self.pending = None
        self.slots = {}
        self.cold = self.taken = self.released = 0
        self.egress = self.ingress = 0
        self.rows = []
        self.step = checkpoint.step
        self.native_release = checkpoint.release
        self.on_host, self.on_device, self.consumed, self.produced = ({}, {}, {}, {})
        if checkpoint.cuda:
            stream = torch.cuda.current_stream(checkpoint.device)
            for events, keys in (
                (self.on_host, self.early),
                (self.on_device, self.early),
                (self.consumed, layers),
                (self.produced, self.early),
            ):
                for layer in keys:
                    event = torch.cuda.Event()
                    event.record(stream)
                    events[layer] = event

        @wraps(self.native_release)
        def release(ticket, gradients):
            self.native_release(ticket, gradients)
            if ticket[1] in self.ordinals:
                self.release(ticket, gradients)

        self.release_wrapper = release
        checkpoint.release = release

    def fail(self, condition, message):
        if not condition:
            raise RuntimeError(message)

    def slot(self, layer):
        return self.ordinals[layer] % 2

    def before_cold(self, layer):
        self.fail(
            self.cold < len(self.layers)
            and self.layers[self.cold] == layer
            and not self.taken
            and self.checkpoint.step == self.step,
            "FA3 cold outputs left the single admitted checkpoint order.",
        )
        probe = self.checkpoint.transfer_probe
        if probe is not None:
            probe.begin("attention", self.ordinals[layer], self.checkpoint._stream())
        if self.pending is not None:
            previous, _source = self.pending
            if self.checkpoint.cuda:
                stream = self.checkpoint._stream()
                stream.wait_event(self.on_host[previous])
            # The original CUDA allocation belongs to the compute stream. Keep its
            # last reference until the same stream explicitly fences the peer read.
            self.pending = None
        if probe is not None:
            probe.ready(self.checkpoint._stream())

    def publish(self, layer, source):
        self.fail(
            self.layers[self.cold] == layer
            and self.pending is None
            and type(source) is torch.Tensor
            and source.device == self.checkpoint.device
            and source.dtype == torch.bfloat16
            and source.shape == self.shape
            and source.is_contiguous()
            and source.storage_offset() == 0
            and source.untyped_storage().nbytes() == source.nbytes,
            "Native FA3 output changed its exact storage or order.",
        )
        probe = self.checkpoint.transfer_probe
        if probe is not None:
            probe.publish(self.checkpoint._stream())
        source = source.detach()
        if layer in self.host:
            self.pending = (layer, source)
            if self.checkpoint.cuda:
                self.produced[layer].record(self.checkpoint._stream())
                with torch.cuda.stream(self.checkpoint.d2h):
                    self.checkpoint.d2h.wait_event(self.produced[layer])
                    if probe is not None:
                        probe.transmit(self.checkpoint.d2h)
                    self.host[layer].copy_(source, non_blocking=True)
                    if probe is not None:
                        probe.finish(self.checkpoint.d2h)
                    self.on_host[layer].record(self.checkpoint.d2h)
            else:
                self.host[layer].copy_(source)
            self.egress += source.nbytes
        else:
            slot = self.slot(layer)
            self.fail(slot not in self.slots, "Native FA3 cold restore slot was already assigned.")
            self.slots[slot] = (layer, source, source._version)
        self.cold += 1

    def restore(self, layer):
        self.fail(
            self.checkpoint.step == self.step
            and self.cold == len(self.layers)
            and self.pending is None
            and self.taken == self.released
            and self.taken < self.cold
            and self.layers[-1 - self.taken] == layer,
            "FA3 replay followed a stale or concurrent checkpoint.",
        )
        owner, value, version = self.slots[self.slot(layer)]
        self.fail(owner == layer and value._version == version, "FA3 replay would borrow stale output storage.")
        if self.checkpoint.cuda and layer in self.host:
            stream = self.checkpoint._stream()
            stream.wait_event(self.on_device[layer])
        self.taken += 1
        return value

    def release(self, ticket, gradients):
        step, layer = ticket
        self.fail(
            step == self.step and self.taken == self.released + 1 and self.layers[-1 - self.released] == layer,
            "FA3 storage was released before the native nested backward or out of order.",
        )
        slot = self.slot(layer)
        owner, value, version = self.slots[slot]
        self.fail(owner == layer and value._version == version, "Native replay modified the borrowed FA3 storage.")
        pointer = value.untyped_storage().data_ptr()
        self.fail(
            not any(
                isinstance(grad, torch.Tensor) and grad.untyped_storage().data_ptr() == pointer for grad in gradients
            ),
            "A native checkpoint gradient outlives its borrowed FA3 output.",
        )
        ordinal = self.ordinals[layer]
        if ordinal >= 2:
            incoming = self.layers[ordinal - 2]
            if self.checkpoint.cuda:
                self.consumed[layer].record(self.checkpoint._stream())
                with torch.cuda.stream(self.checkpoint.h2d):
                    self.checkpoint.h2d.wait_event(self.on_host[incoming])
                    self.checkpoint.h2d.wait_event(self.consumed[layer])
                    value.copy_(self.host[incoming], non_blocking=True)
                    self.on_device[incoming].record(self.checkpoint.h2d)
            else:
                value.copy_(self.host[incoming])
            self.fail(value._version == version + 1, "FA3 restore did not increment the original output version.")
            self.ingress += value.nbytes
            self.slots[slot] = (incoming, value, value._version)
        else:
            del self.slots[slot]
        self.released += 1

    def finish(self, update):
        total = sum(tensor.nbytes for tensor in self.host.values())
        self.fail(
            update == self.checkpoint.step == self.step + 1
            and not self.slots
            and self.pending is None
            and self.cold == self.taken == self.released == len(self.layers)
            and self.egress == self.ingress == total,
            "A complete update did not drain every FA3 host and device ticket.",
        )
        row = {
            "copied_layers": list(self.early),
            "resident_tail": list(self.layers[-2:]),
            "d2h_bytes": self.egress,
            "h2d_bytes": self.ingress,
            "released": self.released,
        }
        self.rows.append(row)
        self.step = update
        self.cold = self.taken = self.released = self.egress = self.ingress = 0
        return row

    def close(self):
        self.fail(self.checkpoint.release is self.release_wrapper, "Checkpoint release owner changed.")
        if self.checkpoint.cuda:
            # Normally drained. Record peer streams for storage retirement after an aborted run.
            if self.pending is not None:
                self.pending[1].record_stream(self.checkpoint.d2h)
            for _layer, value, _version in self.slots.values():
                value.record_stream(self.checkpoint.h2d)
        del self.checkpoint.release
