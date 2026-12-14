"""Keep Lightning mixer graphs by moving projection views and rebuilding scan operands."""

from contextlib import contextmanager
from math import prod
from weakref import ref

import torch
from torch.autograd.graph import saved_tensors_hooks

from halo.kernels.mamba_input_scaling import _prepare_scan
from halo.models.families.nemotron_projection_replay import ProjectionReplay

_PROJECTION = -1


def _keep(t):
    return t.detach(), t._version


def _read(entry):
    value, version = entry
    if value._version != version:
        raise RuntimeError("A saved Lightning mixer operand changed before backward.")
    return value


class LiveScan:
    """One retained mixer. Copy a split projection once and prepare scan operands once per backward."""

    def __init__(self, pool, index):
        self.pool, self.index, self.step = pool, index, pool.step
        self.bytes = 2 * prod(pool.shape)
        self.projection = None
        self.inputs = None
        self.owners = {}
        self.live = {}
        self.rebuilt = {}
        self.counter = 0
        self.closed = False
        self.acquired = False
        self.inline = False
        self.basis_saves = 0

    def prepare(self, inputs, diag, summary, c, *, inline=False):
        # The original convolution output, time step and decay are already needed by
        # _MambaScalingWithStateRelay. Detach the three convolution views, without copies.
        if self.inputs is not None or self.inline or self.closed:
            raise RuntimeError("Unexpected duplicate Lightning scan operands.")
        if summary is None and not inline:
            raise RuntimeError("A materialized scan adjoint requires its packed state operand.")
        self.inline = inline
        if not inline:
            self.inputs = tuple(_keep(t) for t in inputs)
        operands = ((0, diag), (3, c)) if summary is None else ((0, diag), (1, summary), (3, c))
        self.owners = {t.data_ptr(): i for i, t in operands}
        if len(self.owners) != len(operands):
            raise RuntimeError("Lightning scan operands unexpectedly share storage.")

    def finish_scan(self):
        # Both consumers save C. The diagonal reads dt*x, the state projection
        # reads dt*x*decay. B also feeds the scaling VJP and stays on device.
        if self.inline:
            if self.basis_saves != 2 or not self.owners:
                raise RuntimeError("Both inline scan gradients must retain the same C basis.")
        elif sorted(entry[0] for entry in self.live.values() if entry[0] >= 0) != [0, 1, 3, 3]:
            raise RuntimeError("Unexpected Lightning scan backward consumers.")
        self.owners.clear()

    def pack(self, t):
        if t.dtype != torch.bfloat16 or t.device != self.pool.device:
            return _keep(t)
        owner = self.owners.get(t.data_ptr()) if self.owners else None
        storage = t.untyped_storage()
        if owner is None:
            if storage.nbytes() != self.bytes or t.nbytes == self.bytes or self.pool.shape[-1] not in t.stride():
                return _keep(t)
            owner = _PROJECTION
            if self.projection is None:
                self.projection = storage.data_ptr()
                batch, length, width = self.pool.shape
                value = t.detach().as_strided((batch, length, width), (length * width, width, 1), 0)
                self.pool.publish(self.index, value)
            if self.projection != storage.data_ptr():
                raise RuntimeError("More than one input projection in the Lightning mixer.")
        elif t.storage_offset() or storage.nbytes() != t.nbytes:
            raise RuntimeError("Unexpected subset of a packed Lightning scan operand.")
        if self.inline and owner >= 0:
            if owner != 3:
                raise RuntimeError("An inline scan gradient retained its expanded input.")
            self.basis_saves += 1
            return _keep(t)
        self.counter += 1
        self.live[self.counter] = (owner, t.shape, t.stride(), t.storage_offset(), ref(t), t._version)
        return self.counter

    def unpack(self, entry):
        if type(entry) is not int:
            return _read(entry)
        if (
            not self.closed
            or entry not in self.live
            or self.step + int(self.index == 0 and self.acquired) != self.pool.step
        ):
            raise RuntimeError("Stale or repeated Lightning mixer activation.")
        owner, shape, stride, offset, weak, version = self.live.pop(entry)
        original = weak()
        if original is not None and original._version != version:
            raise RuntimeError("A retained Lightning view changed after capture.")
        if owner == _PROJECTION and owner not in self.rebuilt:
            self.rebuilt[owner] = self.pool.take(self.index)
            self.acquired = True
        elif owner >= 0 and owner not in self.rebuilt:
            if self.inputs is None:
                raise RuntimeError("Packed Lightning operands were already reconstructed.")
            diag, summary, _, c = _prepare_scan(*(_read(item) for item in self.inputs))
            self.rebuilt.update({0: diag, 1: summary, 3: c})
            self.inputs = None
        tensor = self.rebuilt[owner]
        if all(x[0] != owner for x in self.live.values()):
            del self.rebuilt[owner]
        return tensor.as_strided(shape, stride, offset)

    @contextmanager
    def capture(self):
        self.pool.begin(self.index)
        with saved_tensors_hooks(self.pack, self.unpack):
            yield
        if self.projection is None or self.owners or (self.inputs is None and not self.inline):
            raise RuntimeError("Missing saved Lightning mixer projection or scan.")
        self.closed = True


def install_live_scans(decoder, shape):
    """Borrow the existing projection queue for eager layers, beyond the replayed prefix."""
    mixers = tuple(b for b in decoder if b.block_type == "linear_attention")
    live = tuple(b for b in mixers if not b.gradient_checkpointing)
    if (
        len(mixers) != 23
        or not 3 <= len(live) <= 23
        or live != mixers[-len(live) :]
        or shape not in ((4, 4096), (2, 8192), (1, 16384), (17, 1024), (9, 2048))
        or any(hasattr(b.mixer, "_live_scan_queue") for b in mixers)
    ):
        raise RuntimeError("The live Lightning scan requires a retained Mamba tail and fixed-size rows.")
    layers = tuple(b.layer_idx for b in live)
    device = live[0].mixer.norm.weight.device
    if device.type != "cuda" or torch.cuda.get_device_capability(device) != (9, 0):
        raise RuntimeError("The live Lightning scan requires Hopper.")
    pool = ProjectionReplay(layers, shape, device, live_scan=True)
    for index, block in enumerate(live):
        block.mixer._live_scan_queue = (pool, index)
