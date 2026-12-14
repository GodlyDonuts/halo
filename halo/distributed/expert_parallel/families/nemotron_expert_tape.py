"""Stream one shared projection and two dropout bitmaps through a Lightning checkpoint."""

import logging
from contextlib import contextmanager

import torch
from torch.autograd.function import once_differentiable

from halo.env import env_flag, env_non_negative_int
from halo.kernels.lightning_router_vjp import selected_rows, warm_selected_rows
from halo.kernels.lowp.frozen_lightning import QAT_FP8, QAT_RELU2_GATE
from halo.kernels.lowp.lightning_rows import expert_rows
from halo.kernels.lowp.mamba_fp8 import shared_products
from halo.kernels.nemotron_frozen_ffn import HIDDEN, INTERMEDIATE, _FrozenSharedExpert
from halo.kernels.routed_gather_dropout import expert_frame
from halo.models.checkpoint_input_offload import CheckpointInputOffload

logger = logging.getLogger(__name__)
TENSOR_ROUTER = env_flag("HALO_NEMOTRON_QAT_TENSOR_ROUTER")
_SPARSE_DX = TENSOR_ROUTER or env_flag("HALO_NEMOTRON_QAT_SPARSE_ROUTER")
_RESIDENT = env_non_negative_int("HALO_NEMOTRON_EXPERT_TAPE_SLOTS", 0)


class SelectedGate(torch.autograd.Function):
    """Propagate selected probability gradients through the frozen FP32 router."""

    @staticmethod
    def forward(ctx, flat, weight, selected, ids):
        ctx.save_for_backward(weight, selected, ids)
        return selected

    @staticmethod
    @once_differentiable
    def backward(ctx, dprob):
        weight, selected, ids = ctx.saved_tensors
        # Each expert can win at most one slot per token. Forced and duplicate routes are excluded.
        ds = torch.ops.aten.sigmoid_backward.default(dprob, selected)
        if _SPARSE_DX:
            return selected_rows(ds, ids, weight), None, None, None
        logits = ds.new_zeros((ds.size(0), weight.size(0)))
        logits.scatter_(1, ids, ds)
        with torch.autocast("cuda", enabled=False):
            return logits.mm(weight.float()).bfloat16(), None, None, None


class _SortedGates(torch.autograd.Function):
    @staticmethod
    def forward(ctx, gates, tape):
        ctx.save_for_backward(tape.dest)
        ctx.shape = gates.shape
        return tape.sorted

    @staticmethod
    def backward(ctx, grad):
        (dest,) = ctx.saved_tensors
        return grad.gather(0, dest).float().view(ctx.shape), None


class _SharedReplay(_FrozenSharedExpert):
    @staticmethod
    def forward(ctx, flat, up, down, raw):
        ctx.save_for_backward(raw, up, down)
        ctx.report_backward = False
        return flat


class _Release(torch.autograd.Function):
    @staticmethod
    def forward(ctx, normalized, frame):
        ctx.pool, ctx.ticket = frame.pool, frame.ticket
        return normalized

    @staticmethod
    def backward(ctx, grad):
        ctx.pool.release(ctx.ticket, (grad,))
        if ctx.ticket[1] == 0:
            logger.info("Drained Lightning expert tape at update %d across %d layers.", ctx.pool.step, ctx.pool.layers)
            if _RESIDENT:
                logger.info(
                    "Lightning expert mask tape completed update %d with %d slots and %d bytes each way.",
                    ctx.pool.step,
                    len(ctx.pool.stage),
                    sum(t.nbytes for t in ctx.pool.host),
                )
        return grad, None


def make_pool(device, tokens, layers, top_k, width):
    # The local arm leaves the original frozen preactivation in place. Only
    # the two packed dropout masks pass through the checkpoint ring.
    # The 32K layout exchanges all eight W2 mirrors for the 23 shared preactivations
    # and mask pairs. No extra mask transfer may overlap the existing input ring.
    whole = tokens == 32768 and QAT_RELU2_GATE and layers == _RESIDENT
    if _RESIDENT and (
        not 2 <= _RESIDENT <= layers
        or layers != 23
        or (tokens not in (8192, 16384, 17408, 18432) and not whole)
        or top_k != 6
        or width != 1856
    ):
        raise ValueError("Unexpected resident Lightning expert tape layout.")
    if _SPARSE_DX:
        if not QAT_FP8 or layers != 23 or top_k != 6 or width != 1856 or not 0 < tokens <= 32768:
            raise ValueError("Sparse router gradients require native Lightning FP8 QAT with six experts.")
        warm_selected_rows(device)
        logger.info("Lightning warmed the six-row router VJP at %d tokens.", tokens)
    words = tokens * ((0 if _RESIDENT else INTERMEDIATE) + top_k * ((HIDDEN + width) // 16))
    return CheckpointInputOffload(device, (words,), layers, resident_tail=True, slots=_RESIDENT or 2)


def _stamp(layer):
    tensors = [layer.gate.weight]
    target = layer._native_balancing_target()
    if target is not None:
        tensors.append(getattr(*target))
    return tuple((id(t), t._version) for t in tensors)


class ExpertTape:
    """A single-use frame tied to the layer and original checkpoint microbatch."""

    def __init__(self, pool, layer, step):
        self.pool = pool
        self.ticket = (step, layer._pinned_down_layer)
        self.stamp = (_stamp(layer), layer.routed_scaling_factor, layer._TOPK_WEIGHT_NORM_EPS)
        self.draws = []
        self.selected = self.ids = self.sorted = self.routes = self.dest = None
        self.shared = False
        self.raw = None
        self.storage = None
        self.replay = False
        self.calls = 0
        self.tokens = layer._pinned_down_arena.routed_rows // layer.top_k

    @contextmanager
    def activate(self, layer, step, replay):
        index = layer._pinned_down_layer
        if (
            self.ticket != (step, index)
            or step != self.pool.step
            or self.stamp != (_stamp(layer), layer.routed_scaling_factor, layer._TOPK_WEIGHT_NORM_EPS)
            or self.storage is not None
            or self.calls != 2 * int(replay)
            or expert_frame.get() is not None
        ):
            raise RuntimeError("Stale Lightning expert tape or changed router.")
        self.replay = replay
        self.storage = self.pool._take(self.ticket) if replay else self.pool.writable_stage(index)
        token = expert_frame.set(self)
        try:
            with expert_rows(replay):
                yield
            if (
                self.calls != 2 + 2 * int(replay)
                or not self.shared
                or self.ids is None
                or self.routes is None
                or self.sorted is None
                or self.dest is None
                or self.selected is None
            ):
                raise RuntimeError("Incomplete Lightning expert tape.")
            if not replay:
                self.pool._publish(index, self.storage)
        finally:
            self.storage = None
            expert_frame.reset(token)

    def mask(self, up, replay, seed, offset, rows, width):
        if (
            self.replay != replay
            or self.calls != 2 * int(replay) + int(not up)
            or self.storage is None
            or self.tokens * 6 != rows
            or (width == HIDDEN) != up
        ):
            raise RuntimeError("Out-of-order Lightning tape mask.")
        stamp = (seed, offset, rows, width)
        if not replay:
            self.draws.append(stamp)
        elif self.draws[int(not up)] != stamp:
            raise RuntimeError("Lightning replay changed its native dropout draw.")
        self.calls += 1
        tail = (self.storage if _RESIDENT else self.storage[self.tokens * INTERMEDIATE :]).view(torch.uint8)
        split = rows * HIDDEN // 8
        return (tail[:split] if up else tail[split:]).view(rows, width // 8)

    def retain_shared(self, projected):
        if self.shared or self.replay or projected.dtype != torch.bfloat16:
            raise RuntimeError("Invalid shared expert tape capture.")
        self.shared = True
        if _RESIDENT:
            if (
                projected.device != self.pool.device
                or projected.requires_grad
                or not projected.is_contiguous()
                or projected.storage_offset()
                or projected.untyped_storage().nbytes() != projected.nbytes
                or projected.numel() != self.tokens * INTERMEDIATE
            ):
                raise RuntimeError("Expected one dedicated frozen BF16 shared activation.")
            self.raw = (projected.detach().view(self.tokens, INTERMEDIATE), projected._version)
        else:
            self._projection().copy_(projected.view(self.tokens, INTERMEDIATE))
        return projected

    def _projection(self):
        if _RESIDENT:
            if not self.replay or self.raw is None or self.raw[0]._version != self.raw[1]:
                raise RuntimeError("Missing, modified or reused shared activation.")
            value, _ = self.raw
            self.raw = None
            return value
        return self.storage[: self.tokens * INTERMEDIATE].view(self.tokens, INTERMEDIATE)

    def release_after(self, x):
        if not self.replay or not self.shared:
            raise RuntimeError("Missing expert replay state.")
        return _Release.apply(x, self)

    def bind(self, layer, inputs, shared):
        x, gate_input, shared_input = inputs
        flat = x.view(-1, HIDDEN)
        offsets, indices, inverse = self.routes
        selected = SelectedGate.apply(gate_input.view_as(flat), layer.gate.weight, self.selected, self.ids)
        gates = layer._renormalize_topk_weights(selected) * layer.routed_scaling_factor
        weights = _SortedGates.apply(gates, self)
        project = layer._grouped_ffn_from_routes(flat, flat.dtype)
        if project is None:
            raise RuntimeError("Missing routed checkpoint adjoints.")
        with torch.autocast("cuda", dtype=flat.dtype):
            rows = project(offsets, indices, inverse)
        with torch.autocast("cuda", enabled=False):
            routed = rows.join(weights, indices, flat.detach())
            raw = self._projection()
            if (pair := getattr(layer, "_shared_products", None)) is not None:
                dense, _ = shared_products(shared_input.view_as(flat), shared, pair, replay=True, raw=raw)
            else:
                dense = _SharedReplay.apply(
                    shared_input.view_as(flat), shared.up_proj.weight, shared.down_proj.weight, raw
                )
        return routed, dense
