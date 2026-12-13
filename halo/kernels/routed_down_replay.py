"""Retain Lightning's routed-down checkpoint outputs in pinned host memory."""

from __future__ import annotations

import logging
from typing import NamedTuple

import torch
import torch.nn.functional as F
from torch.autograd.function import once_differentiable

from halo.env import env_flag
from halo.kernels.lowp.frozen_lightning import BANK_DTYPE, QAT_FP8, QAT_RELU2_GATE, bank_contiguous
from halo.kernels.lowp.lightning_rows import JOINED_ROWS, backward_rows, current_rows
from halo.kernels.moe_permute import routed_gate_gradient
from halo.kernels.nemotron_grouped_lora import (
    NEMOTRON_LIGHTNING_DOWN_SHAPE,
    implicit_down_input,
    is_hopper_grouped_lora_device,
    nemotron_grouped_lora,
)
from halo.kernels.relu_squared import relu_squared, warm_relu_squared
from halo.kernels.routed_a_adjoint import direct_a_gradient
from halo.kernels.routed_down_activation import warm_pinned_down_activation_adjoint
from halo.kernels.routed_down_dropout import RoutedDownDropout
from halo.kernels.routed_gather_dropout import COLD_DOWN_A, DIRECT_DOWN_A, PACKED_ROUTED_DROPOUT, packed_routed_dropout
from halo.kernels.routed_output_gradient import RoutedDownGradientEdges
from halo.kernels.routed_up_b_adjoint import WIDE_ROUTED_B_ADJOINT, implicit_down_b
from halo.kernels.routed_up_projection import NEMOTRON_LIGHTNING_TOP_K, routed_lora_gradients

logger = logging.getLogger(__name__)
_FUSED_NATIVE_DROPOUT = env_flag("HALO_NEMOTRON_PINNED_ROUTED_DOWN_PHILOX")

PINNED_ROUTED_DOWN_TOKENS = 8192
WIDE_ROUTED_DOWN_SHAPES = frozenset(
    {(1, 4096), (1, 8192), (17, 1024), (9, 2048), (4, 4096), (2, 8192), (1, 16384), (2, 16384), (1, 32768)}
)
_SUPPORTED_PINNED_SHAPES = WIDE_ROUTED_DOWN_SHAPES | {(1, PINNED_ROUTED_DOWN_TOKENS)}
_FUSED_REPLAY_SHAPE = (1, PINNED_ROUTED_DOWN_TOKENS)
_EXPERTS, _INTERMEDIATE, _HIDDEN = NEMOTRON_LIGHTNING_DOWN_SHAPE
_SLOTS = 2
_RANK = 32
_DROPOUT = 0.05
_SCALE = 2.0


IMPLICIT_W2 = env_flag("HALO_NEMOTRON_IMPLICIT_W2")
_implicit_devices = set()


def warm_implicit_down(device):
    """Warm all token-indexed consumers once. The persistent B schedule must already be initialized."""
    if not IMPLICIT_W2 or device in _implicit_devices:
        return
    if not (
        is_hopper_grouped_lora_device(device) and PACKED_ROUTED_DROPOUT and WIDE_ROUTED_B_ADJOINT and DIRECT_DOWN_A
    ):
        raise RuntimeError("Implicit W2 requires the packed Hopper replay with wide B and direct down A.")
    with torch.cuda.device(device):
        rows = 384
        grad = torch.zeros((64, _HIDDEN), device=device, dtype=torch.bfloat16)
        tokens = torch.arange(64, device=device).repeat_interleave(6)
        gates = grad.new_ones(rows)
        offsets = torch.full((_EXPERTS,), rows, device=device, dtype=torch.int32)
        gate_output = grad.new_zeros((rows, _HIDDEN))
        gate_grad = torch.empty_like(gates) if QAT_FP8 else None
        if gate_grad is None:
            routed_gate_gradient(grad, gate_output, tokens, gates, replace=True)
        hidden = grad.new_zeros((rows, _RANK))
        b = grad.new_zeros((_EXPERTS, _RANK, _HIDDEN))
        latent, _ = implicit_down_b(grad, b, hidden, offsets, tokens, gates)
        bank = grad.new_zeros((1, _INTERMEDIATE, _HIDDEN), dtype=BANK_DTYPE)
        a = grad.new_zeros((1, _INTERMEDIATE, _RANK))
        mask = torch.zeros((rows, _INTERMEDIATE // 8), device=device, dtype=torch.uint8)
        raw = grad.new_zeros((rows, _INTERMEDIATE))
        implicit_down_input(
            grad,
            bank,
            latent,
            a,
            mask,
            raw,
            offsets,
            tokens,
            gates,
            slot=gate_output,
            prepared=True,
            gate_grad=gate_grad,
        )
    _implicit_devices.add(device)


class _Frame(NamedTuple):
    hidden: torch.Tensor
    offsets: torch.Tensor
    sorted_token: torch.Tensor


class PinnedRoutedDownArena:
    """Bounded GPU staging for retained routed outputs."""

    def __init__(
        self,
        device: torch.device,
        layer_count: int,
        *,
        share_staging: bool = False,
        verify_router_replay: bool = False,
        fuse_activation_adjoint: bool = False,
        sequence_tokens: int = PINNED_ROUTED_DOWN_TOKENS,
        batch_size: int = 1,
        slots: int = _SLOTS,
        mixed: bool = False,
    ):
        input_shape = (batch_size, sequence_tokens)
        if any(type(dim) is not int for dim in input_shape) or input_shape not in _SUPPORTED_PINNED_SHAPES:
            raise ValueError("Pinned routed down requires a supported Lightning batch and sequence length.")
        if input_shape != _FUSED_REPLAY_SHAPE and (verify_router_replay or fuse_activation_adjoint):
            raise ValueError("Pinned routed-down router replay and the fused activation adjoint require 8K batch one.")
        if type(slots) is not int or slots not in (1, _SLOTS) or (slots == 1 and not share_staging):
            raise ValueError("Pinned W2 needs one shared slot or two staging slots.")
        self.slots = slots
        self.transfer_probe = None
        if mixed and (
            layer_count != 23
            or not share_staging
            or not PACKED_ROUTED_DROPOUT
            or not IMPLICIT_W2
            or not DIRECT_DOWN_A
            or not COLD_DOWN_A
            or input_shape not in WIDE_ROUTED_DOWN_SHAPES
            or slots != (1 if batch_size * sequence_tokens == 32768 else 2)
        ):
            raise ValueError("Mixed W2 requires local packed Lightning with the original shared staging layout.")
        if QAT_RELU2_GATE and (
            not mixed or not env_flag("HALO_NEMOTRON_RESIDENT_MAMBA") or env_flag("HALO_NEMOTRON_RESIDENT_W2")
        ):
            raise ValueError("The QAT gate VJP replaces W2 residency on the packed Lightning checkpoint path.")
        self.mixed = mixed
        # For 23 blocks the last one or two cold slots coincide with the first replay slots.
        # Rebuild one of each three earlier layers with the original rank-32 latent.
        # Two rotating buffers hold the tail. On a single 4K sequence, move
        # the other W2 outputs to host to keep more Mamba mixers on device.
        private = (2, 7, 12, 17) if mixed and batch_size * sequence_tokens in (8192, 16384) else ()
        if mixed and env_flag("HALO_NEMOTRON_RESIDENT_W2"):
            if not env_flag("HALO_NEMOTRON_QAT_FP8") or not env_flag("HALO_NEMOTRON_RESIDENT_MAMBA"):
                raise ValueError("The expanded W2 buffers require the resident FP8 expert schedule.")
            if input_shape == (1, 8192):
                # The two final outputs stay in the rotating slots. Every other layer has a private output.
                private = tuple(range(layer_count - slots))
            elif batch_size * sequence_tokens in (17408, 18432, 32768):
                # Keep the seven or eight outputs that needed a fresh GEMM on replay.
                private = tuple(range(0, layer_count - slots, 3))
            else:
                raise ValueError("Unsupported expanded W2 layout.")
        if QAT_RELU2_GATE:
            # The cold buffers remain scratch for weighted unpermute. No W2 primal survives the layer.
            private = ()
        self._retained = {layer: slots + i for i, layer in enumerate(private)}
        rebuild = mixed and not QAT_RELU2_GATE and not private and input_shape != (1, 4096)
        self.reproject = frozenset(range(0, layer_count - slots, 3)) if rebuild else frozenset()
        self.rebuilt = 0
        if layer_count < _SLOTS or not is_hopper_grouped_lora_device(device):
            raise ValueError("Pinned routed down requires at least two layers on a Hopper device.")
        self.device = device
        self.layer_count = layer_count
        self.sequence_tokens = sequence_tokens
        self.input_shape = input_shape
        self.routed_rows = batch_size * sequence_tokens * NEMOTRON_LIGHTNING_TOP_K
        self.packed_dropout = PACKED_ROUTED_DROPOUT
        if self.packed_dropout and (input_shape not in WIDE_ROUTED_DOWN_SHAPES or _FUSED_NATIVE_DROPOUT):
            raise ValueError("Packed pinned W2 requires the native wide microbatch and independent RNG contract.")
        self.fuse_activation_adjoint = fuse_activation_adjoint or self.packed_dropout
        self.dropout = None
        if _FUSED_NATIVE_DROPOUT:
            if not fuse_activation_adjoint or input_shape != _FUSED_REPLAY_SHAPE:
                raise ValueError("Pinned routed-down Philox requires the 8K fused activation adjoint.")
            self.dropout = RoutedDownDropout(device)
        if self.packed_dropout:
            warm_pinned_down_activation_adjoint(device, packed=True)
        elif fuse_activation_adjoint:
            with torch.enable_grad():
                warm_relu_squared(device)
            warm_pinned_down_activation_adjoint(device)
        self.microbatch = 0
        self.expert_adjoints = None
        self.down_adjoints = 0
        self._stream_id = None
        self._cold_count = self._replay_count = self._release_count = 0
        self._cold_consumed_count = 0
        self._verify_router_replay = verify_router_replay
        self._router_replay_count = 0
        self._frames: dict[int, _Frame] = {}
        self._slot_layers: dict[int, int] = {}
        output_shape = (self.routed_rows, _HIDDEN)
        # With shared staging the last cold outputs can already be the first replay operands.
        stop = 0 if QAT_RELU2_GATE else layer_count - (slots if mixed else int(slots == 1))
        self._host_index = {
            layer: i
            for i, layer in enumerate(j for j in range(stop) if j not in self.reproject and j not in self._retained)
        }
        host_layers = len(self._host_index)
        if mixed:
            with torch.enable_grad():
                warm_relu_squared(device)
        self._host = tuple(
            torch.empty(output_shape, device="cpu", dtype=torch.bfloat16, pin_memory=True) for _ in range(host_layers)
        )
        self._cold = tuple(
            torch.empty(output_shape, device=device, dtype=torch.bfloat16)
            for _ in range(self.slots + len(self._retained))
        )
        self._replay = self._cold if share_staging else tuple(torch.empty_like(slot) for slot in self._cold)
        self._cold_consumed = tuple(torch.cuda.Event() for _ in self._cold) if share_staging else ()
        self._d2h, self._h2d = (torch.cuda.Stream(device=device) for _ in range(2))
        self._produced, self._on_host, self._on_device, self._released = (
            tuple(torch.cuda.Event() for _ in range(layer_count)) for _ in range(4)
        )
        # Event allocation is lazy. Initialize handles during model load.
        for events in (self._produced, self._on_host, self._on_device, self._released, self._cold_consumed):
            for event in events:
                event.record(torch.cuda.current_stream(device))

    def set_reprojection(self, layers: tuple[int, ...]) -> None:
        """Switch only between complete microbatches. The final output already lives in the shared slot."""
        if (
            self.mixed
            or self.slots != 1
            or not self.packed_dropout
            or self._replay is not self._cold
            or self._cold_count
            or self._frames
            or self._slot_layers
            or self._replay_count
            or self._release_count
            or self.transfer_probe is not None
            or tuple(sorted(set(layers))) != layers
            or any(type(i) is not int or i < 0 or i >= self.layer_count - 1 for i in layers)
        ):
            raise ValueError(
                "W2 reprojection requires a drained single-slot packed arena and unique host layer indices."
            )
        self.reproject = frozenset(layers)

    def cold_buffer(self, layer: int) -> torch.Tensor:
        if layer != self._cold_count or self._cold_count == self.layer_count:
            raise RuntimeError("Pinned routed down requires one complete in-order cold microbatch.")
        if self._cold_consumed and self._cold_consumed_count != layer:
            raise RuntimeError("Pinned routed down did not record the previous cold consumer.")
        stream = self._compute_stream()
        if self.transfer_probe is not None:
            self.transfer_probe.begin("w2", layer, stream)
        # Retire the previous transfer even when this layer uses its private buffer.
        if layer - self.slots in self._host_index and layer - self.slots not in self.reproject:
            stream.wait_event(self._on_host[layer - self.slots])
        if self.transfer_probe is not None:
            self.transfer_probe.ready(stream)
        return self._cold[self._retained.get(layer, layer % self.slots)]

    def publish(self, layer: int, output: torch.Tensor, frame: _Frame) -> None:
        if layer != self._cold_count or output is not self._cold[self._retained.get(layer, layer % self.slots)]:
            raise RuntimeError("Pinned routed down published a different cold output slot.")
        probe = self.transfer_probe
        if probe is not None:
            probe.publish(self._compute_stream())
        if layer in self._host_index and layer not in self.reproject:
            self._produced[layer].record(self._compute_stream())
            with torch.cuda.stream(self._d2h):
                self._d2h.wait_event(self._produced[layer])
                if probe is not None:
                    probe.transmit(self._d2h)
                self._host[self._host_index[layer]].copy_(output, non_blocking=True)
                if probe is not None:
                    probe.finish(self._d2h)
                self._on_host[layer].record(self._d2h)
        self._frames[layer] = frame
        self._cold_count += 1
        if self._cold_count == self.layer_count and not self._cold_consumed:
            for position in range(self.slots):
                self._prefetch(position)

    def cold_consumer_finished(self, layer: int) -> None:
        """Record the model stream after weighted unpermute has read the cold output."""
        if not self._cold_consumed:
            return
        if layer != self._cold_consumed_count or layer + 1 != self._cold_count:
            raise RuntimeError("Pinned routed down requires one cold consumer per published output.")
        if layer + self.slots >= self.layer_count:
            self._cold_consumed[layer % self.slots].record(self._compute_stream())
        self._cold_consumed_count += 1
        if self._cold_consumed_count == self.layer_count:
            for position in range(self.slots):
                self._prefetch(position)

    def take(self, layer: int, offsets: torch.Tensor, sorted_token: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        position = self._replay_count
        slot = position % self.slots
        if layer != self.layer_count - 1 - position or self._slot_layers.get(slot) != layer:
            raise RuntimeError("Pinned routed down attempted to replay an unprefetched or out-of-order layer.")
        if self._verify_router_replay and not self.microbatch and self._router_replay_count != position + 1:
            raise RuntimeError("Pinned routed down reached replay before its frozen router logits were consumed.")
        frame = self._frames.pop(layer)
        same_routes = (offsets == frame.offsets).all() & (sorted_token == frame.sorted_token).all()
        torch._assert_async(same_routes, "Pinned routed down checkpoint replay changed the expert rows.")
        stream = self._compute_stream()
        if layer in self._host_index and layer not in self.reproject:
            stream.wait_event(self._on_device[layer])
        self._replay_count += 1
        return self._replay[self._retained.get(layer, slot)].detach(), frame.hidden

    def record_router_replay(self, layer: int) -> None:
        """Associate a consumed frozen-logits slot with this arena's first routed backward."""
        if not self._verify_router_replay or self.microbatch:
            return
        position = self._router_replay_count
        if position != self._replay_count or layer != self.layer_count - 1 - position:
            raise RuntimeError("Frozen router logits replayed a duplicate or out-of-order arena layer.")
        self._router_replay_count += 1

    def note_down_adjoint(self, layer: int, microbatch: int, implicit: bool) -> None:
        """Check actual W2 completion after all three products, independently of staging release."""
        if self.expert_adjoints is None:
            if implicit:
                raise RuntimeError("Token-indexed W2 requires the checkpoint adjoint owner.")
            return
        expected = (microbatch + 1) * self.layer_count - layer
        if (
            implicit != IMPLICIT_W2
            or layer < 0
            or layer >= self.layer_count
            or self.down_adjoints + 1 != expected
            or self.expert_adjoints != expected
            or self.microbatch != microbatch + int(layer == 0)
        ):
            raise RuntimeError("Out-of-order or mismatched Lightning W2 input adjoint.")
        self.down_adjoints = expected
        if layer == 0:
            logger.info(
                "Lightning W2 %s completed %d layers at microbatch %d.",
                "implicit" if implicit else "materialized",
                self.layer_count,
                microbatch,
            )

    def _owned_slot(self, layer: int, microbatch: int) -> int:
        position = self._release_count
        slot = position % self.slots
        if (
            microbatch != self.microbatch
            or position >= self._replay_count
            or layer != self.layer_count - 1 - position
            or self._slot_layers.get(slot) != layer
        ):
            raise RuntimeError("Pinned routed down attempted to release a stale or unconsumed replay slot.")
        return slot

    def gradient_slot(self, layer: int, microbatch: int, output: torch.Tensor) -> torch.Tensor:
        """Lend only the live slot, for the router reduction and its same-stream consumer."""
        idx = self._owned_slot(layer, microbatch)
        self._compute_stream()
        buffer = self._replay[self._retained.get(layer, idx)]
        if not self.mixed or buffer.data_ptr() != output.data_ptr() or buffer.shape != output.shape:
            raise RuntimeError("Expected the live mixed W2 replay operand.")
        return buffer

    def release_after_router_adjoint(self, layer: int, microbatch: int) -> None:
        position = self._release_count
        slot = self._owned_slot(layer, microbatch)
        del self._slot_layers[slot]
        self._released[layer].record(self._compute_stream())
        self._release_count += 1
        if position + self.slots < self.layer_count:
            self._prefetch(position + self.slots)
        if self._release_count == self.layer_count:
            if self._frames or self._slot_layers or self._replay_count != self.layer_count:
                raise RuntimeError("Pinned routed down ended a microbatch with live replay state.")
            self._cold_count = self._cold_consumed_count = self._replay_count = self._release_count = 0
            if self.expert_adjoints is not None and self.expert_adjoints != (self.microbatch + 1) * self.layer_count:
                raise RuntimeError("Pinned routed down missed a Lightning expert checkpoint adjoint.")
            self.microbatch += 1
            if self.mixed:
                if self.rebuilt != self.microbatch * len(self.reproject):
                    raise RuntimeError("Unexpected W2 rebuild count.")
                logger.info(
                    "Mixed down placement update %d parked %d, rebuilt %d, resident %d.",
                    self.microbatch,
                    len(self._host),
                    len(self.reproject),
                    len(self._cold),
                )
            if self.microbatch == 1:
                logger.info(
                    "Nemotron pinned routed-down replay completed its first backward across %d expert layers.",
                    self.layer_count,
                )
                if self._verify_router_replay:
                    if self._router_replay_count != self.layer_count:
                        raise RuntimeError("The first pinned routed-down backward left frozen router slots unused.")
                    logger.info(
                        "Nemotron frozen router replay consumed all %d original FP32 logits slots in its first backward.",
                        self._router_replay_count,
                    )

    def _compute_stream(self) -> torch.cuda.Stream:
        stream = torch.cuda.current_stream(self.device)
        if self._stream_id is None:
            self._stream_id = stream.cuda_stream
        elif self._stream_id != stream.cuda_stream:
            raise RuntimeError("Pinned routed down requires one model execution stream.")
        return stream

    def _prefetch(self, position: int) -> None:
        layer = self.layer_count - 1 - position
        slot = position % self.slots
        if slot in self._slot_layers:
            raise RuntimeError("Pinned routed down attempted to overwrite a live replay slot.")
        if layer not in self._host_index or layer in self.reproject:
            # QAT leases scratch only. Other schedules either retained this row or reproject it on the model stream.
            self._slot_layers[slot] = layer
            return
        with torch.cuda.stream(self._h2d):
            self._h2d.wait_event(self._on_host[layer])
            if position < self.slots and self._cold_consumed:
                last_cold = self.layer_count - 1 - (self.layer_count - 1 - slot) % self.slots
                if last_cold != layer:
                    self._h2d.wait_event(self._on_host[last_cold])
                self._h2d.wait_event(self._cold_consumed[slot])
            elif position >= self.slots:
                self._h2d.wait_event(self._released[layer + self.slots])
            # The in-place copy advances the shared version only after the router adjoint reads the old view.
            self._replay[slot].copy_(self._host[self._host_index[layer]], non_blocking=True)
            self._on_device[layer].record(self._h2d)
        self._slot_layers[slot] = layer


class _PinnedRoutedDownProjection(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, frozen, a, b, offsets, sorted_token, arena, layer, replay, gates=None, edge=None):
        preactivation = x if arena.fuse_activation_adjoint else None
        hidden = None
        if arena.packed_dropout and not replay and COLD_DOWN_A:
            x, hidden, mask = packed_routed_dropout(x, None, reuse_clean=False, replay=False, projection=(a, offsets))
        elif arena.packed_dropout:
            # The wide cache already activated the cold input. Only replay has the raw W1 values.
            x, dropped, mask = packed_routed_dropout(x, None, reuse_clean=False, replay=replay)
        elif arena.dropout is not None:
            with torch.autocast("cuda", enabled=False):
                x, dropped, mask = arena.dropout(x, replay=replay)
        else:
            if preactivation is not None:
                with torch.autocast("cuda", enabled=False):
                    x = relu_squared(preactivation)
            dropped, mask = torch.ops.aten.native_dropout.default(x, _DROPOUT, True)
        if replay:
            output, hidden = arena.take(layer, offsets, sorted_token)
            if layer in arena.reproject:
                # Same BF16 activation as the cold W1 pack, with its original rank-32 W2 latent and dropout mask.
                with torch.autocast("cuda", enabled=False):
                    active = relu_squared(preactivation)
                    nemotron_grouped_lora(active, frozen, hidden, b, offsets, output=output)
                arena.rebuilt += 1
            ctx.arena, ctx.layer, ctx.microbatch = arena, layer, arena.microbatch
            ctx.implicit = gates is not None
            if ctx.implicit:
                if JOINED_ROWS & 2:
                    ctx.joined_rows = current_rows(True)
                if dropped is not None or preactivation is None or mask.dtype != torch.uint8:
                    raise RuntimeError("Expected direct down A with packed bits and raw W1.")
                ctx.save_for_backward(frozen, a, b, offsets, hidden, mask, preactivation, sorted_token, gates, output)
                return edge
            ctx.save_for_backward(frozen, a, b, offsets, hidden, dropped, mask, preactivation)
        else:
            if hidden is None:
                hidden = F.grouped_mm(dropped, a, offs=offsets)
            output = arena.cold_buffer(layer)
            nemotron_grouped_lora(x, frozen, hidden, b, offsets, output=output)
            arena.publish(layer, output, _Frame(hidden, offsets, sorted_token))
        return output

    @staticmethod
    @once_differentiable
    def backward(ctx, gradient, scaled_gradient=None):
        if ctx.implicit:
            frozen, a, b, offsets, hidden, mask, raw, tokens, gates, output = ctx.saved_tensors
            grad = gradient.contiguous()
            if grad.shape != (tokens.numel() // NEMOTRON_LIGHTNING_TOP_K, _HIDDEN) or grad.data_ptr() % 16:
                raise RuntimeError("Implicit W2 requires aligned Lightning token gradients.")
            # The adapter paths always use the original token gradient. With the homogeneous
            # adjoint the leased buffer supplies dimensions and a stream-ownership check only.
            slot = ctx.arena.gradient_slot(ctx.layer, ctx.microbatch, output)
            dw = torch.empty_like(gates) if QAT_FP8 else routed_gate_gradient(grad, slot, tokens, gates, replace=True)
            dh, db = implicit_down_b(grad, b, hidden, offsets, tokens, gates)
            da = direct_a_gradient(raw, None, mask, dh, offsets)
            with backward_rows(ctx, True):
                dx = implicit_down_input(
                    grad,
                    frozen,
                    dh,
                    a,
                    mask,
                    raw,
                    offsets,
                    tokens,
                    gates,
                    slot=slot,
                    prepared=True,
                    gate_grad=dw if QAT_FP8 else None,
                )
            ctx.arena.release_after_router_adjoint(ctx.layer, ctx.microbatch)
            ctx.arena.note_down_adjoint(ctx.layer, ctx.microbatch, True)
            if ctx.microbatch == 0 and ctx.layer == 0:
                if QAT_RELU2_GATE:
                    logger.info("Nemotron reduced the gate from the ReLU-squared adjoint for %d rows.", tokens.numel())
                else:
                    logger.info(
                        "Nemotron staged the W2 gradient inside the router reduction for %d rows.", tokens.numel()
                    )
                logger.info("Nemotron consumed token gradients in the routed W2 backward.")
            return dx, None, da, db, None, None, None, None, None, dw, None
        # Weighted unpermute has unpacked this output and queued its gradient reads on the model stream.
        ctx.arena.release_after_router_adjoint(ctx.layer, ctx.microbatch)
        frozen, a, b, offsets, hidden, dropped, mask, preactivation = ctx.saved_tensors
        need_x, _, need_a, need_b = ctx.needs_input_grad[:4]
        dx, da, db = routed_lora_gradients(
            frozen,
            a,
            b,
            offsets,
            None,
            hidden,
            dropped,
            mask,
            gradient,
            _SCALE,
            1.0 / (1.0 - _DROPOUT),
            need_x=need_x,
            need_a=need_a,
            need_b=need_b,
            scaled_gradient=scaled_gradient,
            preactivation=preactivation,
        )
        ctx.arena.note_down_adjoint(ctx.layer, ctx.microbatch, False)
        if preactivation is not None and need_x and ctx.microbatch == 0 and ctx.layer == 0:
            logger.info(
                "Nemotron fused the pinned routed-down activation adjoint across %d expert layers.",
                ctx.arena.layer_count,
            )
        return dx, None, da, db, None, None, None, None, None


class _PinnedRoutedDownWithScaledGradient(_PinnedRoutedDownProjection):
    @staticmethod
    def forward(ctx, *args):
        output = _PinnedRoutedDownProjection.forward(ctx, *args)
        ctx.set_materialize_grads(False)
        return output, output.view_as(output)


class DeferredDown(NamedTuple):
    """Bind the sorted gates at the checkpoint edge after the native expert sort."""

    operands: tuple

    def join(self, weights, indices, edge):
        x, _, _, _, _, tokens, arena, _, _ = self.operands
        if (
            tokens is not indices
            or arena.expert_adjoints is None
            or weights.shape != tokens.shape
            or not weights.requires_grad
            or edge.shape != (tokens.numel() // NEMOTRON_LIGHTNING_TOP_K, _HIDDEN)
            or edge.requires_grad
            or any(
                t.device != x.device or t.dtype != torch.bfloat16 or not t.is_contiguous() or t.data_ptr() % 16
                for t in (weights, edge)
            )
        ):
            raise ValueError("Expected the original replay indices, BF16 gates and detached token edge.")
        return _PinnedRoutedDownProjection.apply(*self.operands, weights, edge)


def pinned_routed_down_projection(
    x: torch.Tensor,
    frozen: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    offsets: torch.Tensor,
    sorted_token: torch.Tensor,
    arena: PinnedRoutedDownArena,
    layer: int,
    *,
    replay: bool,
    dual_gradient: bool = False,
) -> torch.Tensor | RoutedDownGradientEdges | DeferredDown:
    """Restore the down output and regenerate native dropout. An opted-in arena takes raw preactivation."""
    if dual_gradient and arena.input_shape != _FUSED_REPLAY_SHAPE:
        raise RuntimeError("Pinned routed-down dual gradients require 8,192 tokens in one sequence.")
    if (
        x.shape != (arena.routed_rows, _INTERMEDIATE)
        or frozen.shape != NEMOTRON_LIGHTNING_DOWN_SHAPE
        or frozen.requires_grad
        or a.shape != (_EXPERTS, _INTERMEDIATE, _RANK)
        or b.shape != (_EXPERTS, _RANK, _HIDDEN)
        or any(
            t.device != arena.device
            or t.dtype != (BANK_DTYPE if t is frozen else torch.bfloat16)
            or not bank_contiguous(t)
            for t in (x, frozen, a, b)
        )
        or offsets.shape != (_EXPERTS,)
        or offsets.dtype != torch.int32
        or sorted_token.shape != (arena.routed_rows,)
        or sorted_token.dtype != torch.int64
        or any(t.device != arena.device or not t.is_contiguous() for t in (offsets, sorted_token))
        or torch.is_grad_enabled() != replay
        or (replay and not (x.requires_grad and a.requires_grad and b.requires_grad))
        or torch.cuda.is_current_stream_capturing()
    ):
        raise RuntimeError(
            "Pinned routed down requires the configured single-stream, reentrant Lightning BF16 rank-32 layout."
        )
    if IMPLICIT_W2 and replay:
        if (
            dual_gradient
            or not arena.packed_dropout
            or not arena.fuse_activation_adjoint
            or arena.device not in _implicit_devices
            or arena.expert_adjoints is None
            or any(t.data_ptr() % 16 for t in (x, frozen, a, b, offsets, sorted_token))
        ):
            raise RuntimeError("Missing warm packed W2 checkpoint or aligned operands.")
        return DeferredDown((x, frozen, a, b, offsets, sorted_token, arena, layer, replay))
    projection = _PinnedRoutedDownWithScaledGradient if dual_gradient else _PinnedRoutedDownProjection
    output = projection.apply(x, frozen, a, b, offsets, sorted_token, arena, layer, replay)
    return RoutedDownGradientEdges(*output) if dual_gradient else output
