"""Reuse a compact Lightning scan's two outputs and chunk history in a checkpoint.

The original BF16 diagonal, off-diagonal and carried state and both packed
bases are the only retained data. Backward uses the ordinary scan kernels
with the recomputed convolution and step inputs. The recurrent graph and all
three VJPs are rebuilt on replay.
"""

from dataclasses import dataclass

import torch

from halo.kernels.mamba_fused_diagonal import _JoinedDiagonal
from halo.kernels.mamba_input_scaling import _MambaScalingWithStateRelay
from halo.kernels.mamba_stream import _StreamState


class _SavedScaling(_MambaScalingWithStateRelay):
    @staticmethod
    def forward(ctx, hidden, dt, decay, scale, b, c, packet):
        ctx.set_materialize_grads(False)
        ctx.save_for_backward(hidden, dt, decay, scale, None, packet.basis_b)
        # The two input gradients and the state product feed the original
        # joint adjoint. B and C gradients travel via the joined diagonal.
        return (
            hidden.new_empty(()).expand_as(hidden),
            hidden.new_empty(()).expand_as(hidden),
            hidden.new_empty(()).expand(packet.history.size(0), 512, 128),
            None,
            None,
        )


class _SavedDiagonal(_JoinedDiagonal):
    @staticmethod
    def forward(ctx, b, c, prefix, values, pb, pc, hidden, dt, output):
        ctx.set_materialize_grads(False)
        ctx.prefix = True
        ctx.save_for_backward(pb.transpose(2, 3), pc.transpose(2, 3), prefix, hidden.unflatten(1, (-1, 128)), dt)
        return output, prefix.new_empty(()).expand_as(b), prefix.new_empty(()).expand_as(c)


class _SavedState(_StreamState):
    @staticmethod
    def forward(ctx, b, c, edge, decay, pc, history, hidden, dt, rate, off, compact):
        ctx.set_materialize_grads(False)
        ctx.save_for_backward(None, None, pc.flatten(0, 2), decay, None, history, hidden, dt, rate)
        return off, off.new_empty(()).expand_as(off)


@dataclass(frozen=True)
class ScanPacket:
    diagonal: torch.Tensor
    off: torch.Tensor
    history: torch.Tensor
    basis_b: torch.Tensor
    basis_c: torch.Tensor

    def _tensors(self):
        return self.diagonal, self.off, self.history, self.basis_b, self.basis_c

    def store(self, slot):
        batch, chunks = self.diagonal.shape[:2]
        basis = (batch, chunks, 8, 128, 128)
        shapes = (
            (batch, chunks, 128, 64, 64),
            (batch, chunks, 8, 128, 8, 64),
            (batch * chunks * 8, 128, 512),
            basis,
            basis,
        )
        raw = (self.diagonal, self.off.transpose(2, 3), self.history, self.basis_b, self.basis_c)
        if (
            slot
            or torch.is_grad_enabled()
            or any(
                x.shape != shape
                or x.dtype != torch.bfloat16
                or x.device != self.diagonal.device
                or x.requires_grad
                or not x.is_contiguous()
                or x.untyped_storage().nbytes() != x.nbytes
                for x, shape in zip(raw, shapes, strict=True)
            )
        ):
            raise RuntimeError("Invalid first-pass compact Lightning scan.")
        slot["packet"] = self
        slot["versions"] = tuple(t._version for t in self._tensors())

    @staticmethod
    def replay(slot, hidden, dt, decay, scale, prefix, basis, inputs):
        packet = slot.pop("packet", None)
        if (
            not isinstance(packet, ScanPacket)
            or not torch.is_grad_enabled()
            or packet.diagonal.shape != hidden.unflatten(1, (-1, 128)).shape
            or packet.diagonal.device != hidden.device
            or inputs is None
            or basis is None
            or slot.pop("versions", None) != tuple(t._version for t in packet._tensors())
            or slot
        ):
            raise RuntimeError("Missing, stale or modified compact Lightning scan.")
        b, c = basis
        x, residual, state, _, _ = _SavedScaling.apply(hidden, dt, decay, scale.detach(), b, c, packet)
        diagonal, db, dc = _SavedDiagonal.apply(
            b, c, prefix, x.unflatten(1, (-1, 128)), packet.basis_b, packet.basis_c, *inputs[:2], packet.diagonal
        )
        off, grad = _SavedState.apply(
            db, dc, state, prefix[..., -1], packet.basis_c, packet.history, *inputs, packet.off, True
        )
        return diagonal, off, residual, grad
