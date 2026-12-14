"""Reuse original FlashAttention results inside a Lightning decoder checkpoint."""

import logging

import torch
from torch.utils._python_dispatch import TorchDispatchMode

from halo.models.families.nemotron_attention_transport import AttentionOutputTransport

logger = logging.getLogger(__name__)
_LAYERS = (5, 12, 19, 26, 33, 42)


def _signature(args, kwargs, shape):
    # The pinned FA3 custom op has 24 positional operands followed by causal=True.
    # Reject non-default window, split, cache, FP8, masking and rotary arguments.
    if (
        kwargs
        or len(args) != 25
        or args[24] is not True
        or args[23] != 128**-0.5
        or any(args[i] is not None for i in (3, 4, 5, 6, 9, 10, 11, *range(14, 23)))
    ):
        raise RuntimeError("Expected a causal Lightning FA3 call with default options.")
    batch, length = shape
    q, k, v = args[:3]
    if q.ndim == 3:
        prefix = (batch * length,)
        offsets = args[7:9]
        if args[12:14] != (length, length) or any(
            not isinstance(t, torch.Tensor)
            or t.shape != (batch + 1,)
            or t.device != q.device
            or t.dtype != torch.int32
            or not t.is_contiguous()
            for t in offsets
        ):
            raise RuntimeError("Unexpected Lightning FA3 row boundaries.")
    elif q.ndim == 4 and all(args[i] is None for i in (7, 8, 12, 13)):
        prefix = shape
        offsets = ()
    else:
        raise RuntimeError("Unexpected Lightning FA3 layout.")
    if any(
        t.device != q.device or t.dtype != torch.bfloat16 or t.shape != (*prefix, heads, 128) or not t.is_contiguous()
        for t, heads in zip((q, k, v), (32, 2, 2), strict=True)
    ):
        raise RuntimeError("Expected full aligned BF16 Lightning attention rows.")
    return (q.device, prefix, tuple(x.stride() for x in (q, k, v))), offsets


class _AttentionCall(TorchDispatchMode):
    """Intercept exactly the custom forward op. The native FA3 autograd wrapper owns backward."""

    def __init__(self, tape, layer, scope):
        super().__init__()
        self.tape = tape
        self.layer = layer
        self.scope = scope
        self.used = False

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        if func is not self.tape.forward_op:
            return func(*args, **(kwargs or {}))
        if self.used:
            raise RuntimeError("Multiple FA3 calls in one Lightning decoder block.")
        self.used = True
        tape = self.tape
        signature, offsets = _signature(args, kwargs, tape.shape)
        q = args[0]
        index = self.layer.layer_idx
        slot = self.scope.slot(self.layer, "native_attention_pair")
        transport = tape.transport
        if self.scope.is_recompute:
            if slot.pop("signature") != signature:
                raise RuntimeError("The FA3 input layout changed during replay.")
            for before, after in zip(slot.pop("offsets"), offsets, strict=True):
                torch._assert_async((before == after).all(), "FA3 row boundaries changed during replay.")
            saved = slot.pop("payload")
            if tuple(t._version for t in saved) != slot.pop("versions"):
                raise RuntimeError("A stored Lightning FA3 tensor was modified.")
            if transport is not None:
                saved = (transport.restore(index).view(q.shape), *saved)
            return saved

        if transport is not None:
            transport.before_cold(index)
        result = func(*args, **(kwargs or {}))
        out, lse, partial, partial_lse = result
        batch, length = tape.shape
        expected_lse = (32, batch * length) if offsets else (batch, 32, length)
        if (
            out.shape != q.shape
            or out.dtype != q.dtype
            or not out.is_contiguous()
            or lse.shape != expected_lse
            or lse.dtype != torch.float32
            or partial.numel()
            or partial_lse.numel()
            or any(t.device != q.device or t.untyped_storage().nbytes() != t.nbytes for t in result)
        ):
            raise RuntimeError("Unexpected Lightning FA3 output or split attention.")
        # Keep the exact dispatcher objects. Detaching below the autograd keys
        # can produce aliases with an independent version counter.
        self.cold = tuple((t, t._version) for t in result)
        saved = tuple(result)
        if transport is not None:
            transport.publish(index, saved[0].view(-1, 32, 128))
            saved = saved[1:]
        slot.update(
            signature=signature,
            offsets=tuple(t.clone() for t in offsets),
            payload=saved,
            versions=tuple(t._version for t in saved),
        )
        return result


class LightningAttentionReplay:
    def __init__(self, blocks, shape):
        self.shape = shape
        self.calls = 0
        self.forward_op = torch.ops.flash_attn_3._flash_attn_forward.default
        self.transport = None
        if tuple(b.layer_idx for b in blocks if b.block_type == "full_attention") != _LAYERS:
            raise RuntimeError("Missing Lightning attention checkpoint.")
        batch, length = shape
        owners = {getattr(b._gradient_checkpointing_func, "_halo_checkpoint_input_offload", None) for b in blocks}
        if len(owners) != 1:
            raise RuntimeError("All Lightning checkpoints must share one storage policy.")
        owner = owners.pop()
        if owner is not None:
            self.transport = AttentionOutputTransport(owner, _LAYERS, batch * length)
            release = owner.release

            def drain(ticket, gradients):
                release(ticket, gradients)
                if ticket[1] == 0:
                    update = owner.step
                    if self.calls != 12 * update:
                        raise RuntimeError("Missing attention replay before checkpoint release.")
                    row = self.transport.finish(update)
                    logger.info(
                        "Lightning FA3 drained update %d with %d bytes per direction.", update, row["d2h_bytes"]
                    )

            owner.release = drain

    def run(self, block, scope, function, args, kwargs):
        ordinal = self.calls % 12
        index = _LAYERS[ordinal if ordinal < 6 else 11 - ordinal]
        if (
            block.layer_idx != index
            or scope.is_recompute != (ordinal >= 6)
            or not scope.grad_enabled
            or not scope.reentrant_with_rng
            or block.config._attn_implementation != "flash_attention_3"
            or block.config.attention_dropout != 0
        ):
            raise RuntimeError("Unexpected Lightning attention replay sequence or model.")
        frame = scope.slot(block, "attention_weights")
        stamp = tuple((id(p), p._version) for p in block.mixer.parameters())
        if scope.is_recompute:
            if frame.pop("stamp") != stamp:
                raise RuntimeError("Attention weights changed during checkpoint replay.")
        else:
            frame["stamp"] = stamp
        call = _AttentionCall(self, block, scope)
        with call:
            output = function(*args, **kwargs)
        if not call.used:
            raise RuntimeError("Missing FlashAttention 3 dispatch.")
        if not scope.is_recompute and any(t._version != v for t, v in call.cold):
            raise RuntimeError("A cold Lightning FA3 tensor was modified.")
        self.calls += 1
        if ordinal == 11:
            logger.info("Lightning reused six FA3 outputs at update %d.", self.calls // 12)
        return output
