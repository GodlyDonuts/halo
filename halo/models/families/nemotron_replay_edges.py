"""Avoid materializing unused Lightning mixer projections during reentrant backward."""

import logging
from functools import wraps

import torch
from peft.tuners.lora.layer import Linear
from torch import nn

from halo.env import env_flag, env_non_negative_int
from halo.kernels.lowp.mamba_fp8 import DENSE_DTYPE, enabled_attention_product
from halo.kernels.mamba_lora_residual import (
    ATTENTION_MASK,
    AttentionLoraInputAdjoint,
    MambaLoraInputAdjoint,
    MambaLoraResidual,
    is_mamba_lora_input_adjoint_warm,
)
from halo.models.families.nemotron_attention_replay import LightningAttentionReplay
from halo.models.families.nemotron_live_scan import install_live_scans
from halo.models.families.nemotron_mamba_lora import _AttentionVariant, _RankVariant
from halo.models.families.nemotron_projection_replay import (
    INPUT_COLUMNS,
    PROJECTION_SHAPES,
    ProjectionReplay,
    projection_roster,
)
from halo.models.gradient_checkpointing import active_recompute_scope, in_backward_pass

logger = logging.getLogger(__name__)
_IN = 4096
_OUT = 2688


class _FrozenEdge(torch.autograd.Function):
    @staticmethod
    def forward(ctx, flat, frozen):
        ctx.save_for_backward(frozen)
        return flat[:, :_OUT]

    @staticmethod
    def backward(ctx, grad):
        (frozen,) = ctx.saved_tensors
        return torch.mm(grad, frozen), None


class _TerminalEdge(MambaLoraResidual):
    @staticmethod
    def forward(ctx, base, hidden, adapter):
        # Only CheckpointFunction.backward sees this view. The residual add is
        # linear and its backward reads neither input nor the sum.
        ctx.save_for_backward(hidden, adapter)
        return base


class _AttentionEdge(_TerminalEdge):
    @staticmethod
    def forward(ctx, base, hidden, adapter):
        ctx.attention = True
        return _TerminalEdge.forward(ctx, base, hidden, adapter)


def _observed(module):
    return module._forward_hooks or module._forward_pre_hooks or module._backward_hooks or module._backward_pre_hooks


def _weights(layer, mamba, width=_IN, columns=_OUT):
    if (
        type(layer) is not Linear
        or not layer.training
        or layer.disable_adapters
        or layer.merged
        or len(layer.active_adapters) != 1
        or _observed(layer)
    ):
        raise RuntimeError("Expected an unobserved Lightning output projection with one enabled adapter.")
    key = layer.active_adapters[0]
    dropout = layer.lora_dropout[key]
    base, a, b = layer.base_layer, layer.lora_A[key], layer.lora_B[key]
    if (
        layer.scaling[key] != 2.0
        or type(dropout) is not nn.Dropout
        or dropout.p != 0.05
        or not dropout.training
        or dropout.inplace
        or _observed(dropout)
        or (
            type(layer.lora_variant.get(key)) is not _RankVariant
            if mamba
            else (
                type(layer.lora_variant.get(key)) is not _AttentionVariant
                if ATTENTION_MASK
                else bool(layer.lora_variant)
            )
        )
        or any(
            type(p) is not nn.Linear
            or p.bias is not None
            or _observed(p)
            or p.weight.shape != size
            or p.weight.requires_grad != trainable
            or p.weight.dtype
            != (DENSE_DTYPE if not trainable and (mamba or enabled_attention_product(size)) else torch.bfloat16)
            or type(p.weight) is not nn.Parameter
            or not p.weight.is_contiguous()
            or p.weight.device != base.weight.device
            for p, size, trainable in (
                (base, (columns, width), False),
                (a, (32, width), True),
                (b, (columns, 32), True),
            )
        )
    ):
        raise RuntimeError("Dense replay requires the warmed frozen and BF16 rank-32 path.")
    return base.weight, a.weight, b.weight


def _bind(block, shape, record, attention):
    mamba = block.block_type == "linear_attention"
    name = "out_proj" if mamba else "o_proj"
    mixer = block.mixer
    layer = getattr(mixer, name)
    if type(layer) is not Linear:
        raise RuntimeError("Dense replay requires a PEFT Linear instance.")
    original = layer.forward
    binding = block._gradient_checkpointing_func
    if (
        type(block).__name__ != "NemotronHBlock"
        or type(mixer).__name__ != ("NemotronHMamba2Mixer" if mamba else "NemotronHAttention")
        or not getattr(binding, "_ep_scoped", False)
        or getattr(binding, "_halo_prepare_replay", False) is not None
        or "forward" in vars(layer)
        or not is_mamba_lora_input_adjoint_warm(layer.base_layer.weight.device, _IN)
    ):
        raise RuntimeError("Dense replay requires native scoped Lightning mixers and a warmed input adjoint.")

    pending = None

    def prepare(function):
        def run(*args, **kwargs):
            nonlocal pending
            scope = active_recompute_scope()
            if scope is None or pending is not None or binding._halo_prepare_replay is not prepare:
                raise RuntimeError("Dense replay lost its unique checkpoint invocation.")
            pending = scope
            try:
                if attention is not None and not mamba:
                    result = attention.run(block, scope, function, args, kwargs)
                else:
                    result = function(*args, **kwargs)
                if pending is not None:
                    raise RuntimeError("Missing terminal projection in a Lightning checkpoint.")
                return result
            finally:
                pending = None

        return run

    @wraps(original)
    def output(x, *args, **kwargs):
        nonlocal pending
        scope = active_recompute_scope()
        if scope is None or not scope.grad_enabled:
            return original(x, *args, **kwargs)
        if pending is not scope:
            raise RuntimeError("Dense output reached the wrong checkpoint invocation.")
        pending = None
        if not scope.is_recompute:
            result = original(x, *args, **kwargs)
        hooks = nn.modules.module
        if (
            not scope.reentrant_with_rng
            or scope.is_recompute != torch.is_grad_enabled()
            or scope.is_recompute != in_backward_pass()
            or args
            or kwargs
            or x.shape != (*shape, _IN)
            or x.dtype != torch.bfloat16
            or not x.is_contiguous()
            or x.device != layer.base_layer.weight.device
            or torch.is_autocast_enabled("cuda")
            or torch.is_inference_mode_enabled()
            or torch.compiler.is_compiling()
            or not block.training
            or not block.gradient_checkpointing
            or not mixer.training
            or block._gradient_checkpointing_func is not binding
            or block.mixer is not mixer
            or getattr(mixer, name) is not layer
            or _observed(block)
            or _observed(mixer)
            or hooks._global_forward_hooks
            or hooks._global_forward_pre_hooks
            or hooks._global_backward_hooks
            or hooks._global_backward_pre_hooks
        ):
            raise RuntimeError("Unexpected observer, input or checkpoint owner on a Lightning mixer output.")
        frozen, a, b = _weights(layer, mamba)
        slot = scope.slot(layer, "terminal_projection")
        frame = tuple((id(t), t._version) for t in (frozen, a, b))
        record(block.layer_idx, scope.is_recompute)
        if not scope.is_recompute:
            slot["frame"] = frame
            return result
        if slot.pop("frame", None) != frame or not x.requires_grad:
            raise RuntimeError("Dense replay saw stale weights or a detached input.")
        flat = x.view(-1, _IN)
        # The view supplies only shape and strides. Neither adjoint saves it.
        if mamba:
            base, latent = MambaLoraInputAdjoint.apply(flat.detach()[:, :_OUT], flat, frozen, a)
        else:
            if ATTENTION_MASK:
                base, latent = AttentionLoraInputAdjoint.apply(flat.detach()[:, :_OUT], flat, frozen, a)
                return _AttentionEdge.apply(base, latent, b).view(*shape, _OUT)
            # Vanilla PEFT uses the original 3D dropout and its autograd edge.
            key = layer.active_adapters[0]
            base = _FrozenEdge.apply(flat, frozen)
            latent = layer.lora_A[key](layer.lora_dropout[key](x)).view(-1, 32)
        return _TerminalEdge.apply(base, latent, b).view(*shape, _OUT)

    return layer, output, binding, prepare


def _bind_input(block, shape, tape, index):
    mixer = block.mixer
    linear = mixer.in_proj
    binding = block._gradient_checkpointing_func
    if (
        type(linear) is not Linear
        or "forward" in vars(linear)
        or not is_mamba_lora_input_adjoint_warm(tape.device, _OUT)
        or not env_flag("HALO_NEMOTRON_MAMBA_LORA_INPUT_ADJOINT")
    ):
        raise RuntimeError("Expected the warmed rank-32 Mamba input adjoint.")
    original = linear.forward

    @wraps(original)
    def input_projection(x, *args, **kwargs):
        scope = active_recompute_scope()
        if scope is None or not scope.grad_enabled:
            return original(x, *args, **kwargs)
        if (
            not scope.reentrant_with_rng
            or scope.is_recompute != torch.is_grad_enabled()
            or scope.is_recompute != in_backward_pass()
            or args
            or kwargs
            or x.shape != (*shape, _OUT)
            or x.dtype != torch.bfloat16
            or not x.is_contiguous()
            or x.device != tape.device
            or torch.is_autocast_enabled("cuda")
            or torch.is_inference_mode_enabled()
            or torch.compiler.is_compiling()
            or not block.training
            or not block.gradient_checkpointing
            or not mixer.training
            or block._gradient_checkpointing_func is not binding
            or block.mixer is not mixer
            or mixer.in_proj is not linear
            or tape.layers[index] != block.layer_idx
            or _observed(block)
            or _observed(mixer)
            or nn.modules.module._global_forward_hooks
            or nn.modules.module._global_forward_pre_hooks
            or nn.modules.module._global_backward_hooks
            or nn.modules.module._global_backward_pre_hooks
        ):
            raise RuntimeError("Unexpected Lightning Mamba input projection owner or layout.")
        frozen, a, b = _weights(linear, True, _OUT, INPUT_COLUMNS)
        frame = (tape.step, index, tuple((id(t), t._version) for t in (frozen, a, b)))
        slot = scope.slot(linear, "mamba_projection")
        if not scope.is_recompute:
            tape.begin(index)
            result = original(x)
            tape.publish(index, result)
            slot["frame"] = frame
            return result
        if not x.requires_grad or slot.pop("frame", None) != frame:
            raise RuntimeError("Stale adapter or detached input at Mamba projection replay.")
        saved = tape.take(index)
        # Recreate dropout, latent and both autograd edges. Only the BF16 primal comes from the tape.
        base, latent = MambaLoraInputAdjoint.apply(saved.view(-1, INPUT_COLUMNS), x.view(-1, _OUT), frozen, a)
        return _TerminalEdge.apply(base, latent, b).view_as(saved)

    return linear, input_projection


def install_dense_adjoints(decoder, shape):
    dense = tuple(b for b in decoder if b.block_type in ("linear_attention", "full_attention"))
    order = tuple(b.layer_idx for b in dense)
    if (
        len(decoder) != 52
        or len(dense) != 29
        or sum(b.block_type == "full_attention" for b in dense) != 6
        or any(decoder[i] is not block for i, block in zip(order, dense, strict=True))
    ):
        raise RuntimeError("Expected all 23 Mamba and six attention output projections.")
    resident = env_flag("HALO_NEMOTRON_RESIDENT_MAMBA")
    live_scan = env_flag("HALO_NEMOTRON_QAT_LIVE_SCAN")
    if live_scan and not (
        resident and env_flag("HALO_NEMOTRON_QAT_COMPACT_SCAN") and env_flag("HALO_NEMOTRON_QAT_FP8")
    ):
        raise ValueError("Live Lightning scans require resident QAT with compact scan history.")
    if resident:
        if shape not in PROJECTION_SHAPES and shape != (1, 4096):
            raise ValueError("Unsupported resident Mamba layout.")
        active = tuple(b for b in dense if b.gradient_checkpointing)
        retained = tuple(i for i, block in enumerate(decoder) if not block.gradient_checkpointing)
        short = shape in ((1, 4096), (1, 8192))
        long = shape[0] * shape[1] == 32768
        if (
            any(not block.gradient_checkpointing for block in decoder if block.block_type == "moe")
            or (short and active)
            or (long and retained)
            or (not short and not long and not 1 <= len(active) <= 23)
            or env_flag("HALO_NEMOTRON_ATTENTION_REPLAY") != long
        ):
            raise RuntimeError("Incompatible Lightning resident Mamba checkpoint schedule.")
        logger.info(
            "Lightning resident Mamba at %d x %d tokens kept decoder layers %s.",
            *shape,
            list(retained),
        )
        if live_scan:
            install_live_scans(decoder, shape)
        if short:
            return
    partial = shape == (1, 8192) or (resident and shape[0] * shape[1] != 32768)
    if partial:
        # Only terminal products inside a true reentrant checkpoint can be skipped.
        # The six retained attention layers and the retained Mamba tail stay eager.
        dense = tuple(b for b in dense if b.gradient_checkpointing)
        mixers = tuple(b for b in decoder if b.block_type == "linear_attention")
        if (
            (not resident and len(dense) not in (18, 19, 20))
            or len(dense) > len(mixers)
            or any(b is not mixers[i] for i, b in enumerate(dense))
        ):
            raise RuntimeError("Partial dense replay requires a checkpointed Mamba prefix and a retained tail.")
        order = tuple(b.layer_idx for b in dense)
    cycle = tuple((i, False) for i in order) + tuple((i, True) for i in reversed(order))
    calls = 0

    def record(index, replay):
        nonlocal calls
        if cycle[calls % len(cycle)] != (index, replay):
            raise RuntimeError("Dense replay lost a Lightning projection or changed checkpoint order.")
        calls += 1
        if partial:
            if calls % len(cycle) == 0:
                logger.info("Replayed %d Lightning Mamba outputs at update %d.", len(order), calls // len(cycle))
        elif calls == len(cycle):
            logger.info("Replayed all 29 Lightning mixer outputs through their BF16-output adjoints.")

    attention = None
    if env_flag("HALO_NEMOTRON_ATTENTION_REPLAY"):
        if shape not in ((1, 16384), (2, 16384), (1, 32768)):
            raise ValueError("Attention replay requires the Lightning long-context decoder.")
        host = shape[0] * shape[1] == 32768
        if any(
            (getattr(b._gradient_checkpointing_func, "_halo_checkpoint_input_offload", None) is not None) != host
            for b in decoder
        ):
            raise RuntimeError("Unexpected checkpoint storage for long Lightning attention.")
        attention = LightningAttentionReplay(decoder, shape)
    cap = env_non_negative_int("HALO_NEMOTRON_QAT_SCAN_MIB", 0)
    spill = env_flag("HALO_NEMOTRON_QAT_SCAN_SPILL")
    if spill and not (
        resident and not live_scan and shape in ((1, 32768), (2, 16384)) and cap and attention is not None
    ):
        raise ValueError("Scan packet exchange requires full 32K checkpoint and attention replay.")
    if cap:
        # Three 4096-channel planes and the 1024-channel B and C bases.
        per_layer = shape[0] * shape[1] * (3 * 4096 + 2 * 1024) * 2
        layers = [b for b in dense if b.block_type == "linear_attention"]
        count = min(len(layers), cap * 1024**2 // per_layer)
        if (
            not count
            or not resident
            or not env_flag("HALO_NEMOTRON_QAT_SCAN_INPUTS")
            or any(not block.gradient_checkpointing or hasattr(block.mixer, "_keep_scan_packet") for block in layers)
        ):
            raise ValueError("Scan retention requires a complete, checkpointed Lightning mixer within budget.")
        for block in layers[-count:]:
            block.mixer._keep_scan_packet = True
        logger.info("Lightning held %d compact Mamba packets totaling %d bytes.", count, count * per_layer)
    bindings = tuple(_bind(block, shape, record, attention) for block in dense)
    if len({id(binding) for _, _, binding, _ in bindings}) != len(dense):
        raise RuntimeError("Dense adjoints require distinct checkpoint scopes.")
    if shape in PROJECTION_SHAPES:
        mixers = tuple(b for b in dense if b.block_type == "linear_attention")
        if len(mixers) != (len(order) if partial else 23):
            raise RuntimeError("Expected all 23 Lightning Mamba blocks.")
        # On short packed batches PCIe copies contend with both expert streams.
        # Leave the other projections on the original RNG-preserving reentrant path.
        if not resident:
            mixers = tuple(mixers[i] for i in projection_roster(shape))
        tape = ProjectionReplay(
            tuple(b.layer_idx for b in mixers),
            shape,
            mixers[0].mixer.in_proj.base_layer.weight.device,
            resident=resident,
            spill=spill,
        )
        inputs = tuple(_bind_input(b, shape, tape, i) for i, b in enumerate(mixers))
        if len({id(linear) for linear, _ in inputs}) != len(mixers):
            raise RuntimeError("Expected distinct Lightning Mamba projection instances.")
        for linear, project in inputs:
            linear.forward = project
    for linear, output, binding, prepare in bindings:
        linear.forward = output
        binding._halo_prepare_replay = prepare
