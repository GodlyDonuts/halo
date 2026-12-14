"""Build only the cotangent graph for a local Lightning expert checkpoint."""

import logging

import torch
from torch import nn
from torch.nn.functional import linear

from halo.distributed.expert_parallel.families.nemotron_expert_tape import ExpertTape, make_pool
from halo.kernels.lightning_expert_norm import EXPERT_NORM, expert_inputs, warm_expert_inputs
from halo.kernels.lowp.mamba_fp8 import shared_products
from halo.kernels.moe_permute import MoEWeightedUnpermute
from halo.kernels.nemotron_frozen_ffn import HIDDEN, _FrozenSharedExpert
from halo.kernels.routed_down_replay import DeferredDown
from halo.kernels.routed_gather_dropout import EXPERT_TAPE
from halo.models.gradient_checkpointing import active_recompute_scope, in_backward_pass

logger = logging.getLogger(__name__)


class _RoutedEdge(MoEWeightedUnpermute):
    """Keep W2 for the gate gradient. The incoming gradient never reads the reduced rows."""

    @staticmethod
    def forward(ctx, rows, weights, indices, shape_source):
        if not ctx.needs_input_grad[1] or rows.dtype != shape_source.dtype:
            raise RuntimeError("Expected a differentiable gate and BF16 routed output.")
        ctx.weight_grad = True
        ctx.save_for_backward(rows.contiguous(), weights.contiguous(), indices.contiguous())
        return shape_source


class _SharedEdge(_FrozenSharedExpert):
    @staticmethod
    def forward(ctx, value, up, down, report_backward):
        ctx.save_for_backward(linear(value, up), up, down)
        ctx.report_backward = report_backward
        return value


class _ResidualEdge(torch.autograd.Function):
    @staticmethod
    def forward(ctx, residual, routed, shared):
        return residual

    @staticmethod
    def backward(ctx, gradient):
        return gradient, gradient, gradient


def _backward_graph(block, residual, shared, tape=None):
    # These three views never escape CheckpointFunction.backward. Its incoming
    # gradient seeds all three edges, independently of their primal values.
    layer = block.mixer
    if EXPERT_NORM:
        if tape is None:
            raise RuntimeError("Fused expert RMSNorm requires a full Lightning checkpoint tape.")
        residual, *inputs = expert_inputs(tape.release_after(residual), block.norm)
    else:
        normalized = block.norm(residual.to(block.norm.weight.dtype))
        flat = normalized.view(-1, HIDDEN)
        if flat.dtype != residual.dtype or not flat.requires_grad:
            raise RuntimeError("Expected differentiable BF16 Lightning normalization.")
        if tape is not None:
            inputs = [tape.release_after(normalized)] * 3
    if tape is not None:
        routed, dense = tape.bind(layer, inputs, shared)
        return _ResidualEdge.apply(residual, routed.view_as(residual), dense.view_as(residual))
    ids, gates = layer._route_hidden_states(flat)
    rows, weights, indices, _ = layer._grouped_expert_rows(flat, ids.long(), gates.float(), flat.dtype, None)
    if isinstance(rows, DeferredDown):
        with torch.autocast("cuda", enabled=False):
            routed = rows.join(weights, indices, flat.detach())
    else:
        routed = _RoutedEdge.apply(rows, weights, indices, flat.detach())
    with torch.autocast("cuda", enabled=False):
        if (pair := getattr(layer, "_shared_products", None)) is not None:
            dense, _ = shared_products(normalized.view_as(flat), shared, pair, replay=True)
        else:
            dense = _SharedEdge.apply(normalized.view_as(flat), shared.up_proj.weight, shared.down_proj.weight, False)
    return _ResidualEdge.apply(residual, routed.view_as(residual), dense.view_as(residual))


def _guard(block, shared, hidden, shape):
    layer = block.mixer
    hooks = nn.modules.module
    if (
        not block.training
        or not block.gradient_checkpointing
        or not layer.training
        or layer.ep_size != 1
        or layer.expert_tp_size != 1
        or not layer.dispatcher._noop
        or type(layer.fc1_latent_proj) is not nn.Identity
        or type(layer.fc2_latent_proj) is not nn.Identity
        or layer._capture_routing
        or layer._forced_topk_indices is not None
        or type(shared).__name__ != "NemotronHMLP"
        or shared is not getattr(layer, layer._shared_expert_attr)
        or hidden.shape != (*shape, HIDDEN)
        or hidden.dtype != torch.bfloat16
        or not hidden.is_contiguous()
        or hidden.device != layer.down_proj.device
        or any(
            getattr(block.config, key, False)
            for key in ("output_hidden_states", "output_router_logits", "output_attentions")
        )
        or hooks._global_forward_hooks
        or hooks._global_forward_pre_hooks
        or hooks._global_backward_hooks
        or hooks._global_backward_pre_hooks
        or any(
            m._forward_hooks or m._forward_pre_hooks or m._backward_hooks or m._backward_pre_hooks
            for m in (
                block,
                layer,
                layer.fc1_latent_proj,
                layer.fc2_latent_proj,
                shared,
                shared.up_proj,
                shared.down_proj,
                shared.act_fn,
            )
        )
    ):
        raise RuntimeError("Expert adjoint requires the unobserved local Lightning checkpoint.")


def _bind(block, arena, pool=None):
    original = block._gradient_checkpointing_func
    layer = block.mixer
    shared = getattr(layer, layer._shared_expert_attr)
    if (
        not getattr(original, "_ep_scoped", False)
        or getattr(original, "_halo_prepare_replay", False) is not None
        or type(block).__name__ != "NemotronHBlock"
        or block.block_type != "moe"
    ):
        raise RuntimeError("Expert adjoint requires the scoped Lightning MoE block.")

    def prepare(function):
        def run(hidden, *rest, **options):
            scope = active_recompute_scope()
            if (
                scope is None
                or not scope.reentrant_with_rng
                or not scope.grad_enabled
                or scope.is_recompute != torch.is_grad_enabled()
                or scope.is_recompute != in_backward_pass()
                or block._gradient_checkpointing_func is not original
                or original._halo_prepare_replay is not prepare
                or block.mixer is not layer
                or any(x is not None for x in rest)
                or any(
                    options.get(k)
                    for k in ("use_cache", "output_hidden_states", "output_router_logits", "output_attentions")
                )
                or options.get("cache") is not None
                or options.get("past_key_values") is not None
            ):
                raise RuntimeError("Expert adjoint lost its RNG-preserving reentrant checkpoint.")
            _guard(block, shared, hidden, arena.input_shape)
            slot = scope.slot(block, "expert_adjoint")
            up, down = shared.up_proj.weight, shared.down_proj.weight
            frame = (arena.microbatch, id(up), up._version, id(down), down._version)
            if up.requires_grad or down.requires_grad:
                raise RuntimeError("The shared expert must remain frozen.")
            if not scope.is_recompute:
                slot["frame"] = frame
                if pool is not None:
                    tape = slot["tape"] = ExpertTape(pool, layer, arena.microbatch)
                    with tape.activate(layer, arena.microbatch, False):
                        return function(hidden, *rest, **options)
                return function(hidden, *rest, **options)
            if slot.pop("frame", None) != frame or not hidden.requires_grad:
                raise RuntimeError("Expert adjoint found a stale checkpoint.")
            if pool is None:
                graph = _backward_graph(block, hidden, shared)
            else:
                tape = slot.pop("tape")
                with tape.activate(layer, arena.microbatch, True):
                    graph = _backward_graph(block, hidden, shared, tape)
            if arena.expert_adjoints != arena.layer_count * (arena.microbatch + 1) - layer._pinned_down_layer - 1:
                raise RuntimeError("Expert adjoint replay order changed.")
            arena.expert_adjoints += 1
            if arena.expert_adjoints == arena.layer_count:
                logger.info("Built the first 23 Lightning MoE checkpoint adjoints without terminal forward outputs.")
            return graph

        return run

    return prepare


def install_expert_adjoints(blocks, layers, arena):
    if tuple(block.mixer for block in blocks) != layers:
        raise RuntimeError("Expected every Lightning expert in native decoder order.")
    if len({id(block._gradient_checkpointing_func) for block in blocks}) != len(blocks):
        raise RuntimeError("Expert adjoints require distinct checkpoint scopes.")
    pool = None
    if EXPERT_NORM:
        if not EXPERT_TAPE or len(layers) != 23:
            raise ValueError("Fused expert RMSNorm requires all 23 Lightning checkpoint tapes.")
        warm_expert_inputs(arena.device)
        logger.info("Lightning warmed the fused RMSNorm input gradient for 23 expert checkpoints.")
    if EXPERT_TAPE:
        first = layers[0]
        pool = make_pool(
            arena.device, arena.routed_rows // first.top_k, len(blocks), first.top_k, first.down_proj.shape[1]
        )
    bindings = tuple(_bind(block, arena, pool) for block in blocks)
    arena.expert_adjoints = 0
    for block, binding in zip(blocks, bindings, strict=True):
        block._gradient_checkpointing_func._halo_prepare_replay = binding
