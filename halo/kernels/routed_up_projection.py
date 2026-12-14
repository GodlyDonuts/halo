"""Fuse rank-32 routed up-projection dropout, gradient merge, and input unpermute."""

from __future__ import annotations

import torch
import torch.nn.functional as F
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable

from halo.env import env_flag
from halo.kernels.grouped_mm import grouped_mm_grads
from halo.kernels.lora_rank_scale import RANK_SCALE, double_rank_inputs, warm_rank_scale
from halo.kernels.lowp.frozen_lightning import QAT_GRAPH_A
from halo.kernels.lowp.lightning_rows import JOINED_ROWS, backward_rows, current_rows
from halo.kernels.nemotron_grouped_lora import (
    INDIRECT_UP,
    TMA_DOWN_DX,
    TMA_UP_DX,
    grouped_input_adjoint,
    is_hopper_grouped_lora_device,
    nemotron_grouped_lora,
    warm_grouped_input,
)
from halo.kernels.nemotron_grouped_lora import (
    NEMOTRON_LIGHTNING_UP_SHAPE as NEMOTRON_LIGHTNING_UP_SHAPE,
)
from halo.kernels.relu_squared import relu_squared
from halo.kernels.routed_a_adjoint import direct_a_gradient, warm_direct_a
from halo.kernels.routed_down_activation import PACKED_W2_ADJOINT, packed_down_adjoint_, pinned_down_activation_adjoint
from halo.kernels.routed_gather_dropout import (
    COLD_DOWN_A,
    COLD_UP_A,
    DIRECT_DOWN_A,
    DIRECT_UP_A,
    PACKED_ROUTED_DROPOUT,
    graph_adapter,
    packed_routed_dropout,
    routed_gather_dropout,
    warm_graph_adapter,
    warm_packed_routed_dropout,
    warm_routed_gather_dropout,
)
from halo.kernels.routed_output_gradient import RoutedDownGradientEdges
from halo.kernels.routed_up_b_adjoint import (
    routed_up_b_adjoint,
    supports_routed_up_b_adjoint,
    use_short_routed_adjoint,
    use_wide_routed_b_adjoint,
)
from halo.kernels.routed_up_cache import NEMOTRON_LIGHTNING_CHECKPOINT_TOKENS, PackedRoutedUp, pack_routed_up
from halo.kernels.wide_routed_up import WideRoutedUpActivation

_RUNTIME_ARGS = ("sorted_rows", "inv_keep")
_FEATURE_TILE = 1024
NEMOTRON_LIGHTNING_TOP_K = 6
_FUSED_ROUTED_GATHER_DROPOUT = env_flag("HALO_NEMOTRON_FUSED_ROUTED_GATHER_DROPOUT")
_warmed_routed_up_layouts: set[tuple[torch.device, int, int]] = set()


supports_routed_up_projection_device = is_hopper_grouped_lora_device


@triton.jit(do_not_specialize=_RUNTIME_ARGS, do_not_specialize_on_alignment=_RUNTIME_ARGS)
def _routed_input_grad_kernel(
    base,
    adapter,
    mask,
    inv_map,
    result,
    sorted_rows,
    inv_keep,
    hidden: tl.constexpr,
    top_k: tl.constexpr,
    tile: tl.constexpr,
    packed: tl.constexpr,
):
    token = tl.program_id(0).to(tl.int64)
    feature = tl.program_id(1) * tile + tl.arange(0, tile)
    live_feature = feature < hidden
    total = tl.zeros((tile,), dtype=tl.float32)
    for slot in tl.static_range(top_k):
        routed_row = tl.load(inv_map + token * top_k + slot)
        index = routed_row * hidden + feature
        live = live_feature & (routed_row >= 0) & (routed_row < sorted_rows)
        if adapter is None:
            merged = tl.load(base + index, live, other=0).to(tl.float32)
        else:
            if packed:
                group = tl.program_id(1) * (tile // 8) + tl.arange(0, tile // 8)
                mask_live = (group < hidden // 8) & (routed_row >= 0) & (routed_row < sorted_rows)
                bits = tl.load(mask + routed_row * (hidden // 8) + group, mask_live, other=0).to(tl.uint32)
                shifts = tl.arange(0, 8)
                kept = tl.reshape((bits[:, None] >> shifts[None, :]) & 1, (tile,)).to(tl.float32)
            else:
                kept = tl.load(mask + index, live, other=0).to(tl.float32)
            base_grad = tl.load(base + index, live, other=0).to(tl.float32)
            adapter_grad = tl.load(adapter + index, live, other=0).to(tl.float32)
            # Match native_dropout_backward's BF16 output and autograd's BF16 merge.
            dropped = ((kept * adapter_grad) * inv_keep).to(tl.bfloat16).to(tl.float32)
            merged = (base_grad + dropped).to(tl.bfloat16).to(tl.float32)
        total += merged
    tl.store(result + token * hidden + feature, total, live_feature)


def _routed_input_gradient(base, adapter, mask, inv_map, inv_keep):
    packed = mask.dtype == torch.uint8
    if (
        base.ndim != 2
        or base.shape != adapter.shape
        or not _valid_dropout_mask(base, mask)
        or inv_map.ndim != 2
        or base.dtype != torch.bfloat16
        or adapter.dtype != torch.bfloat16
        or inv_map.dtype != torch.int64
        or not base.is_cuda
        or any(t.device != base.device or not t.is_contiguous() for t in (base, adapter, mask, inv_map))
    ):
        raise ValueError("Expected contiguous CUDA BF16 gradients, a dropout mask and an int64 inverse map.")
    sorted_rows, hidden = base.shape
    tokens, top_k = inv_map.shape
    result = base.new_empty((tokens, hidden))
    _routed_input_grad_kernel[(tokens, triton.cdiv(hidden, _FEATURE_TILE))](
        base, adapter, mask, inv_map, result, sorted_rows, inv_keep, hidden, top_k, _FEATURE_TILE, packed
    )
    return result


def _reduce_merged(base, inv_map):
    tokens, top_k = inv_map.shape
    rows, hidden = base.shape
    if (
        (hidden, top_k) != (NEMOTRON_LIGHTNING_UP_SHAPE[1], NEMOTRON_LIGHTNING_TOP_K)
        or rows != tokens * top_k
        or inv_map.device != base.device
        or inv_map.dtype != torch.int64
        or not inv_map.is_contiguous()
        or inv_map.data_ptr() % 16
    ):
        raise ValueError("Expected a contiguous int64 inverse map with six routes per token.")
    result = base.new_empty((tokens, hidden))
    _routed_input_grad_kernel[(tokens, triton.cdiv(hidden, _FEATURE_TILE))](
        base, None, None, inv_map, result, rows, 1.0, hidden, top_k, _FEATURE_TILE, False
    )
    return result


def _valid_dropout_mask(base, mask):
    if mask.dtype == torch.bool:
        return mask.shape == base.shape
    rows, width = base.shape
    return mask.dtype == torch.uint8 and width % 8 == 0 and mask.shape == (rows, width // 8)


def _take_routed_up(retention, offsets, sorted_token, inv_map):
    saved = retention.pop("projection", None)
    if saved is None:
        raise RuntimeError("Routed-up checkpoint replay has no retained projection.")
    output, hidden, *routes = saved
    current = (offsets, sorted_token, inv_map)
    if any(
        first.shape != second.shape or first.device != second.device or first.dtype != second.dtype
        for first, second in zip(routes, current, strict=True)
    ):
        raise RuntimeError("Routed-up checkpoint replay changed the route shape.")
    same_offsets = (routes[0] == offsets).all()
    same_tokens = (routes[1] == sorted_token).all()
    same_inverse = (routes[2] == inv_map).all()
    torch._assert_async(same_offsets & same_tokens & same_inverse, "Routed-up checkpoint replay changed the routes.")
    if isinstance(output, (PackedRoutedUp, WideRoutedUpActivation)):
        output = output.restore()
    return output, hidden


def routed_lora_gradients(
    frozen,
    a,
    b,
    offsets,
    inv_map,
    hidden,
    dropped,
    mask,
    gradient,
    scale,
    inv_keep,
    *,
    need_x,
    need_a,
    need_b,
    scaled_gradient=None,
    preactivation=None,
    replay_source=None,
    replay_order=None,
    fuse_b_adjoint=False,
):
    """Apply the native grouped LoRA adjoint to the saved projection operands."""
    if gradient is None:
        raise RuntimeError("Routed down requires its ordinary BF16 cotangent.")
    need_hidden = need_x or need_a
    short = use_short_routed_adjoint(gradient)
    wide = use_wide_routed_b_adjoint(gradient)
    fuse_b = (
        (wide or short or (fuse_b_adjoint and inv_map is not None))
        and scaled_gradient is None
        and scale == 2.0
        and need_hidden
        and need_b
        and supports_routed_up_b_adjoint(gradient, b, hidden, offsets)
    )
    if (wide or short) and not fuse_b:
        raise RuntimeError(
            "Scheduled routed LoRA B adjoint requires the native BF16 gradient, rank 32 and both adjoints."
        )
    grad_a = schedule = None
    if RANK_SCALE:
        if fuse_b or scaled_gradient is not None or scale != 2.0 or not (need_hidden and need_b):
            raise RuntimeError("Rank scaling requires two native unscaled grouped B adjoints.")
        doubled_hidden, doubled_b = double_rank_inputs(hidden, b, gradient)
        grad_hidden, grad_b = grouped_mm_grads(doubled_hidden, doubled_b, gradient, offsets, True, True)
        del doubled_hidden, doubled_b
    elif short:
        if (dropped is None) != QAT_GRAPH_A or not (
            need_x and need_a and (TMA_UP_DX if inv_map is not None else TMA_DOWN_DX)
        ):
            raise RuntimeError("Short adapters require retained inputs and the fused routed input gradient.")
        grad_hidden, grad_b, third = routed_up_b_adjoint(gradient, b, hidden, offsets, dropped=dropped)
        if QAT_GRAPH_A:
            schedule = third
        else:
            grad_a = third
    elif fuse_b:
        grad_hidden, grad_b = routed_up_b_adjoint(gradient, b, hidden, offsets)
    else:
        if scaled_gradient is None:
            scaled_gradient = gradient * scale
        grad_hidden, grad_b = grouped_mm_grads(hidden, b, scaled_gradient, offsets, need_hidden, need_b)
    # The adapter B products are the final readers of a locally scaled dY.
    del scaled_gradient
    grad_x = None
    if grad_hidden is not None:
        direct = TMA_UP_DX if inv_map is not None else TMA_DOWN_DX
        fused_down = preactivation is not None and PACKED_W2_ADJOINT
        need_dropped = need_x and not (direct or fused_down)
        if dropped is None:
            up = inv_map is not None
            source = replay_source if up else preactivation
            if (
                not (QAT_GRAPH_A or (DIRECT_UP_A if up else DIRECT_DOWN_A))
                or source is None
                or up != (replay_order is not None)
                or scale != 2.0
                or inv_keep != 1.0 / 0.95
            ):
                raise RuntimeError("Missing the packed replay source for a direct Lightning A gradient.")
            grad_a = (
                direct_a_gradient(source, replay_order, mask, grad_hidden, offsets, schedule=schedule)
                if need_a
                else None
            )
            grad_dropped = F.grouped_mm(grad_hidden, a.transpose(-2, -1), offs=offsets) if need_dropped else None
        elif not short:
            grad_dropped, grad_a = grouped_mm_grads(dropped, a, grad_hidden, offsets, need_dropped, need_a)
        if need_x and direct:
            if scale != 2.0 or inv_keep != 1.0 / 0.95:
                raise ValueError("Lightning grouped input adjoints require dropout 0.05 and scale 2.")
            grad_x = grouped_input_adjoint(gradient.contiguous(), frozen, grad_hidden, a, mask, preactivation, offsets)
            if inv_map is not None:
                grad_x = _reduce_merged(grad_x, inv_map)
        elif need_x:
            grad_base = F.grouped_mm(gradient.contiguous(), frozen.transpose(-2, -1), offs=offsets)
            if fused_down:
                grad_x = packed_down_adjoint_(grad_base, grad_hidden, a, mask, preactivation, offsets)
            elif preactivation is not None:
                grad_x = pinned_down_activation_adjoint(grad_base, grad_dropped, mask, preactivation)
            elif inv_map is None:
                grad_x = grad_base + torch.ops.aten.native_dropout_backward.default(grad_dropped, mask, inv_keep)
            else:
                grad_x = _routed_input_gradient(grad_base, grad_dropped, mask, inv_map, inv_keep)
    return grad_x, grad_a, grad_b


class _RoutedUpProjection(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        x,
        frozen,
        a,
        b,
        offsets,
        sorted_token,
        inv_map,
        dropout,
        scale,
        tma_lora,
        retention,
        replay,
        compact,
        fuse_b_adjoint,
    ):
        # Overflow drops only the sparse projection. The retained LoRA-A result is still live.
        output, hidden = _take_routed_up(retention, offsets, sorted_token, inv_map) if replay else (None, None)
        if QAT_GRAPH_A:
            if (
                not tma_lora
                or retention is not None
                or replay
                or compact
                or (dropout, scale) != (0.05, 2.0)
                or (inv_map is None) != (sorted_token is None)
            ):
                raise RuntimeError("Graphed Lightning A requires a retained TMA block and native dropout.")
            source = x
            if inv_map is None:
                # Match the expert activation. CUDA autocast promotes the square to FP32.
                with torch.autocast(x.device.type, enabled=False):
                    source = relu_squared(x)
            sorted_x, hidden, mask = graph_adapter(source, sorted_token, a, offsets)
            dropped = None
        elif PACKED_ROUTED_DROPOUT and retention is not None:
            if not tma_lora or sorted_token is None or (dropout, scale) != (0.05, 2.0):
                raise RuntimeError("Packed Lightning W1 requires the checkpointed TMA path.")
            if not replay and COLD_UP_A:
                sorted_x, hidden, mask = packed_routed_dropout(
                    x, sorted_token, reuse_clean=False, replay=False, projection=(a, offsets)
                )
                dropped = None
            else:
                sorted_x, dropped, mask = packed_routed_dropout(
                    x, sorted_token, reuse_clean=output is not None, replay=replay
                )
        elif (
            _FUSED_ROUTED_GATHER_DROPOUT
            and sorted_token is not None
            and x.shape == (NEMOTRON_LIGHTNING_CHECKPOINT_TOKENS, NEMOTRON_LIGHTNING_UP_SHAPE[1])
        ):
            if not tma_lora or retention is None or (dropout, scale) != (0.05, 2.0):
                raise RuntimeError("Nemotron routed gather dropout requires compact TMA replay with native dropout.")
            sorted_x, dropped, mask = routed_gather_dropout(x, sorted_token, replay=replay)
        else:
            sorted_x = x if sorted_token is None else x.index_select(0, sorted_token)
            if not tma_lora:
                base = F.grouped_mm(sorted_x, frozen, offs=offsets)
            dropped, mask = torch.ops.aten.native_dropout.default(sorted_x, dropout, True)
        if not replay and hidden is None:
            hidden = F.grouped_mm(dropped, a, offs=offsets)
        if output is None:
            if tma_lora:
                if sorted_x is None:
                    if not (
                        INDIRECT_UP and PACKED_ROUTED_DROPOUT and sorted_token is not None and retention is not None
                    ):
                        raise RuntimeError("Only packed W1 may gather the clean operand inside the product.")
                    output = nemotron_grouped_lora(x, frozen, hidden, b, offsets, tokens=sorted_token)
                else:
                    output = nemotron_grouped_lora(sorted_x, frozen, hidden, b, offsets)
            else:
                delta = F.grouped_mm(hidden, b, offs=offsets)
                output = base + scale * delta
            if retention is not None and not replay:
                if retention:
                    raise RuntimeError("Routed-up checkpoint already has a retained projection.")
                saved = output.detach()
                if compact:
                    saved = pack_routed_up(saved)
                retention["projection"] = (saved, hidden.detach(), offsets, sorted_token, inv_map)
        ctx.save_for_backward(
            frozen,
            a,
            b,
            offsets,
            inv_map,
            hidden,
            dropped,
            mask if ctx.needs_input_grad[0] or dropped is None else None,
            x if dropped is None else None,
            sorted_token if dropped is None else None,
        )
        ctx.inv_keep = 1.0 / (1.0 - dropout)
        ctx.scale = scale
        if JOINED_ROWS & 2 and replay:
            ctx.joined_rows = current_rows(True)
        ctx.fuse_b_adjoint = fuse_b_adjoint
        return output

    @staticmethod
    @once_differentiable
    def backward(ctx, gradient, scaled_gradient=None):
        frozen, a, b, offsets, inv_map, hidden, dropped, mask, source, order = ctx.saved_tensors
        need_x, _, need_a, need_b = ctx.needs_input_grad[:4]
        with backward_rows(ctx, False):
            grad_x, grad_a, grad_b = routed_lora_gradients(
                frozen,
                a,
                b,
                offsets,
                inv_map,
                hidden,
                dropped,
                mask,
                gradient,
                ctx.scale,
                ctx.inv_keep,
                need_x=need_x,
                need_a=need_a,
                need_b=need_b,
                scaled_gradient=scaled_gradient,
                fuse_b_adjoint=ctx.fuse_b_adjoint,
                preactivation=source if QAT_GRAPH_A and inv_map is None else None,
                replay_source=source,
                replay_order=order,
            )
        return grad_x, None, grad_a, grad_b, None, None, None, None, None, None, None, None, None, None


class _RoutedDownWithScaledGradient(_RoutedUpProjection):
    @staticmethod
    def forward(ctx, *args):
        output = _RoutedUpProjection.forward(ctx, *args)
        ctx.set_materialize_grads(False)
        return output, output.view_as(output)


def warm_routed_up_projection(device: torch.device, hidden: int, top_k: int) -> None:
    """Warm the selected input adjoint and gather dropout signatures."""
    if _FUSED_ROUTED_GATHER_DROPOUT and (hidden, top_k) == (NEMOTRON_LIGHTNING_UP_SHAPE[1], NEMOTRON_LIGHTNING_TOP_K):
        if not all(
            env_flag(flag)
            for flag in (
                "HALO_NEMOTRON_TMA_GROUPED_LORA",
                "HALO_NEMOTRON_RETAIN_ROUTED_UP",
                "HALO_NEMOTRON_COMPACT_ROUTED_UP",
            )
        ):
            raise ValueError("Nemotron routed gather dropout requires the TMA, routed-up retention and compact flags.")
        warm_routed_gather_dropout(device, top_k)
    packed = PACKED_ROUTED_DROPOUT and (hidden, top_k) == (NEMOTRON_LIGHTNING_UP_SHAPE[1], NEMOTRON_LIGHTNING_TOP_K)
    direct = (TMA_UP_DX or TMA_DOWN_DX) and (hidden, top_k) == (
        NEMOTRON_LIGHTNING_UP_SHAPE[1],
        NEMOTRON_LIGHTNING_TOP_K,
    )
    if RANK_SCALE and (hidden, top_k) == (NEMOTRON_LIGHTNING_UP_SHAPE[1], NEMOTRON_LIGHTNING_TOP_K):
        warm_rank_scale(device)
    if QAT_GRAPH_A:
        if not direct or not TMA_UP_DX or not TMA_DOWN_DX or packed or RANK_SCALE or _FUSED_ROUTED_GATHER_DROPOUT:
            raise ValueError("Graph adapter A requires the two retained TMA adapter gradients.")
        warm_graph_adapter(device)
        warm_direct_a(device, up=True, down=True)
    if direct:
        if TMA_DOWN_DX and PACKED_W2_ADJOINT:
            raise ValueError("Select only one W2 input adjoint implementation.")
        warm_grouped_input(
            device,
            packed=packed or QAT_GRAPH_A,
            activation=packed or QAT_GRAPH_A or env_flag("HALO_NEMOTRON_PINNED_ROUTED_DOWN_ACTIVATION_ADJOINT"),
        )
    if (COLD_UP_A or COLD_DOWN_A) and not PACKED_ROUTED_DROPOUT:
        raise ValueError("Fused cold A projections require packed routed dropout.")
    if (DIRECT_UP_A or DIRECT_DOWN_A) and not PACKED_ROUTED_DROPOUT:
        raise ValueError("Direct Lightning A gradients require packed dropout replay.")
    if PACKED_W2_ADJOINT and not PACKED_ROUTED_DROPOUT:
        raise ValueError("Packed W2 adjoint requires packed Lightning replay.")
    if packed:
        if _FUSED_ROUTED_GATHER_DROPOUT or not env_flag("HALO_NEMOTRON_PINNED_ROUTED_DOWN"):
            raise ValueError("Packed Lightning dropout requires pinned W2 and its own gather.")
        warm_packed_routed_dropout(device, top_k)
        if DIRECT_UP_A or DIRECT_DOWN_A:
            warm_direct_a(device, up=DIRECT_UP_A, down=DIRECT_DOWN_A)
    key = (device, hidden, top_k)
    if key in _warmed_routed_up_layouts:
        return
    with torch.cuda.device(device):
        gradient = torch.zeros((top_k, hidden), device=device, dtype=torch.bfloat16)
        mask = torch.ones_like(gradient, dtype=torch.bool)
        inv_map = torch.arange(top_k, device=device).view(1, top_k)
        _routed_input_gradient(gradient, gradient, mask, inv_map, 1.0)
        if direct and TMA_UP_DX:
            _reduce_merged(gradient, inv_map)
        if packed:
            bits = torch.full((top_k, hidden // 8), 255, dtype=torch.uint8, device=device)
            _routed_input_gradient(gradient, gradient, bits, inv_map, 1.0 / 0.95)
    _warmed_routed_up_layouts.add(key)


def routed_up_projection(
    x: torch.Tensor,
    frozen: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    offsets: torch.Tensor,
    sorted_token: torch.Tensor,
    inv_map: torch.Tensor,
    dropout: float,
    scale: float,
    *,
    tma_lora: bool = False,
    retention: dict | None = None,
    replay: bool = False,
    compact: bool = False,
    fuse_b_adjoint: bool = False,
) -> torch.Tensor:
    """Project routed rows with native dropout and the fused input adjoint."""
    if x.ndim != 2 or x.shape[0] == 0 or frozen.requires_grad or not 0 < dropout < 1:
        raise ValueError("Routed up projection requires nonempty tokens, a frozen base and active dropout.")
    if (x.device, x.size(-1), inv_map.size(-1)) not in _warmed_routed_up_layouts:
        raise RuntimeError("Fused routed up projection was not warmed. Load the model through Halo.")
    if tma_lora and (dropout, scale) != (0.05, 2.0):
        raise ValueError("Hopper grouped LoRA requires dropout 0.05 and scale 2.")
    if (retention is not None and not tma_lora) or (replay and retention is None):
        raise ValueError("Routed-up retention requires Hopper TMA and a checkpoint slot.")
    if compact and retention is None:
        raise ValueError("Routed-up compaction requires a retained checkpoint projection.")
    if fuse_b_adjoint and (
        not tma_lora
        or x.shape != (NEMOTRON_LIGHTNING_CHECKPOINT_TOKENS, NEMOTRON_LIGHTNING_UP_SHAPE[1])
        or frozen.shape != NEMOTRON_LIGHTNING_UP_SHAPE
        or inv_map.shape != (NEMOTRON_LIGHTNING_CHECKPOINT_TOKENS, NEMOTRON_LIGHTNING_TOP_K)
    ):
        raise ValueError("Routed-up LoRA B fusion requires the 8K single-rank Lightning TMA layout.")
    return _RoutedUpProjection.apply(
        x,
        frozen,
        a,
        b,
        offsets,
        sorted_token,
        inv_map,
        dropout,
        scale,
        tma_lora,
        retention,
        replay,
        compact,
        fuse_b_adjoint,
    )


def routed_down_projection(
    x: torch.Tensor,
    frozen: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    offsets: torch.Tensor,
    dropout: float,
    scale: float,
    *,
    dual_gradient: bool = False,
    activate_inside: bool = False,
) -> torch.Tensor | RoutedDownGradientEdges:
    """Project expert-sorted activations with the Hopper LoRA epilogue and native grouped backward."""
    if (dropout, scale) != (0.05, 2.0):
        raise ValueError("Hopper grouped LoRA requires dropout 0.05 and scale 2.")
    if activate_inside != QAT_GRAPH_A or (activate_inside and dual_gradient):
        raise ValueError("Expected a raw W1 preactivation only for the retained graph adapter.")
    projection = _RoutedDownWithScaledGradient if dual_gradient else _RoutedUpProjection
    output = projection.apply(x, frozen, a, b, offsets, None, None, dropout, scale, True, None, False, False, False)
    return RoutedDownGradientEdges(*output) if dual_gradient else output
