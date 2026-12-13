"""Mamba state projections with BF16 GEMM operands and FP32 outputs and adjoints."""

from __future__ import annotations

import logging
from functools import cache

import torch
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable

from halo.kernels.fp32_matmul import bmm_fp32
from halo.kernels.mamba_scan_norm import LIGHTNING_CHECKPOINT_SHAPES, LIGHTNING_SCAN_NORM_SHAPES

logger = logging.getLogger(__name__)

_DECAY_TOKEN_TILE = 64
_DECAY_MAX_HEAD_DIM = 64
_DECAY_RUNTIME_ARGS = (
    "chunks",
    "value_batch_stride",
    "value_chunk_stride",
    "value_token_stride",
    "value_head_stride",
    "value_feature_stride",
    "decay_batch_stride",
    "decay_head_stride",
    "decay_chunk_stride",
    "decay_token_stride",
)


@cache
def _supports_fused_decay(device: torch.device) -> bool:
    return device.type == "cuda" and torch.cuda.get_device_capability(device) == (9, 0)


@triton.jit(
    do_not_specialize=_DECAY_RUNTIME_ARGS,
    do_not_specialize_on_alignment=(*_DECAY_RUNTIME_ARGS, "values", "decay"),
)
def _state_decay_kernel(
    values,
    decay,
    packed,
    grad_scaled,
    grad_values,
    grad_decay,
    chunks,
    value_batch_stride,
    value_chunk_stride,
    value_token_stride,
    value_head_stride,
    value_feature_stride,
    decay_batch_stride,
    decay_head_stride,
    decay_chunk_stride,
    decay_token_stride,
    heads: tl.constexpr,
    features: tl.constexpr,
    tokens: tl.constexpr,
    token_tile: tl.constexpr,
    feature_tile: tl.constexpr,
    backward: tl.constexpr,
):
    batch_chunk = tl.program_id(0)
    batch = (batch_chunk // chunks).to(tl.int64)
    chunk = batch_chunk % chunks
    head = tl.program_id(1)
    token = tl.program_id(2) * token_tile + tl.arange(0, token_tile)
    feature = tl.arange(0, feature_tile)
    values += batch * value_batch_stride + chunk * value_chunk_stride + head * value_head_stride
    decay += batch * decay_batch_stride + head * decay_head_stride + chunk * decay_chunk_stride
    live = (token[:, None] < tokens) & (feature[None, :] < features)
    value = tl.load(values + token[:, None] * value_token_stride + feature[None, :] * value_feature_stride, live, 0)
    factor = tl.load(decay + token * decay_token_stride, token < tokens, 0)

    # Contiguous [batch * chunks * groups, heads_per_group * features, tokens].
    chunk_base = batch_chunk.to(tl.int64)
    head_feature = (chunk_base * heads + head) * features + feature
    packed_offset = head_feature[None, :] * tokens + token[:, None]
    if backward:
        grad = tl.load(grad_scaled + packed_offset, live, 0)
        token_head = (chunk_base * tokens + token) * heads + head
        tl.store(grad_values + token_head[:, None] * features + feature[None, :], grad * factor[:, None], live)
        tl.store(grad_decay + token_head, tl.sum(grad * value, axis=1), token < tokens)
    else:
        tl.store(packed + packed_offset, (value * factor[:, None]).to(tl.bfloat16), live)


def _launch_state_decay(values, decay, groups, *, grad_scaled=None):
    batch, chunks, tokens, heads, features = values.shape
    packed = grad_values = grad_decay = None
    backward = grad_scaled is not None
    if backward:
        grad_values = values.new_empty(values.shape)
        grad_decay = decay.new_empty((batch, chunks, tokens, heads))
    else:
        packed = values.new_empty((batch * chunks * groups, heads // groups * features, tokens), dtype=torch.bfloat16)
    _state_decay_kernel[(batch * chunks, heads, triton.cdiv(tokens, _DECAY_TOKEN_TILE))](
        values,
        decay,
        packed,
        grad_scaled,
        grad_values,
        grad_decay,
        chunks,
        *values.stride(),
        *decay.stride(),
        heads,
        features,
        tokens,
        _DECAY_TOKEN_TILE,
        triton.next_power_of_2(features),
        backward,
        num_warps=4,
        enable_fp_fusion=False,
    )
    if backward:
        return grad_values, grad_decay.permute(0, 3, 1, 2)
    return packed


def _pack_bf16(tensor: torch.Tensor) -> torch.Tensor:
    return tensor.to(dtype=torch.bfloat16, memory_format=torch.contiguous_format)


def _pack_basis(basis: torch.Tensor) -> torch.Tensor:
    return _pack_bf16(basis.transpose(2, 3)).flatten(0, 2)


class _SharedBasis(torch.autograd.Function):
    @staticmethod
    def forward(ctx, basis):
        # One group-major BF16 pack for the diagonal scan and the state BMM.
        # Only the FP32 edge receives gradients, so both paths add before rounding.
        data = basis.transpose(2, 3).contiguous()
        ctx.mark_non_differentiable(data)
        ctx.set_materialize_grads(False)
        edge = basis.new_empty((), dtype=torch.float32).expand_as(basis)
        return edge, data

    @staticmethod
    @once_differentiable
    def backward(ctx, grad, _unused):
        return grad.bfloat16() if grad is not None else None


def share_mamba_basis(basis: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Return an FP32 gradient edge and the shared BF16 Lightning state operand."""
    if basis.dtype != torch.bfloat16 or basis.ndim != 5 or basis.shape[2:] != (128, 8, 128):
        raise ValueError("Expected BF16 Lightning chunk basis.")
    return _SharedBasis.apply(basis)


def _state_operand(basis, packed):
    if packed is None:
        if not any(basis.stride()) and basis.shape[2:] == (128, 8, 128):
            raise ValueError("Missing shared Mamba basis.")
        return _pack_basis(basis)
    if (
        packed.shape != basis.transpose(2, 3).shape
        or packed.device != basis.device
        or packed.dtype != torch.bfloat16
        or not packed.is_contiguous()
        or packed.requires_grad
        or any(basis.stride())
    ):
        raise ValueError("Mismatched shared Mamba basis.")
    return packed.flatten(0, 2)


def _projection_grads(
    left: torch.Tensor, right: torch.Tensor, grad: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    return bmm_fp32(grad, right.transpose(-2, -1)), bmm_fp32(left.transpose(-2, -1), grad)


class _MambaStateSummary(torch.autograd.Function):
    @staticmethod
    def forward(ctx, basis, values, decay, state_adjoint, packed=None, prepared=None):
        batch, chunks, tokens, heads, head_dim = values.shape
        groups, state_size = basis.shape[3:]
        ctx.fused_decay = head_dim <= _DECAY_MAX_HEAD_DIM and _supports_fused_decay(values.device)
        if prepared is not None:
            if (
                not ctx.fused_decay
                or state_adjoint is None
                or any(values.stride())
                or prepared.requires_grad
                or prepared.dtype != torch.bfloat16
                or not prepared.is_contiguous()
                or prepared.device != values.device
                or prepared.shape != (batch * chunks * groups, heads // groups * head_dim, tokens)
            ):
                raise ValueError("Malformed fused state-summary operand.")
            left = prepared
        elif ctx.fused_decay:
            left = _launch_state_decay(values, decay, groups)
        else:
            width = heads // groups * head_dim
            scaled = (values * decay.permute(0, 2, 3, 1)[..., None]).reshape(batch, chunks, tokens, groups, width)
            left = _pack_bf16(scaled.permute(0, 1, 3, 4, 2)).flatten(0, 2)
        right = _state_operand(basis, packed)
        ctx.relay = state_adjoint is not None
        ctx.defer_product = prepared is not None and state_adjoint.dtype == torch.bfloat16
        if ctx.defer_product and (
            packed is None or (tokens, groups, state_size, heads, head_dim) != (128, 8, 128, 64, 64)
        ):
            raise ValueError("Deferred summary product needs the packed Lightning basis and 128 states.")
        ctx.values_shape = values.shape
        if ctx.relay:
            if (
                not ctx.fused_decay
                or state_adjoint.shape != left.shape
                or state_adjoint.dtype != (torch.bfloat16 if ctx.defer_product else torch.float32)
                or state_adjoint.device != values.device
            ):
                raise ValueError("The state relay must match the production state-pack layout.")
            ctx.save_for_backward(left, right, None, None)
        else:
            ctx.save_for_backward(left, right, values, decay)
        ctx.groups = groups
        return bmm_fp32(left, right).reshape(batch, chunks, heads, head_dim, state_size)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_output):
        left, right, values, decay = ctx.saved_tensors
        batch, chunks, tokens, heads, head_dim = ctx.values_shape
        groups, state_size = ctx.groups, right.shape[-1]
        width = heads // groups * head_dim
        grad = _pack_bf16(grad_output.reshape(batch, chunks, groups, width, state_size)).flatten(0, 2)
        if ctx.defer_product:
            # The input VJP contracts this native BF16 operand with B at the point of use.
            grad_left = grad
            grad_right = bmm_fp32(left.transpose(-2, -1), grad)
        else:
            grad_left, grad_right = _projection_grads(left, right, grad)
        grad_basis = grad_right.reshape(batch, chunks, groups, tokens, state_size).transpose(2, 3)
        if ctx.relay:
            return grad_basis, None, None, grad_left, None, None
        if ctx.fused_decay:
            grad_values, grad_decay = _launch_state_decay(values, decay, groups, grad_scaled=grad_left)
        else:
            grad_scaled = grad_left.reshape(batch, chunks, groups, width, tokens).permute(0, 1, 4, 2, 3)
            grad_scaled = grad_scaled.reshape(values.shape)
            grad_values = grad_scaled * decay.permute(0, 2, 3, 1)[..., None]
            grad_decay = (grad_scaled * values).sum(dim=-1).permute(0, 3, 1, 2)
        return grad_basis, grad_values, grad_decay, None, None, None


class _MambaStateSummaryWithBF16Adjoint(_MambaStateSummary):
    @staticmethod
    def forward(ctx, basis, values, decay, state_adjoint, packed=None, prepared=None):
        ctx.set_materialize_grads(False)
        states = _MambaStateSummary.forward(ctx, basis, values, decay, state_adjoint, packed, prepared)
        return states, states.new_empty((), dtype=torch.bfloat16).expand_as(states)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_states, bf16_adjoint):
        if grad_states is not None and bf16_adjoint is not None:
            raise RuntimeError("The BF16 recurrence adjoint must exclusively feed state-summary backward.")
        if bf16_adjoint is not None:
            if bf16_adjoint.dtype != torch.bfloat16 or not bf16_adjoint.is_contiguous():
                raise ValueError("The BF16 state-summary adjoint needs native contiguous state strides.")
            return _MambaStateSummary.backward(ctx, bf16_adjoint)
        if grad_states is not None:
            return _MambaStateSummary.backward(ctx, grad_states)
        return None, None, None, None, None, None


def _off_projection_adjoint(ctx, grad_output):
    left, right = ctx.saved_tensors
    batch, chunks, tokens, groups, heads_per_group, head_dim = grad_output.shape
    state_size = left.shape[-1]
    width = heads_per_group * head_dim
    grad = _pack_bf16(grad_output.transpose(2, 3)).reshape(-1, tokens, width)
    grad_left = bmm_fp32(grad, right.transpose(-2, -1))
    grad_basis = grad_left.reshape(batch, chunks, groups, tokens, state_size).transpose(2, 3)
    # The transposed product writes the FP32 adjoint in carried-state order before groups become heads.
    grad_states = bmm_fp32(grad.transpose(-2, -1), left).reshape(
        batch, chunks, groups * heads_per_group, head_dim, state_size
    )
    return grad_basis, grad_states


class _MambaOffProjection(torch.autograd.Function):
    @staticmethod
    def forward(ctx, basis, carried_states, packed_carried_states, packed=None):
        batch, chunks, tokens, groups, state_size = basis.shape
        heads, head_dim = (64, 64) if carried_states is None else carried_states.shape[2:4]
        heads_per_group = heads // groups
        width = heads_per_group * head_dim
        left = _state_operand(basis, packed)
        if packed_carried_states is None:
            states = carried_states.reshape(batch, chunks, groups, width, state_size).transpose(-2, -1)
            right = _pack_bf16(states).flatten(0, 2)
        else:
            right = packed_carried_states
        ctx.save_for_backward(left, right)
        projected = bmm_fp32(left, right).reshape(batch, chunks, groups, tokens, heads_per_group, head_dim)
        return projected.transpose(2, 3)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_output):
        return (*_off_projection_adjoint(ctx, grad_output), None, None)


@cache
def _record_bf16_off_operand(device: torch.device, batch: int, length: int) -> None:
    logger.info(
        "Nemotron Mamba off-projection consumed its first BF16 adjoint on %s at %d×%d.",
        device,
        length,
        batch,
    )


class _MambaOffProjectionWithBF16Adjoint(_MambaOffProjection):
    @staticmethod
    def forward(ctx, basis, carried_states, packed_carried_states, packed=None):
        ctx.set_materialize_grads(False)
        raw = _MambaOffProjection.forward(ctx, basis, carried_states, packed_carried_states, packed)
        ctx.adjoint_shape = raw.shape
        # The edge carries the cotangent's type and shape. Its forward value is never read.
        return raw, raw.new_empty((), dtype=torch.bfloat16).expand_as(raw)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_output, bf16_adjoint):
        if bf16_adjoint is None:
            if grad_output is None:
                return None, None, None, None
            return (*_off_projection_adjoint(ctx, grad_output), None, None)
        if grad_output is not None:
            raise RuntimeError("The Mamba BF16 off-diagonal adjoint requires an exclusive scan norm consumer.")
        if (
            bf16_adjoint.shape != ctx.adjoint_shape
            or bf16_adjoint.dtype != torch.bfloat16
            or not bf16_adjoint.transpose(2, 3).is_contiguous()
        ):
            raise ValueError("The Mamba BF16 off-diagonal adjoint must have the native packed BMM layout.")
        batch, chunks, tokens = bf16_adjoint.shape[:3]
        _record_bf16_off_operand(bf16_adjoint.device, batch, chunks * tokens)
        return (*_off_projection_adjoint(ctx, bf16_adjoint), None, None)


def _require_fp32_operands(basis: torch.Tensor, *operands: torch.Tensor) -> None:
    if not basis.is_cuda or any(
        tensor.dtype != torch.float32 or tensor.device != basis.device for tensor in (basis, *operands)
    ):
        raise ValueError("Mamba state projection operands must share one CUDA device and use FP32.")


def mamba_state_summary(
    basis: torch.Tensor,
    values: torch.Tensor,
    decay: torch.Tensor,
    *,
    state_adjoint: torch.Tensor | None = None,
    prepared: torch.Tensor | None = None,
    packed_basis: torch.Tensor | None = None,
    bf16_adjoint: bool = False,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Reduce chunks to FP32 states and optionally expose the direct BF16 summary cotangent edge."""
    _require_fp32_operands(basis, values, decay)
    if basis.ndim != 5 or values.ndim != 5:
        raise ValueError("Mamba state summary expects five-dimensional basis and value tensors.")
    batch, chunks, tokens, heads, head_dim = values.shape
    groups, state_size = basis.shape[3:]
    if (
        min(batch, chunks, tokens, heads, head_dim, groups, state_size) < 1
        or basis.shape[:3] != (batch, chunks, tokens)
        or decay.shape != (batch, heads, chunks, tokens)
        or heads % groups
    ):
        raise ValueError("Mamba state summary operands must agree on their chunks, heads, and groups.")
    operation = _MambaStateSummaryWithBF16Adjoint if bf16_adjoint else _MambaStateSummary
    return operation.apply(basis, values, decay, state_adjoint, packed_basis, prepared)


def mamba_off_projection(
    basis: torch.Tensor,
    carried_states: torch.Tensor | None,
    *,
    packed_basis: torch.Tensor | None = None,
    bf16_adjoint: bool = False,
    packed_carried_states: torch.Tensor | None = None,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Project carried states to FP32 and optionally give one scan norm its BF16 adjoint edge."""
    if carried_states is None:
        _require_fp32_operands(basis)
        if (
            torch.is_grad_enabled()
            or bf16_adjoint
            or packed_carried_states is None
            or basis.ndim != 5
            or basis.shape[2:] != (128, 8, 128)
            or (basis.size(0), basis.size(1) * 128) not in LIGHTNING_CHECKPOINT_SHAPES
        ):
            raise ValueError("A packed-only off-projection requires a cold Lightning checkpoint.")
    else:
        _require_fp32_operands(basis, carried_states)
    if basis.ndim != 5 or (carried_states is not None and carried_states.ndim != 5):
        raise ValueError("Mamba off-diagonal projection expects five-dimensional basis and state tensors.")
    batch, chunks, tokens, groups, state_size = basis.shape
    heads, head_dim = (64, 64) if carried_states is None else carried_states.shape[2:4]
    if (
        min(batch, chunks, tokens, groups, state_size, heads, head_dim) < 1
        or (carried_states is not None and carried_states.shape != (batch, chunks, heads, head_dim, state_size))
        or heads % groups
    ):
        raise ValueError("Mamba off-diagonal projection operands must agree on their chunks, heads, and groups.")
    if packed_carried_states is not None and (
        packed_carried_states.shape != (batch * chunks * groups, state_size, heads // groups * head_dim)
        or packed_carried_states.device != basis.device
        or packed_carried_states.dtype != torch.bfloat16
        or not packed_carried_states.is_contiguous()
        or packed_carried_states.requires_grad
    ):
        raise ValueError("The carried BF16 operand must match the native off-projection GEMM layout.")
    if bf16_adjoint:
        if (
            (batch, chunks * tokens) not in LIGHTNING_SCAN_NORM_SHAPES
            or (tokens, groups, state_size, heads, head_dim) != (128, 8, 128, 64, 64)
            or not _supports_fused_decay(basis.device)
        ):
            raise ValueError("The BF16 off-diagonal adjoint requires Lightning's flat Hopper scan.")
        return _MambaOffProjectionWithBF16Adjoint.apply(basis, carried_states, packed_carried_states, packed_basis)
    return _MambaOffProjection.apply(basis, carried_states, packed_carried_states, packed_basis)
