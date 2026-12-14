"""Mamba scan output and adjoint over real tokens, with the off-diagonal decay and residual fused."""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable

_TOKEN_TILE = 16
_OFF_STRIDES = ("off_batch_stride", "off_chunk_stride", "off_token_stride", "off_group_stride", "off_head_stride")
_DECAY_STRIDES = ("decay_batch_stride", "decay_head_stride", "decay_chunk_stride", "decay_token_stride")
_HIDDEN_STRIDES = ("hidden_batch_stride", "hidden_token_stride", "hidden_head_stride")
_RUNTIME = ("chunks", "length", "scale_stride", *_OFF_STRIDES, *_DECAY_STRIDES, *_HIDDEN_STRIDES)
_FORWARD_RUNTIME = (*_RUNTIME, "diag_batch_stride", "diag_chunk_stride", "diag_token_stride", "diag_head_stride")
_BACKWARD_RUNTIME = (*_RUNTIME, "grad_batch_stride", "grad_token_stride", "grad_head_stride")


@triton.jit
def _coordinates(
    chunks,
    length,
    heads: tl.constexpr,
    heads_per_group: tl.constexpr,
    chunk_size: tl.constexpr,
    features: tl.constexpr,
    token_tile: tl.constexpr,
    feature_tile: tl.constexpr,
):
    chunk_head = tl.program_id(0)
    chunk_index, head = chunk_head // heads, chunk_head % heads
    batch, chunk = (chunk_index // chunks).to(tl.int64), chunk_index % chunks
    group, local_head = head // heads_per_group, head % heads_per_group
    token = tl.program_id(1) * token_tile + tl.arange(0, token_tile)
    position = chunk * chunk_size + token
    feature = tl.arange(0, feature_tile)
    real_token = (token < chunk_size) & (position < length)
    real_element = real_token[:, None] & (feature[None, :] < features)
    return batch, chunk, head, group, local_head, token, position, feature, real_token, real_element


@triton.jit(do_not_specialize=_FORWARD_RUNTIME, do_not_specialize_on_alignment=_FORWARD_RUNTIME)
def _epilogue_forward_kernel(
    diag,
    off,
    decay,
    hidden,
    scale,
    output,
    chunks,
    length,
    heads: tl.constexpr,
    heads_per_group: tl.constexpr,
    chunk_size: tl.constexpr,
    features: tl.constexpr,
    diag_batch_stride,
    diag_chunk_stride,
    diag_token_stride,
    diag_head_stride,
    diag_feature_stride: tl.constexpr,
    off_batch_stride,
    off_chunk_stride,
    off_token_stride,
    off_group_stride,
    off_head_stride,
    off_feature_stride: tl.constexpr,
    decay_batch_stride,
    decay_head_stride,
    decay_chunk_stride,
    decay_token_stride,
    hidden_batch_stride,
    hidden_token_stride,
    hidden_head_stride,
    hidden_feature_stride: tl.constexpr,
    scale_stride,
    token_tile: tl.constexpr,
    feature_tile: tl.constexpr,
):
    batch, chunk, head, group, local_head, token, position, feature, real_token, real_element = _coordinates(
        chunks, length, heads, heads_per_group, chunk_size, features, token_tile, feature_tile
    )
    diag_ptr = diag + batch * diag_batch_stride + chunk * diag_chunk_stride + head * diag_head_stride
    off_ptr = off + batch * off_batch_stride + chunk * off_chunk_stride
    off_ptr += group * off_group_stride + local_head * off_head_stride
    decay_ptr = decay + batch * decay_batch_stride + head * decay_head_stride + chunk * decay_chunk_stride
    hidden_ptr = hidden + batch * hidden_batch_stride + head * hidden_head_stride
    diag_value = tl.load(
        diag_ptr + token[:, None] * diag_token_stride + feature[None, :] * diag_feature_stride, real_element, other=0
    )
    off_value = tl.load(
        off_ptr + token[:, None] * off_token_stride + feature[None, :] * off_feature_stride, real_element, other=0
    )
    coefficient = tl.exp(tl.load(decay_ptr + token * decay_token_stride, real_token, other=0))
    hidden_value = tl.load(
        hidden_ptr + position[:, None] * hidden_token_stride + feature[None, :] * hidden_feature_stride,
        real_element,
        other=0,
    )
    residual_scale = tl.load(scale + head * scale_stride).to(tl.float32)
    result = (diag_value + off_value * coefficient[:, None]) + residual_scale * hidden_value
    dest = ((batch * length + position[:, None]) * heads + head) * features + feature[None, :]
    tl.store(output + dest, result, real_element)


@triton.jit(do_not_specialize=_BACKWARD_RUNTIME, do_not_specialize_on_alignment=_BACKWARD_RUNTIME)
def _epilogue_backward_kernel(
    grad_output,
    off,
    decay,
    hidden,
    scale,
    grad_diag,
    grad_off,
    grad_decay,
    grad_hidden,
    scale_partials,
    chunks,
    length,
    heads: tl.constexpr,
    heads_per_group: tl.constexpr,
    chunk_size: tl.constexpr,
    features: tl.constexpr,
    grad_batch_stride,
    grad_token_stride,
    grad_head_stride,
    grad_feature_stride: tl.constexpr,
    off_batch_stride,
    off_chunk_stride,
    off_token_stride,
    off_group_stride,
    off_head_stride,
    off_feature_stride: tl.constexpr,
    decay_batch_stride,
    decay_head_stride,
    decay_chunk_stride,
    decay_token_stride,
    hidden_batch_stride,
    hidden_token_stride,
    hidden_head_stride,
    hidden_feature_stride: tl.constexpr,
    scale_stride,
    token_tile: tl.constexpr,
    feature_tile: tl.constexpr,
    need_scale_grad: tl.constexpr,
):
    batch, chunk, head, group, local_head, token, position, feature, real_token, real_element = _coordinates(
        chunks, length, heads, heads_per_group, chunk_size, features, token_tile, feature_tile
    )
    groups: tl.constexpr = heads // heads_per_group
    in_chunk = token < chunk_size
    chunk_element = in_chunk[:, None] & (feature[None, :] < features)
    chunk_index = batch * chunks + chunk
    grad_ptr = grad_output + batch * grad_batch_stride + head * grad_head_stride
    off_ptr = off + batch * off_batch_stride + chunk * off_chunk_stride
    off_ptr += group * off_group_stride + local_head * off_head_stride
    decay_ptr = decay + batch * decay_batch_stride + head * decay_head_stride + chunk * decay_chunk_stride
    grad = tl.load(
        grad_ptr + position[:, None] * grad_token_stride + feature[None, :] * grad_feature_stride,
        real_element,
        other=0,
    )
    off_value = tl.load(
        off_ptr + token[:, None] * off_token_stride + feature[None, :] * off_feature_stride, real_element, other=0
    )
    coefficient = tl.exp(tl.load(decay_ptr + token * decay_token_stride, real_token, other=0))
    residual_scale = tl.load(scale + head * scale_stride).to(tl.float32)

    hidden_offset = ((batch * length + position[:, None]) * heads + head) * features + feature[None, :]
    if grad_hidden is not None:
        tl.store(grad_hidden + hidden_offset, grad * residual_scale, real_element)
    off_row = ((chunk_index * groups + group) * chunk_size + token[:, None]) * heads_per_group + local_head
    off_offset = off_row * features + feature[None, :]
    tl.store(grad_off + off_offset, grad * coefficient[:, None], chunk_element)
    decay_offset = ((batch * heads + head) * chunks + chunk) * chunk_size + token
    tl.store(grad_decay + decay_offset, tl.sum(grad * off_value, axis=1) * coefficient, in_chunk)
    if length < chunks * chunk_size:
        diag_offset = ((chunk_index * chunk_size + token[:, None]) * heads + head) * features + feature[None, :]
        tl.store(grad_diag + diag_offset, grad, chunk_element)
    if need_scale_grad:
        hidden_ptr = hidden + batch * hidden_batch_stride + head * hidden_head_stride
        hidden_value = tl.load(
            hidden_ptr + position[:, None] * hidden_token_stride + feature[None, :] * hidden_feature_stride,
            real_element,
            other=0,
        )
        partials_per_chunk = tl.cdiv(chunk_size, token_tile)
        partial_offset = (chunk_index * heads + head) * partials_per_chunk + tl.program_id(1)
        partial = tl.sum(tl.sum(grad * hidden_value, axis=1), axis=0)
        tl.store(scale_partials + partial_offset, partial)


class _MambaScanEpilogue(torch.autograd.Function):
    @staticmethod
    def forward(ctx, diag, off, decay, hidden, scale, hidden_adjoint, raw_hidden_adjoint):
        batch, chunks, chunk_size, heads, features = diag.shape
        length = hidden.shape[1]
        heads_per_group = off.shape[-2]
        token_tiles = triton.cdiv(chunk_size, _TOKEN_TILE)
        output = diag.new_empty(hidden.shape)
        ctx.shared_hidden_adjoint = hidden_adjoint is not None
        ctx.raw_hidden_adjoint = raw_hidden_adjoint
        _epilogue_forward_kernel[(batch * chunks * heads, token_tiles)](
            diag,
            off,
            decay,
            hidden,
            scale,
            output,
            chunks,
            length,
            heads,
            heads_per_group,
            chunk_size,
            features,
            *diag.stride(),
            *off.stride(),
            *decay.stride(),
            *hidden.stride(),
            scale.stride(0),
            _TOKEN_TILE,
            triton.next_power_of_2(features),
            num_warps=4,
            enable_fp_fusion=False,
        )
        ctx.save_for_backward(off, decay, hidden if ctx.needs_input_grad[4] else None, scale)
        ctx.diag_shape = diag.shape
        return output

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_output):
        off, decay, hidden, scale = ctx.saved_tensors
        batch, chunks, chunk_size, groups, heads_per_group, features = off.shape
        heads = groups * heads_per_group
        length = grad_output.shape[1]
        token_tiles = triton.cdiv(chunk_size, _TOKEN_TILE)
        padded = length < chunks * chunk_size
        grad_diag = grad_output.new_empty(ctx.diag_shape) if padded else grad_output.reshape(ctx.diag_shape)
        # Give the contraction's backward its group-major layout directly.
        grad_off = off.new_empty((batch, chunks, groups, chunk_size, heads_per_group, features)).transpose(2, 3)
        grad_decay = decay.new_empty(decay.shape)
        grad_hidden = grad_output if ctx.raw_hidden_adjoint else grad_output.new_empty(grad_output.shape)
        scale_partials = decay.new_empty((batch * chunks, heads, token_tiles)) if hidden is not None else None
        hidden_values = grad_output if hidden is None else hidden
        _epilogue_backward_kernel[(batch * chunks * heads, token_tiles)](
            grad_output,
            off,
            decay,
            hidden_values,
            scale,
            grad_diag,
            grad_off,
            grad_decay,
            None if ctx.raw_hidden_adjoint else grad_hidden,
            grad_decay if scale_partials is None else scale_partials,
            chunks,
            length,
            heads,
            heads_per_group,
            chunk_size,
            features,
            *grad_output.stride(),
            *off.stride(),
            *decay.stride(),
            *hidden_values.stride(),
            scale.stride(0),
            _TOKEN_TILE,
            triton.next_power_of_2(features),
            hidden is not None,
            num_warps=4,
            enable_fp_fusion=False,
        )
        grad_scale = None if scale_partials is None else scale_partials.sum(dim=(0, 2)).to(scale.dtype)
        if ctx.shared_hidden_adjoint:
            return grad_diag, grad_off, grad_decay, None, grad_scale, grad_hidden, None
        return grad_diag, grad_off, grad_decay, grad_hidden, grad_scale, None, None


def mamba_scan_epilogue(
    diagonal: torch.Tensor,
    raw_off: torch.Tensor,
    cumulative_decay: torch.Tensor,
    hidden_states: torch.Tensor,
    residual_scale: torch.Tensor,
    *,
    hidden_adjoint: torch.Tensor | None = None,
    raw_hidden_adjoint: bool = False,
) -> torch.Tensor:
    """Apply the per-head decay and residual to the scan. Keep raw off-diagonal groups in their native layout."""
    batch, chunks, chunk_size, heads, features = diagonal.shape
    length = hidden_states.shape[1]
    if raw_off.ndim == 5:
        raw_off = raw_off.unsqueeze(3)
    if (
        min(batch, chunks, chunk_size, heads, features, length) < 1
        or triton.cdiv(length, chunk_size) != chunks
        or raw_off.ndim != 6
        or raw_off.shape[:3] != (batch, chunks, chunk_size)
        or raw_off.shape[3] * raw_off.shape[4] != heads
        or raw_off.shape[5] != features
        or cumulative_decay.shape != (batch, heads, chunks, chunk_size)
        or hidden_states.shape != (batch, length, heads, features)
        or residual_scale.shape != (heads,)
    ):
        raise ValueError("Mamba scan epilogue operands must agree on their chunks, heads, and features.")
    if (
        not diagonal.is_cuda
        or residual_scale.device != diagonal.device
        or residual_scale.dtype not in (torch.bfloat16, torch.float32)
        or any(
            value.dtype != torch.float32 or value.device != diagonal.device
            for value in (diagonal, raw_off, cumulative_decay)
        )
    ):
        raise ValueError(
            "The Mamba scan epilogue needs CUDA FP32 operands and an FP32 or BF16 residual scale on the same GPU."
        )
    if hidden_adjoint is None:
        if raw_hidden_adjoint:
            raise ValueError("A raw residual adjoint requires the FP32 relay.")
        if hidden_states.dtype != torch.float32 or hidden_states.device != diagonal.device:
            raise ValueError("Expected FP32 residual input on the scan device.")
    else:
        if (
            hidden_states.dtype != torch.bfloat16
            or hidden_states.device != diagonal.device
            or hidden_adjoint.shape != hidden_states.shape
            or hidden_adjoint.dtype != torch.float32
            or hidden_adjoint.device != diagonal.device
        ):
            raise ValueError("Expected a BF16 residual with its FP32 adjoint on the scan device.")
        hidden_states = hidden_states.detach()
    return _MambaScanEpilogue.apply(
        diagonal, raw_off, cumulative_decay, hidden_states, residual_scale, hidden_adjoint, raw_hidden_adjoint
    )
