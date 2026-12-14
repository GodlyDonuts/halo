"""Fuse the FP32 state and diagonal adjoints into Lightning input scaling."""

from __future__ import annotations

import logging
from functools import cache

import torch
import triton
import triton.language as tl

logger = logging.getLogger(__name__)


@cache
def _record_product(device: torch.device, batch: int, length: int) -> None:
    logger.info("Lightning fused the state product on %s for %d x %d tokens.", device, batch, length)


_TILE = 64
_RUNTIME = (
    "chunks",
    "length",
    "value_batch",
    "value_chunk",
    "value_token",
    "value_head",
    "value_feature",
    "rate_batch",
    "rate_head",
    "rate_chunk",
    "rate_token",
    "diag_batch",
    "diag_chunk",
    "diag_token",
    "diag_head",
    "diag_feature",
    "hidden_batch",
    "hidden_token",
    "hidden_head",
    "hidden_feature",
    "step_batch",
    "step_token",
    "step_head",
    "residual_batch",
    "residual_token",
    "residual_head",
    "residual_feature",
    "scale_stride",
)


@triton.jit
def _add_halves(values, rows: tl.constexpr, columns: tl.constexpr):
    halves = tl.reshape(values, (rows, 2, columns // 2))
    a, b = tl.split(tl.permute(halves, (0, 2, 1)))
    return a + b


@triton.jit
def _feature_sum_tree(values, rows: tl.constexpr):
    # Match PyTorch's contiguous FP32 sum over 64 features at the Lightning row shape.
    a = _add_halves(values, rows, 64)
    b = _add_halves(a, rows, 32)
    c = _add_halves(b, rows, 16)
    d = _add_halves(c, rows, 8)
    e = _add_halves(d, rows, 4)
    return tl.reshape(_add_halves(e, rows, 2), (rows,))


@triton.jit
def _decay_sum(values, rows: tl.constexpr):
    # Match the separate state-decay reduction on Hopper. Each of eight
    # partials visits every eighth feature, then merges with peers at XOR 1, 4, 2.
    halves = tl.reshape(values, (rows, 2, 32))
    lo, hi = tl.split(tl.permute(halves, (0, 2, 1)))
    a, b = tl.split(tl.permute(tl.reshape(lo, (rows, 2, 16)), (0, 2, 1)))
    c, d = tl.split(tl.permute(tl.reshape(hi, (rows, 2, 16)), (0, 2, 1)))
    v0, v1 = tl.split(tl.permute(tl.reshape(a, (rows, 2, 8)), (0, 2, 1)))
    v2, v3 = tl.split(tl.permute(tl.reshape(b, (rows, 2, 8)), (0, 2, 1)))
    v4, v5 = tl.split(tl.permute(tl.reshape(c, (rows, 2, 8)), (0, 2, 1)))
    v6, v7 = tl.split(tl.permute(tl.reshape(d, (rows, 2, 8)), (0, 2, 1)))
    partial = v0 + v1 + v2 + v3 + v4 + v5 + v6 + v7
    even, odd = tl.split(tl.reshape(partial, (rows, 4, 2)))
    pairs = _add_halves(even + odd, rows, 4)
    return tl.reshape(_add_halves(pairs, rows, 2), (rows,))


@triton.jit(do_not_specialize=_RUNTIME, do_not_specialize_on_alignment=_RUNTIME)
def _merge_state_input_vjp(
    values,
    decay,
    state_grad,
    basis,
    diag_grad,
    hidden,
    dt,
    residual_grad,
    residual_scale,
    d_hidden,
    d_step,
    d_decay,
    chunks,
    length,
    value_batch,
    value_chunk,
    value_token,
    value_head,
    value_feature,
    rate_batch,
    rate_head,
    rate_chunk,
    rate_token,
    diag_batch,
    diag_chunk,
    diag_token,
    diag_head,
    diag_feature,
    hidden_batch,
    hidden_token,
    hidden_head,
    hidden_feature,
    step_batch,
    step_token,
    step_head,
    residual_batch,
    residual_token,
    residual_head,
    residual_feature,
    scale_stride,
    heads: tl.constexpr,
    features: tl.constexpr,
    tokens: tl.constexpr,
    token_tile: tl.constexpr,
    feature_tile: tl.constexpr,
):
    # Eight consecutive heads reuse the same packed state basis.
    head = tl.program_id(0)
    batch_chunk = tl.program_id(1).to(tl.int64)
    batch, chunk = batch_chunk // chunks, batch_chunk % chunks
    token = tl.program_id(2) * token_tile + tl.arange(0, token_tile)
    feature = tl.arange(0, feature_tile)
    position = chunk * tokens + token
    in_chunk = token < tokens
    live_scan = in_chunk[:, None] & (feature[None, :] < features)
    live_token = in_chunk & (position < length)
    live_hidden = live_token[:, None] & (feature[None, :] < features)
    value_offset = batch * value_batch + chunk * value_chunk + head * value_head
    value_offset += token[:, None] * value_token + feature[None, :] * value_feature
    state_offset = ((batch_chunk * heads + head) * features + feature[None, :]) * tokens + token[:, None]
    rate_offset = batch * rate_batch + head * rate_head + chunk * rate_chunk + token * rate_token
    if values is not None:
        x = tl.load(values + value_offset, live_scan, 0.0)
    if basis is None:
        g_state = tl.load(state_grad + state_offset, live_scan, 0.0)
    else:
        # One head and 128 tokens per CTA. State size and chunk length both equal 128.
        state = tl.arange(0, 128)
        group = batch_chunk * 8 + head // 8
        left = tl.load(state_grad + ((batch_chunk * heads + head) * 64 + feature[:, None]) * 128 + state[None, :])
        right = tl.load(basis + (group * 128 + token[:, None]) * 128 + state[None, :])
        g_state = tl.trans(tl.dot(left, tl.trans(right)))
    rate = tl.load(decay + rate_offset, in_chunk, 0.0)
    scan_token_head = (batch_chunk * tokens + token) * heads + head
    if values is not None:
        tl.store(d_decay + scan_token_head, tl.sum(g_state * x, axis=1), in_chunk)

    if basis is not None:
        diag_offset = scan_token_head[:, None] * features + feature[None, :]
    else:
        diag_offset = batch * diag_batch + chunk * diag_chunk + head * diag_head
        diag_offset += token[:, None] * diag_token + feature[None, :] * diag_feature
    g_diag = tl.load(diag_grad + diag_offset, live_hidden, 0.0).to(tl.float32)
    g = g_diag + g_state * rate[:, None]

    if basis is not None:
        hidden_offset = ((batch_chunk * tokens + token[:, None]) * 6144 + head * features) + feature[None, :]
        residual_offset = diag_offset
    else:
        hidden_offset = batch * hidden_batch + head * hidden_head
        hidden_offset += position[:, None] * hidden_token + feature[None, :] * hidden_feature
        residual_offset = batch * residual_batch + head * residual_head
        residual_offset += position[:, None] * residual_token + feature[None, :] * residual_feature
    step_offset = batch * step_batch + head * step_head + position * step_token
    step = tl.load(dt + step_offset, live_token, 0.0)
    source = tl.load(hidden + hidden_offset, live_hidden, 0.0).to(tl.float32)
    if values is None:
        scaled = source * step[:, None]
        terms = g_state * scaled
        if basis is not None:
            # Batch-one 8K already used the merged gradient on the control.
            if (length == 8192) & (tl.num_programs(1) == chunks):
                total = tl.sum(terms, axis=1)
            else:
                total = _decay_sum(terms, token_tile)
        else:
            total = tl.sum(terms, axis=1)
        tl.store(d_decay + scan_token_head, total, in_chunk)
    residual = tl.load(residual_grad + residual_offset, live_hidden, 0.0).to(tl.float32)
    scale = tl.load(residual_scale + head * scale_stride).to(tl.float32)
    residual = residual * scale
    output = ((batch * length + position[:, None]) * heads + head) * features + feature[None, :]
    tl.store(d_hidden + output, (g * step[:, None] + residual).to(tl.bfloat16), live_hidden)
    products = g * source
    dt_destination = (batch * length + position) * heads + head
    tl.store(d_step + dt_destination, _feature_sum_tree(products, token_tile), live_token)


def mamba_state_input_vjp(
    values: torch.Tensor | None,
    decay: torch.Tensor,
    state_grad: torch.Tensor,
    diag_grad: torch.Tensor,
    hidden: torch.Tensor,
    dt: torch.Tensor,
    residual_grad: torch.Tensor,
    residual_scale: torch.Tensor,
    basis: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Join the state, diagonal, and residual adjoints before rounding the input gradient to BF16."""
    layout = diag_grad if values is None else values
    batch, chunks, tokens, heads, features = layout.shape
    length = hidden.shape[1]
    if basis is not None and (
        values is not None
        or heads != 64
        or hidden.stride()[1:] != (6144, 64, 1)
        or (batch > 1 and hidden.stride(0) != length * 6144)
        or basis.shape != (batch, chunks, 8, 128, 128)
        or basis.dtype != torch.bfloat16
        or not basis.is_contiguous()
        or basis.device != hidden.device
    ):
        raise ValueError("Expected the prepared BF16 Lightning state basis.")
    if (
        hidden.shape != (batch, length, heads, features)
        or dt.shape != (batch, length, heads)
        or residual_grad.shape != hidden.shape
        or diag_grad.shape != layout.shape
        or (values is None and length != chunks * tokens)
        or decay.shape != (batch, heads, chunks, tokens)
        or tokens != 128
        or features != 64
        or triton.cdiv(length, tokens) != chunks
        or not state_grad.is_contiguous()
        or state_grad.numel() != layout.numel()
        or state_grad.shape != (batch * chunks * 8, heads // 8 * features, tokens)
        or residual_scale.shape != (heads,)
        or residual_scale.dtype not in (torch.bfloat16, torch.float32)
        or hidden.dtype != torch.bfloat16
        or not hidden.is_cuda
        or any(
            t.device != hidden.device
            for t in (layout, decay, state_grad, diag_grad, dt, residual_grad, residual_scale)
        )
        or state_grad.dtype != (torch.float32 if basis is None else torch.bfloat16)
        or any(t.dtype != torch.float32 for t in (decay, dt))
        or diag_grad.dtype != layout.dtype
        or residual_grad.dtype != layout.dtype
        or (layout.dtype != torch.float32 and (basis is None or layout.dtype != torch.bfloat16))
    ):
        raise ValueError(
            "Expected the native padded Lightning layout, feature-major FP32 BMM adjoint or packed BF16 state operand, and BF16 hidden."
        )
    if basis is not None:
        diag_grad = diag_grad.contiguous()
        residual_grad = residual_grad.contiguous()
    d_hidden = hidden.new_empty(hidden.shape)
    d_step = dt.new_empty(dt.shape)
    d_decay = decay.new_empty((batch, chunks, tokens, heads))
    block = 128 if basis is not None else _TILE
    _merge_state_input_vjp[(heads, batch * chunks, triton.cdiv(tokens, block))](
        values,
        decay,
        state_grad,
        basis,
        diag_grad,
        hidden,
        dt,
        residual_grad,
        residual_scale,
        d_hidden,
        d_step,
        d_decay,
        chunks,
        length,
        *layout.stride(),
        *decay.stride(),
        *diag_grad.stride(),
        *hidden.stride(),
        *dt.stride(),
        *residual_grad.stride(),
        residual_scale.stride(0),
        heads,
        features,
        tokens,
        block,
        _TILE,
        num_warps=8 if basis is not None else 4,
        enable_fp_fusion=False,
    )
    if basis is not None and length > 256:
        _record_product(hidden.device, batch, length)
    return d_hidden, d_step, d_decay.permute(0, 3, 1, 2)
