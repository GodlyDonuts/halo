"""Mamba input scaling and the FP32 merge of its scan and residual adjoints."""

from __future__ import annotations

from functools import cache

import torch
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable

from halo.kernels.fp32_matmul import bmm_fp32
from halo.kernels.mamba_epilogue import mamba_scan_epilogue
from halo.kernels.mamba_state_projections import _launch_state_decay
from halo.kernels.mamba_state_relay import mamba_state_input_vjp

_HEADS = 64
_WIDTH = 64
_STATE_GROUPS = 8
_STATE_CHUNK = 128
_RUNTIME = (
    "tokens",
    "h_batch",
    "h_token",
    "h_head",
    "dt_batch",
    "dt_token",
    "dt_head",
    "dx_batch",
    "dx_token",
    "dx_head",
    "dr_batch",
    "dr_token",
    "dr_head",
)


@triton.jit(do_not_specialize=_RUNTIME, do_not_specialize_on_alignment=_RUNTIME)
def _input_scaling_kernel(
    h,
    dt,
    x,
    grad_scaled,
    grad_residual,
    grad_hidden,
    dt_products,
    tokens,
    h_batch,
    h_token,
    h_head,
    dt_batch,
    dt_token,
    dt_head,
    dx_batch,
    dx_token,
    dx_head,
    dr_batch,
    dr_token,
    dr_head,
    heads: tl.constexpr,
    width: tl.constexpr,
    backward: tl.constexpr,
):
    token = tl.program_id(0)
    batch = tl.program_id(1).to(tl.int64)
    head, feature = tl.arange(0, heads), tl.arange(0, width)
    flat_row = (batch * tokens + token) * heads + head
    offset = flat_row[:, None] * width + feature[None, :]
    h_offset = batch * h_batch + token * h_token + head * h_head
    dt_offset = batch * dt_batch + token * dt_token + head * dt_head
    source = tl.load(h + h_offset[:, None] + feature[None, :]).to(tl.float32)
    step = tl.load(dt + dt_offset)
    if backward:
        dx_offset = batch * dx_batch + token * dx_token + head * dx_head
        dr_offset = batch * dr_batch + token * dr_token + head * dr_head
        dx = tl.load(grad_scaled + dx_offset[:, None] + feature[None, :])
        residual = tl.load(grad_residual + dr_offset[:, None] + feature[None, :])
        tl.store(grad_hidden + offset, (dx * step[:, None] + residual).to(tl.bfloat16))
        tl.store(dt_products + offset, dx * source)
    else:
        tl.store(x + offset, source * step[:, None])


def _launch(hidden, dt, grad_scaled=None, grad_residual=None):
    batch, tokens, heads, width = hidden.shape
    backward = grad_scaled is not None
    scaled = None if backward else dt.new_empty(hidden.shape)
    dh = hidden.new_empty(hidden.shape) if backward else None
    dt_products = dt.new_empty(hidden.shape) if backward else None
    _input_scaling_kernel[(tokens, batch)](
        hidden,
        dt,
        scaled,
        grad_scaled,
        grad_residual,
        dh,
        dt_products,
        tokens,
        *hidden.stride()[:-1],
        *dt.stride(),
        *(grad_scaled.stride()[:-1] if backward else (0, 0, 0)),
        *(grad_residual.stride()[:-1] if backward else (0, 0, 0)),
        heads,
        width,
        backward,
        num_warps=4,
        enable_fp_fusion=False,
    )
    if backward:
        return dh, dt_products.sum(dim=-1)
    return scaled


class _MambaInputScaling(torch.autograd.Function):
    @staticmethod
    def forward(ctx, hidden, dt):
        ctx.set_materialize_grads(False)
        ctx.save_for_backward(hidden, dt)
        scaled = _launch(hidden, dt)
        # The broadcast scalar carries the residual adjoint without allocating an FP32 input plane.
        return scaled, scaled.new_zeros(()).expand(hidden.shape)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_scaled, grad_residual):
        hidden, dt = ctx.saved_tensors
        want_hidden, want_dt = ctx.needs_input_grad
        return _scaling_backward(hidden, dt, grad_scaled, grad_residual, want_hidden, want_dt)


def _scaling_backward(hidden, dt, grad_scaled, grad_residual, want_hidden, want_dt):
    if grad_scaled is None or grad_residual is None or grad_scaled.stride(-1) != 1 or grad_residual.stride(-1) != 1:
        dh = grad_residual
        ddt = None
        if grad_scaled is not None:
            if want_hidden:
                scan = grad_scaled * dt[..., None]
                dh = scan if dh is None else scan + dh
            if want_dt:
                ddt = (grad_scaled * hidden.float()).sum(dim=-1)
        return dh.to(hidden.dtype) if want_hidden and dh is not None else None, ddt

    dh, ddt = _launch(hidden, dt, grad_scaled, grad_residual)
    return dh if want_hidden else None, ddt if want_dt else None


def scale_mamba_input(hidden: torch.Tensor, dt: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Return the scaled input and a view that receives the FP32 residual adjoint."""
    if (
        hidden.ndim != 4
        or hidden.shape[-2:] != (_HEADS, _WIDTH)
        or hidden.dtype != torch.bfloat16
        or hidden.stride(-1) != 1
        or not hidden.is_cuda
        or dt.shape != hidden.shape[:-1]
        or dt.dtype != torch.float32
        or dt.device != hidden.device
    ):
        raise ValueError("Mamba input scaling needs unit-stride BF16 features and matching FP32 rates on CUDA.")
    return _MambaInputScaling.apply(hidden, dt)


@cache
def warm_mamba_input_scaling(device: torch.device, residual_dtype: torch.dtype) -> None:
    """Warm the BF16 input footprints of forward scaling, epilogue, and backward."""
    tokens, chunks, groups, chunk = 129, 2, 8, 128
    capacity = torch.zeros((1, tokens, 6144), dtype=torch.bfloat16, device=device)
    hidden = capacity[..., : _HEADS * _WIDTH].unflatten(-1, (_HEADS, _WIDTH)).requires_grad_()
    dt = torch.ones((1, tokens, _HEADS), dtype=torch.float32, device=device, requires_grad=True)
    diag = dt.new_zeros((1, chunks, chunk, _HEADS, _WIDTH))
    raw_off = dt.new_zeros((1, chunks, groups, chunk, _HEADS // groups, _WIDTH)).transpose(2, 3)
    decay = dt.new_zeros((1, _HEADS, chunks, chunk))
    with torch.enable_grad(), torch.autocast(device.type, enabled=False):
        for train_scale in (False, True):
            scale = hidden.new_ones(_HEADS, dtype=residual_dtype, requires_grad=train_scale)
            scaled, residual = scale_mamba_input(hidden, dt)
            output = mamba_scan_epilogue(diag, raw_off, decay, hidden, scale, hidden_adjoint=residual)
            inputs = (hidden, dt, scale) if train_scale else (hidden, dt)
            grad = torch.ones_like(scaled)
            torch.autograd.grad((scaled, output), inputs, (grad, grad))


_PACK_RUNTIME = (
    "chunks",
    "step_batch",
    "step_token",
    "step_head",
    "rate_batch",
    "rate_head",
    "rate_chunk",
    "rate_token",
)


@triton.jit(do_not_specialize=_PACK_RUNTIME, do_not_specialize_on_alignment=_PACK_RUNTIME)
def _prepare_scan_kernel(
    hidden,
    b,
    c,
    step,
    rate,
    diagonal,
    summary,
    packed_b,
    packed_c,
    chunks,
    step_batch,
    step_token,
    step_head,
    rate_batch,
    rate_head,
    rate_chunk,
    rate_token,
    rows: tl.constexpr,
):
    # Each head owns 64 features of X and 16 disjoint channels of its group's B and C.
    bc = tl.program_id(0).to(tl.int64)
    batch, chunk = bc // chunks, bc % chunks
    head = tl.program_id(1)
    t = tl.program_id(2) * rows + tl.arange(0, rows)
    absolute = bc * 128 + t
    position = chunk * 128 + t
    f = tl.arange(0, 64)
    h = tl.load(hidden + absolute[:, None] * 6144 + head * 64 + f[None, :]).to(tl.float32)
    dt = tl.load(step + batch * step_batch + position * step_token + head * step_head)
    v = h * dt[:, None]
    owner = bc * 64 + head
    tl.store(diagonal + (owner * 128 + t[:, None]) * 64 + f[None, :], v.to(tl.bfloat16))
    if summary is not None:
        # The state product must use the unrounded v.
        d = tl.load(rate + batch * rate_batch + head * rate_head + chunk * rate_chunk + t * rate_token)
        tl.store(summary + (owner * 64 + f[None, :]) * 128 + t[:, None], (v * d[:, None]).to(tl.bfloat16))
    lane = tl.arange(0, 16)
    src = absolute[:, None] * 6144 + head * 16 + lane[None, :]
    dst = ((bc * 8 + head // 8) * 128 + t[:, None]) * 128 + (head % 8) * 16 + lane[None, :]
    tl.store(packed_b + dst, tl.load(b + src))
    tl.store(packed_c + dst, tl.load(c + src))


def _prepare_scan(hidden, b, c, dt, decay, *, inline_summary=False):
    batch, length, heads, width = hidden.shape
    chunks = length // 128
    if (
        length == 0
        or length % 128
        or (heads, width) != (64, 64)
        or hidden.stride()[1:] != (6144, 64, 1)
        or any(t.shape != (batch, length, 8, 128) or t.stride()[1:] != (6144, 128, 1) for t in (b, c))
        or any(
            t.dtype != torch.bfloat16 or t.device != hidden.device or (batch > 1 and t.stride(0) != length * 6144)
            for t in (hidden, b, c)
        )
        or dt.shape != (batch, length, 64)
        or decay.shape != (batch, 64, chunks, 128)
        or any(t.dtype != torch.float32 or t.device != hidden.device for t in (dt, decay))
    ):
        raise ValueError("Expected aligned Lightning convolution slices and FP32 step and state decay.")
    diag = hidden.new_empty((batch, chunks, heads, 128, width))
    summary = None if inline_summary else hidden.new_empty((batch * chunks * 8, 512, 128))
    bp = hidden.new_empty((batch, chunks, 8, 128, 128))
    cp = torch.empty_like(bp)
    rows = 32
    _prepare_scan_kernel[(batch * chunks, heads, 128 // rows)](
        hidden,
        b,
        c,
        dt,
        decay,
        diag,
        summary,
        bp,
        cp,
        chunks,
        *dt.stride(),
        *decay.stride(),
        rows,
        num_warps=4,
        enable_fp_fusion=False,
    )
    return diag, summary, bp, cp


class _MambaScalingWithStateRelay(torch.autograd.Function):
    @staticmethod
    def forward(ctx, hidden, dt, decay, residual_scale, b=None, c=None, compact=False, inline_summary=False):
        ctx.set_materialize_grads(False)
        if b is not None:
            if inline_summary and not compact:
                raise ValueError("Unmaterialized state operands require compact Lightning.")
            diag, summary, bp, cp = _prepare_scan(hidden, b, c, dt, decay, inline_summary=inline_summary)
            ctx.mark_non_differentiable(diag, bp, cp, *((summary,) if summary is not None else ()))
            ctx.save_for_backward(hidden, dt, decay, residual_scale, None, bp)
            edge = dt.new_empty
            scan_edge = hidden.new_empty if compact else edge
            return (
                scan_edge(()).expand_as(hidden),
                scan_edge(()).expand_as(hidden),
                hidden.new_empty(()).expand(bp.size(0) * bp.size(1) * bp.size(2), 512, 128),
                edge(()).expand_as(b),
                edge(()).expand_as(c),
                diag,
                summary,
                bp,
                cp,
            )
        scaled = _launch(hidden, dt)
        ctx.save_for_backward(hidden, dt, decay, residual_scale, scaled, None)
        residual_adjoint = scaled.new_zeros(()).expand(hidden.shape)
        batch, tokens, heads, width = hidden.shape
        # The state summary sends its FP32 BMM adjoint in feature-major order.
        state_adjoint = scaled.new_zeros(()).expand(
            batch * (tokens // _STATE_CHUNK) * _STATE_GROUPS, heads // _STATE_GROUPS * width, _STATE_CHUNK
        )
        return scaled, residual_adjoint, state_adjoint

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_diagonal, grad_residual, grad_states, *extra):
        hidden, dt, decay, scale, scaled, basis = ctx.saved_tensors
        values = scaled.unflatten(1, (-1, _STATE_CHUNK)) if scaled is not None else None
        want_hidden, want_dt, want_decay = ctx.needs_input_grad[:3]
        if grad_diagonal is None or grad_residual is None or grad_states is None:
            # A loss on the final state alone bypasses the diagonal and scan output.
            ddecay = None
            if grad_states is not None:
                if basis is not None:
                    grad_states = bmm_fp32(grad_states, basis.flatten(0, 2).transpose(-2, -1))
                if values is None:
                    values = _launch(hidden, dt).unflatten(1, (-1, _STATE_CHUNK))
                grad_state_values, ddecay = _launch_state_decay(values, decay, _STATE_GROUPS, grad_scaled=grad_states)
                grad_state_values = grad_state_values.flatten(1, 2)
                grad_diagonal = grad_state_values if grad_diagonal is None else grad_diagonal + grad_state_values
            if grad_residual is not None:
                grad_residual = grad_residual * scale.float()[None, None, :, None]
            dh, ddt = _scaling_backward(hidden, dt, grad_diagonal, grad_residual, want_hidden, want_dt)
        else:
            dh, ddt, ddecay = mamba_state_input_vjp(
                values,
                decay,
                grad_states,
                grad_diagonal.unflatten(1, (-1, _STATE_CHUNK)),
                hidden,
                dt,
                grad_residual,
                scale,
                basis,
            )
        result = (dh if want_hidden else None, ddt if want_dt else None, ddecay if want_decay else None, None)
        if scaled is None:
            db, dc, *unused = extra
            if any(t is not None for t in unused):
                raise RuntimeError("Only the FP32 edges can carry scan gradients.")
            return (
                *result,
                db.bfloat16() if db is not None else None,
                dc.bfloat16() if dc is not None else None,
                None,
                None,
            )
        return result


def prepare_mamba_scan(hidden, dt, decay, scale, b, c, *, compact=False, inline_summary=False):
    """Prepare BF16 scan operands and defer the state input product to the merged backward."""
    return _MambaScalingWithStateRelay.apply(hidden, dt, decay, scale.detach(), b, c, compact, inline_summary)


def scale_mamba_state_relay(
    hidden: torch.Tensor, dt: torch.Tensor, decay: torch.Tensor, residual_scale: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Scale the input and collect the FP32 residual and state-summary adjoints."""
    return _MambaScalingWithStateRelay.apply(hidden, dt, decay, residual_scale.detach())


@cache
def warm_mamba_state_relay(device: torch.device, residual_dtype: torch.dtype) -> None:
    """Warm the merged adjoint and raw-residual epilogue for both residual training modes."""
    capacity = torch.zeros((1, _STATE_CHUNK, 6144), dtype=torch.bfloat16, device=device)
    hidden = capacity[..., :4096].unflatten(-1, (64, 64))
    dt = torch.ones((1, 128, 64), device=device, dtype=torch.float32)
    values = dt.new_zeros((1, 1, 128, 64, 64))
    decay = dt.new_zeros((1, 64, 1, 128))
    packed = dt.new_zeros((8, 512, 128))
    off = dt.new_zeros((1, 1, 8, 128, 8, 64)).transpose(2, 3)
    dy = dt.new_zeros(hidden.shape)
    with torch.enable_grad(), torch.autocast(device.type, enabled=False):
        for train_scale in (False, True):
            scale = hidden.new_ones(64, dtype=residual_dtype, requires_grad=train_scale)
            relay = dt.new_zeros((), requires_grad=True).expand(hidden.shape)
            output = mamba_scan_epilogue(
                values, off, decay, hidden, scale, hidden_adjoint=relay, raw_hidden_adjoint=True
            )
            torch.autograd.grad(output, (relay, scale) if train_scale else (relay,), dy)
        mamba_state_input_vjp(values, decay, packed, values, hidden, dt, dy, scale)
