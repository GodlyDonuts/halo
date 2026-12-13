"""One ordered state scan for the packed Lightning norm on Hopper."""

import logging
from functools import cache
from types import SimpleNamespace

import torch
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable

from halo.kernels.fp32_matmul import bmm_fp32
from halo.kernels.mamba_scan import _record_summary_adjoint
from halo.kernels.mamba_state_projections import (
    _MambaStateSummaryWithBF16Adjoint,
    _record_bf16_off_operand,
    _state_operand,
)

logger = logging.getLogger(__name__)
_warm_reverse: dict[torch.device, frozenset] = {}
_warm: dict[torch.device, frozenset] = {}

_RUNTIME = ("chunks", "stride_batch", "stride_head")


@triton.jit
def _state_output(
    current,
    c,
    off,
    rid,
    k,
    c_stride: tl.constexpr,
    off_stride: tl.constexpr,
    order: tl.constexpr,
):
    # Both variants traverse the 128 states in their original order.
    if order == 0:
        basis = tl.load(c + k[:, None] * c_stride + k[None, :])
        projected = tl.dot(basis, tl.trans(current))
        tl.store(off + k[:, None] * off_stride + rid[None, :], projected)
    else:
        basis = tl.load(c + k[:, None] * c_stride + k[None, :])
        projected = tl.dot(current, tl.trans(basis))
        tl.store(off + k[:, None] * off_stride + rid[None, :], tl.trans(projected))


@triton.jit(do_not_specialize=_RUNTIME, do_not_specialize_on_alignment=_RUNTIME)
def _stream_state(
    left,
    b,
    c,
    decay,
    carried,
    packed,
    off,
    chunks,
    stride_batch,
    stride_head,
    block: tl.constexpr,
    order: tl.constexpr,
):
    # Interleave neighboring features of each state group to reuse the B and C panels.
    owner = tl.program_id(0)
    head = owner // (64 // block) % 64
    batch = owner // (4096 // block)
    rid = (owner % (64 // block)) * block + tl.arange(0, block)
    k = tl.arange(0, 128)
    group = head // 8
    channel = (head % 8) * 64 + rid
    first = batch * chunks * 8 + group
    left += first * 512 * 128 + channel[:, None] * 128 + k[None, :]
    b += first * 128 * 128 + k[:, None] * 128 + k[None, :]
    c += first * 128 * 128
    decay += batch * stride_batch + head * stride_head
    if off is not None:
        off += first * 128 * 512
    if packed is not None:
        packed += first * 128 * 512 + k[:, None] * 512 + channel[None, :]
    if carried is not None:
        carried += (batch * (chunks + 1) * 64 + head) * 64 * 128 + rid[:, None] * 128 + k[None, :]

    state = tl.full((block, 128), 0.0, tl.float32)
    if carried is not None:
        tl.store(carried, state)
    steps = chunks - 1 if carried is None else chunks
    for chunk in range(steps):
        operand = state.to(tl.bfloat16)
        if packed is not None:
            tl.store(packed + chunk * 8 * 128 * 512, tl.trans(operand))
        if order < 2:
            _state_output(
                operand,
                c + chunk * 8 * 128 * 128,
                off + chunk * 8 * 128 * 512,
                channel,
                k,
                128,
                512,
                order,
            )
        # Preserve the complete product rounding before the original fused multiply-add.
        a = tl.load(left + chunk * 8 * 512 * 128)
        basis = tl.load(b + chunk * 8 * 128 * 128)
        summary = tl.dot(a, basis)
        factor = tl.exp(tl.load(decay + chunk * 128))
        state = tl.fma(state, tl.full((block, 128), factor, tl.float32), summary)
        if carried is not None:
            tl.store(carried + (chunk + 1) * 64 * 64 * 128, state)
    if carried is None:
        # The cold caller discards the final state, so its last B product is unnecessary.
        operand = state.to(tl.bfloat16)
        if packed is not None:
            tl.store(packed + steps * 8 * 128 * 512, tl.trans(operand))
        if order < 2:
            _state_output(
                operand,
                c + steps * 8 * 128 * 128,
                off + steps * 8 * 128 * 512,
                channel,
                k,
                128,
                512,
                order,
            )


def emit(left, b, c, decay, history, config, *, compact=False):
    block, order, warps, stages = config
    batch, heads, chunks = decay.shape
    groups = batch * chunks * 8
    if not (
        heads == 64
        and decay.dtype == torch.float32
        and decay.stride(-1) == 128
        and chunks >= 1
        and left.shape == (groups, 512, 128)
        and b.shape == c.shape == (groups, 128, 128)
        and all(t.dtype == torch.bfloat16 and t.is_contiguous() and t.device == decay.device for t in (left, b, c))
    ):
        raise ValueError("Expected packed BF16 Lightning state operands and terminal FP32 decay.")
    packed = left.new_empty((groups, 128, 512)) if history or order == 2 else None
    if compact and order != 1:
        raise ValueError("Compact history requires the streamed state projection.")
    # The reverse product can read the same BF16 pre-chunk state as dC.
    # Without a separate history no consumer needs the final state update.
    carried = decay.new_empty((batch, chunks + 1, 64, 64, 128)) if history and not compact else None
    off = (left if compact else decay).new_empty((groups, 128, 512)) if order != 2 else None
    _stream_state[(batch * 4096 // block,)](
        left,
        b,
        c,
        decay,
        carried,
        packed,
        off,
        chunks,
        *decay.stride()[:2],
        block,
        order,
        num_warps=warps,
        num_stages=stages,
    )
    if order == 2:
        off = torch.bmm(c, packed, out_dtype=torch.float32)
    return off, carried, packed if history else None


@triton.jit
def _butterfly(x, height: tl.constexpr, sectors: tl.constexpr, stride: tl.constexpr):
    pairs = tl.permute(tl.reshape(x, (height, sectors, 2, stride)), (0, 1, 3, 2))
    a, b = tl.split(pairs)
    return a + b


@triton.jit
def _decay_sum(current, before, height: tl.constexpr, mode: tl.constexpr):
    # In the pinned four-warp implementation each lane rounds the peer's
    # product before contracting its own multiply into the first butterfly.
    lo, hi = tl.split(tl.permute(tl.reshape(current, (height, 4, 2, 16)), (0, 1, 3, 2)))
    a, b = tl.split(tl.permute(tl.reshape(before, (height, 4, 2, 16)), (0, 1, 3, 2)))
    y = tl.fma(lo, a, hi * b) if mode == 3 else tl.fma(hi, b, lo * a)
    z = _butterfly(y, height, 4, 8)
    w = _butterfly(z, height, 4, 4)
    u = _butterfly(w, height, 4, 2)
    v = _butterfly(u, height, 4, 1)
    p = _butterfly(v, height, 1, 2)
    return tl.reshape(_butterfly(p, height, 1, 1), (height,))


@triton.jit(do_not_specialize=("chunks",), do_not_specialize_on_alignment=("chunks",))
def _reverse_stream(
    grad,
    c,
    decay,
    carried,
    gs,
    partials,
    chunks,
    block: tl.constexpr,
    mode: tl.constexpr,
):
    owner = tl.program_id(0)
    row = owner // (64 // block)
    head = row % 64
    batch = row // 64
    feature = (owner % (64 // block)) * block + tl.arange(0, block)
    k = tl.arange(0, 128)
    channel = (head % 8) * 64 + feature
    first = batch * chunks * 8 + head // 8
    grad += first * 128 * 512 + k[None, :] * 512 + channel[:, None]
    c += first * 128 * 128 + k[:, None] * 128 + k[None, :]
    decay += row * chunks * 128
    coord = feature[:, None] * 128 + k[None, :]
    if carried.dtype.element_ty == tl.bfloat16:
        carried += first * 128 * 512 + k[None, :] * 512 + channel[:, None]
    else:
        carried += (batch * (chunks + 1) * 64 + head) * 64 * 128 + coord
    gs += (batch * chunks * 64 + head) * 64 * 128 + coord
    partials += row * chunks * 64 + feature
    carry = tl.full((block, 128), 0.0, tl.float32)
    # No gradient of the discarded final state. The zero initial state's VJP is also unused.
    tl.store(gs + (chunks - 1) * 64 * 64 * 128, carry.to(tl.bfloat16))
    tl.store(partials + (chunks - 1) * 64, tl.full((block,), 0.0, tl.float32))
    coeff = tl.exp(tl.load(decay + (chunks - 1) * 128))
    for i in range(chunks - 1):
        j = chunks - 1 - i
        g = tl.load(grad + j * 8 * 128 * 512)
        right = tl.load(c + j * 8 * 128 * 128)
        prod = tl.dot(g, right)
        before = tl.load(carried + (j - 1) * 64 * 64 * 128).to(tl.float32)
        carry = tl.fma(carry, tl.full((block, 128), coeff, tl.float32), prod)
        tl.store(gs + (j - 1) * 64 * 64 * 128, carry.to(tl.bfloat16))
        coeff = tl.exp(tl.load(decay + (j - 1) * 128))
        d = _decay_sum(carry, before, block, mode)
        tl.store(partials + (j - 1) * 64, coeff * d)


def _state_cotangents(grad, c, decay, carried, tile):
    batch, _, chunks = decay.shape
    expected = (batch * chunks * 8, 128, 512) if carried.dtype == torch.bfloat16 else (batch, chunks + 1, 64, 64, 128)
    if (
        carried.shape != expected
        or not carried.is_contiguous()
        or carried.device != decay.device
        or carried.dtype not in (torch.bfloat16, torch.float32)
    ):
        raise ValueError("Expected a packed BF16 or full FP32 history on the scan device.")
    if decay.stride() != (64 * chunks * 128, chunks * 128, 128):
        raise ValueError("Expected packed terminal Lightning rates.")
    summary = grad.new_empty(batch, chunks, 64, 64, 128)
    parts = decay.new_empty(batch, 64, chunks, 64)
    _reverse_stream[(batch * 4096 // tile,)](
        grad,
        c,
        decay,
        carried,
        summary,
        parts,
        chunks,
        tile,
        3,
        num_warps=4,
        num_stages=2,
        enable_fp_fusion=False,
    )
    return summary, parts.sum(dim=-1)


@cache
def _record_reverse(device: torch.device, batch: int, length: int, tile: int) -> None:
    logger.info(
        "Lightning streamed reverse state products on %s for %d x %d tokens in %d channels.",
        device,
        batch,
        length,
        tile,
    )


@cache
def warm_stream_state(device: torch.device, *, compact: bool = False) -> None:
    """Compile every admitted history and tile variant before training."""
    left = torch.zeros((16, 512, 128), device=device, dtype=torch.bfloat16)
    b = torch.zeros((16, 128, 128), device=device, dtype=torch.bfloat16)
    decay = torch.zeros((1, 64, 2, 128), device=device, dtype=torch.float32)[..., -1]
    for tile in (16, 32):
        for history in (False, True):
            emit(left, b, b, decay, history, (tile, 1, 4, 2), compact=compact)
    grad = left.view(16, 128, 512)
    history = grad if compact else torch.zeros((1, 3, 64, 64, 128), device=device, dtype=torch.float32)
    for tile in (32, 64):
        _state_cotangents(grad, b, decay, history, tile)
    _warm_reverse[device] = frozenset(_reverse_stream.device_caches[device.index][0])
    _warm[device] = frozenset(_stream_state.device_caches[device.index][0])


@cache
def _record_stream(device: torch.device, history: bool, tile: int, batch: int, length: int) -> None:
    logger.info(
        "Lightning streamed %s state products on %s for %d x %d tokens in %d channels.",
        "training" if history else "cold",
        device,
        batch,
        length,
        tile,
    )


class _StreamState(torch.autograd.Function):
    @staticmethod
    def forward(ctx, b, c, edge, decay, left, pb, pc, training, tile, compact):
        device = decay.device
        batch, _, chunks = decay.shape
        if device not in _warm or not _warm[device] or left.requires_grad:
            raise RuntimeError("The ordered state scan requires a warmed device and prepared operands.")
        u, v = _state_operand(b, pb), _state_operand(c, pc)
        if edge.dtype != torch.bfloat16 or edge.shape != left.shape or edge.device != device:
            raise ValueError("Expected a BF16 state-product relay.")
        out, carried, packed = emit(left, u, v, decay, training, (tile, 1, 4, 2), compact=compact)
        if frozenset(_stream_state.device_caches[device.index][0]) != _warm[device]:
            raise RuntimeError("New stream-state signature after load.")
        _record_stream(device, training, tile, batch, chunks * 128)
        raw = out.reshape(batch, chunks, 8, 128, 8, 64).transpose(2, 3)
        if not training:
            return raw, None
        ctx.set_materialize_grads(False)
        ctx.save_for_backward(left, u, v, decay, carried, packed)
        # Keep the native BF16 gradient edge for the scan-norm consumer.
        return raw, raw.new_empty((), dtype=torch.bfloat16).expand_as(raw)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_raw, grad_edge):
        if grad_raw is not None or grad_edge is None:
            raise RuntimeError("The ordered state scan requires the exclusive BF16 norm adjoint.")
        left, u, v, decay, carried, packed = ctx.saved_tensors
        batch, _, chunks = decay.shape
        if (
            grad_edge.shape != (batch, chunks, 128, 8, 8, 64)
            or grad_edge.dtype != torch.bfloat16
            or not grad_edge.transpose(2, 3).is_contiguous()
        ):
            raise ValueError("Expected the exclusive BF16 Lightning off-projection cotangent.")
        # Keep dC and dB as the original BF16-operand, FP32-output products.
        # Feed the dHistory product into the reverse scan without a global write.
        grad = grad_edge.transpose(2, 3).view(-1, 128, 512)
        dc = bmm_fp32(grad, packed.transpose(-2, -1)).reshape(batch, chunks, 8, 128, 128).transpose(2, 3)
        tile = 32 if batch == 1 else 64
        summary, dd = _state_cotangents(grad, v, decay, packed if carried is None else carried, tile)
        device = decay.device
        if frozenset(_reverse_stream.device_caches[device.index][0]) != _warm_reverse[device]:
            raise RuntimeError("New reverse-state signature after load.")
        _record_bf16_off_operand(device, batch, chunks * 128)
        _record_summary_adjoint(device)
        _record_reverse(device, batch, chunks * 128, tile)
        state = SimpleNamespace(
            saved_tensors=(left, u, None, None),
            groups=8,
            values_shape=(batch, chunks, 128, 64, 64),
            defer_product=True,
            relay=True,
        )
        db, _, _, ds, _, _ = _MambaStateSummaryWithBF16Adjoint.backward(state, None, summary)
        return db, dc, ds, dd, None, None, None, None, None, None


def mamba_stream_state(b, c, edge, decay, left, pb, pc, *, compact=False):
    """Stream the packed state products only for a zero initial state and norm-only consumer."""
    training = torch.is_grad_enabled()
    batch, _, chunks = decay.shape
    tile = 16 if training and batch == 1 else 32
    return _StreamState.apply(b, c, edge, decay, left, pb, pc, training, tile, compact)
