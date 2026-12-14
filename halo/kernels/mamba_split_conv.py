"""Four-tap frozen Lightning projection derivative on one Hopper GPU."""

import logging
from functools import cache

import torch
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable

from halo.env import env_flag

logger = logging.getLogger(__name__)
GATE_VIEW = env_flag("HALO_NEMOTRON_QAT_GATE_VIEW")
if GATE_VIEW and not all(
    (
        env_flag("HALO_NEMOTRON_QAT_SPLIT_CONV"),
        env_flag("HALO_NEMOTRON_MAMBA_SCAN_NORM"),
        env_flag("HALO_NEMOTRON_QAT_FP8"),
    )
):
    raise ValueError("Direct Lightning gate gradients require the frozen QAT split convolution and scan norm.")
_warmed: set[torch.device] = set()

# Each token contains a gate, three convolved fields and the time step.
_FIELDS = (4096, 4096, 1024, 1024, 64)
_PROJECTED = sum(_FIELDS)
_CONVOLVED = sum(_FIELDS[1:4])


@triton.jit
def _silu_grad(z):
    # Match the CUDA fast-math SiLU derivative used by the image. Both
    # rounding points and the device approximations need a direct GPU check.
    return tl.inline_asm_elementwise(
        """{
            .reg .f32 a,b;
            mul.ftz.f32 a, $1, 0fbfb8aa3b;
            ex2.approx.ftz.f32 a, a;
            add.ftz.f32 a, a, 0f3f800000;
            rcp.approx.ftz.f32 a, a;
            sub.ftz.f32 b, 0f3f800000, a;
            fma.rn.ftz.f32 b, $1, b, 0f3f800000;
            mul.ftz.f32 $0, a, b;
        }""",
        constraints="=f,f",
        args=[z],
        dtype=tl.float32,
        is_pure=True,
        pack=1,
    )


@triton.jit
def _window(x, dy, w, bias, result, row, channel, length, width, count: tl.constexpr, block: tl.constexpr):
    # Advance across time with a four-element register window. Each warp owns
    # adjacent channels, so neither the input nor the transpose requires atomics.
    offset = channel + tl.arange(0, block)
    w0 = tl.load(w + offset * 4).to(tl.float32)
    w1 = tl.load(w + offset * 4 + 1).to(tl.float32)
    w2 = tl.load(w + offset * 4 + 2).to(tl.float32)
    w3 = tl.load(w + offset * 4 + 3).to(tl.float32)
    b = tl.load(bias + offset).to(tl.float32)
    src = x + row * 10304 + offset
    x0 = tl.load(src - 3 * 10304, row >= 3, 0.0).to(tl.float32)
    x1 = tl.load(src - 2 * 10304, row >= 2, 0.0).to(tl.float32)
    x2 = tl.load(src - 10304, row >= 1, 0.0).to(tl.float32)
    d0 = tl.full((block,), 0.0, tl.float32)
    d1 = tl.full((block,), 0.0, tl.float32)
    d2 = tl.full((block,), 0.0, tl.float32)
    for step in tl.static_range(count + 3):
        if step < count:
            x3 = tl.load(src + step * 10304).to(tl.float32)
            incoming = tl.load(dy + (row + step) * width + tl.arange(0, block)).to(tl.float32)
        else:
            valid = row + step < length
            x3 = tl.load(src + step * 10304, valid, 0.0).to(tl.float32)
            incoming = tl.load(dy + (row + step) * width + tl.arange(0, block), valid, 0.0).to(tl.float32)
        z = tl.fma(x3, w3, tl.fma(x2, w2, tl.fma(x1, w1, tl.fma(x0, w0, b))))
        d3 = incoming * _silu_grad(z)
        if step >= 3:
            # The native convolution starts each accumulator at positive zero.
            # Its first multiply-add changes a negative zero product to positive zero.
            start = tl.fma(d0, w3, tl.full((block,), 0.0, tl.float32))
            dx = tl.fma(d3, w0, tl.fma(d2, w1, tl.fma(d1, w2, start)))
            tl.store(result + (row + step - 3) * 10304 + 4096 + offset, dx.to(tl.bfloat16))
        d0, d1, d2 = d1, d2, d3
        x0, x1, x2 = x1, x2, x3


@triton.jit(do_not_specialize=["length"], do_not_specialize_on_alignment=["length"])
def _projected_dx(x, w, bias, gate, hidden, b, c, dt, out, length, rows: tl.constexpr, block: tl.constexpr):
    tl.static_assert(1024 % block == 0)
    row = tl.program_id(0) * rows
    ch = tl.program_id(1) * block
    base = tl.program_id(2) * length
    dest = out + base * 10304
    if ch < 6144:
        if ch < 4096:
            dy = hidden + base * 4096 + ch
            width = 4096
        else:
            dy = b + base * 1024 + ch - 4096 if ch < 5120 else c + base * 1024 + ch - 5120
            width = 1024
        _window(x + base * 10304, dy, w, bias, dest, row, ch, length, width, rows, block)
    else:
        rr = row + tl.arange(0, rows)[:, None]
        if gate is not None:
            col = ch - 6144 + tl.arange(0, block)[None, :]
            if ch < 10240:
                tl.store(dest + rr * 10304 + col, tl.load(gate + (base + rr) * 4096 + col))
                return
        cc = tl.arange(0, 64)[None, :]
        tl.store(dest + rr * 10304 + 10240 + cc, tl.load(dt + (base + rr) * 64 + cc))


def gate_gradient(gate):
    """Reserve projection storage at the gate producer for the sibling fields in backward."""
    if not GATE_VIEW:
        return gate.new_empty(gate.shape)
    owner = gate.new_empty((*gate.shape[:-1], _PROJECTED))
    owner._lightning_gate_storage = True
    return owner[..., :4096]


def _destination(grad, batch, length):
    owner = grad._base
    if (
        owner is None
        or not getattr(owner, "_lightning_gate_storage", False)
        or owner.shape != (batch, length, _PROJECTED)
        or not owner.is_contiguous()
        or owner.requires_grad
        or owner.storage_offset() != 0
        or grad.storage_offset() != 0
        or grad.stride() != owner.stride()
        or owner.untyped_storage().nbytes() != owner.numel() * owner.element_size()
    ):
        raise RuntimeError("Expected the original gate view of the Lightning projection gradient.")
    return owner


@cache
def _gate_notice(device):
    logger.info("Lightning placed the gate derivative in the projection gradient on %s.", device)


def _launch(x, w, bias, grads):
    batch, length, channels = x.shape
    if (
        channels != _CONVOLVED
        or x.stride()[1:] != (_PROJECTED, 1)
        or (batch != 1 and x.stride(0) != length * _PROJECTED)
        or length % 128
        or batch * length > 32768
        or w.shape != (_CONVOLVED, 4)
        or bias.shape != (_CONVOLVED,)
        or not w.is_contiguous()
        or not bias.is_contiguous()
        or not all(
            t is not None and t.device == x.device and t.dtype == torch.bfloat16 and t.data_ptr() % 16 == 0
            for t in (x, w, bias, *grads)
        )
        or any(t.shape != (batch, length, n) for t, n in zip(grads, _FIELDS, strict=True))
        or any(not t.is_contiguous() for t in grads[int(GATE_VIEW) :])
    ):
        raise RuntimeError("Expected aligned Lightning split gradients and a strided four-tap convolution input.")
    if GATE_VIEW:
        out = _destination(grads[0], batch, length)
        # Gate lanes have already been written. Remaining programs write disjoint spans.
        grads = (None, *grads[1:])
        channels = _CONVOLVED
    else:
        out = x.new_empty((batch, length, _PROJECTED))
        channels = 10240
    rows, block = 16, 256
    _projected_dx[(length // rows, channels // block + 1, batch)](
        x,
        w,
        bias,
        *grads,
        out,
        length,
        rows,
        block,
        num_warps=4,
        num_stages=1,
        enable_fp_fusion=False,
    )
    return out


@cache
def _record(device, batch, length):
    logger.info(
        "Lightning combined frozen convolution and both gradient joins at %d x %d on %s.", batch, length, device
    )


class _ProjectedConv(torch.autograd.Function):
    @staticmethod
    def forward(ctx, projected, weight, bias, convolution):
        gate, x, dt = projected.split((4096, _CONVOLVED, 64), -1)
        result = convolution(x.transpose(1, 2), weight, bias, activation="silu").transpose(1, 2)
        if result.shape != x.shape or result.dtype != x.dtype or not result.is_contiguous():
            raise RuntimeError("Expected the channel-last Lightning convolution.")
        ctx.save_for_backward(x, weight, bias)
        ctx.set_materialize_grads(False)
        return gate, *result.split(_FIELDS[1:4], -1), dt

    @staticmethod
    @once_differentiable
    def backward(ctx, *grads):
        x, weight, bias = ctx.saved_tensors
        result = _launch(x, weight, bias, grads)
        if GATE_VIEW:
            _gate_notice(x.device)
        _record(x.device, x.size(0), x.size(1))
        return result, None, None, None


def projected_conv(projected, weight, bias, convolution):
    """Preserve the ordinary Halo convolution in forward and specialize its frozen derivative."""
    if (
        projected.device not in _warmed
        or projected.ndim != 3
        or projected.shape[-1] != _PROJECTED
        or projected.dtype != torch.bfloat16
        or not projected.is_contiguous()
        or weight.requires_grad
        or bias is None
        or bias.requires_grad
        or weight.shape != (_CONVOLVED, 4)
        or bias.shape != (_CONVOLVED,)
        or any(
            t.device != projected.device or t.dtype != projected.dtype or not t.is_contiguous() for t in (weight, bias)
        )
    ):
        raise RuntimeError("The split adjoint requires a warmed frozen BF16 Lightning mixer.")
    return _ProjectedConv.apply(projected, weight, bias, convolution)


def warm_projected_conv(device):
    """Warm the one shape-independent specialization before a training step or CUDA capture."""
    if device in _warmed:
        return
    if device.type != "cuda" or torch.cuda.get_device_capability(device) != (9, 0):
        raise RuntimeError("The frozen split adjoint requires a Hopper GPU.")
    projected = torch.zeros((1, 128, _PROJECTED), device=device, dtype=torch.bfloat16)
    x = projected[..., 4096:10240]
    _launch(
        x,
        projected.new_zeros((_CONVOLVED, 4)),
        projected.new_zeros((_CONVOLVED,)),
        (gate_gradient(projected[..., :4096]).zero_(), *(projected.new_zeros((1, 128, n)) for n in _FIELDS[1:])),
    )
    _warmed.add(device)
