"""Combine the three expert input adjoints, frozen RMSNorm and residual in one Hopper pass."""

import torch
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable

from halo.env import env_flag

EXPERT_NORM = env_flag("HALO_NEMOTRON_QAT_EXPERT_NORM")
_WIDTH = 2688
_ready = set()


@triton.jit
def _expert_norm_vjp(x, weight, inv, residual, routed, gate, shared, result, width: tl.constexpr, block: tl.constexpr):
    row = tl.program_id(0)
    j = tl.arange(0, block)
    valid = j < width
    ptr = row * width + j
    # Keep the two BF16 joins in the native order of the three autograd edges.
    a = tl.load(shared + ptr, valid, 0).to(tl.float32)
    b = tl.load(routed + ptr, valid, 0).to(tl.float32)
    c = tl.load(gate + ptr, valid, 0).to(tl.float32)
    first = (a + b).to(tl.bfloat16).to(tl.float32)
    dy = (first + c).to(tl.bfloat16).to(tl.float32)
    rstd = tl.load(inv + row)
    value = tl.load(x + ptr, valid, 0).to(tl.float32)
    w = tl.load(weight + j, valid, 0).to(tl.float32)
    dwx = dy * w
    proj = value * rstd
    dot = tl.sum(dwx * proj, 0)
    dx = ((rstd / width) * (width * dwx - proj * dot)).to(tl.bfloat16)
    skip = tl.load(residual + ptr, valid, 0).to(tl.float32)
    tl.store(result + ptr, skip + dx.to(tl.float32), valid)


def _join(x, weight, inv, residual, routed, gate, shared):
    if not all(
        t is not None and t.shape == x.shape and t.dtype == x.dtype and t.is_contiguous() and t.device == x.device
        for t in (residual, routed, gate, shared)
    ):
        raise RuntimeError("Expected all four contiguous Lightning gradient branches.")
    out = torch.empty_like(x)
    _expert_norm_vjp[(x.numel() // _WIDTH,)](
        x, weight, inv, residual, routed, gate, shared, out, _WIDTH, 4096, num_warps=4
    )
    return out


def _native(x, weight, eps):
    with torch.autocast("cuda", enabled=False):
        y, inv = torch.ops.aten._fused_rms_norm.default(x, [_WIDTH], weight, eps)
    if inv.dtype != torch.float32 or not inv.is_contiguous() or inv.numel() * _WIDTH != x.numel():
        raise RuntimeError("Expected the native FP32 inverse RMS for every hidden row.")
    return y, inv


class _ExpertInputs(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight, eps):
        y, inv = _native(x, weight, eps)
        ctx.set_materialize_grads(False)
        ctx.save_for_backward(x, weight, inv)
        # A repeated Tensor handle collapses every derivative into the last output slot.
        # Distinct views keep separate autograd edges without another activation buffer.
        return x, y, y.view_as(y), y.view_as(y)

    @staticmethod
    @once_differentiable
    def backward(ctx, residual, routed, gate, shared):
        x, weight, inv = ctx.saved_tensors
        return _join(x, weight, inv, residual, routed, gate, shared), None, None


def expert_inputs(x, norm):
    """Give routed, gate and shared branches their own edge to the same normalized BF16 rows."""
    w = norm.weight
    if (
        x.device not in _ready
        or x.dtype != torch.bfloat16
        or x.ndim != 3
        or x.size(-1) != _WIDTH
        or not x.is_contiguous()
        or not x.requires_grad
        or not torch.is_grad_enabled()
        or type(norm).__name__ != "NemotronHRMSNorm"
        or getattr(norm, "native_rms_casting_mode", None) != "gemma"
        or not getattr(norm, "with_scale", True)
        or not norm.training
        or w.requires_grad
        or w.device != x.device
        or w.shape != (_WIDTH,)
        or w.dtype != x.dtype
        or not w.is_contiguous()
        or norm._forward_hooks
        or norm._forward_pre_hooks
        or norm._backward_hooks
        or norm._backward_pre_hooks
    ):
        raise RuntimeError("Expected warmed, unobserved frozen native Lightning RMSNorm during replay.")
    return _ExpertInputs.apply(x, w, norm.variance_epsilon)


def warm_expert_inputs(device):
    """Compile with the same dtypes and alignments as the checkpoint replay."""
    if device.type != "cuda" or torch.cuda.get_device_capability(device) != (9, 0):
        raise ValueError("Lightning expert RMSNorm requires Hopper.")
    x = torch.zeros((1, 8, _WIDTH), device=device, dtype=torch.bfloat16)
    w = x.new_ones(_WIDTH)
    y, inv = _native(x, w, 1e-5)
    _join(x, w, inv, x, y, y, y)
    _ready.add(x.device)
