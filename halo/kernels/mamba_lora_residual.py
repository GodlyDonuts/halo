"""Hopper's BF16 rank-32 LoRA residual for Lightning's Mamba projections."""

import logging

import torch
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable

from halo.env import env_flag
from halo.kernels.lora_rank_scale import RANK_SCALE, double_rank_inputs, warm_rank_scale
from halo.kernels.lowp.mamba_fp8 import DENSE_DTYPE, FP8_MAMBA, enabled_attention_product, mamba_input_gradient
from halo.kernels.mamba_adapter_mask import dense_dropout, warm_dense_dropout
from halo.kernels.routed_gather_dropout import _keep_pair

MAMBA_LORA_RANK = 32
MAMBA_LORA_SCALE = 2.0
_DROPOUT = 0.05
_DROPOUT_SCALE = tl.constexpr(1.0 / (1.0 - _DROPOUT))
_BLOCK_M = 64
_BLOCK_N = 128

_warmed: set[tuple[torch.device, int]] = set()
_input_adjoint_warmed: set[tuple[torch.device, int]] = set()
logger = logging.getLogger(__name__)
_logged_input_adjoint = False
_GEMM_ALPHA = env_flag("HALO_NEMOTRON_QAT_RANK_ALPHA")
if _GEMM_ALPHA and (RANK_SCALE or FP8_MAMBA != 3 or not env_flag("HALO_NEMOTRON_QAT_FP8")):
    raise ValueError("Native rank alpha requires both Lightning QAT projections with ordinary routed adjoints.")
_alpha_widths: set[tuple[bool, int]] = set()
ATTENTION_MASK = env_flag("HALO_NEMOTRON_QAT_ATTENTION_MASK")
_attention_logged = False
_DENSE_MASK = env_flag("HALO_NEMOTRON_QAT_DENSE_MASK")
if ATTENTION_MASK and not _DENSE_MASK:
    raise ValueError("Lightning attention adapters require packed rank-32 adjoints.")
if _DENSE_MASK and (
    FP8_MAMBA != 3
    or not env_flag("HALO_NEMOTRON_QAT_FP8")
    or not env_flag("HALO_NEMOTRON_MAMBA_LORA_INPUT_ADJOINT")
    or not env_flag("HALO_NEMOTRON_MAMBA_RANK32_LORA")
):
    raise ValueError("Packed Mamba masks require both native QAT projections with rank-32 input gradients.")


def _rank_gradients(hidden, adapter, dy):
    """Apply the fixed LoRA multiplier in the two GEMMs without an expanded cotangent."""
    if (
        MAMBA_LORA_SCALE != 2.0
        or dy.ndim != 2
        or dy.shape[1] not in (2688, 10304, 4096, 256)
        or dy.shape[0] <= 0
        or dy.shape[0] % 64
        or hidden.shape != (dy.shape[0], MAMBA_LORA_RANK)
        or adapter.shape != (dy.shape[1], MAMBA_LORA_RANK)
        or any(t.dtype != torch.bfloat16 or t.device != dy.device for t in (dy, adapter, hidden))
    ):
        raise ValueError("Expected aligned Lightning rank-32 B operands with scale two.")
    # beta=0 leaves the two input buffers unread and both returns have fresh storage.
    dh = torch.addmm(hidden, dy, adapter, beta=0, alpha=MAMBA_LORA_SCALE)
    db = torch.addmm(adapter, dy.T, hidden, beta=0, alpha=MAMBA_LORA_SCALE)
    return dh, db


@triton.jit(do_not_specialize=("rows",), do_not_specialize_on_alignment=("rows",))
def _rank_residual(
    base,
    hidden,
    adapter,
    output,
    rows,
    columns: tl.constexpr,
    scale: tl.constexpr,
    block_m: tl.constexpr,
    block_n: tl.constexpr,
):
    row = tl.program_id(0) * block_m + tl.arange(0, block_m)
    column = tl.program_id(1) * block_n + tl.arange(0, block_n)
    rank = tl.arange(0, 32)
    active = (row[:, None] < rows) & (column[None, :] < columns)
    indices = row[:, None] * columns + column[None, :]
    latent = tl.load(hidden + row[:, None] * 32 + rank[None, :], row[:, None] < rows, 0)
    weight = tl.load(adapter + column[None, :] * 32 + rank[:, None], column[None, :] < columns, 0)
    delta = tl.dot(latent, weight).to(tl.bfloat16)
    scaled = (delta.to(tl.float32) * scale).to(tl.bfloat16)
    previous = tl.load(base + indices, active, 0)
    result = (previous.to(tl.float32) + scaled.to(tl.float32)).to(tl.bfloat16)
    tl.store(output + indices, result, active)


class MambaLoraResidual(torch.autograd.Function):
    """Add the scaled LoRA result to a fresh cuBLAS base projection with PEFT's BF16 rounding."""

    @staticmethod
    def forward(ctx, base, hidden, adapter):
        ctx.save_for_backward(hidden, adapter)
        rows, columns = base.shape
        output = torch.empty_like(base)
        _rank_residual[(triton.cdiv(rows, _BLOCK_M), triton.cdiv(columns, _BLOCK_N))](
            base,
            hidden,
            adapter,
            output,
            rows,
            columns,
            MAMBA_LORA_SCALE,
            _BLOCK_M,
            _BLOCK_N,
            num_warps=4,
            enable_fp_fusion=False,
        )
        return output

    @staticmethod
    @once_differentiable
    def backward(ctx, dy):
        hidden, adapter = ctx.saved_tensors
        with torch.autocast("cuda", enabled=False):
            if _GEMM_ALPHA:
                if not all(ctx.needs_input_grad[1:]) or (dy.device, dy.size(1)) not in _warmed:
                    raise RuntimeError("Missing warmed Lightning B adjoints for GEMM alpha.")
                dhidden, dadapter = _rank_gradients(hidden, adapter, dy)
                owner = (getattr(ctx, "attention", False), dy.size(1))
                if owner not in _alpha_widths:
                    _alpha_widths.add(owner)
                    if owner[0]:
                        logger.info("Lightning scaled both attention B gradients inside GEMM at width %d.", dy.size(1))
                    else:
                        logger.info("Lightning scaled both Mamba B gradients inside GEMM at width %d.", dy.size(1))
                return dy, dhidden, dadapter
            if RANK_SCALE:
                if MAMBA_LORA_SCALE != 2.0 or not all(ctx.needs_input_grad[1:]):
                    raise RuntimeError("Rank scaling requires both native Mamba LoRA B adjoints.")
                hidden, adapter = double_rank_inputs(hidden, adapter, dy)
                delta_grad = dy
            else:
                delta_grad = dy * MAMBA_LORA_SCALE
            dhidden = torch.mm(delta_grad, adapter) if ctx.needs_input_grad[1] else None
            dadapter = torch.mm(delta_grad.T, hidden) if ctx.needs_input_grad[2] else None
        return dy, dhidden, dadapter


def is_mamba_lora_residual_warm(device: torch.device, columns: int) -> bool:
    """Whether the BF16 residual's forward specialization has run on this device."""
    return (device, columns) in _warmed


def warm_mamba_lora_residual(device: torch.device, columns: int) -> None:
    """Compile one output width with a short dummy row and no adapter state."""
    warm_rank_scale(device)
    if is_mamba_lora_residual_warm(device, columns):
        return
    with torch.cuda.device(device):
        base = torch.zeros((_BLOCK_M, columns), dtype=torch.bfloat16, device=device)
        hidden = base.new_zeros((_BLOCK_M, MAMBA_LORA_RANK))
        adapter = base.new_zeros((columns, MAMBA_LORA_RANK))
        MambaLoraResidual.apply(base, hidden, adapter)
        if _GEMM_ALPHA:
            _rank_gradients(hidden, adapter, base)
    _warmed.add((device, columns))


@triton.jit
def _rank_input_adjoint(
    base,
    latent,
    weight,
    mask,
    destination,
    WIDTH: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    packed: tl.constexpr,
):
    row = tl.program_id(0) * BLOCK_M + tl.arange(0, BLOCK_M)
    column = tl.program_id(1) * BLOCK_N + tl.arange(0, BLOCK_N)
    rank = tl.arange(0, 32)
    offset = row[:, None] * WIDTH + column[None, :]
    u = tl.load(latent + row[:, None] * 32 + rank[None, :])
    a = tl.load(weight + rank[:, None] * WIDTH + column[None, :])
    dx = tl.dot(u, a).to(tl.bfloat16)
    if packed:
        bits = tl.load(mask + offset // 8)
        keep = (bits.to(tl.uint32) >> (column[None, :] & 7)) & 1
        adapter = _keep_pair(dx, keep)
    else:
        keep = tl.load(mask + offset).to(tl.float32)
        adapter = ((keep * dx.to(tl.float32)) * _DROPOUT_SCALE).to(tl.bfloat16)
    frozen = tl.load(base + offset)
    tl.store(destination + offset, frozen.to(tl.float32) + adapter.to(tl.float32))


def _lora_input_adjoint(base, latent, weight, mask):
    rows, width = base.shape
    # Only launch complete tiles. Both frozen widths are multiples of 128.
    if rows <= 0 or rows % _BLOCK_M or width not in (2688, 4096) or width % _BLOCK_N:
        raise ValueError("The Lightning adapter input adjoint requires complete 64 by 128 tiles.")
    if _DENSE_MASK and (
        mask.shape != (rows, width // 8)
        or mask.dtype != torch.uint8
        or not mask.is_contiguous()
        or mask.device != base.device
        or mask.data_ptr() % 16
    ):
        raise ValueError("Expected one aligned packed byte per eight Mamba adapter inputs.")
    out = torch.empty_like(base)
    _rank_input_adjoint[(rows // _BLOCK_M, width // _BLOCK_N)](
        base,
        latent,
        weight,
        mask,
        out,
        width,
        _BLOCK_M,
        _BLOCK_N,
        _DENSE_MASK,
        num_warps=4,
        enable_fp_fusion=False,
    )
    return out


class MambaLoraInputAdjoint(torch.autograd.Function):
    """Join the frozen and rank-32 input gradients after the native dropout rounding."""

    @staticmethod
    def forward(ctx, projected, x, frozen, a):
        if _DENSE_MASK:
            dropout_input, mask = dense_dropout(x)
        else:
            dropout_input, mask = torch.ops.aten.native_dropout(x, _DROPOUT, True)
        inner = torch.mm(dropout_input, a.T)
        ctx.save_for_backward(frozen, a, dropout_input, mask)
        return projected, inner

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_base, grad_inner):
        global _logged_input_adjoint, _attention_logged
        frozen, a, dropout_input, mask = ctx.saved_tensors
        with torch.autocast("cuda", enabled=False):
            da = torch.mm(grad_inner.T, dropout_input) if ctx.needs_input_grad[3] else None
            dx = None
            if ctx.needs_input_grad[1]:
                if getattr(ctx, "attention", False):
                    dtype = DENSE_DTYPE if enabled_attention_product(frozen.shape) else torch.bfloat16
                    if not ATTENTION_MASK or frozen.dtype != dtype or frozen.requires_grad:
                        raise RuntimeError("Expected a frozen Lightning attention projection.")
                    frozen_dx = mamba_input_gradient(grad_base, frozen, attention=True)
                    if not _attention_logged:
                        _attention_logged = True
                        logger.info("Lightning joined packed attention dropout after the BF16 base gradient.")
                else:
                    frozen_dx = mamba_input_gradient(grad_base, frozen)
                dx = _lora_input_adjoint(frozen_dx, grad_inner, a, mask)
                if not _logged_input_adjoint:
                    _logged_input_adjoint = True
                    logger.info("Nemotron fused its first Lightning Mamba LoRA input adjoint in backward.")
        return None, dx, None, da


def is_mamba_lora_input_adjoint_warm(device: torch.device, width: int) -> bool:
    return (device, width) in _input_adjoint_warmed


def warm_mamba_lora_input_adjoint(device: torch.device, width: int) -> None:
    if is_mamba_lora_input_adjoint_warm(device, width):
        return
    with torch.cuda.device(device):
        base = torch.zeros((_BLOCK_M, width), device=device, dtype=torch.bfloat16)
        latent = base.new_zeros((_BLOCK_M, MAMBA_LORA_RANK))
        a = base.new_zeros((MAMBA_LORA_RANK, width))
        mask = warm_dense_dropout(base) if _DENSE_MASK else torch.ones_like(base, dtype=torch.bool)
        _lora_input_adjoint(base, latent, a, mask)
    _input_adjoint_warmed.add((device, width))


class AttentionLoraResidual(MambaLoraResidual):
    """Use the shared arithmetic and keep separate dispatch evidence for a shared width."""

    @staticmethod
    def forward(ctx, base, hidden, adapter):
        ctx.attention = True
        return MambaLoraResidual.forward(ctx, base, hidden, adapter)


class AttentionLoraInputAdjoint(MambaLoraInputAdjoint):
    """Keep the attention base in BF16 even when its shape also occurs in a Mamba block."""

    @staticmethod
    def forward(ctx, projected, x, frozen, a):
        ctx.attention = True
        return MambaLoraInputAdjoint.forward(ctx, projected, x, frozen, a)
