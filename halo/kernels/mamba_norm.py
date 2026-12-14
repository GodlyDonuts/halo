"""Grouped gated RMS normalization over Mamba scan outputs."""

import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice

_ROWS_PER_TILE = 4


@triton.jit
def _inputs(
    x,
    gate,
    row,
    feature,
    mask,
    stride_x,
    stride_g,
):
    data = tl.load(x + row[:, None] * stride_x + feature[None, :], mask, other=0.0).to(tl.float32)
    g = tl.load(gate + row[:, None] * stride_g + feature[None, :], mask, other=0.0).to(tl.float32)
    reciprocal = 1.0 + libdevice.exp(-g)
    active_gate = tl.div_rn(g, reciprocal)
    sigmoid = tl.div_rn(1.0, reciprocal)
    return data, g, active_gate, sigmoid


@triton.jit(
    do_not_specialize=["rows", "stride_x", "stride_g"],
    do_not_specialize_on_alignment=["rows", "stride_x", "stride_g", "x", "gate", "weight"],
)
def _gated_norm_forward(
    x,
    gate,
    weight,
    output,
    rms,
    rows,
    eps,
    width: tl.constexpr,
    group: tl.constexpr,
    stride_x,
    stride_g,
    block: tl.constexpr,
):
    row = tl.program_id(0) * block + tl.arange(0, block)
    group_num = tl.program_id(1)
    feature = group_num * group + tl.arange(0, group)
    live = row < rows
    data, _, active_gate, _ = _inputs(x, gate, row, feature, live[:, None], stride_x, stride_g)
    joined = data * active_gate
    denominator = tl.rsqrt(tl.sum(joined * joined, axis=1) * (1.0 / group) + eps)
    normalized = joined * denominator[:, None]
    gamma = tl.load(weight + feature).to(tl.float32)
    result = normalized * gamma[None, :]
    offsets = row[:, None] * width + feature[None, :]
    tl.store(output + offsets, result, live[:, None])
    tl.store(rms + row * (width // group) + group_num, denominator, live)


@triton.jit(
    do_not_specialize=["rows", "stride_x", "stride_g", "stride_up", "need_x", "need_gate"],
    do_not_specialize_on_alignment=["rows", "stride_x", "stride_g", "stride_up", "x", "gate", "weight", "upstream"],
)
def _gated_norm_backward(
    x,
    gate,
    weight,
    rms,
    upstream,
    dx,
    dg,
    dw,
    rows,
    width: tl.constexpr,
    group: tl.constexpr,
    stride_x,
    stride_g,
    stride_up,
    block: tl.constexpr,
    need_x,
    need_gate,
    need_weight: tl.constexpr,
):
    block_id = tl.program_id(0)
    row = block_id * block + tl.arange(0, block)
    group_num = tl.program_id(1)
    feature = group_num * group + tl.arange(0, group)
    live = row < rows
    mask = live[:, None]
    data, g, active_gate, sigmoid = _inputs(x, gate, row, feature, mask, stride_x, stride_g)
    gamma = tl.load(weight + feature).to(tl.float32)
    upstream_value = tl.load(upstream + row[:, None] * stride_up + feature[None, :], mask, other=0.0)
    out_grad = upstream_value.to(tl.float32)
    denominator = tl.load(rms + row * (width // group) + group_num, live, other=0.0)
    joined = data * active_gate
    if need_weight:
        normalized = joined * denominator[:, None]
        grad_elements = out_grad * normalized
        dw_block = tl.sum(grad_elements, axis=0)
        tl.store(dw + block_id * width + feature, dw_block)
    if need_x or need_gate:
        z_grad = out_grad * gamma[None, :]
        dot = tl.sum(z_grad * joined, axis=1)
        reciprocal_cubed = denominator * denominator * denominator
        variance_grad = (-0.5 * dot) * reciprocal_cubed
        direct = z_grad * denominator[:, None]
        indirect = ((variance_grad * (1.0 / group))[:, None] * 2.0) * joined
        joined_grad = direct + indirect
        offsets = row[:, None] * width + feature[None, :]
        if need_x:
            tl.store(dx + offsets, joined_grad * active_gate, mask)
        if need_gate:
            silu_grad = (joined_grad * data) * sigmoid * (1.0 + g * (1.0 - sigmoid))
            tl.store(dg + offsets, silu_grad, mask)


class _MambaGatedNorm(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, gate, weight, group, eps, block):
        width = x.shape[-1]
        rows = x.numel() // width
        flat_x = x.reshape(rows, width)
        flat_gate = gate.reshape(rows, width)
        output = torch.empty(x.shape, device=x.device, dtype=x.dtype)
        rms = x.new_empty((rows, width // group), dtype=torch.float32)
        _gated_norm_forward[(triton.cdiv(rows, block), width // group)](
            flat_x,
            flat_gate,
            weight,
            output,
            rms,
            rows,
            eps,
            width,
            group,
            flat_x.stride(0),
            flat_gate.stride(0),
            block,
            num_warps=4,
            enable_fp_fusion=False,
        )
        ctx.save_for_backward(x, gate, weight, rms)
        ctx.settings = group, block
        return output

    @staticmethod
    def backward(ctx, upstream):
        x, gate, weight, rms = ctx.saved_tensors
        group, block = ctx.settings
        width = x.shape[-1]
        rows = x.numel() // width
        flat_x = x.reshape(rows, width)
        flat_gate = gate.reshape(rows, width)
        flat_up = upstream.reshape(rows, width)
        if flat_up.stride(1) != 1:
            flat_up = flat_up.contiguous()
        need_x, need_gate, need_weight = ctx.needs_input_grad[:3]
        dx = torch.empty(x.shape, dtype=x.dtype, device=x.device) if need_x else None
        dg = torch.empty(gate.shape, dtype=gate.dtype, device=gate.device) if need_gate else None
        partials = x.new_empty((triton.cdiv(rows, block), width), dtype=torch.float32) if need_weight else None
        _gated_norm_backward[(triton.cdiv(rows, block), width // group)](
            flat_x,
            flat_gate,
            weight,
            rms,
            flat_up,
            dx if need_x else x,
            dg if need_gate else flat_gate,
            partials if need_weight else x,
            rows,
            width,
            group,
            flat_x.stride(0),
            flat_gate.stride(0),
            flat_up.stride(0),
            block,
            need_x,
            need_gate,
            need_weight,
            num_warps=4,
            enable_fp_fusion=False,
        )
        dweight = partials.sum(dim=0).to(weight.dtype) if need_weight else None
        return dx, dg, dweight, None, None, None


def mamba_gated_norm(
    x: torch.Tensor, gate: torch.Tensor, weight: torch.Tensor, group_size: int, eps: float
) -> torch.Tensor:
    """Normalize an FP32 Mamba scan with unit feature strides and power-of-two groups."""
    return _MambaGatedNorm.apply(x, gate, weight, group_size, eps, _ROWS_PER_TILE)
