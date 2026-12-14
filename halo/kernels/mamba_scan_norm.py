"""Fused scan output and grouped gated RMSNorm for Lightning on Hopper."""

import logging
from functools import cache

import torch
from torch.autograd.function import once_differentiable
from triton.experimental import gluon
from triton.experimental.gluon import language as gl
from triton.experimental.gluon.language.extra import libdevice

from halo.env import env_flag

logger = logging.getLogger(__name__)

EP8_DENSE = env_flag("HALO_NEMOTRON_EP8_DENSE")


def ep8_scan_shapes():
    """Full, independent Lightning rows up to the native dispatch limit."""
    return tuple(
        (batch, length) for length in (1024, 2048, 4096, 8192, 16384, 32768) for batch in range(1, 49152 // length + 1)
    )


_WIDTH, _GROUP_WIDTH, _CHUNK, _ROWS_PER_TILE = 4096, 512, 128, 4
LIGHTNING_SCAN_NORM_TOKENS = 8192
LIGHTNING_4K_SCAN_NORM_SHAPE = (4, 4096)
LIGHTNING_CHECKPOINT_SHAPES = (
    LIGHTNING_4K_SCAN_NORM_SHAPE,
    (17, 1024),
    (9, 2048),
    (2, 8192),
    (1, 16384),
    (2, 16384),
    (1, 32768),
    (1, 1024),
    (1, 2048),
    (1, 4096),
)
if EP8_DENSE:
    # Keep the original 8K state-relay owner separate from the checkpoint variants.
    LIGHTNING_CHECKPOINT_SHAPES += tuple(
        s for s in ep8_scan_shapes() if s != (1, LIGHTNING_SCAN_NORM_TOKENS) and s not in LIGHTNING_CHECKPOINT_SHAPES
    )
LIGHTNING_EXTENDED_SCAN_NORM_SHAPES = LIGHTNING_CHECKPOINT_SHAPES[1:]
LIGHTNING_SCAN_NORM_SHAPES = (
    (1, LIGHTNING_SCAN_NORM_TOKENS),
    LIGHTNING_4K_SCAN_NORM_SHAPE,
    *LIGHTNING_EXTENDED_SCAN_NORM_SHAPES,
)
_warmed_scan_norm: set[tuple[torch.device, torch.dtype, bool, torch.dtype]] = set()
FORWARD_LAYOUT = gl.BlockedLayout([1, 4], [1, 32], [4, 1], [1, 0])
ROW_BACKWARD = gl.BlockedLayout([1, 8], [1, 32], [4, 1], [1, 0])
ROW_DECAY = gl.BlockedLayout([1, 2, 4], [1, 2, 16], [4, 1, 1], [2, 1, 0])
BF16_GATE_BACKWARD_LAYOUT = gl.BlockedLayout([1, 8], [1, 32], [2, 2], [1, 0])
EPILOGUE_REDUCTION_LAYOUT = gl.BlockedLayout([1, 4], [2, 16], [4, 1], [1, 0])
# Split the 512-feature dimension into eight heads of 64. Each head still has
# four consecutive features per lane and sixteen lanes, as in the native VJP.
# Four heads per warp keep the conversion within a warp for the BF16 gate layout.
DECAY_REDUCTION_LAYOUT = gl.BlockedLayout([1, 2, 4], [1, 2, 16], [2, 2, 1], [2, 1, 0])


@gluon.jit
def _scan_inputs(diagonal, off, decay, hidden, scale, row, column, group, length, hidden_stride):
    chunk_index, token = row // 128, row % 128
    head = column // 64
    scan_offset = row[:, None] * 4096 + column[None, :]
    off_offset = ((chunk_index[:, None] * 8 + group) * 128 + token[:, None]) * 512 + column[None, :] % 512
    decay_offset = head[None, :] * length + row[:, None]
    # Keeping the multiplications and additions separate matches the native FP32 epilogue.
    raw_off = gl.load(off + off_offset).to(gl.float32)
    coefficient = gl.exp(gl.load(decay + decay_offset))
    skip = gl.load(scale + head).to(gl.float32)
    data = gl.load(hidden + row[:, None] * hidden_stride + column[None, :]).to(gl.float32)
    scan = (gl.load(diagonal + scan_offset).to(gl.float32) + raw_off * coefficient) + skip[None, :] * data
    return scan, raw_off, coefficient, off_offset


@gluon.jit
def _store_off_and_decay(
    dscan,
    raw_off,
    coefficient,
    off_offset,
    decay,
    d_off,
    d_decay,
    block,
    group,
    length,
    decay_layout: gl.constexpr,
    decay_head_layout: gl.constexpr,
):
    gl.store(d_off + off_offset, dscan * coefficient)
    terms = gl.convert_layout(gl.reshape(dscan * raw_off, (4, 8, 64)), decay_layout)
    per_head_sum = gl.sum(terms, axis=2)
    row = block * 4 + gl.arange(0, 4, layout=gl.SliceLayout(1, decay_head_layout))
    head = group * 8 + gl.arange(0, 8, layout=gl.SliceLayout(0, decay_head_layout))
    offset = head[None, :] * length + row[:, None]
    coefficient = gl.exp(gl.load(decay + offset))
    gl.store(d_decay + offset, per_head_sum * coefficient)


@gluon.jit
def _row_dot(terms, layout: gl.constexpr, width: gl.constexpr):
    # Preserve the previous per-warp folds on each panel, then pair the
    # original warp totals at distances 2 and 1, all in registers.
    panels: gl.constexpr = 512 // width
    local: gl.constexpr = gl.BlockedLayout([1, 1, width // 32], [1, 1, 32], [4, 1, 1], [2, 1, 0])
    values = gl.convert_layout(gl.reshape(terms, (4, panels, width)), local)
    pieces = gl.sum(values, axis=2)
    if panels == 4:
        lo, hi = gl.split(gl.permute(gl.reshape(pieces, (4, 2, 2)), (0, 2, 1)))
        pieces = lo + hi
    a, b = gl.split(pieces)
    return gl.convert_layout(a + b, gl.SliceLayout(1, layout))


@gluon.jit(
    do_not_specialize=["length"],
    do_not_specialize_on_alignment=["length"],
)
def _direct_boundary(
    diagonal,
    off,
    decay,
    hidden,
    scale,
    gate,
    weight,
    output_or_dscan,
    rms,
    upstream,
    d_gate,
    d_weight,
    d_off,
    d_decay,
    length,
    hidden_stride: gl.constexpr,
    gate_stride: gl.constexpr,
    eps,
    norm_layout: gl.constexpr,
    decay_layout: gl.constexpr,
    decay_head_layout: gl.constexpr,
    backward: gl.constexpr,
    need_weight: gl.constexpr,
):
    batch = gl.program_id(2)
    block = gl.program_id(0) + batch * gl.num_programs(0)
    group = gl.program_id(1)
    shift = batch * 63 * length
    decay = decay + shift
    d_decay = d_decay + shift
    row = block * 4 + gl.arange(0, 4, layout=gl.SliceLayout(1, norm_layout))
    column = group * 512 + gl.arange(0, 512, layout=gl.SliceLayout(0, norm_layout))
    offset = row[:, None] * 4096 + column[None, :]
    scan, raw_off, coefficient, off_offset = _scan_inputs(
        diagonal, off, decay, hidden, scale, row, column, group, length, hidden_stride
    )
    raw_gate = gl.load(gate + row[:, None] * gate_stride + column[None, :]).to(gl.float32)
    reciprocal = 1.0 + libdevice.exp(-raw_gate)
    active_gate = gl.div_rn(raw_gate, reciprocal)
    joined = scan * active_gate
    gamma = gl.load(weight + column).to(gl.float32)
    rms_offset = row * 8 + group

    if backward:
        denominator = gl.load(rms + rms_offset)
        # The projection provides BF16 dY. The native ToCopyBackward only widens it.
        out_grad = gl.load(upstream + offset).to(gl.float32)
        if need_weight:
            normalized = joined * denominator[:, None]
            partial = gl.sum(out_grad * normalized, axis=0)
            gl.store(d_weight + block * 4096 + column, partial)
        z_grad = out_grad * gamma[None, :]
        dot = gl.sum(z_grad * joined, axis=1) if need_weight else _row_dot(z_grad * joined, norm_layout, 256)
        reciprocal_cubed = denominator * denominator * denominator
        variance_grad = (-0.5 * dot) * reciprocal_cubed
        direct_term = z_grad * denominator[:, None]
        indirect = ((variance_grad * (1.0 / 512))[:, None] * 2.0) * joined
        joined_grad = direct_term + indirect
        dscan = joined_grad * active_gate
        gl.store(output_or_dscan + offset, dscan)
        sigmoid = gl.div_rn(1.0, reciprocal)
        gated = (joined_grad * scan) * sigmoid * (1.0 + raw_gate * (1.0 - sigmoid))
        gl.store(d_gate + offset, gated)
        _store_off_and_decay(
            dscan,
            raw_off,
            coefficient,
            off_offset,
            decay,
            d_off,
            d_decay,
            block,
            group,
            length,
            decay_layout,
            decay_head_layout,
        )
    else:
        denominator = gl.rsqrt(_row_dot(joined * joined, norm_layout, 128) * (1.0 / 512) + eps)
        normalized = joined * denominator[:, None]
        # Exactly the BF16 rounding of the native norm's FP32 result followed by Tensor.to(bfloat16).
        gl.store(output_or_dscan + offset, (normalized * gamma[None, :]).to(gl.bfloat16))
        gl.store(rms + rms_offset, denominator)


@gluon.jit(
    do_not_specialize=["hidden_stride"],
    do_not_specialize_on_alignment=["hidden_stride"],
)
def _direct_d_scale(d_scan, hidden, partials, hidden_stride, layout: gl.constexpr):
    chunk_head = gl.program_id(0)
    chunk_index, head = chunk_head // 64, chunk_head % 64
    tile = gl.program_id(1)
    token = tile * 16 + gl.arange(0, 16, layout=gl.SliceLayout(1, layout))
    feature = gl.arange(0, 64, layout=gl.SliceLayout(0, layout))
    row = chunk_index * 128 + token
    column = head * 64 + feature
    d_scan_value = gl.load(d_scan + row[:, None] * 4096 + column[None, :])
    hidden_value = gl.load(hidden + row[:, None] * hidden_stride + column[None, :]).to(gl.float32)
    per_token = gl.sum(d_scan_value * hidden_value, axis=1)
    gl.store(partials + chunk_head * 8 + tile, gl.sum(per_token, axis=0))


def _launch(inputs, output, rms, upstream, d_gate, d_weight, d_off, d_decay, eps, *, backward, need_weight):
    _diag, _off, _decay, hidden, _scale, gate, _weight = inputs
    batch, length, width = gate.shape
    layout = BF16_GATE_BACKWARD_LAYOUT if backward else FORWARD_LAYOUT
    decay_layout = DECAY_REDUCTION_LAYOUT
    if backward and not need_weight:
        layout = ROW_BACKWARD
        decay_layout = ROW_DECAY
    _direct_boundary[(length // _ROWS_PER_TILE, width // _GROUP_WIDTH, batch)](
        *inputs,
        output,
        rms,
        upstream,
        d_gate,
        d_weight,
        d_off,
        d_decay,
        length,
        hidden.stride(1),
        gate.stride(1),
        eps,
        layout,
        decay_layout,
        gl.SliceLayout(2, decay_layout),
        backward,
        need_weight,
        num_warps=4,
        enable_fp_fusion=False,
    )


class _MambaScanGatedNorm(torch.autograd.Function):
    @staticmethod
    def forward(ctx, diagonal, off, decay, hidden, scale, gate, weight, hidden_relay, eps, off_adjoint):
        inputs = diagonal, off, decay, hidden, scale, gate, weight
        exposed = diagonal.new_empty(gate.shape, dtype=torch.bfloat16)
        rms = decay.new_empty((gate.numel() // _WIDTH, _WIDTH // _GROUP_WIDTH))
        _launch(
            inputs,
            exposed,
            rms,
            exposed,
            gate,
            weight,
            off,
            decay,
            eps,
            backward=False,
            need_weight=False,
        )
        ctx.bf16_off_adjoint = off_adjoint is not None
        ctx.save_for_backward(*inputs, rms)
        return exposed

    @staticmethod
    @once_differentiable
    def backward(ctx, upstream):
        *inputs, rms = ctx.saved_tensors
        diag, off, decay, hidden, scale, gate, weight = inputs
        upstream = upstream.contiguous()
        d_scan = diag.new_empty(hidden.shape)
        d_gate = gate.new_empty(gate.shape)
        need_scale, need_weight = ctx.needs_input_grad[4], ctx.needs_input_grad[6]
        rows = gate.numel() // _WIDTH
        partials = decay.new_empty((rows // _ROWS_PER_TILE, _WIDTH)) if need_weight else weight
        d_off = off.new_empty(
            (off.size(0), off.size(1), 8, 128, 8, 64),
            dtype=torch.bfloat16 if ctx.bf16_off_adjoint else off.dtype,
        ).transpose(2, 3)
        d_decay = decay.new_empty(decay.shape)
        _launch(
            inputs,
            d_scan,
            rms,
            upstream,
            d_gate,
            partials,
            d_off,
            d_decay,
            0.0,
            backward=True,
            need_weight=need_weight,
        )
        d_weight = partials.sum(dim=0).to(weight.dtype) if need_weight else None

        d_scale = None
        if need_scale:
            chunks = rows // _CHUNK
            scale_partials = decay.new_empty((chunks, 64, 8))
            _direct_d_scale[(chunks * 64, 8)](
                d_scan,
                hidden,
                scale_partials,
                hidden.stride(1),
                EPILOGUE_REDUCTION_LAYOUT,
                num_warps=4,
                enable_fp_fusion=False,
            )
            d_scale = scale_partials.sum(dim=(0, 2)).to(scale.dtype)
        batch, length = hidden.shape[:2]
        if (batch, length) in LIGHTNING_SCAN_NORM_SHAPES:
            _record_live_backward(hidden.device, batch, length, need_weight)
            if ctx.bf16_off_adjoint:
                _record_live_bf16_off_backward(hidden.device, batch, length)
        raw_adjoint, packed_adjoint = (None, d_off) if ctx.bf16_off_adjoint else (d_off, None)
        return (
            d_scan.view_as(diag),
            raw_adjoint,
            d_decay,
            None,
            d_scale,
            d_gate,
            d_weight,
            d_scan,
            None,
            packed_adjoint,
        )


@cache
def _record_live_backward(device: torch.device, batch: int, length: int, need_weight: bool) -> None:
    if not need_weight:
        logger.info(
            "Lightning frozen scan norm used one warp per row on %s for %d x %d tokens.", device, batch, length
        )
    logger.info(
        "Nemotron fused scan and BF16 gated norm completed its first Lightning backward on %s at %d×%d.",
        device,
        length,
        batch,
    )


@cache
def _record_live_bf16_off_backward(device: torch.device, batch: int, length: int) -> None:
    logger.info(
        "Nemotron fused scan norm wrote its first BF16 off-diagonal adjoint on %s at %d×%d.",
        device,
        length,
        batch,
    )


def mamba_scan_norm_supported(diag, off, decay, hidden, scale, gate, weight, hidden_adjoint):
    """Check the validated flat Lightning layout before deferring to the fused norm."""
    if hidden.ndim != 4:
        return False
    batch, length = hidden.shape[:2]
    if (
        (batch, length) not in LIGHTNING_SCAN_NORM_SHAPES
        or hidden.shape != (batch, length, 64, 64)
        or gate is None
        or gate.shape != (batch, length, _WIDTH)
        or gate.dtype != torch.bfloat16
        or weight.dtype != torch.bfloat16
        or hidden.dtype != torch.bfloat16
        or scale.dtype not in (torch.bfloat16, torch.float32)
        or diag.dtype not in (torch.float32, torch.bfloat16)
        or off.dtype != diag.dtype
        or decay.dtype != torch.float32
        or hidden_adjoint.dtype != diag.dtype
    ):
        return False
    chunks = length // _CHUNK
    return (
        diag.shape == (batch, chunks, _CHUNK, 64, 64)
        and off.shape == (batch, chunks, _CHUNK, 8, 8, 64)
        and decay.shape == (batch, 64, chunks, _CHUNK)
        and scale.shape == (64,)
        and weight.shape == (_WIDTH,)
        and hidden_adjoint.shape == hidden.shape
        and hidden.stride()[1:] == (6144, 64, 1)
        and gate.stride()[1:] == (10304, 1)
        and (batch == 1 or (hidden.stride(0), gate.stride(0)) == (length * 6144, length * 10304))
        and all(t.is_contiguous() for t in (diag, decay, scale, weight))
        and off.transpose(2, 3).is_contiguous()
        and all(t.device == hidden.device for t in (diag, off, decay, scale, gate, weight, hidden_adjoint))
        and hidden.is_cuda
    )


def mamba_scan_gated_norm(diag, off, decay, hidden, scale, gate, weight, hidden_adjoint, eps, *, off_adjoint=None):
    """Apply the FP32 scan epilogue and RMS reduction, then round once to the BF16 projection input."""
    if not mamba_scan_norm_supported(diag, off, decay, hidden, scale, gate, weight, hidden_adjoint):
        raise ValueError("Mamba scan norm requires a supported contiguous Lightning row layout and BF16 gate.")
    if off_adjoint is not None and (
        off_adjoint.shape != off.shape
        or off_adjoint.dtype != torch.bfloat16
        or off_adjoint.device != off.device
        or off_adjoint.untyped_storage().nbytes() != off_adjoint.element_size()
    ):
        raise ValueError("The fused Mamba scan requires the scalar BF16 off-diagonal cotangent edge.")
    if (hidden.device, scale.dtype, off_adjoint is not None, diag.dtype) not in _warmed_scan_norm:
        raise RuntimeError("Mamba scan norm was not warmed. Enable it before loading Lightning through Halo.")
    raw_off = off if off_adjoint is None else off.detach()
    return _MambaScanGatedNorm.apply(
        diag, raw_off, decay, hidden.detach(), scale, gate, weight, hidden_adjoint, eps, off_adjoint
    )


@cache
def warm_mamba_scan_gated_norm(
    device: torch.device, scale_dtype: torch.dtype, *, bf16_off_adjoint: bool = False, compact: bool = False
) -> None:
    """Compile the two gradient modes for the BF16 gate and both trainable parameter choices."""
    hbank = torch.ones((1, _CHUNK, 6144), device=device, dtype=torch.bfloat16)
    hidden = hbank[..., :_WIDTH].unflatten(-1, (64, 64))
    gatebank = torch.ones((1, _CHUNK, 10304), device=device, dtype=torch.bfloat16)
    gate = gatebank[..., :_WIDTH].requires_grad_()
    diag = torch.ones(
        (1, 1, _CHUNK, 64, 64), device=device, dtype=torch.bfloat16 if compact else torch.float32, requires_grad=True
    )
    off = diag.new_ones((1, 1, 8, _CHUNK, 8, 64)).transpose(2, 3).requires_grad_()
    decay = diag.new_zeros((1, 64, 1, _CHUNK), dtype=torch.float32, requires_grad=True)
    relay = diag.new_zeros(()).expand_as(hidden).requires_grad_()
    with torch.enable_grad(), torch.autocast(device.type, enabled=False):
        off_adjoint = (
            off.new_zeros((), dtype=torch.bfloat16).expand_as(off).requires_grad_() if bf16_off_adjoint else None
        )
        raw_off = off if off_adjoint is None else off.detach()
        off_leaf = off if off_adjoint is None else off_adjoint
        for train_scale, train_weight in ((False, False), (False, True), (True, False), (True, True)):
            scale = hidden.new_ones(64, dtype=scale_dtype, requires_grad=train_scale)
            weight = hidden.new_ones(_WIDTH, requires_grad=train_weight)
            output = _MambaScanGatedNorm.apply(
                diag, raw_off, decay, hidden, scale, gate, weight, relay, 1e-5, off_adjoint
            )
            leaves = (diag, off_leaf, decay, gate, relay)
            leaves += (scale,) if train_scale else ()
            leaves += (weight,) if train_weight else ()
            torch.autograd.grad(output, leaves, torch.ones_like(output))
    _warmed_scan_norm.add((device, scale_dtype, bf16_off_adjoint, diag.dtype))
