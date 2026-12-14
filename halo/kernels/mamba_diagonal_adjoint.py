"""Hopper Lightning diagonal gradients over causal bands and FP32 rate intervals."""

from __future__ import annotations

import logging
from functools import cache

import torch
import triton
import triton.language as tl
from triton.experimental import gluon
from triton.experimental.gluon import language as gl

from halo.env import env_flag

_TURN_DX = env_flag("HALO_NEMOTRON_QAT_TURN_DX")
if _TURN_DX and not (
    env_flag("HALO_NEMOTRON_QAT_FP8")
    and env_flag("HALO_NEMOTRON_QAT_PREFIX_SCAN")
    and env_flag("HALO_NEMOTRON_QAT_COMPACT_SCAN")
):
    raise ValueError("The transposed Lightning diagonal product requires the compact QAT prefix scan.")

_TOKEN_TILE = 32
_CHUNK = 128
_HEADS = 64
_WIDTH = 64
_GROUPS = 8
_STATE = 128
_GRAD_RUNTIME = ("chunks", "batch_stride")


@triton.jit
def _band_affinity(
    b, c, query, key, chunk, groups: tl.constexpr, state: tl.constexpr, q: tl.constexpr, t: tl.constexpr
):
    stride: tl.constexpr = state if b.dtype.element_ty == tl.bfloat16 else groups * state
    affinity = tl.zeros((q, t), tl.float32)
    for block in range(state // t):
        feature = block * t + tl.arange(0, t)
        left = tl.load(c + query[:, None] * stride + feature[None, :], query[:, None] < chunk, 0.0)
        right = tl.load(b + key[None, :] * stride + feature[:, None])
        affinity = tl.dot(left.to(tl.bfloat16), right.to(tl.bfloat16), affinity)
    return affinity


@gluon.jit
def _plus(a, b):
    return a + b


@gluon.jit
def _local_rates(triangles, parts):
    # Keep the scan's per-axis order while sharing lanes across columns. The
    # reverse scan folds four successive terms per lane for the two long bands.
    row = gl.program_id(0).to(gl.int64)
    tile = gl.program_id(1)
    source = triangles + (row * 4 + tile) * 512
    dest = parts + (row * 4 + tile) * 128 + tile * 32
    if tile < 2:
        _finish_local(source, dest, 4)
    elif tile == 2:
        _finish_local(source, dest, 2)
    else:
        _finish_local(source, dest, 0)


@gluon.jit
def _finish_local(source, dest, run: gl.constexpr):
    # The last band has no cross terms and retains the original 2D layout.
    tail: gl.constexpr = gl.BlockedLayout([2, 2], [2, 16], [8, 1], [1, 0])
    memory: gl.constexpr = gl.BlockedLayout([1, 4], [4, 8], [8, 1], [1, 0]) if run else tail
    vertical: gl.constexpr = gl.BlockedLayout([run, 1], [32 // run, run], [1, 8], [0, 1]) if run else tail
    horizontal: gl.constexpr = gl.BlockedLayout([1, 1], [32, 1], [1, 8], [0, 1]) if run else tail
    qi = gl.arange(0, 32, layout=gl.SliceLayout(1, memory))
    kj = gl.arange(0, 32, layout=gl.SliceLayout(0, memory))
    offset = (qi * (qi - 1) // 2)[:, None] + kj[None, :]
    local = gl.load(source + offset, qi[:, None] > kj[None, :], 0.0)
    suffix = gl.associative_scan(gl.convert_layout(local, vertical), 0, _plus, reverse=True)
    prefix = gl.associative_scan(gl.convert_layout(suffix, horizontal), 1, _plus)
    i = gl.arange(0, 32, layout=gl.SliceLayout(1, horizontal))
    j = gl.arange(0, 32, layout=gl.SliceLayout(0, horizontal))
    rate = gl.sum(gl.where(i[:, None] == j[None, :] + 1, prefix, 0.0), axis=1)
    if run:
        cross = gl.load(dest + i - 1, i > 0, 0.0)
        # Read every shifted prefix before any lane overwrites it.
        gl.barrier()
        rate = rate + cross
    gl.store(dest + i, rate)


@triton.jit
def _rate_partials(term, destination, query, key, chunk: tl.constexpr, q: tl.constexpr, t: tl.constexpr):
    # Intervals inside the first tile and intervals leaving it contribute independently.
    if q == t:
        local = term
    else:
        lane = tl.arange(0, t)
        local = tl.gather(term, tl.broadcast_to(lane[:, None], (t, t)), 0)
    local_query = key[:, None]
    local_key = key[None, :]
    query_suffix = tl.cumsum(local, axis=0, reverse=True)
    interval_sum = tl.cumsum(query_suffix, axis=1)
    local_rate = tl.sum(tl.where(local_query == local_key + 1, interval_sum, 0.0), axis=1)
    if q == t:
        tl.store(destination + key, local_rate)
    else:
        later = tl.arange(0, q) >= t
        cross = tl.where(later[:, None], term, 0.0)
        lane = tl.arange(0, t)
        cross_cols = tl.cumsum(tl.sum(cross, axis=0), axis=0)
        key_grad = tl.gather(cross_cols, tl.maximum(lane - 1, 0), axis=0)
        tl.store(destination + key, local_rate + tl.where(lane > 0, key_grad, 0.0))
        query_grad = tl.cumsum(tl.sum(cross, axis=1), axis=0, reverse=True)
        tl.store(destination + query, query_grad, later & (query < chunk))


@triton.jit
def _split_rates(term, destination, triangle, query, key, chunk: tl.constexpr, q: tl.constexpr, t: tl.constexpr):
    # Extract the first 32 rows without indexed shuffles. Only 496 strict
    # lower-triangular FP32 terms per head and tile contribute locally.
    j = tl.arange(0, t)
    if q == 4 * t:
        half, _ = tl.split(tl.permute(tl.reshape(term, (2, 2 * t, t)), (1, 2, 0)))
        first, _ = tl.split(tl.permute(tl.reshape(half, (2, t, t)), (1, 2, 0)))
    elif q == 2 * t:
        first, _ = tl.split(tl.permute(tl.reshape(term, (2, t, t)), (1, 2, 0)))
    else:
        first = term
    offset = (j * (j - 1) // 2)[:, None] + j[None, :]
    tl.store(triangle + offset, first, j[:, None] > j[None, :])
    if q > t:
        i = tl.arange(0, q)
        later = i >= t
        cross = tl.where(later[:, None], term, 0.0)
        cross_cols = tl.cumsum(tl.sum(cross, axis=0), axis=0)
        tl.store(destination + key, cross_cols)
        query_grad = tl.cumsum(tl.sum(cross, axis=1), axis=0, reverse=True)
        tl.store(destination + query, query_grad, later & (query < chunk))


@triton.jit
def _prefix_gradient(term, partial, query, key, chunk: tl.constexpr, q: tl.constexpr, t: tl.constexpr):
    # A prefix is a query endpoint with positive sign and a key endpoint with negative sign.
    # The existing shared cumsum edge propagates both contributions to the individual rates.
    rows = tl.sum(term, axis=1)
    cols = tl.sum(term, axis=0)
    if q > t:
        tl.store(partial + query, rows, (tl.arange(0, q) >= t) & (query < chunk))
    if q == 4 * t:
        lo, _ = tl.split(tl.trans(tl.reshape(rows, (2, 2 * t))))
        first, _ = tl.split(tl.trans(tl.reshape(lo, (2, t))))
    elif q == 2 * t:
        first, _ = tl.split(tl.trans(tl.reshape(rows, (2, t))))
    else:
        first = rows
    tl.store(partial + key, first - cols)


@triton.jit
def _column_band(
    b,
    c,
    rate,
    values,
    grad,
    dg,
    dx,
    parts,
    triangles,
    prefix: tl.constexpr,
    batch_chunk,
    batch,
    chunk_index,
    group,
    key_tile,
    batch_stride,
    head_stride: tl.constexpr,
    chunk_stride: tl.constexpr,
    seq_stride: tl.constexpr,
    chunk: tl.constexpr,
    heads: tl.constexpr,
    width: tl.constexpr,
    groups: tl.constexpr,
    state: tl.constexpr,
    t: tl.constexpr,
    q: tl.constexpr,
    turn: tl.constexpr,
    step,
):
    heads_in_group: tl.constexpr = heads // groups
    tiles: tl.constexpr = chunk // t
    pairs: tl.constexpr = tiles * (tiles + 1) // 2
    key_base = key_tile * t
    query = key_base + tl.arange(0, q)
    key = key_base + tl.arange(0, t)
    feature = tl.arange(0, width)
    live_query = query < chunk
    if b.dtype.element_ty == tl.bfloat16:
        basis_base = (batch_chunk * groups + group) * chunk * state
    else:
        basis_base = (batch_chunk * chunk * groups + group) * state
    affinity = _band_affinity(b + basis_base, c + basis_base, query, key, chunk, groups, state, q, t)
    group_grad = tl.zeros((q, t), tl.float32)
    for relative_head in tl.range(heads_in_group, num_stages=1 if b.dtype.element_ty == tl.bfloat16 else 2):
        head = group * heads_in_group + relative_head
        pitch = batch_stride // heads if prefix else head_stride
        rates = rate + batch * batch_stride + chunk_index * chunk_stride + head * pitch
        raw_rate = tl.load(rates + query * seq_stride, live_query, 0.0)
        active = live_query[:, None] & (query[:, None] >= key[None, :])
        strict = live_query[:, None] & (query[:, None] > key[None, :])
        if prefix:
            key_prefix = tl.load(rates + key)
            decay = tl.exp(tl.where(active, raw_rate[:, None] - key_prefix[None, :], -float("inf")))
        else:
            intervals = tl.cumsum(tl.where(strict, raw_rate[:, None], 0.0), axis=0)
            decay = tl.where(active, tl.exp(intervals), 0.0)
        value_base = (batch_chunk * chunk * heads + head) * width
        if values.dtype.element_ty == tl.bfloat16:
            source = ((batch_chunk * heads + head) * chunk + key[:, None]) * width + feature[None, :]
        else:
            source = value_base + key[:, None] * heads * width + feature[None, :]
        # Keep the value fragment out of the live range of the transposed product.
        if b.dtype.element_ty == tl.bfloat16 and not turn:
            value = tl.load(values + source).to(tl.bfloat16)
        grad_base = grad + (batch_chunk * chunk * heads + head) * width
        grad_value = tl.load(
            grad_base + query[:, None] * heads * width + feature[None, :],
            live_query[:, None],
            0.0,
        ).to(tl.bfloat16)
        weight = affinity * decay
        if turn:
            # 64 features by 32 keys gives Hopper a full warp-group M tile.
            # Keep the query reduction in order and transpose only the result view.
            weighted_grad = tl.trans(tl.dot(tl.trans(grad_value), weight.to(tl.bfloat16)))
        else:
            weighted_grad = tl.dot(tl.trans(weight.to(tl.bfloat16)), grad_value)
        tl.store(dx + value_base + key[:, None] * heads * width + feature[None, :], weighted_grad)
        if step is not None:
            tl.static_assert(turn)
            absolute = batch_chunk * chunk + key
            x = tl.load(values + absolute[:, None] * 6144 + head * width + feature[None, :])
            dt = tl.load(step + absolute * heads + head)
            value = (x.to(tl.float32) * dt[:, None]).to(tl.bfloat16)
        elif b.dtype.element_ty != tl.bfloat16 or turn:
            value = tl.load(values + source).to(tl.bfloat16)
        matrix_grad = tl.dot(grad_value, tl.trans(value))
        group_grad += matrix_grad * decay
        term = tl.where(strict, (matrix_grad * affinity) * decay, 0.0)
        partial = parts + ((batch_chunk * heads + head) * tiles + key_tile) * chunk
        if prefix:
            _prefix_gradient(term, partial, query, key, chunk, q, t)
        elif triangles is None:
            _rate_partials(term, partial, query, key, chunk, q, t)
        else:
            triangle = triangles + ((batch_chunk * heads + head) * 4 + key_tile) * 512
            _split_rates(term, partial, triangle, query, key, chunk, q, t)
    query_tile = query // t
    pair = query_tile * (query_tile + 1) // 2 + key_tile
    pair_offset = pair * (t * t) + (query % t) * t
    base = (batch_chunk * groups + group) * pairs * t * t
    tl.store(dg + base + pair_offset[:, None] + tl.arange(0, t)[None, :], group_grad, live_query[:, None])


@triton.jit(do_not_specialize=_GRAD_RUNTIME, do_not_specialize_on_alignment=_GRAD_RUNTIME)
def _tile_owner_kernel(
    b,
    c,
    rate,
    values,
    grad,
    dg,
    dx,
    parts,
    triangles,
    prefix: tl.constexpr,
    chunks,
    batch_stride,
    head_stride: tl.constexpr,
    chunk_stride: tl.constexpr,
    seq_stride: tl.constexpr,
    chunk: tl.constexpr,
    heads: tl.constexpr,
    width: tl.constexpr,
    groups: tl.constexpr,
    state: tl.constexpr,
    t: tl.constexpr,
    turn: tl.constexpr = False,
    step=None,
):
    # A group of adjacent bands reads overlapping slices of the same upstream gradient.
    tile = tl.program_id(0)
    bands: tl.constexpr = chunk // t
    if step is not None:
        # The two extra grid coordinates avoid the variable integer divide
        # and let the packed 128-register loop keep both input pointers live.
        batch_chunk = (tl.program_id(2) * chunks + tl.program_id(1)).to(tl.int64)
        group, key_tile = tile // bands, tile % bands
        batch, chunk_index = tl.program_id(2), tl.program_id(1)
    else:
        batch_chunk = (tile // (groups * bands)).to(tl.int64)
        batch, chunk_index = batch_chunk // chunks, batch_chunk % chunks
        group, key_tile = tile // bands % groups, tile % bands
    if key_tile < 2:
        _column_band(
            b,
            c,
            rate,
            values,
            grad,
            dg,
            dx,
            parts,
            triangles,
            prefix,
            batch_chunk,
            batch,
            chunk_index,
            group,
            key_tile,
            batch_stride,
            head_stride,
            chunk_stride,
            seq_stride,
            chunk,
            heads,
            width,
            groups,
            state,
            t,
            4 * t,
            turn,
            step,
        )
    elif key_tile == 2:
        _column_band(
            b,
            c,
            rate,
            values,
            grad,
            dg,
            dx,
            parts,
            triangles,
            prefix,
            batch_chunk,
            batch,
            chunk_index,
            group,
            key_tile,
            batch_stride,
            head_stride,
            chunk_stride,
            seq_stride,
            chunk,
            heads,
            width,
            groups,
            state,
            t,
            2 * t,
            turn,
            step,
        )
    else:
        _column_band(
            b,
            c,
            rate,
            values,
            grad,
            dg,
            dx,
            parts,
            triangles,
            prefix,
            batch_chunk,
            batch,
            chunk_index,
            group,
            key_tile,
            batch_stride,
            head_stride,
            chunk_stride,
            seq_stride,
            chunk,
            heads,
            width,
            groups,
            state,
            t,
            t,
            turn,
            step,
        )


@triton.jit
def _basis_gradient_kernel(
    b,
    c,
    dg,
    db,
    dc,
    state_b,
    state_c,
    chunk: tl.constexpr,
    groups: tl.constexpr,
    state: tl.constexpr,
    t: tl.constexpr,
    s: tl.constexpr,
    limbs: tl.constexpr,
):
    tiles: tl.constexpr = chunk // t
    pairs: tl.constexpr = tiles * (tiles + 1) // 2
    # Both directions and both feature slices reuse the same triangular derivative.
    tile = tl.program_id(0)
    per_group: tl.constexpr = 2 * tiles * (state // s)
    batch_chunk = (tile // (groups * per_group)).to(tl.int64)
    group = tile // per_group % groups
    transpose = tile % per_group >= per_group // 2
    owner = tile // (state // s) % tiles
    feature = tile % (state // s) * s + tl.arange(0, s)
    tokens = tl.arange(0, t)
    base = (batch_chunk * chunk * groups + group) * state
    if b.dtype.element_ty == tl.bfloat16:
        operand = tl.where(transpose, c, b) + (batch_chunk * groups + group) * chunk * state
        stride: tl.constexpr = state
    else:
        operand = tl.where(transpose, c, b) + base
        stride: tl.constexpr = groups * state
    destination = tl.where(transpose, db, dc) + base
    gradient = dg + (batch_chunk * groups + group) * pairs * t * t
    low = tl.zeros((t, s), tl.float32)
    high = tl.zeros((t, s), tl.float32)
    for other in range(tl.where(transpose, owner, 0), tl.where(transpose, tiles, owner + 1)):
        query = tl.where(transpose, other, owner)
        key = tl.where(transpose, owner, other)
        pair = query * (query + 1) // 2 + key
        row_stride = tl.where(transpose, 1, t)
        col_stride = tl.where(transpose, t, 1)
        slope = tl.load(gradient + pair * t * t + tokens[:, None] * row_stride + tokens[None, :] * col_stride)
        values = tl.load(operand + (other * t + tokens[:, None]) * stride + feature[None, :])
        leading = slope.to(tl.bfloat16)
        high = tl.dot(leading, values.to(tl.bfloat16), high)
        if limbs == 2:
            trailing = (slope - leading.to(tl.float32)).to(tl.bfloat16)
            low = tl.dot(trailing, values.to(tl.bfloat16), low)
    result = high + low
    row = owner * t + tokens[:, None]
    if state_b is not None:
        # Both state contractions produce group-major FP32 gradients. Keep
        # the two-limb sum separate and round only the complete gradient.
        partial = tl.where(transpose, state_b, state_c)
        index = ((batch_chunk * groups + group) * chunk + row) * state + feature[None, :]
        result = tl.load(partial + index) + result
    tl.store(destination + row * groups * state + feature[None, :], result)


@triton.jit
def _sum_rates(parts, output, chunk: tl.constexpr, t: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    tile = tl.program_id(1)
    tiles: tl.constexpr = chunk // t
    source = tl.arange(0, tiles)
    token = tile * t + tl.arange(0, t)
    values = tl.load(parts + (row * tiles + source[:, None]) * chunk + token[None, :], source[:, None] <= tile, 0.0)
    tl.store(output + row * chunk + token, tl.sum(values, axis=0))


@cache
def _is_hopper(device: torch.device) -> bool:
    return device.type == "cuda" and torch.cuda.get_device_capability(device) == (9, 0)


def supports_mamba_diagonal_adjoint(basis: torch.Tensor, values: torch.Tensor) -> bool:
    """Return whether the scan has Hopper Lightning's fixed tile geometry."""
    return (
        values.shape[2:] == (_CHUNK, _HEADS, _WIDTH)
        and basis.shape[-2:] == (_GROUPS, _STATE)
        and _is_hopper(values.device)
    )


@cache
def _record_bands(device: torch.device, batch: int, length: int, packed: bool, copied: bool, joined: bool) -> None:
    if _TURN_DX:
        logging.getLogger(__name__).info("Lightning used a feature-major diagonal input gradient on %s.", device)
    if joined:
        logging.getLogger(__name__).info(
            "Lightning joined state and diagonal basis gradients on %s for %d x %d tokens.", device, batch, length
        )
    logging.getLogger(__name__).info(
        "Lightning diagonal bands on %s for %d x %d tokens, packed=%d copied=%d.",
        device,
        batch,
        length,
        packed,
        copied,
    )


def mamba_diagonal_adjoint(
    b: torch.Tensor,
    c: torch.Tensor,
    rates: torch.Tensor,
    values: torch.Tensor,
    grad: torch.Tensor,
    *,
    state_basis: tuple[torch.Tensor, torch.Tensor] | None = None,
    prefix: bool = False,
    step: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return FP32 rates, value adjoints in the incoming dtype and optionally joined BF16 basis gradients."""
    batch, chunks, tokens, heads, width = values.shape
    if not supports_mamba_diagonal_adjoint(b, values) or b.shape != (batch, chunks, tokens, _GROUPS, _STATE):
        raise ValueError("Mamba diagonal adjoint requires Lightning's chunk, group, and head dimensions on Hopper.")
    packed = b.dtype == torch.bfloat16
    if (
        c.dtype != b.dtype
        or b.device != values.device
        or c.device != values.device
        or b.dtype not in (torch.bfloat16, torch.float32)
    ):
        raise ValueError("Expected matching Mamba bases.")
    if (
        values.dtype not in (torch.float32, torch.bfloat16)
        or rates.dtype != torch.float32
        or rates.device != values.device
        or grad.device != values.device
        or (grad.dtype != torch.float32 and not (prefix and values.dtype == grad.dtype == torch.bfloat16))
    ):
        raise ValueError("The Mamba adjoint requires FP32 rates and matching scan gradients.")
    if c.shape != b.shape or grad.shape != values.shape or rates.shape != (batch, heads, chunks, tokens):
        raise ValueError("The scan and its adjoint must have matching shapes.")
    if _TURN_DX and not (prefix and packed and values.dtype == grad.dtype == torch.bfloat16):
        raise ValueError("The transposed Lightning product needs packed BF16 values and gradients with FP32 prefixes.")
    operands = (b.transpose(2, 3), c.transpose(2, 3)) if packed else (b, c)
    data = values.transpose(2, 3) if values.dtype == torch.bfloat16 else values
    if step is not None and (
        not _TURN_DX
        or batch * chunks * tokens > 32768
        or values.stride()[1:] != (tokens * 6144, 6144, width, 1)
        or (batch > 1 and values.stride(0) != chunks * tokens * 6144)
        or step.shape != (batch, chunks * tokens, heads)
        or step.dtype != torch.float32
        or not step.is_contiguous()
        or step.device != values.device
    ):
        raise ValueError("The inline diagonal requires the original Lightning convolution view and FP32 steps.")
    if not all(x.is_contiguous() for x in operands) or (step is None and not data.is_contiguous()):
        raise ValueError("Mamba diagonal adjoint requires contiguous B, C, and scan values.")
    # The fused norm emits contiguous dScan. Normalize externally supplied gradients
    # once so each 32-key band can use aligned vector loads across the 64 features.
    copied = not grad.is_contiguous() or grad.data_ptr() % 16 != 0
    if copied:
        grad = grad.clone(memory_format=torch.contiguous_format)
    tiles = tokens // _TOKEN_TILE
    pairs = tiles * (tiles + 1) // 2
    dg = rates.new_empty((batch * chunks, _GROUPS, pairs, _TOKEN_TILE, _TOKEN_TILE))
    dx = grad.new_empty(values.shape)
    parts = rates.new_empty((batch * chunks, heads, tiles, tokens))
    # The mixed FP32 path keeps the fused scan. The split variant spills on the pinned compiler.
    if prefix and (not packed or values.dtype != torch.bfloat16 or not rates.is_contiguous()):
        raise ValueError("The prefix adjoint requires a packed scan with contiguous per-head sums.")
    triangles = (
        rates.new_empty((batch * chunks, heads, 4, 512))
        if not prefix and packed and values.dtype == torch.bfloat16
        else None
    )
    grid = (_GROUPS * tiles, chunks, batch) if step is not None else (batch * chunks * _GROUPS * tiles,)
    _tile_owner_kernel[grid](
        b,
        c,
        rates,
        values,
        grad,
        dg,
        dx,
        parts,
        triangles,
        prefix,
        chunks,
        heads * chunks * tokens if prefix else rates.stride(0),
        0 if prefix else rates.stride(1),
        rates.stride(2),
        rates.stride(3),
        tokens,
        heads,
        width,
        _GROUPS,
        _STATE,
        _TOKEN_TILE,
        _TURN_DX,
        *((step,) if step is not None else ()),
        num_stages=1 if _TURN_DX else 2,
        **({"maxnreg": 128} if _TURN_DX else {}),
        num_warps=8,
        enable_fp_fusion=False,
    )
    if triangles is not None:
        _local_rates[(batch * chunks * heads, 4)](triangles, parts, num_warps=8, enable_fp_fusion=False)
        del triangles
    if chunks > 2:
        _record_bands(
            grad.device, batch, chunks * tokens, values.dtype == torch.bfloat16, copied, state_basis is not None
        )
    if state_basis is None:
        left = right = None
        db, dc = rates.new_empty(b.shape), rates.new_empty(c.shape)
    else:
        left, right = state_basis
        if (
            not packed
            or values.dtype != torch.bfloat16
            or any(
                a.shape != b.transpose(2, 3).shape
                or a.device != b.device
                or a.dtype != torch.float32
                or not a.is_contiguous()
                for a in (left, right)
            )
        ):
            raise ValueError("Expected group-major FP32 state gradients and packed BF16 operands.")
        db, dc = b.new_empty(b.shape), c.new_empty(c.shape)
    _basis_gradient_kernel[(batch * chunks * 2 * _GROUPS * tiles * (_STATE // 64),)](
        b,
        c,
        dg,
        db,
        dc,
        left,
        right,
        tokens,
        _GROUPS,
        _STATE,
        _TOKEN_TILE,
        64,
        2,
        num_warps=4,
    )
    dr = rates.new_empty((batch, chunks, heads, tokens))
    _sum_rates[(batch * chunks * heads, tiles)](parts, dr, tokens, _TOKEN_TILE, num_warps=4)
    return db, dc, dr.permute(0, 2, 1, 3), dx
