"""Hopper Mamba diagonal contraction over shared BF16 or widened B and C."""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable

from halo.kernels.mamba_diagonal_adjoint import mamba_diagonal_adjoint, supports_mamba_diagonal_adjoint
from halo.kernels.mamba_scan import mamba_decay_tile, mamba_diagonal_grads, mamba_scan_dot

_TOKEN_TILE = 32
_STATE_TILE = 32
_HEAD_DIM = 64
_RUNTIME_ARGS = ("chunks", "decay_batch_stride")


def supports_mamba_fused_diagonal(chunk_size: int, heads: int, head_dim: int, groups: int, state_size: int) -> bool:
    """Return whether the geometry permits full tiles and two heads from one group per program."""
    return (
        min(chunk_size, heads, groups, state_size) > 0
        and chunk_size % _TOKEN_TILE == 0
        and state_size % _STATE_TILE == 0
        and head_dim == _HEAD_DIM
        and heads % (2 * groups) == 0
    )


@triton.jit
def _affinity_tile(
    b,
    c,
    query,
    key,
    groups: tl.constexpr,
    state: tl.constexpr,
    token_tile: tl.constexpr,
    state_tile: tl.constexpr,
):
    affinity = tl.full((token_tile, token_tile), 0.0, tl.float32)
    for state_block in range(state // state_tile):
        features = state_block * state_tile + tl.arange(0, state_tile)
        c_tile = tl.load(c + query[:, None] * groups * state + features[None, :])
        b_tile = tl.load(b + key[None, :] * groups * state + features[:, None])
        affinity = tl.dot(c_tile.to(tl.bfloat16), b_tile.to(tl.bfloat16), affinity)
    return affinity


@triton.jit(do_not_specialize=_RUNTIME_ARGS, do_not_specialize_on_alignment=_RUNTIME_ARGS)
def _fused_diagonal_kernel(
    b,
    c,
    decay,
    values,
    result,
    chunks,
    decay_batch_stride,
    groups: tl.constexpr,
    state: tl.constexpr,
    heads: tl.constexpr,
    width: tl.constexpr,
    chunk: tl.constexpr,
    token_tile: tl.constexpr,
    state_tile: tl.constexpr,
    decay_head_stride: tl.constexpr,
    decay_chunk_stride: tl.constexpr,
    decay_token_stride: tl.constexpr,
    bf16_dot: tl.constexpr,
    reuse_query: tl.constexpr,
    prefix: tl.constexpr,
):
    # Adjacent programs share one pair of value panels, then one group of bases.
    tile = tl.program_id(0)
    queries: tl.constexpr = chunk // token_tile
    batch_chunk = (tile // (queries * (heads // 2))).to(tl.int64)
    head = (tile // queries % (heads // 2)) * 2
    group = head // (heads // groups)
    query_tile = tile % queries
    batch, sequence_chunk = batch_chunk // chunks, batch_chunk % chunks
    # Resolve the dynamic head pitch from chunks so 256-token warmup covers all lengths.
    pitch = chunks * chunk if prefix else decay_head_stride
    decay_base = decay + batch * decay_batch_stride + sequence_chunk * decay_chunk_stride + head * pitch
    if b.dtype.element_ty == tl.bfloat16:
        bc_base = (batch_chunk * groups + group) * chunk * state
        stride: tl.constexpr = state
    else:
        bc_base = (batch_chunk * chunk * groups + group) * state
        stride: tl.constexpr = groups * state
    values_base = (batch_chunk * chunk * heads + head) * width
    rows = tl.arange(0, token_tile)
    features = tl.arange(0, width)
    query = query_tile * token_tile + rows
    if prefix:
        pq0 = tl.load(decay_base + query)
        pq1 = tl.load(decay_base + pitch + query)
    # Each key block shares the same query. Keep four BF16 fragments in K order.
    if reuse_query:
        cached = ()
        for i in tl.static_range(state // state_tile):
            k = i * state_tile + tl.arange(0, state_tile)
            fragment = tl.load(c + bc_base + query[:, None] * stride + k[None, :])
            cached += (fragment.to(tl.bfloat16),)
    accum0 = tl.full((token_tile, width), 0.0, tl.float32)
    accum1 = tl.full((token_tile, width), 0.0, tl.float32)
    for key_tile in range(query_tile + 1):
        key = key_tile * token_tile + rows
        if reuse_query:
            affinity = tl.zeros((token_tile, token_tile), tl.float32)
            for j in tl.static_range(state // state_tile):
                k = j * state_tile + tl.arange(0, state_tile)
                right = tl.load(b + bc_base + key[None, :] * stride + k[:, None])
                affinity = tl.dot(cached[j], right.to(tl.bfloat16), affinity)
        else:
            affinity = _affinity_tile(b + bc_base, c + bc_base, query, key, groups, state, token_tile, state_tile)
        if values.dtype.element_ty == tl.bfloat16:
            source = values + ((batch_chunk * heads + head) * chunk + key[:, None]) * width + features[None, :]
            next_head: tl.constexpr = chunk * width
        else:
            source = values + values_base + key[:, None] * heads * width + features[None, :]
            next_head: tl.constexpr = width
        if prefix:
            live = query[:, None] >= key[None, :]
            pk0 = tl.load(decay_base + key)
            pk1 = tl.load(decay_base + pitch + key)
            decay0 = tl.exp(tl.where(live, pq0[:, None] - pk0[None, :], -float("inf")))
            decay1 = tl.exp(tl.where(live, pq1[:, None] - pk1[None, :], -float("inf")))
        else:
            decay0 = mamba_decay_tile(decay_base, query_tile, key_tile, decay_token_stride, chunk, token_tile)
            decay1 = mamba_decay_tile(
                decay_base + decay_head_stride, query_tile, key_tile, decay_token_stride, chunk, token_tile
            )
        accum0 = mamba_scan_dot(affinity * decay0, tl.load(source), accum0, bf16_dot)
        accum1 = mamba_scan_dot(affinity * decay1, tl.load(source + next_head), accum1, bf16_dot)
    store = result + values_base + query[:, None] * heads * width + features[None, :]
    tl.store(store, accum0)
    tl.store(store + width, accum1)


class _MambaFusedDiagonal(torch.autograd.Function):
    @staticmethod
    def forward(ctx, b, c, decay, values, bf16_dot, packed_basis, prepared, prefix, inputs=None):
        output_edge = values
        if prepared is not None:
            values = prepared.transpose(2, 3)
        if packed_basis is not None:
            b, c = (operand.transpose(2, 3) for operand in packed_basis)
        ctx.bf16_dot = bf16_dot
        ctx.prefix = prefix
        if inputs is None:
            ctx.save_for_backward(b, c, decay, values)
        else:
            h, dt, _ = inputs
            ctx.save_for_backward(b, c, decay, h.unflatten(1, (-1, 128)), dt)
        batch, chunks, chunk, heads, width = values.shape
        groups, state = b.shape[-2:]
        reuse_query = bf16_dot and (groups, state, heads, width, chunk) == (8, 128, 64, 64, 128)
        result = output_edge.new_empty(values.shape)
        _fused_diagonal_kernel[(batch * chunks * (heads // 2) * (chunk // _TOKEN_TILE),)](
            b,
            c,
            decay,
            values,
            result,
            chunks,
            decay.stride(0),
            groups,
            state,
            heads,
            width,
            chunk,
            _TOKEN_TILE,
            _STATE_TILE,
            0 if prefix else decay.stride(1),
            decay.stride(2),
            decay.stride(3),
            bf16_dot,
            reuse_query,
            prefix,
            **({"num_stages": 2, "maxnreg": 128} if reuse_query else {}),
            num_warps=4,
        )
        return result

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_output):
        b, c, decay, values = ctx.saved_tensors
        if ctx.bf16_dot and supports_mamba_diagonal_adjoint(b, values):
            return (
                *mamba_diagonal_adjoint(b, c, decay, values, grad_output, prefix=ctx.prefix),
                None,
                None,
                None,
                None,
            )
        heads_per_group = values.size(-2) // b.size(-2)
        # Recompute the affinities for the IEEE scan adjoint. B and C also
        # receive FP32 gradients from the interchunk contractions.
        with torch.autocast(values.device.type, enabled=False):
            affinities = torch.einsum("bclgn,bcsgn->bclsg", c, b)
            grad_affinities, grad_decay, grad_values = mamba_diagonal_grads(
                affinities, decay, values, grad_output, heads_per_group, bf16_dot=ctx.bf16_dot
            )
            grad_b = torch.einsum("bclsg,bclgn->bcsgn", grad_affinities, c)
            grad_c = torch.einsum("bclsg,bcsgn->bclgn", grad_affinities, b)
        return grad_b, grad_c, grad_decay, grad_values, None, None, None, None


class _JoinedDiagonal(_MambaFusedDiagonal):
    """Make the diagonal the owner of both convolution basis gradients."""

    @staticmethod
    def forward(ctx, b, c, decay, values, bf16_dot, packed_basis, prepared, prefix, inputs=None):
        ctx.set_materialize_grads(False)
        out = _MambaFusedDiagonal.forward(ctx, b, c, decay, values, bf16_dot, packed_basis, prepared, prefix, inputs)
        # Summary and off projection read only the packed tensors. These
        # scalar views carry their FP32 adjoints into this backward.
        return out, decay.new_empty(()).expand_as(b), decay.new_empty(()).expand_as(c)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad, db, dc):
        if grad is None:
            # The final state can be differentiated without the diagonal.
            return (
                None if db is None else db.bfloat16(),
                None if dc is None else dc.bfloat16(),
                None,
                None,
                None,
                None,
                None,
                None,
                None,
            )
        b, c, rates, values, *step = ctx.saved_tensors

        def packed(value):
            if value is None:
                return rates.new_zeros(b.transpose(2, 3).shape)
            return value.transpose(2, 3).contiguous()

        return (
            *mamba_diagonal_adjoint(
                b,
                c,
                rates,
                values,
                grad,
                state_basis=(packed(db), packed(dc)),
                prefix=ctx.prefix,
                step=step[0] if step else None,
            ),
            None,
            None,
            None,
            None,
            None,
        )


def mamba_fused_diagonal(
    b: torch.Tensor,
    c: torch.Tensor,
    decay: torch.Tensor,
    values: torch.Tensor,
    *,
    bf16_dot: bool = False,
    packed_basis: tuple[torch.Tensor, torch.Tensor] | None = None,
    prepared: torch.Tensor | None = None,
    basis_inputs: tuple[torch.Tensor, torch.Tensor] | None = None,
    prefix: bool = False,
    inputs: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Contract within chunks with BF16-origin B/C, returning their gradients in FP32.

    A BF16 value edge also stores the output and input adjoint in BF16.
    With shared BF16 operands, B and C are FP32 gradient edges. Otherwise
    they carry the widened BF16 values. Values already include the time step and decay holds FP32 per-head
    rates, or their inclusive cumulative sums with prefix=True. Inputs reside on a Hopper GPU. With bf16_dot, the diagonal products
    use BF16 operands and keep FP32 accumulation, rates, and reductions.
    """
    if not values.is_cuda or any(
        tensor.device != values.device or tensor.dtype != torch.float32 for tensor in (b, c, decay)
    ):
        raise ValueError("Fused Mamba bases and rates must share one CUDA device and use FP32.")
    if values.dtype != torch.float32 and not (prefix and prepared is not None and values.dtype == torch.bfloat16):
        raise ValueError("Only the prepared prefix scan can exchange BF16 diagonal edges.")
    if b.ndim != 5 or b.shape != c.shape or values.ndim != 5:
        raise ValueError("Fused Mamba diagonal expects matching B/C and five-dimensional scan values.")
    batch, chunks, chunk, heads, width = values.shape
    groups, state = b.shape[-2:]
    if (
        min(batch, chunks) < 1
        or b.shape[:3] != values.shape[:3]
        or decay.shape != (batch, heads, chunks, chunk)
        or not supports_mamba_fused_diagonal(chunk, heads, width, groups, state)
    ):
        raise ValueError("Fused Mamba diagonal requires aligned chunk and state tiles and pairs of 64-wide heads.")
    if prefix and (prepared is None or not decay.is_contiguous()):
        raise ValueError("The diagonal prefix path needs a packed scan and contiguous FP32 prefix sums.")
    if prepared is not None and (
        packed_basis is None
        or prepared.shape != values.transpose(2, 3).shape
        or not prepared.is_contiguous()
        or prepared.requires_grad
        or prepared.dtype != torch.bfloat16
        or prepared.device != values.device
        or any(values.stride())
    ):
        raise ValueError("Expected a packed head-major BF16 diagonal input.")
    if packed_basis is not None:
        if (
            not bf16_dot
            or not supports_mamba_diagonal_adjoint(b, values)
            or any(b.stride())
            or any(c.stride())
            or (prepared is None and not values.is_contiguous())
            or len(packed_basis) != 2
            or any(
                p.requires_grad
                or p.dtype != torch.bfloat16
                or p.device != b.device
                or not p.is_contiguous()
                or p.shape != b.transpose(2, 3).shape
                for p in packed_basis
            )
        ):
            raise ValueError("Expected two shared Lightning bases with FP32 gradient edges.")
    elif not all(tensor.is_contiguous() for tensor in (b, c, values)):
        raise ValueError("Fused Mamba diagonal requires contiguous B, C, and scan values.")
    if inputs is not None and (basis_inputs is None or not prefix or values.dtype != torch.bfloat16):
        raise ValueError("Inline diagonal sources require a compact Lightning prefix and joined basis gradients.")
    if basis_inputs is not None:
        if (
            prepared is None
            or len(basis_inputs) != 2
            or any(t.shape != b.shape or t.dtype != torch.bfloat16 or t.device != b.device for t in basis_inputs)
        ):
            raise ValueError("Joined gradients require prepared BF16 convolution bases.")
        return _JoinedDiagonal.apply(*basis_inputs, decay, values, bf16_dot, packed_basis, prepared, prefix, inputs)
    return _MambaFusedDiagonal.apply(b, c, decay, values, bf16_dot, packed_basis, prepared, prefix)
