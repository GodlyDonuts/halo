"""FP32 causal tile contraction and state propagation for the Mamba-2 chunk scan."""

from __future__ import annotations

import logging
from functools import cache

import torch
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable

from halo.kernels.mamba_scan_norm import LIGHTNING_CHECKPOINT_SHAPES, LIGHTNING_SCAN_NORM_TOKENS

logger = logging.getLogger(__name__)
_CARRY_SHAPES = frozenset(
    (batch, length // 128) for batch, length in ((1, LIGHTNING_SCAN_NORM_TOKENS), *LIGHTNING_CHECKPOINT_SHAPES)
)
_warmed_summary_adjoint: dict[torch.device, int] = {}
_warmed_carry_pack: dict[torch.device, int] = {}

_TOKEN_TILE = 32
_FEATURE_TILE = 32
_STATE_TILE = 128
_CHUNK_RUNTIME_ARGS = (
    "chunks",
    "affinity_batch_stride",
    "affinity_chunk_stride",
    "decay_batch_stride",
    "values_batch_stride",
    "values_chunk_stride",
    "values_token_stride",
    "values_head_stride",
    "values_feature_stride",
)
_CHUNK_GRAD_RUNTIME_ARGS = _CHUNK_RUNTIME_ARGS + (
    "grad_batch_stride",
    "grad_chunk_stride",
    "grad_token_stride",
    "grad_head_stride",
    "grad_feature_stride",
)
_STATE_RUNTIME_ARGS = ("chunks", "decay_batch_stride", "decay_head_stride")
_STATE_FORWARD_RUNTIME_ARGS = _STATE_RUNTIME_ARGS + ("initial_batch_stride", "summaries_batch_stride")
_STATE_BACKWARD_RUNTIME_ARGS = _STATE_RUNTIME_ARGS + (
    "grad_batch_stride",
    "grad_chunk_stride",
    "grad_head_stride",
    "grad_feature_stride",
    "grad_state_stride",
)

_SUMMARY_RELAY_RUNTIME_ARGS = (
    "chunks",
    "history_batch_stride",
    "history_chunk_stride",
    "history_head_stride",
    "history_feature_stride",
    "history_state_stride",
    "final_batch_stride",
    "final_head_stride",
    "final_feature_stride",
    "final_state_stride",
    "decay_batch_stride",
    "decay_head_stride",
)


@triton.jit
def mamba_scan_dot(left, right, accumulator, bf16_dot: tl.constexpr):
    if bf16_dot:
        return tl.dot(left.to(tl.bfloat16), right.to(tl.bfloat16), accumulator)
    else:
        return tl.dot(left, right, accumulator, input_precision="ieee")


@triton.jit
def mamba_decay_tile(decay, query_tile, key_tile, token_stride, chunk_size: tl.constexpr, tile: tl.constexpr):
    """Exponentiate the causal intervals of a decay tile."""
    offsets = tl.arange(0, tile)
    queries = query_tile * tile + offsets
    keys = key_tile * tile + offsets
    query_decay = tl.load(decay + queries * token_stride, queries < chunk_size, other=0.0)
    if query_tile == key_tile:
        increments = tl.where(queries[:, None] > keys[None, :], query_decay[:, None], 0.0)
        interval = tl.cumsum(increments, axis=0)
        result = tl.where(queries[:, None] >= keys[None, :], tl.exp(interval), 0.0)
    else:
        # Sum disjoint intervals rather than subtracting distant cumulative sums.
        next_key = keys + 1
        key_decay = tl.load(
            decay + next_key * token_stride, ((offsets + 1) < tile) & (next_key < chunk_size), other=0.0
        )
        suffix = tl.cumsum(key_decay, axis=0, reverse=True)
        prefix = tl.cumsum(query_decay, axis=0)
        middle = 0.0
        for middle_tile in range(key_tile + 1, query_tile):
            interior = middle_tile * tile + offsets
            middle += tl.sum(tl.load(decay + interior * token_stride, interior < chunk_size, other=0.0), axis=0)
        result = tl.exp(prefix[:, None] + middle + suffix[None, :])
    return result


@triton.jit
def _load_affinity_tile(
    affinity, queries, keys, chunk_size: tl.constexpr, query_stride: tl.constexpr, key_stride: tl.constexpr
):
    return tl.load(
        affinity + queries[:, None] * query_stride + keys[None, :] * key_stride,
        (queries[:, None] < chunk_size) & (keys[None, :] < chunk_size),
        other=0.0,
    )


@triton.jit(do_not_specialize=_CHUNK_RUNTIME_ARGS, do_not_specialize_on_alignment=_CHUNK_RUNTIME_ARGS)
def _contract_tiles_kernel(
    affinities,
    decay,
    values,
    output,
    chunks,
    heads: tl.constexpr,
    heads_per_group: tl.constexpr,
    chunk_size: tl.constexpr,
    features: tl.constexpr,
    affinity_batch_stride,
    affinity_chunk_stride,
    affinity_query_stride: tl.constexpr,
    affinity_key_stride: tl.constexpr,
    affinity_group_stride: tl.constexpr,
    decay_batch_stride,
    decay_head_stride: tl.constexpr,
    decay_chunk_stride: tl.constexpr,
    decay_token_stride: tl.constexpr,
    values_batch_stride,
    values_chunk_stride,
    values_token_stride,
    values_head_stride,
    values_feature_stride,
    tiles: tl.constexpr,
    token_tile: tl.constexpr,
    feature_tile: tl.constexpr,
    transpose: tl.constexpr,
    bf16_dot: tl.constexpr,
):
    batch_chunk = tl.program_id(0)
    head = tl.program_id(1)
    feature_tiles = tl.cdiv(features, feature_tile)
    tile_index = tl.program_id(2) // feature_tiles
    feature_index = tl.program_id(2) % feature_tiles
    batch, chunk = (batch_chunk // chunks).to(tl.int64), batch_chunk % chunks
    group = head // heads_per_group
    affinity = (
        affinities + batch * affinity_batch_stride + chunk * affinity_chunk_stride + group * affinity_group_stride
    )
    rate = decay + batch * decay_batch_stride + head * decay_head_stride + chunk * decay_chunk_stride
    source = values + batch * values_batch_stride + chunk * values_chunk_stride + head * values_head_stride
    token_offsets = tl.arange(0, token_tile)
    feature_offsets = feature_index * feature_tile + tl.arange(0, feature_tile)
    own_tokens = tile_index * token_tile + token_offsets
    start = tile_index if transpose else 0
    stop = tiles if transpose else tile_index + 1
    accum = tl.full((token_tile, feature_tile), 0.0, tl.float32)
    for other_tile in range(start, stop):
        query_tile = other_tile if transpose else tile_index
        key_tile = tile_index if transpose else other_tile
        queries = query_tile * token_tile + token_offsets
        keys = key_tile * token_tile + token_offsets
        weights = _load_affinity_tile(affinity, queries, keys, chunk_size, affinity_query_stride, affinity_key_stride)
        weights *= mamba_decay_tile(rate, query_tile, key_tile, decay_token_stride, chunk_size, token_tile)
        if transpose:
            weights = tl.trans(weights)
        other_tokens = other_tile * token_tile + token_offsets
        tile_values = tl.load(
            source + other_tokens[:, None] * values_token_stride + feature_offsets[None, :] * values_feature_stride,
            (other_tokens[:, None] < chunk_size) & (feature_offsets[None, :] < features),
            other=0.0,
        )
        accum = mamba_scan_dot(weights, tile_values, accum, bf16_dot)
    dest = ((batch_chunk.to(tl.int64) * chunk_size + own_tokens[:, None]) * heads + head) * features
    dest += feature_offsets[None, :]
    tl.store(output + dest, accum, (own_tokens[:, None] < chunk_size) & (feature_offsets[None, :] < features))


@triton.jit
def _causal_pair(index):
    query = tl.floor((tl.sqrt(8.0 * index + 1.0) - 1.0) * 0.5).to(tl.int32)
    # Correct a rounded-down root on an exact triangular number.
    query += (((query + 1) * (query + 2)) // 2 <= index).to(tl.int32)
    return query, index - query * (query + 1) // 2


@triton.jit(do_not_specialize=_CHUNK_GRAD_RUNTIME_ARGS, do_not_specialize_on_alignment=_CHUNK_GRAD_RUNTIME_ARGS)
def _tile_gradients_kernel(
    affinities,
    decay,
    values,
    grad_output,
    grad_affinities,
    decay_partials,
    chunks,
    heads: tl.constexpr,
    heads_per_group: tl.constexpr,
    chunk_size: tl.constexpr,
    features: tl.constexpr,
    affinity_batch_stride,
    affinity_chunk_stride,
    affinity_query_stride: tl.constexpr,
    affinity_key_stride: tl.constexpr,
    affinity_group_stride: tl.constexpr,
    decay_batch_stride,
    decay_head_stride: tl.constexpr,
    decay_chunk_stride: tl.constexpr,
    decay_token_stride: tl.constexpr,
    values_batch_stride,
    values_chunk_stride,
    values_token_stride,
    values_head_stride,
    values_feature_stride,
    grad_batch_stride,
    grad_chunk_stride,
    grad_token_stride,
    grad_head_stride,
    grad_feature_stride,
    tiles: tl.constexpr,
    token_tile: tl.constexpr,
    feature_tile: tl.constexpr,
    bf16_dot: tl.constexpr,
):
    batch_chunk = tl.program_id(0)
    group = tl.program_id(1)
    pair = tl.program_id(2)
    query_tile, key_tile = _causal_pair(pair)
    batch, chunk = (batch_chunk // chunks).to(tl.int64), batch_chunk % chunks
    affinity = (
        affinities + batch * affinity_batch_stride + chunk * affinity_chunk_stride + group * affinity_group_stride
    )
    offsets = tl.arange(0, token_tile)
    queries = query_tile * token_tile + offsets
    keys = key_tile * token_tile + offsets
    position_mask = (queries[:, None] < chunk_size) & (keys[None, :] < chunk_size)
    affinity_tile = _load_affinity_tile(
        affinity, queries, keys, chunk_size, affinity_query_stride, affinity_key_stride
    )
    group_grad = tl.full((token_tile, token_tile), 0.0, tl.float32)
    for head_in_group in range(heads_per_group):
        head = group * heads_per_group + head_in_group
        rate = decay + batch * decay_batch_stride + head * decay_head_stride + chunk * decay_chunk_stride
        source = values + batch * values_batch_stride + chunk * values_chunk_stride + head * values_head_stride
        grad = grad_output + batch * grad_batch_stride + chunk * grad_chunk_stride + head * grad_head_stride
        weight_grad = tl.full((token_tile, token_tile), 0.0, tl.float32)
        for feature_index in range(tl.cdiv(features, feature_tile)):
            feature_offsets = feature_index * feature_tile + tl.arange(0, feature_tile)
            grad_query = tl.load(
                grad + queries[:, None] * grad_token_stride + feature_offsets[None, :] * grad_feature_stride,
                (queries[:, None] < chunk_size) & (feature_offsets[None, :] < features),
                other=0.0,
            )
            values_key = tl.load(
                source + keys[:, None] * values_token_stride + feature_offsets[None, :] * values_feature_stride,
                (keys[:, None] < chunk_size) & (feature_offsets[None, :] < features),
                other=0.0,
            )
            weight_grad = mamba_scan_dot(grad_query, tl.trans(values_key), weight_grad, bf16_dot)

        decay_tile = mamba_decay_tile(rate, query_tile, key_tile, decay_token_stride, chunk_size, token_tile)
        group_grad += decay_tile * weight_grad
        interval_grad = (weight_grad * affinity_tile) * decay_tile
        interval_grad = tl.where(position_mask & (queries[:, None] > keys[None, :]), interval_grad, 0.0)
        pairs: tl.constexpr = tiles * (tiles + 1) // 2
        width: tl.constexpr = 2 * token_tile + 1
        partial = decay_partials + ((batch_chunk.to(tl.int64) * heads + head) * pairs + pair) * width
        # Each rate owns the intervals that include it: key < rate <= query.
        if query_tile == key_tile:
            query_suffixes = tl.cumsum(interval_grad, axis=0, reverse=True)
            interval_sums = tl.cumsum(query_suffixes, axis=1)
            rate_grad = tl.sum(tl.where(queries[:, None] == keys[None, :] + 1, interval_sums, 0.0), axis=1)
            tl.store(partial + offsets, rate_grad)
        else:
            through_key = tl.cumsum(tl.sum(interval_grad, axis=0), axis=0)
            key_grad = tl.gather(through_key, tl.maximum(offsets - 1, 0), axis=0)
            tl.store(partial + offsets, tl.where(offsets > 0, key_grad, 0.0))
            query_grad = tl.cumsum(tl.sum(interval_grad, axis=1), axis=0, reverse=True)
            tl.store(partial + token_tile + offsets, query_grad)
            if query_tile > key_tile + 1:
                middle_grad = tl.sum(tl.sum(interval_grad, axis=1), axis=0)
                tl.store(partial + 2 * token_tile, middle_grad)
    groups: tl.constexpr = heads // heads_per_group
    dest = ((batch_chunk.to(tl.int64) * groups + group) * chunk_size + queries[:, None]) * chunk_size + keys[None, :]
    tl.store(grad_affinities + dest, group_grad, position_mask)


@triton.jit
def _reduce_causal_partials(source, result, chunk_size: tl.constexpr, tiles: tl.constexpr, token_tile: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    rate = tl.program_id(1) * token_tile + tl.arange(0, token_tile)
    rate_tile = rate // token_tile
    lane = rate % token_tile
    pairs: tl.constexpr = tiles * (tiles + 1) // 2
    width: tl.constexpr = 2 * token_tile + 1
    index = tl.arange(0, triton.next_power_of_2(pairs))
    query, key = _causal_pair(index)
    slot = tl.where(
        rate_tile[None, :] == key[:, None],
        lane[None, :],
        tl.where(rate_tile[None, :] == query[:, None], token_tile + lane[None, :], 2 * token_tile),
    )
    relevant = (key[:, None] <= rate_tile[None, :]) & (rate_tile[None, :] <= query[:, None])
    mask = relevant & (rate[None, :] < chunk_size) & (index[:, None] < pairs)
    values = tl.load(source + (row * pairs + index[:, None]) * width + slot, mask, other=0.0)
    tl.store(result + row * chunk_size + rate, tl.sum(values, axis=0), rate < chunk_size)


def _contract_tiles(affinities, decay, values, heads_per_group, *, transpose, bf16_dot=False):
    batch, chunks, chunk_size, heads, features = values.shape
    tiles = triton.cdiv(chunk_size, _TOKEN_TILE)
    output = values.new_empty(values.shape)
    _contract_tiles_kernel[(batch * chunks, heads, tiles * triton.cdiv(features, _FEATURE_TILE))](
        affinities,
        decay,
        values,
        output,
        chunks,
        heads,
        heads_per_group,
        chunk_size,
        features,
        *affinities.stride(),
        *decay.stride(),
        *values.stride(),
        tiles,
        _TOKEN_TILE,
        _FEATURE_TILE,
        transpose,
        bf16_dot,
        num_warps=4,
    )
    return output


def mamba_diagonal_grads(affinities, decay, values, grad_output, heads_per_group, *, bf16_dot=False):
    """Return FP32 gradients for the group affinities, decay rates, and values."""
    batch, chunks, chunk_size, heads, features = values.shape
    tiles = triton.cdiv(chunk_size, _TOKEN_TILE)
    groups = heads // heads_per_group
    pairs = tiles * (tiles + 1) // 2
    decay_partials = decay.new_empty((batch, chunks, heads, pairs, 2 * _TOKEN_TILE + 1))
    grad_affinities = affinities.new_zeros((batch, chunks, groups, chunk_size, chunk_size))
    _tile_gradients_kernel[(batch * chunks, groups, pairs)](
        affinities,
        decay,
        values,
        grad_output,
        grad_affinities,
        decay_partials,
        chunks,
        heads,
        heads_per_group,
        chunk_size,
        features,
        *affinities.stride(),
        *decay.stride(),
        *values.stride(),
        *grad_output.stride(),
        tiles,
        _TOKEN_TILE,
        _FEATURE_TILE,
        bf16_dot,
        num_warps=4,
    )
    grad_decay = decay.new_empty((batch, chunks, heads, chunk_size))
    _reduce_causal_partials[(batch * chunks * heads, tiles)](
        decay_partials, grad_decay, chunk_size, tiles, _TOKEN_TILE, num_warps=4
    )
    grad_decay = grad_decay.permute(0, 2, 1, 3)
    grad_values = _contract_tiles(affinities, decay, grad_output, heads_per_group, transpose=True, bf16_dot=bf16_dot)
    return grad_affinities.permute(0, 1, 3, 4, 2), grad_decay, grad_values


class _MambaDiagonal(torch.autograd.Function):
    @staticmethod
    def forward(ctx, affinities, decay, values, heads_per_group):
        ctx.save_for_backward(affinities, decay, values)
        ctx.heads_per_group = heads_per_group
        return _contract_tiles(affinities, decay, values, heads_per_group, transpose=False)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_output):
        affinities, decay, values = ctx.saved_tensors
        heads_per_group = ctx.heads_per_group
        return (*mamba_diagonal_grads(affinities, decay, values, grad_output, heads_per_group), None)


@triton.jit(do_not_specialize=_STATE_FORWARD_RUNTIME_ARGS, do_not_specialize_on_alignment=_STATE_FORWARD_RUNTIME_ARGS)
def _state_scan_kernel(
    initial,
    summaries,
    decay,
    carried,
    heads: tl.constexpr,
    features: tl.constexpr,
    state_size: tl.constexpr,
    chunks,
    initial_batch_stride,
    initial_head_stride: tl.constexpr,
    initial_feature_stride: tl.constexpr,
    initial_state_stride: tl.constexpr,
    summaries_batch_stride,
    summaries_chunk_stride: tl.constexpr,
    summaries_head_stride: tl.constexpr,
    summaries_feature_stride: tl.constexpr,
    summaries_state_stride: tl.constexpr,
    decay_batch_stride,
    decay_head_stride,
    decay_chunk_stride: tl.constexpr,
    tile: tl.constexpr,
):
    batch_head = tl.program_id(0).to(tl.int64)
    batch, head = batch_head // heads, batch_head % heads
    position = tl.program_id(1) * tile + tl.arange(0, tile)
    feature, state = position // state_size, position % state_size
    mask = position < features * state_size
    entry = initial + batch * initial_batch_stride + head * initial_head_stride
    entry += feature * initial_feature_stride + state * initial_state_stride
    summary = summaries + batch * summaries_batch_stride + head * summaries_head_stride
    summary += feature * summaries_feature_stride + state * summaries_state_stride
    output_stride: tl.constexpr = heads * features * state_size
    output = carried + batch * (chunks + 1) * output_stride + head * features * state_size + position
    rate = decay + batch * decay_batch_stride + head * decay_head_stride
    current = tl.load(entry, mask, other=0.0)
    tl.store(output, current, mask)
    for chunk in range(chunks):
        coefficient = tl.exp(tl.load(rate + chunk * decay_chunk_stride))
        value = tl.load(summary + chunk * summaries_chunk_stride, mask, other=0.0)
        current = current * coefficient + value
        tl.store(output + (chunk + 1) * output_stride, current, mask)


@triton.jit(
    do_not_specialize=_STATE_BACKWARD_RUNTIME_ARGS, do_not_specialize_on_alignment=_STATE_BACKWARD_RUNTIME_ARGS
)
def _state_scan_backward_kernel(
    grad_output,
    decay,
    carried,
    grad_initial,
    grad_summaries,
    decay_partials,
    heads: tl.constexpr,
    features: tl.constexpr,
    state_size: tl.constexpr,
    chunks,
    grad_batch_stride,
    grad_chunk_stride,
    grad_head_stride,
    grad_feature_stride,
    grad_state_stride,
    decay_batch_stride,
    decay_head_stride,
    decay_chunk_stride: tl.constexpr,
    tile: tl.constexpr,
    tiles: tl.constexpr,
):
    batch_head = tl.program_id(0).to(tl.int64)
    batch, head = batch_head // heads, batch_head % heads
    feature_tile = tl.program_id(1)
    position = feature_tile * tile + tl.arange(0, tile)
    feature, state = position // state_size, position % state_size
    per_head: tl.constexpr = features * state_size
    chunk_stride: tl.constexpr = heads * per_head
    mask = position < per_head
    grad = grad_output + batch * grad_batch_stride + head * grad_head_stride
    grad += feature * grad_feature_stride + state * grad_state_stride
    output = carried + batch * (chunks + 1) * chunk_stride + head * per_head + position
    summary = grad_summaries + batch * chunks * chunk_stride + head * per_head + position
    rate = decay + batch * decay_batch_stride + head * decay_head_stride
    partial = decay_partials + batch_head * chunks * tiles + feature_tile
    carry_grad = tl.load(grad + chunks * grad_chunk_stride, mask, other=0.0)
    for reverse_index in range(chunks):
        chunk = chunks - 1 - reverse_index
        coefficient = tl.exp(tl.load(rate + chunk * decay_chunk_stride))
        before = tl.load(output + chunk * chunk_stride, mask, other=0.0)
        tl.store(summary + chunk * chunk_stride, carry_grad, mask)
        tl.store(partial + chunk * tiles, coefficient * tl.sum(carry_grad * before, axis=0))
        carry_grad = carry_grad * coefficient + tl.load(grad + chunk * grad_chunk_stride, mask, other=0.0)
    tl.store(grad_initial + batch_head * per_head + position, carry_grad, mask)


class _MambaInterchunk(torch.autograd.Function):
    @staticmethod
    def forward(ctx, initial, summaries, decay):
        batch, chunks, heads, features, state_size = summaries.shape
        output = summaries.new_empty((batch, chunks + 1, heads, features, state_size))
        tiles = triton.cdiv(features * state_size, _STATE_TILE)
        initial = initial.squeeze(1)
        _state_scan_kernel[(batch * heads, tiles)](
            initial,
            summaries,
            decay,
            output,
            heads,
            features,
            state_size,
            chunks,
            *initial.stride(),
            *summaries.stride(),
            *decay.stride(),
            _STATE_TILE,
            num_warps=4,
        )
        ctx.save_for_backward(decay, output)
        return output

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_output):
        decay, carried = ctx.saved_tensors
        batch, entries, heads, features, state_size = carried.shape
        chunks = entries - 1
        tiles = triton.cdiv(features * state_size, _STATE_TILE)
        grad_initial = carried.new_empty((batch, 1, heads, features, state_size))
        grad_summaries = carried.new_empty((batch, chunks, heads, features, state_size))
        decay_partials = carried.new_empty((batch, heads, chunks, tiles))
        _state_scan_backward_kernel[(batch * heads, tiles)](
            grad_output,
            decay,
            carried,
            grad_initial,
            grad_summaries,
            decay_partials,
            heads,
            features,
            state_size,
            chunks,
            *grad_output.stride(),
            *decay.stride(),
            _STATE_TILE,
            tiles,
            num_warps=4,
        )
        return grad_initial, grad_summaries, decay_partials.sum(dim=-1)


@triton.jit(do_not_specialize=_SUMMARY_RELAY_RUNTIME_ARGS, do_not_specialize_on_alignment=_SUMMARY_RELAY_RUNTIME_ARGS)
def _state_summary_adjoint_kernel(
    grad_history,
    grad_final,
    decay,
    carried,
    grad_initial,
    grad_summaries,
    decay_partials,
    heads: tl.constexpr,
    features: tl.constexpr,
    state_size: tl.constexpr,
    chunks,
    history_batch_stride,
    history_chunk_stride,
    history_head_stride,
    history_feature_stride,
    history_state_stride,
    final_batch_stride,
    final_head_stride,
    final_feature_stride,
    final_state_stride,
    decay_batch_stride,
    decay_head_stride,
    decay_chunk_stride: tl.constexpr,
    tile: tl.constexpr,
    tiles: tl.constexpr,
    has_history: tl.constexpr,
    has_final: tl.constexpr,
):
    batch_head = tl.program_id(0).to(tl.int64)
    batch, head = batch_head // heads, batch_head % heads
    state_tile = tl.program_id(1)
    position = state_tile * tile + tl.arange(0, tile)
    feature, state = position // state_size, position % state_size
    per_head: tl.constexpr = features * state_size
    chunk_stride: tl.constexpr = heads * per_head
    live = position < per_head
    if has_history:
        grad_history += batch * history_batch_stride + head * history_head_stride
        grad_history += feature * history_feature_stride + state * history_state_stride
    carry_grad = tl.full((tile,), 0.0, tl.float32)
    if has_final:
        grad_final += batch * final_batch_stride + head * final_head_stride
        grad_final += feature * final_feature_stride + state * final_state_stride
        carry_grad = tl.load(grad_final, live, 0.0)
    output = carried + batch * (chunks + 1) * chunk_stride + head * per_head + position
    summary = grad_summaries + batch * chunks * chunk_stride + head * per_head + position
    rate = decay + batch * decay_batch_stride + head * decay_head_stride
    partial = decay_partials + batch_head * chunks * tiles + state_tile
    for reverse_index in range(chunks):
        chunk = chunks - 1 - reverse_index
        coefficient = tl.exp(tl.load(rate + chunk * decay_chunk_stride))
        before = tl.load(output + chunk * chunk_stride, live, 0.0)
        # This edge feeds the same BF16 BMM operands as the native cast.
        # Decay and recurrence continue to consume the original FP32 carry.
        tl.store(summary + chunk * chunk_stride, carry_grad.to(tl.bfloat16), live)
        tl.store(partial + chunk * tiles, coefficient * tl.sum(carry_grad * before, axis=0))
        incoming = tl.full((tile,), 0.0, tl.float32)
        if has_history:
            incoming = tl.load(grad_history + chunk * history_chunk_stride, live, 0.0)
        carry_grad = carry_grad * coefficient + incoming
    tl.store(grad_initial + batch_head * per_head + position, carry_grad, live)


class _MambaInterchunkWithSummaryAdjoint(_MambaInterchunk):
    @staticmethod
    def forward(ctx, initial, summaries, decay, summary_adjoint):
        if summary_adjoint.shape != summaries.shape or summary_adjoint.dtype != torch.bfloat16:
            raise ValueError("The state-summary relay requires a BF16 edge of the same shape.")
        ctx.set_materialize_grads(False)
        output = _MambaInterchunk.forward(ctx, initial, summaries, decay)
        return output[:, :-1], output[:, -1]

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_history, grad_final):
        if grad_history is None and grad_final is None:
            return None, None, None, None
        decay, carried = ctx.saved_tensors
        batch, entries, heads, features, state_size = carried.shape
        chunks = entries - 1
        tiles = triton.cdiv(features * state_size, _STATE_TILE)
        grad_initial = carried.new_empty((batch, 1, heads, features, state_size))
        grad_summaries = carried.new_empty((batch, chunks, heads, features, state_size), dtype=torch.bfloat16)
        decay_partials = carried.new_empty((batch, heads, chunks, tiles))
        _state_summary_adjoint_kernel[(batch * heads, tiles)](
            grad_history,
            grad_final,
            decay,
            carried,
            grad_initial,
            grad_summaries,
            decay_partials,
            heads,
            features,
            state_size,
            chunks,
            *((0,) * 5 if grad_history is None else grad_history.stride()),
            *((0,) * 4 if grad_final is None else grad_final.stride()),
            *decay.stride(),
            _STATE_TILE,
            tiles,
            grad_history is not None,
            grad_final is not None,
            num_warps=4,
        )
        if (batch, chunks) in _CARRY_SHAPES:
            _verify_summary_adjoint_warm(carried.device)
            _record_summary_adjoint(carried.device)
        return grad_initial, None, decay_partials.sum(dim=-1), grad_summaries


@cache
def _record_summary_adjoint(device: torch.device) -> None:
    logger.info("Nemotron Mamba recurrence supplied its first Lightning BF16 summary adjoint on %s.", device)


@cache
def warm_mamba_summary_adjoint(device: torch.device) -> None:
    """Warm the history-only one-card signature used by the fused Lightning scan norm."""
    with torch.enable_grad(), torch.autocast(device.type, enabled=False):
        initial = torch.zeros((1, 1, 64, 64, 128), device=device)
        summary = torch.zeros_like(initial, requires_grad=True)
        decay = torch.zeros((1, 64, 1, 128), device=device)[..., -1].requires_grad_()
        adjoint = initial.new_empty((), dtype=torch.bfloat16, requires_grad=True).expand_as(initial)
        history, _ = _MambaInterchunkWithSummaryAdjoint.apply(initial, summary, decay, adjoint)
        torch.autograd.grad(history, (adjoint, decay), torch.zeros_like(history))
    count = len(_state_summary_adjoint_kernel.device_caches[device.index][0])
    _warmed_summary_adjoint[device] = count


def _verify_summary_adjoint_warm(device: torch.device) -> None:
    count = len(_state_summary_adjoint_kernel.device_caches[device.index][0])
    if _warmed_summary_adjoint.get(device) != count:
        raise RuntimeError("The Lightning BF16 summary adjoint must reuse its model-load signature.")


def mamba_interchunk_with_summary_adjoint(
    initial: torch.Tensor, summaries: torch.Tensor, decay: torch.Tensor, adjoint: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Split the native carry and final state so summary BMMs receive the rounded BF16 cotangent."""
    _require_fp32_cuda(summaries, initial, decay)
    device = summaries.device
    batch, chunks = summaries.shape[:2]
    if not (
        (batch, chunks) in _CARRY_SHAPES
        and summaries.shape == (batch, chunks, 64, 64, 128)
        and initial.shape == (batch, 1, 64, 64, 128)
        and decay.shape == (batch, 64, chunks)
        and decay.stride(-1) == 128
        and adjoint.device == device
    ):
        raise ValueError("The BF16 recurrence relay requires the warmed Lightning layout.")
    return _MambaInterchunkWithSummaryAdjoint.apply(initial, summaries, decay, adjoint)


_PACKED_CARRY_RUNTIME_ARGS = (
    "chunks",
    "initial_batch_stride",
    "summary_batch_stride",
    "rate_batch_stride",
    "rate_head_stride",
)


@triton.jit(do_not_specialize=_PACKED_CARRY_RUNTIME_ARGS, do_not_specialize_on_alignment=_PACKED_CARRY_RUNTIME_ARGS)
def _dual_recurrence_kernel(
    initial,
    summaries,
    decay,
    carried,
    packed,
    heads: tl.constexpr,
    features: tl.constexpr,
    states: tl.constexpr,
    heads_per_group: tl.constexpr,
    chunks,
    initial_batch_stride,
    initial_head_stride: tl.constexpr,
    initial_feature_stride: tl.constexpr,
    initial_coord_stride: tl.constexpr,
    summary_batch_stride,
    summary_chunk_stride: tl.constexpr,
    summary_head_stride: tl.constexpr,
    summary_feature_stride: tl.constexpr,
    summary_coord_stride: tl.constexpr,
    rate_batch_stride,
    rate_head_stride,
    rate_chunk_stride: tl.constexpr,
    feature_tile: tl.constexpr,
    state_tile: tl.constexpr,
):
    batch_head = tl.program_id(0).to(tl.int64)
    batch, head = batch_head // heads, batch_head % heads
    feature = tl.program_id(1) * feature_tile + tl.arange(0, feature_tile)
    state = tl.program_id(2) * state_tile + tl.arange(0, state_tile)
    live = (feature[:, None] < features) & (state[None, :] < states)
    initial_offset = feature[:, None] * initial_feature_stride + state[None, :] * initial_coord_stride
    summary_offset = feature[:, None] * summary_feature_stride + state[None, :] * summary_coord_stride
    initial += batch * initial_batch_stride + head * initial_head_stride + initial_offset
    summaries += batch * summary_batch_stride + head * summary_head_stride + summary_offset
    decay += batch * rate_batch_stride + head * rate_head_stride

    # FP32 statistics keep the original feature-major order for the native-size dDecay reduction.
    carried_stride: tl.constexpr = heads * features * states
    if carried is not None:
        carried += (batch * (chunks + 1) * heads + head) * features * states
        carried += feature[:, None] * states + state[None, :]

    # Each CTA covers consecutive BF16 features and FP32 states, so both stores can use complete sectors.
    groups: tl.constexpr = heads // heads_per_group
    width: tl.constexpr = heads_per_group * features
    packed_stride: tl.constexpr = groups * width * states
    group, local_head = head // heads_per_group, head % heads_per_group
    packed += (batch * chunks * groups + group) * states * width + local_head * features
    packed += state[:, None] * width + feature[None, :]

    current = tl.load(initial, live, 0.0)
    if carried is not None:
        tl.store(carried, current, live)
    # A stateless checkpoint forward consumes only the states entering each chunk.
    updates = chunks if carried is not None else chunks - 1
    for chunk in range(updates):
        tl.store(
            packed + chunk * packed_stride,
            tl.trans(current.to(tl.bfloat16)),
            tl.trans(live),
        )
        coefficient = tl.exp(tl.load(decay + chunk * rate_chunk_stride))
        summary = tl.load(summaries + chunk * summary_chunk_stride, live, 0.0)
        current = current * coefficient + summary
        if carried is not None:
            tl.store(carried + (chunk + 1) * carried_stride, current, live)
    if carried is None:
        tl.store(packed + updates * packed_stride, tl.trans(current.to(tl.bfloat16)), tl.trans(live))


def _launch_packed_carry(initial, summaries, decay, groups, *, packed_only=False):
    batch, chunks, heads, features, states = summaries.shape
    heads_per_group = heads // groups
    carried = None if packed_only else summaries.new_empty((batch, chunks + 1, heads, features, states))
    packed = summaries.new_empty((batch * chunks * groups, states, heads_per_group * features), dtype=torch.bfloat16)
    start = initial.squeeze(1)
    feature_tile = state_tile = 16
    _dual_recurrence_kernel[(batch * heads, triton.cdiv(features, feature_tile), triton.cdiv(states, state_tile))](
        start,
        summaries,
        decay,
        carried,
        packed,
        heads,
        features,
        states,
        heads_per_group,
        chunks,
        *start.stride(),
        *summaries.stride(),
        *decay.stride(),
        feature_tile,
        state_tile,
        num_warps=4,
    )
    return carried, packed


class _MambaInterchunkWithCarryPack(_MambaInterchunkWithSummaryAdjoint):
    @staticmethod
    def forward(ctx, initial, summaries, decay, summary_adjoint, groups):
        if summary_adjoint.shape != summaries.shape or summary_adjoint.dtype != torch.bfloat16:
            raise ValueError("The packed carry requires the matching BF16 summary adjoint edge.")
        carried, packed = _launch_packed_carry(initial, summaries, decay, groups)
        ctx.set_materialize_grads(False)
        ctx.mark_non_differentiable(packed)
        ctx.save_for_backward(decay, carried)
        return carried[:, :-1], carried[:, -1], packed

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_history, grad_final, grad_packed):
        if grad_packed is not None:
            raise RuntimeError("The packed state is an operand owned by the existing off-diagonal adjoint.")
        return (*_MambaInterchunkWithSummaryAdjoint.backward(ctx, grad_history, grad_final), None)


@cache
def _record_carry_pack(device: torch.device, training: bool) -> None:
    role = "training" if training else "cold"
    logger.info(
        "Nemotron produced its first Lightning %s carried-state GEMM operand during recurrence on %s.", role, device
    )


@cache
def warm_mamba_carry_pack(device: torch.device) -> None:
    """Warm the dual-output Lightning carry signature without retaining a training graph."""
    initial = torch.zeros((1, 1, 64, 64, 128), device=device)
    summaries = torch.zeros_like(initial)
    decay = torch.zeros((1, 64, 1, 128), device=device)[..., -1]
    _launch_packed_carry(initial, summaries, decay, 8)
    _launch_packed_carry(initial, summaries, decay, 8, packed_only=True)
    _warmed_carry_pack[device] = len(_dual_recurrence_kernel.device_caches[device.index][0])


def mamba_interchunk_with_carry_pack(
    initial: torch.Tensor,
    summaries: torch.Tensor,
    decay: torch.Tensor,
    summary_adjoint: torch.Tensor | None,
    *,
    packed_only: bool = False,
) -> tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor]:
    """Emit the native BF16 GEMM operand and, unless unneeded in a cold checkpoint, both FP32 outputs."""
    _require_fp32_cuda(summaries, initial, decay)
    device = summaries.device
    batch, chunks = summaries.shape[:2]
    if not (
        (batch, chunks) in _CARRY_SHAPES
        and summaries.shape == (batch, chunks, 64, 64, 128)
        and initial.shape == (batch, 1, 64, 64, 128)
        and decay.shape == (batch, 64, chunks)
        and decay.stride(-1) == 128
        and device in _warmed_carry_pack
    ):
        raise ValueError("The dual-output recurrence requires the warmed Lightning layout.")
    if packed_only:
        if (
            torch.is_grad_enabled()
            or summary_adjoint is not None
            or (batch, chunks * 128) not in LIGHTNING_CHECKPOINT_SHAPES
        ):
            raise ValueError("Packed-only carry is restricted to stateless Lightning checkpoint forward.")
        history, packed = _launch_packed_carry(initial, summaries, decay, 8, packed_only=True)
        final = None
    elif summary_adjoint is not None:
        if summary_adjoint.device != device:
            raise ValueError("The BF16 summary adjoint must be on the recurrence device.")
        history, final, packed = _MambaInterchunkWithCarryPack.apply(initial, summaries, decay, summary_adjoint, 8)
    else:
        if torch.is_grad_enabled() and any(tensor.requires_grad for tensor in (initial, summaries, decay)):
            raise ValueError("Differentiable carry packing requires the BF16 summary adjoint.")
        carried, packed = _launch_packed_carry(initial, summaries, decay, 8)
        history, final = carried[:, :-1], carried[:, -1]
    if _warmed_carry_pack[device] != len(_dual_recurrence_kernel.device_caches[device.index][0]):
        raise RuntimeError("Lightning carry packing must reuse its model-load signature.")
    _record_carry_pack(device, summary_adjoint is not None)
    return history, final, packed


def _require_fp32_cuda(reference: torch.Tensor, *inputs: torch.Tensor) -> None:
    if not reference.is_cuda or any(
        tensor.device != reference.device or tensor.dtype != torch.float32 for tensor in (reference, *inputs)
    ):
        raise ValueError("Mamba scan operands must share one CUDA device and use FP32.")


def mamba_scan_diagonal(
    affinities: torch.Tensor, decay: torch.Tensor, values: torch.Tensor, heads_per_group: int
) -> torch.Tensor:
    """Contract within chunks using shared group affinities and causal exponential decay per head."""
    _require_fp32_cuda(values, affinities, decay)
    batch, chunks, chunk_size, heads, features = values.shape
    if (
        min(batch, chunks, chunk_size, heads, features, heads_per_group) < 1
        or heads % heads_per_group
        or affinities.shape != (batch, chunks, chunk_size, chunk_size, heads // heads_per_group)
        or decay.shape != (batch, heads, chunks, chunk_size)
    ):
        raise ValueError("Mamba scan affinities and decay must match the values' chunks and head groups.")
    return _MambaDiagonal.apply(affinities, decay, values, heads_per_group)


def mamba_scan_interchunk(initial: torch.Tensor, summaries: torch.Tensor, decay: torch.Tensor) -> torch.Tensor:
    """Return the initial state and each subsequent state of the affine recurrence across chunks."""
    _require_fp32_cuda(summaries, initial, decay)
    batch, chunks, heads, features, state_size = summaries.shape
    if (
        min(batch, chunks, heads, features, state_size) < 1
        or initial.shape != (batch, 1, heads, features, state_size)
        or decay.shape != (batch, heads, chunks)
    ):
        raise ValueError("Mamba state scan inputs must agree on their batch and state geometry.")
    return _MambaInterchunk.apply(initial, summaries, decay)
