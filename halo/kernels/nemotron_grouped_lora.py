"""Fuse Lightning's frozen grouped GEMM and rank-32 LoRA output on Hopper."""

from __future__ import annotations

import logging
from functools import cache

import torch
import triton
import triton.language as tl
from triton.tools.tensor_descriptor import TensorDescriptor

from halo.env import env_flag
from halo.kernels.lowp.frozen_lightning import (
    BANK_DTYPE,
    QAT_FP8,
    QAT_GRAPH_A,
    bank_consumed,
    bank_contiguous,
    bank_dx,
    bank_forward,
    bank_scale,
)
from halo.kernels.nemotron_clip import warm_guarded_clip
from halo.kernels.nemotron_warp import projection_columns, warp_project

NEMOTRON_LIGHTNING_UP_SHAPE = (128, 2688, 1856)
NEMOTRON_LIGHTNING_DOWN_SHAPE = (128, 1856, 2688)
_TILE = (64, 128, 64)
_WEIGHT_FIRST_TILE = (128, 128, 64)
_WEIGHT_FIRST_ROWS = 49_152
_WIDE_WEIGHT_FIRST_MIN_ROWS = 98_304
_WIDE_WEIGHT_FIRST_MAX_ROWS = 196_608
_WIDE_GROUPED_LORA = env_flag("HALO_NEMOTRON_WIDE_GROUPED_LORA")
_STAGES = 3
_WARP = env_flag("HALO_NEMOTRON_WARP_GROUPED")
INDIRECT_UP = _WARP and env_flag("HALO_NEMOTRON_IMPLICIT_W2")
TMA_UP_DX = env_flag("HALO_NEMOTRON_TMA_UP_DX")
TMA_DOWN_DX = env_flag("HALO_NEMOTRON_TMA_DOWN_DX")
_RANK = 32
_warmed_devices: set[torch.device] = set()


@cache
def _note_wide_projection(device, rows, width, output):
    logging.getLogger(__name__).info(
        "Nemotron used the %s-row grouped LoRA tile for %d by %d.", f"{rows:,}", width, output
    )


@cache
def is_hopper_grouped_lora_device(device: torch.device) -> bool:
    return device.type == "cuda" and torch.cuda.get_device_capability(device) == (9, 0)


@triton.jit
def _grouped_lora_tile_ends(offsets, tile_ends, experts: tl.constexpr, tiles_n: tl.constexpr, block_m: tl.constexpr):
    group = tl.arange(0, experts)
    end = tl.load(offsets + group)
    previous = tl.load(offsets + group - 1, group > 0, 0)
    counts = tl.cdiv(end - previous, block_m) * tiles_n
    tl.store(tile_ends + group, tl.cumsum(counts))


@triton.jit
def _tile_coordinates(
    offsets, tile_ends, prefix, tile, block_m: tl.constexpr, block_n: tl.constexpr, row_run: tl.constexpr = 0
):
    expert = tl.sum((prefix <= tile).to(tl.int32))
    begin = tl.load(offsets + expert - 1, expert > 0, 0)
    end = tl.load(offsets + expert)
    first_tile = tl.load(tile_ends + expert - 1, expert > 0, 0)
    m_tiles = tl.cdiv(end - begin, block_m)
    index = tile - first_tile
    if row_run:
        # Keep the same token gather hot while adjacent CTAs traverse columns.
        return expert, end, begin + (index // row_run) * block_m, (index % row_run) * block_n
    else:
        return expert, end, begin + (index % m_tiles) * block_m, (index // m_tiles) * block_n


@triton.jit
def _grouped_lora_kernel(
    value_descriptor,
    weight_descriptor,
    hidden,
    adapter,
    offsets,
    tile_ends,
    output,
    k: tl.constexpr,
    n: tl.constexpr,
    experts: tl.constexpr,
    block_m: tl.constexpr,
    block_n: tl.constexpr,
    block_k: tl.constexpr,
    stages: tl.constexpr,
):
    prefix = tl.load(tile_ends + tl.arange(0, experts))
    tiles = tl.load(tile_ends + experts - 1)
    program = tl.program_id(0)
    finish = tl.minimum(tiles, program + 1)
    for tile in range(program, finish, tl.num_programs(0)):
        expert, end, m0, n0 = _tile_coordinates(offsets, tile_ends, prefix, tile, block_m, block_n)

        base = tl.zeros((block_m, block_n), tl.float32)
        for step in tl.range(tl.cdiv(k, block_k), num_stages=stages):
            value = value_descriptor.load([m0, step * block_k])
            weight = weight_descriptor.load([expert * k + step * block_k, n0])
            base = tl.dot(value, weight, acc=base)

        rows = m0 + tl.arange(0, block_m)
        cols = n0 + tl.arange(0, block_n)
        rank = tl.arange(0, 32)
        h = tl.load(hidden + rows[:, None] * 32 + rank[None, :], rows[:, None] < end, 0)
        b = tl.load(adapter + (expert * 32 + rank[:, None]) * n + cols[None, :], cols[None, :] < n, 0)
        # The grouped products and the scaled LoRA output each round to BF16 before the add.
        delta = tl.dot(h, b).to(tl.bfloat16).to(tl.float32)
        base = base.to(tl.bfloat16).to(tl.float32)
        scaled = (2.0 * delta).to(tl.bfloat16).to(tl.float32)
        result = (base + scaled).to(tl.bfloat16)
        tl.store(
            output + rows[:, None] * n + cols[None, :],
            result,
            (rows[:, None] < end) & (cols[None, :] < n),
        )


@triton.jit
def _weight_first_grouped_lora_kernel(
    value_descriptor,
    weight_descriptor,
    hidden,
    adapter,
    offsets,
    tile_ends,
    output,
    k: tl.constexpr,
    n: tl.constexpr,
    experts: tl.constexpr,
    block_m: tl.constexpr,
    block_n: tl.constexpr,
    block_k: tl.constexpr,
    stages: tl.constexpr,
):
    tile = tl.program_id(0)
    if tile < tl.load(tile_ends + experts - 1):
        prefix = tl.load(tile_ends + tl.arange(0, experts))
        expert, end, m0, n0 = _tile_coordinates(offsets, tile_ends, prefix, tile, block_m, block_n)
        # Computing the transposed tile gives the frozen weights the left WGMMA operand.
        base = tl.zeros((block_n, block_m), tl.float32)
        for step in tl.range(tl.cdiv(k, block_k), num_stages=stages):
            k0 = step * block_k
            value = value_descriptor.load([m0, k0])
            weight = weight_descriptor.load([expert * k + k0, n0])
            base = tl.dot(weight.T, value.T, acc=base)

        rows = m0 + tl.arange(0, block_m)
        cols = n0 + tl.arange(0, block_n)
        rank = tl.arange(0, 32)
        h = tl.load(hidden + rows[:, None] * 32 + rank[None, :], rows[:, None] < end, 0)
        b = tl.load(adapter + (expert * 32 + rank[:, None]) * n + cols[None, :], cols[None, :] < n, 0)
        delta = tl.dot(b.T, h.T).to(tl.bfloat16).to(tl.float32)
        base = base.to(tl.bfloat16).to(tl.float32)
        scaled = (2.0 * delta).to(tl.bfloat16).to(tl.float32)
        tl.store(
            output + rows[None, :] * n + cols[:, None],
            (base + scaled).to(tl.bfloat16),
            (rows[None, :] < end) & (cols[:, None] < n),
        )


def _launch(value, weight, hidden, adapter, offsets, *, weight_first, output=None, tokens=None):
    rows, k = hidden.size(0), value.size(1)
    experts, n = offsets.numel(), weight.size(-1)
    block_m, block_n, block_k = _WEIGHT_FIRST_TILE if weight_first else _TILE
    kernel = _weight_first_grouped_lora_kernel if weight_first else _grouped_lora_kernel
    if _WARP:
        block_n = projection_columns(block_m, False, fp8=QAT_FP8)
    tiles_n = triton.cdiv(n, block_n)
    tile_ends = torch.empty_like(offsets)
    if output is None:
        output = value.new_empty((rows, n))
    _grouped_lora_tile_ends[(1,)](offsets, tile_ends, experts, tiles_n, block_m)
    # Each expert can contribute one partial row tile. Excess CTAs do no work.
    tiles = (triton.cdiv(rows, block_m) + experts - 1) * tiles_n
    if _WARP:
        return warp_project(
            value,
            bank_forward(weight) if QAT_FP8 else weight,
            hidden,
            adapter,
            offsets,
            tile_ends,
            output,
            tiles,
            block_m,
            tokens=tokens,
            bank_scale=bank_scale(weight),
        )
    kernel[(tiles,)](
        TensorDescriptor.from_tensor(value, [block_m, block_k]),
        TensorDescriptor.from_tensor(weight.view(-1, n), [block_k, block_n]),
        hidden,
        adapter,
        offsets,
        tile_ends,
        output,
        k,
        n,
        experts,
        block_m,
        block_n,
        block_k,
        _STAGES,
        num_warps=8 if weight_first else 4,
        num_stages=_STAGES,
        enable_fp_fusion=False,
    )
    return output


def nemotron_grouped_lora(
    value: torch.Tensor,
    weight: torch.Tensor,
    hidden: torch.Tensor,
    adapter: torch.Tensor,
    offsets: torch.Tensor,
    *,
    output: torch.Tensor | None = None,
    tokens: torch.Tensor | None = None,
) -> torch.Tensor:
    """Project sorted BF16 rows with a frozen bank and the rank-32 LoRA output bank."""
    if weight.shape not in (NEMOTRON_LIGHTNING_UP_SHAPE, NEMOTRON_LIGHTNING_DOWN_SHAPE) or value.ndim != 2:
        raise ValueError("Grouped LoRA requires a Lightning expert bank and two-dimensional routed rows.")
    experts, k, n = weight.shape
    rows = value.size(0) if tokens is None else tokens.numel()
    if tokens is not None and (
        not INDIRECT_UP
        or weight.shape != NEMOTRON_LIGHTNING_UP_SHAPE
        or rows != 6 * value.size(0)
        or rows not in (24576, 49152, 98304, 104448, 110592, 196608)
        or tokens.shape != (rows,)
        or tokens.device != value.device
        or tokens.dtype != torch.int64
        or not tokens.is_contiguous()
        or tokens.data_ptr() % 16
        or output is not None
    ):
        raise ValueError("Expected six aligned token indices per input for the indirect W1 product.")
    if (
        rows == 0
        or rows * n >= 1 << 31
        or value.size(1) != k
        or weight.requires_grad
        or hidden.shape != (rows, _RANK)
        or adapter.shape != (experts, _RANK, n)
        or offsets.shape != (experts,)
        or offsets.dtype != torch.int32
        or offsets.device != value.device
        or not offsets.is_contiguous()
        or offsets.data_ptr() % 16
        or any(
            t.dtype != (BANK_DTYPE if t is weight else torch.bfloat16)
            or t.device != value.device
            or not bank_contiguous(t)
            or t.data_ptr() % 16
            for t in (value, weight, hidden, adapter)
        )
    ):
        raise ValueError("Grouped LoRA requires aligned BF16 inputs, a frozen bank and int32 local offsets.")
    if output is not None and (
        output.shape != (rows, n)
        or output.device != value.device
        or output.dtype != torch.bfloat16
        or output.requires_grad
        or not output.is_contiguous()
        or output.data_ptr() % 16
    ):
        raise ValueError("Grouped LoRA output must be a dedicated contiguous BF16 destination.")
    if value.device not in _warmed_devices:
        raise RuntimeError("Hopper grouped LoRA was not warmed. Load the model through Halo.")
    wide = _WIDE_GROUPED_LORA and (
        rows in (24_576, 49_152) or _WIDE_WEIGHT_FIRST_MIN_ROWS <= rows <= _WIDE_WEIGHT_FIRST_MAX_ROWS
    )
    if tokens is not None and not wide:
        raise RuntimeError("Direct W1 gather requires the wide grouped tile.")
    result = _launch(
        value,
        weight,
        hidden,
        adapter,
        offsets,
        weight_first=wide or rows == _WEIGHT_FIRST_ROWS or (_WARP and rows in (12288, 24576)),
        output=output,
        tokens=tokens,
    )
    if wide:
        _note_wide_projection(value.device, rows, k, n)
    return result


def warm_nemotron_grouped_lora(device: torch.device) -> None:
    """Warm the projection roles with descriptors whose row dimensions stay runtime values."""
    if not is_hopper_grouped_lora_device(device):
        return
    if device.index is None:
        device = torch.device(device.type, torch.cuda.current_device())
    # Native QAT can load prebuilt banks before the EP layer hook runs.
    # Both loaders pass through this device-normalized warmup.
    warm_guarded_clip(device)
    if device in _warmed_devices:
        return
    experts, hidden, width = NEMOTRON_LIGHTNING_UP_SHAPE
    bf16 = {"dtype": torch.bfloat16, "device": device}
    with torch.cuda.device(device):
        # Warm the full expert-count grid with only its first expert active.
        bank = torch.zeros(hidden * width, device=device, dtype=BANK_DTYPE)
        for weight_first, tile in ((False, _TILE), (True, _WEIGHT_FIRST_TILE)):
            rows = tile[0]
            offsets = torch.full((experts,), rows, dtype=torch.int32, device=device)
            lora_hidden = torch.zeros((rows, _RANK), **bf16)
            for _, k, n in (NEMOTRON_LIGHTNING_UP_SHAPE, NEMOTRON_LIGHTNING_DOWN_SHAPE):
                value = torch.zeros((rows, k), **bf16)
                adapter = torch.zeros((1, _RANK, n), **bf16)
                _launch(value, bank.view(1, k, n), lora_hidden, adapter, offsets, weight_first=weight_first)
            if weight_first and INDIRECT_UP:
                index = torch.zeros(rows, dtype=torch.int64, device=device)
                value = torch.zeros((64, hidden), **bf16)
                adapter = torch.zeros((1, _RANK, width), **bf16)
                _launch(
                    value, bank.view(1, hidden, width), lora_hidden, adapter, offsets, weight_first=True, tokens=index
                )
    _warmed_devices.add(device)


@triton.jit
def routed_gradient_tile(dy, tokens, gates, row, col, end, width: tl.constexpr):
    live = row < end
    if tokens is None:
        return tl.load(dy + row[:, None] * width + col[None, :], live[:, None], 0)
    else:
        token = tl.load(tokens + row, live, 0).to(tl.int32)
        gate = tl.load(gates + row, live, 0).to(tl.float32)
        grad = tl.load(dy + token[:, None] * width + col[None, :], live[:, None], 0)
        return (grad.to(tl.float32) * gate[:, None]).to(tl.bfloat16)


@triton.jit
def _grouped_input_adjoint(
    dy,
    tokens,
    gates,
    bank,
    latent,
    adapter,
    mask,
    preactivation,
    offsets,
    ends,
    result,
    k: tl.constexpr,
    n: tl.constexpr,
    experts: tl.constexpr,
    bm: tl.constexpr,
    bn: tl.constexpr,
    bk: tl.constexpr,
    stages: tl.constexpr,
    packed: tl.constexpr,
    activation: tl.constexpr,
):
    tile = tl.program_id(0)
    if tile < tl.load(ends + experts - 1):
        prefix = tl.load(ends + tl.arange(0, experts))
        expert, end, m0, n0 = _tile_coordinates(
            offsets, ends, prefix, tile, bm, bn, (n + bn - 1) // bn if tokens is not None else 0
        )
        acc = tl.zeros((bm, bn), tl.float32)
        # The bank keeps its TMA load in both modes. Gather only the cotangent tile for implicit W2.
        for step in tl.range(k // bk, num_stages=stages):
            if tokens is None:
                g = dy.load([m0, step * bk])
            else:
                g = routed_gradient_tile(
                    dy, tokens, gates, m0 + tl.arange(0, bm), step * bk + tl.arange(0, bk), end, k
                )
            w = bank.load([expert * n + n0, step * bk])
            acc = tl.dot(g, w.T, acc=acc)

        rows = m0 + tl.arange(0, bm)
        cols = n0 + tl.arange(0, bn)
        rank = tl.arange(0, 32)
        h = tl.load(latent + rows[:, None] * 32 + rank[None, :], rows[:, None] < end, 0)
        a = tl.load(adapter + (expert * n + cols[:, None]) * 32 + rank[None, :], cols[:, None] < n, 0)
        delta = tl.dot(h, a.T).to(tl.bfloat16).to(tl.float32)
        index = rows[:, None] * n + cols[None, :]
        live = (rows[:, None] < end) & (cols[None, :] < n)
        if packed:
            byte = n0 // 8 + tl.arange(0, bn // 8)
            flags = tl.load(
                mask + rows[:, None] * (n // 8) + byte[None, :], (rows[:, None] < end) & (byte[None, :] < n // 8), 0
            )
            kept = tl.reshape((flags.to(tl.uint32)[:, :, None] >> tl.arange(0, 8)[None, None, :]) & 1, (bm, bn)).to(
                tl.float32
            )
        else:
            kept = tl.load(mask + index, live, 0).to(tl.float32)
        # Scale was applied to dY before the B gradient. Dropout applies only to the A branch here.
        dropped = ((kept * delta) * (1.0 / 0.95)).to(tl.bfloat16).to(tl.float32)
        merged = (acc.to(tl.bfloat16).to(tl.float32) + dropped).to(tl.bfloat16)
        if activation:
            x = tl.load(preactivation + index, live, 0).to(tl.float32)
            twice = (x * 2.0).to(tl.bfloat16).to(tl.float32)
            merged = tl.where(x <= 0.0, 0.0, twice * merged.to(tl.float32)).to(tl.bfloat16)
        tl.store(result + index, merged, live)


@triton.jit
def _stage_down_gradient(grad, tokens, gates, out):
    # Round the gated operand once, before any of the W2 column tiles reads it.
    row = tl.program_id(0)
    col = tl.arange(0, 512) + tl.program_id(1) * 512
    token = tl.load(tokens + row).to(tl.int32)
    value = tl.load(grad + token * 2688 + col, col < 2688, 0.0)
    product = value.to(tl.float32) * tl.load(gates + row).to(tl.float32)
    tl.store(out + row * 2688 + col, product.to(tl.bfloat16), col < 2688)


def _stage_down(grad, tokens, gates, out):
    if (
        out.shape != (tokens.numel(), 2688)
        or out.dtype != torch.bfloat16
        or out.device != grad.device
        or not out.is_contiguous()
        or out.requires_grad
        or out.data_ptr() % 16
        or out.untyped_storage().data_ptr() == grad.untyped_storage().data_ptr()
    ):
        raise ValueError("Expected the retired BF16 W2 replay slot.")
    _stage_down_gradient[(tokens.numel(), 6)](grad, tokens, gates, out)
    return out


@cache
def _note_staged_down(device, rows, encoded=False):
    action = "encoded" if encoded else "reused"
    logging.getLogger(__name__).info("Nemotron %s the W2 slot for %d routes on %s.", action, rows, device)


def _launch_input(
    dy,
    frozen,
    latent,
    a,
    mask,
    raw,
    offsets,
    bm,
    *,
    tokens=None,
    gates=None,
    slot=None,
    router=None,
    warm_inline=False,
):
    if router is not None and (not QAT_FP8 or not _WARP or tokens is not None or gates is not None):
        raise ValueError("An integrated W2 reduction requires the packed E4M3 input path.")
    if warm_inline and (not QAT_FP8 or frozen.size(0) != 1 or bm != 128):
        raise ValueError("Expected the synthetic single-bank E4M3 warmup.")
    rows, k = latent.size(0), dy.size(1)
    n = frozen.size(1)
    experts = offsets.numel()
    bn, bk = projection_columns(bm, True, mask.size(1) == n // 8, fp8=QAT_FP8) if _WARP else 128, 64
    tiles_n = triton.cdiv(n, bn)
    ends = torch.empty_like(offsets)
    _grouped_lora_tile_ends[(1,)](offsets, ends, experts, tiles_n, bm)
    result = dy.new_empty((rows, n))
    tiles = (triton.cdiv(rows, bm) + experts - 1) * tiles_n
    if _WARP:
        if tokens is not None and (
            not INDIRECT_UP
            or bm != 128
            or k != 2688
            or n != 1856
            or gates is None
            or raw is None
            or mask.dtype != torch.uint8
            or tokens.dtype != torch.int64
            or gates.dtype != torch.bfloat16
            or dy.size(0) * 6 != rows
            or tokens.shape != gates.shape
            or gates.shape != (rows,)
            or any(t.device != dy.device or not t.is_contiguous() or t.data_ptr() % 16 for t in (dy, tokens, gates))
        ):
            raise ValueError("Indirect W2 requires contiguous BF16 gates and token gradients.")
        if tokens is not None:
            if dy.dtype != torch.bfloat16 or dy.shape != (rows // 6, 2688) or slot is None:
                raise ValueError("Staged W2 requires the Lightning BF16 token gradient.")
            dy = _stage_down(dy, tokens, gates, slot)
            tokens = gates = None
            if rows >= _WIDE_WEIGHT_FIRST_MIN_ROWS:
                _note_staged_down(dy.device, rows)
        projected = warp_project(
            dy,
            bank_forward(frozen) if warm_inline else (bank_dx(frozen) if QAT_FP8 else frozen),
            latent,
            a,
            offsets,
            ends,
            result,
            tiles,
            bm,
            mask=mask,
            raw=raw,
            tokens=tokens,
            gates=gates,
            bank_scale=bank_scale(frozen),
            router=router,
        )
        if QAT_FP8:
            bank_consumed(frozen)
        return projected
    _grouped_input_adjoint[(tiles,)](
        TensorDescriptor.from_tensor(dy, [bm, bk]) if tokens is None else dy,
        tokens,
        gates,
        TensorDescriptor.from_tensor(frozen.view(-1, k), [bn, bk]),
        latent,
        a,
        mask,
        raw if raw is not None else latent,
        offsets,
        ends,
        result,
        k,
        n,
        experts,
        bm,
        bn,
        bk,
        _STAGES,
        mask.dtype == torch.uint8,
        raw is not None,
        num_warps=bm // 16,
        num_stages=_STAGES,
        enable_fp_fusion=False,
    )
    return result


_warmed_inputs = set()
_reported_inputs = set()


def implicit_down_input(
    grad, bank, latent, a, mask, raw, offsets, tokens, gates, *, slot, prepared=False, gate_grad=None
):
    """Consume the leased W2 slot, reducing the gate during the FP8 cast when requested."""
    if (gate_grad is not None) != (prepared and QAT_FP8):
        raise RuntimeError("Prepared QAT W2 requires an explicit gate-gradient destination.")
    if not INDIRECT_UP:
        raise RuntimeError("W2 slot reuse requires the direct Hopper path.")
    if prepared:
        rows = latent.size(0)
        if (
            not _WARP
            or slot.shape != (rows, 2688)
            or slot.dtype != torch.bfloat16
            or slot.requires_grad
            or not slot.is_contiguous()
        ):
            raise ValueError("Expected gated W2 gradients in the leased slot.")
        if rows in (24_576, 49_152) or rows >= _WIDE_WEIGHT_FIRST_MIN_ROWS:
            _note_staged_down(slot.device, rows, gate_grad is not None)
        router = (grad, tokens, gates, gate_grad) if gate_grad is not None else None
        return _launch_input(slot, bank, latent, a, mask, raw, offsets, 128, router=router)
    return _launch_input(grad, bank, latent, a, mask, raw, offsets, 128, tokens=tokens, gates=gates, slot=slot)


def warm_grouped_input(device, *, packed, activation):
    """Compile the selected mask and activation contracts before training."""
    if not is_hopper_grouped_lora_device(device) or not env_flag("HALO_NEMOTRON_TMA_GROUPED_LORA"):
        raise ValueError("Lightning grouped input adjoints require the Hopper TMA path.")
    with torch.cuda.device(device):
        options = {"device": device, "dtype": torch.bfloat16}
        for enabled, shape in ((TMA_UP_DX, NEMOTRON_LIGHTNING_UP_SHAPE), (TMA_DOWN_DX, NEMOTRON_LIGHTNING_DOWN_SHAPE)):
            if not enabled:
                continue
            experts, n, k = shape
            use_raw = activation and shape == NEMOTRON_LIGHTNING_DOWN_SHAPE
            signature = (device, n, packed, use_raw)
            if signature in _warmed_inputs:
                continue
            # The warmup has 128 offsets but only expert zero owns rows.
            frozen = torch.zeros((1, n, k), device=device, dtype=BANK_DTYPE)
            a = torch.zeros((1, n, _RANK), **options)
            for bm in (64, 128):
                dy = torch.zeros((bm, k), **options)
                h = torch.zeros((bm, _RANK), **options)
                mask = torch.zeros(
                    (bm, n // 8 if packed else n), dtype=torch.uint8 if packed else torch.bool, device=device
                )
                raw = torch.zeros((bm, n), **options) if use_raw else None
                offsets = torch.full((experts,), bm, dtype=torch.int32, device=device)
                _launch_input(dy, frozen, h, a, mask, raw, offsets, bm)
                if QAT_FP8 and (QAT_GRAPH_A or (not packed and not activation)) and bm == 128:
                    _launch_input(dy, frozen, h, a, mask, raw, offsets, bm, warm_inline=True)
            _warmed_inputs.add(signature)


def grouped_input_adjoint(dy, frozen, latent, a, mask, raw, offsets):
    """Return one sorted BF16 input gradient with the two products rounded independently."""
    device = dy.device
    rows, k = dy.shape
    experts, n, _ = frozen.shape
    packed = mask.dtype == torch.uint8
    signature = (device, n, packed, raw is not None)
    if (
        signature not in _warmed_inputs
        or frozen.shape not in (NEMOTRON_LIGHTNING_UP_SHAPE, NEMOTRON_LIGHTNING_DOWN_SHAPE)
        or frozen.size(2) != k
        or frozen.requires_grad
        or rows <= 0
        or rows * max(n, k) >= 1 << 31
        or latent.shape != (rows, _RANK)
        or a.shape != (experts, n, _RANK)
        or offsets.shape != (experts,)
        or offsets.dtype != torch.int32
        or mask.shape != (rows, n // 8 if packed else n)
        or mask.dtype not in (torch.uint8, torch.bool)
        or (raw is not None and (raw.shape != (rows, n) or raw.dtype != torch.bfloat16))
        or frozen.dtype != BANK_DTYPE
        or any(t.dtype != torch.bfloat16 for t in (dy, latent, a))
        or any(
            t.device != device or not bank_contiguous(t) or t.data_ptr() % 16
            for t in (dy, frozen, latent, a, mask, offsets, raw)
            if t is not None
        )
    ):
        raise ValueError("Expected warmed Hopper grouped input adjoint with aligned Lightning BF16 operands.")
    result = _launch_input(
        dy,
        frozen,
        latent,
        a,
        mask,
        raw,
        offsets,
        128 if rows >= _WEIGHT_FIRST_ROWS or (_WARP and rows in (12288, 24576)) else 64,
    )
    if signature not in _reported_inputs:
        logging.getLogger(__name__).info("Nemotron fused frozen and rank-32 input gradients at width %d on Hopper.", n)
        _reported_inputs.add(signature)
    return result
