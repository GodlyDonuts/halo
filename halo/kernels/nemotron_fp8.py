"""Lightning grouped products with an independent Hopper TMA producer."""

import logging
from functools import cache

import torch
import triton
import triton.experimental.gluon as gluon
import triton.language as tl
from triton.experimental.gluon import language as gl
from triton.experimental.gluon.language.nvidia.hopper import (
    async_copy,
    fence_async_shared,
    mbarrier,
    tma,
    warpgroup_mma,
    warpgroup_mma_wait,
)
from triton.experimental.gluon.nvidia.hopper import TensorDescriptor

from halo.env import env_non_negative_int
from halo.kernels.lowp.frozen_lightning import QAT_GRAPH_A, QAT_RELU2_GATE, QAT_SHARED_DY
from halo.kernels.lowp.lightning_rows import JOINED_ROWS, current_rows

# The pinned Halo and standalone Triton 3.6 wheels expose different names.
_consumer_barrier = gl.barrier if hasattr(gl, "barrier") else gl.thread_barrier


def _panels(value: int) -> tuple[int, ...]:
    """Columns per CTA for W1, W2, dX2 and dX1 respectively."""
    if value == 0:
        return (1, 1, 1, 1)
    widths = tuple(map(int, str(value)))
    if len(widths) != 4 or min(widths) < 1 or max(widths) > 4:
        raise ValueError("Lightning projection panels require four digits from 1 through 4.")
    return widths


_PANELS = _panels(env_non_negative_int("HALO_NEMOTRON_QAT_PANELS", 0))


@gluon.jit
def _produce(
    desc,
    buffers,
    bars,
    row,
    col,
    expert,
    k: gl.constexpr,
    n: gl.constexpr,
    dx: gl.constexpr,
    span: gl.constexpr,
    source=None,
    tokens=None,
    end=None,
):
    x, w, h, a = desc
    xs, ws, hs, ads = buffers
    full, free, rank = bars
    depth: gl.constexpr = xs.type.shape[0]
    bk: gl.constexpr = x.block_type.shape[1]
    # Publish the common LoRA latent and the adjacent adapter panels before
    # the first consumer can block on the epilogue. One barrier protects them
    # for the entire CTA. Unused suffix panels are never consumed.
    if span > 1:
        gl.static_assert(not (dx and source is not None and tokens is None))
        mbarrier.expect(rank, h.block_type.nbytes + span * a.block_type.nbytes)
        tma.async_copy_global_to_shared(h, [row, 0], rank, hs)
        for panel in gl.static_range(span):
            if dx:
                tma.async_copy_global_to_shared(a, [expert * n + col + panel * 256, 0], rank, ads.index(panel))
            else:
                tma.async_copy_global_to_shared(a, [expert * 32, col + panel * 256], rank, ads.index(panel))
    # A forward bank reaches both products in one layout. For its adjoint, three TMA
    # stages overlap the next K tiles with a lane-local transpose into the WGMMA ring.
    if dx and source is not None and tokens is None:
        gl.static_assert(tokens is None and bk == 64 and k % bk == 0)
        tile: gl.constexpr = gl.BlockedLayout([4, 4], [4, 8], [4, 1], [1, 0])
        bn: gl.constexpr = 256
        slots: gl.constexpr = 3
        future = gl.allocate_shared_memory(source.dtype, [slots] + source.block_type.shape, source.layout)
        done = gl.allocate_shared_memory(gl.int64, [slots, 1], mbarrier.MBarrierLayout())
        for s in gl.static_range(slots):
            mbarrier.init(done.index(s), count=1)
            mbarrier.expect(done.index(s), source.block_type.nbytes)
            tma.async_copy_global_to_shared(source, [expert, s * bk, col], done.index(s), future.index(s))
        for i in range(k // bk):
            slot = i % depth
            mbarrier.wait(free.index(slot), ((i // depth) & 1) ^ 1)
            ready = full.index(slot)
            mbarrier.expect(ready, x.block_type.nbytes)
            tma.async_copy_global_to_shared(x, [row, i * bk], ready, xs.index(slot))
            idx = i % slots
            mbarrier.wait(done.index(idx), (i // slots) & 1)
            v = future.index(idx).reshape([bk, bn]).load(tile)
            _consumer_barrier()
            if i + slots < k // bk:
                mbarrier.expect(done.index(idx), source.block_type.nbytes)
                tma.async_copy_global_to_shared(
                    source, [expert, (i + slots) * bk, col], done.index(idx), future.index(idx)
                )
            ws.index(slot).reshape([bn, bk]).store(gl.permute(v, (1, 0)))
            fence_async_shared()
            _consumer_barrier()
            mbarrier.arrive(ready)
        for s in gl.static_range(slots):
            mbarrier.invalidate(done.index(s))
    else:
        if tokens is not None:
            # Use every lane for both the paired W1 gather and the single-column-group W2 gradient.
            gl.static_assert(k == 2688 and n == 1856)
            layout: gl.constexpr = gl.BlockedLayout([1, 16], [512 // bk, bk // 16], [4, 1], [1, 0])
            columns = gl.arange(0, bk, layout=gl.SliceLayout(0, layout))
            rows = row + gl.arange(0, 128, layout=gl.SliceLayout(1, layout))
            ids = gl.load(tokens + rows, rows < end, 0).to(gl.int32)
        # A separate expert dimension zero-fills the final half-panel for K=1856.
        steps: gl.constexpr = (k + bk - 1) // bk
        active = gl.minimum(span, gl.cdiv(n - col, 256)) if span > 1 else 1
        for i in range(active * steps):
            offset = i * bk if span == 1 else (i % steps) * bk
            panel_col = col if span == 1 else col + (i // steps) * 256
            slot = i % depth
            mbarrier.wait(free.index(slot), ((i // depth) & 1) ^ 1)
            ready = full.index(slot)
            if tokens is None:
                mbarrier.expect(ready, x.block_type.nbytes + w.block_type.nbytes)
                tma.async_copy_global_to_shared(x, [row, offset], ready, xs.index(slot))
            else:
                mbarrier.expect(ready, w.block_type.nbytes)
            tma.async_copy_global_to_shared(w, [expert, panel_col, offset], ready, ws.index(slot))

            if tokens is not None:
                ptr = source + ids[:, None] * k + (offset + columns)[None, :]
                async_copy.async_copy_global_to_shared(xs.index(slot), ptr)
                async_copy.mbarrier_arrive(ready, increment_count=False)

    if span == 1:
        # Fill the rank-32 operands while the consumer drains the frozen product.
        mbarrier.expect(rank, h.block_type.nbytes + a.block_type.nbytes)
        tma.async_copy_global_to_shared(h, [row, 0], rank, hs)
        if dx:
            tma.async_copy_global_to_shared(a, [expert * n + col, 0], rank, ads)
        else:
            tma.async_copy_global_to_shared(a, [expert * 32, col], rank, ads)


@gluon.jit
def _masked_pair(base, delta, keep):
    # 27/512 is representable. Fusing the correction with the kept
    # value gives the original rounded /0.95 for every finite BF16.
    # Multiplying by positive zero preserves the sign of dropped values.
    return gl.inline_asm_elementwise(
        """{
            .reg .b32 masked, scaled, factor;
            mov.b32 factor, 0x3d583d58;
            mul.rn.bf16x2 masked, $2, $3;
            fma.rn.bf16x2 scaled, masked, factor, masked;
            add.rn.bf16x2 $0, $1, scaled;
        }""",
        constraints="=r,r,r,r",
        args=[base, delta, keep],
        dtype=gl.bfloat16,
        is_pure=True,
        pack=2,
    )


@gluon.jit
def _two_keep_bits(bits):
    # The Hopper MMA fragment holds pairs of adjacent feature columns.
    # Scatter the low two bits of the even column into independent halfwords.
    return gl.inline_asm_elementwise(
        """{
            .reg .b32 pair, lanes;
            and.b32 pair, $1, 3;
            mul.lo.u32 lanes, pair, 0x8001;
            and.b32 lanes, lanes, 0x00010001;
            mul.lo.u32 $0, lanes, 0x3f80;
        }""",
        constraints="=r,r,r",
        args=[bits],
        dtype=gl.bfloat16,
        is_pure=True,
        pack=2,
    )


@gluon.jit
def _relu_pair(x, merged):
    # Unordered GT keeps NaNs. Both signs of zero clear the product.
    return gl.inline_asm_elementwise(
        """{
            .reg .b32 twice, result, positive, zero;
            mov.b32 zero, 0;
            set.gtu.u32.bf16x2 positive, $1, zero;
            add.rn.bf16x2 twice, $1, $1;
            mul.rn.bf16x2 result, twice, $2;
            and.b32 $0, result, positive;
        }""",
        constraints="=r,r,r",
        args=[x, merged],
        dtype=gl.bfloat16,
        is_pure=True,
        pack=2,
    )


@gluon.jit
def _forward_pair(base, delta):
    # Round the doubled adapter before adding it to the rounded frozen result.
    return gl.inline_asm_elementwise(
        """{
           .reg .b32 twice;
           add.rn.bf16x2 twice, $2, $2;
           add.rn.bf16x2 $0, $1, twice;
        }""",
        constraints="=r,r,r",
        args=[base, delta],
        dtype=gl.bfloat16,
        is_pure=True,
        pack=2,
    )


@gluon.constexpr_function
def _sector(width):
    # Move two bits between the column id and registers. Four lanes
    # write two contiguous 32-byte sectors while each warp keeps its rows.
    registers = [[0, 1], [0, 2], [0, 4], [8, 0], [0, 32]]
    if width == 128:
        registers.append([0, 64])
    lanes = [[0, 8], [0, 16], [1, 0], [2, 0], [4, 0]]
    return gl.DistributedLinearLayout(registers, lanes, [[16, 0], [32, 0]], [], [64, width])


@gluon.jit
def _finish(
    args,
    acc,
    n: gl.constexpr,
    bm: gl.constexpr,
    dx: gl.constexpr,
    packed: gl.constexpr,
    ni: gl.constexpr,
    mi: gl.constexpr,
    stripe: gl.constexpr = 0,
    width: gl.constexpr = 128,
):
    buffers, bars, row, col, end, out, mask, raw, scale_data = args
    xs, ws, hs, ads = buffers
    row = row + mi * 64
    bn: gl.constexpr = 16384 // xs.type.shape[2]
    layout: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[4, 1], instr_shape=[16, width, 16])
    zeros = gl.zeros((64, width), dtype=gl.float32, layout=layout)
    base = acc.to(gl.bfloat16)
    h = hs.slice(mi * 64, 64) if bm > 64 else hs
    a = ads.slice(ni * 128 + stripe * width, width, dim=0 if dx else 1) if bn > 128 else ads
    update = warpgroup_mma(h, a.permute((1, 0)) if dx else a, zeros)

    delta = update.to(gl.bfloat16)
    first = col + ni * 128 + stripe * width
    if dx:
        rr = row + gl.arange(0, 64, layout=gl.SliceLayout(1, layout))[:, None]
        cc = gl.arange(0, width, layout=gl.SliceLayout(0, layout))[None, :]
        if packed:
            # A register group spans 32 adjacent columns. Load the Philox bits
            # once per row and word before fanning them out over the MMA fragment.
            owner_row = row + gl.arange(0, 64, layout=gl.SliceLayout(1, layout))
            flags = gl.full((64, width), 0, gl.int32, layout=layout)
            for group in gl.static_range(width // 32):
                word = (first >> 5) + group
                valid = (owner_row < end) & (word < n // 32)
                bits = gl.load(mask + owner_row * (n // 32) + word, valid, 0)[:, None]
                flags = gl.where((cc >> 5) == group, bits, flags)
            keep = _two_keep_bits(flags.to(gl.uint32) >> (cc % 32))
        else:
            valid = (rr < end) & (first + cc < n)
            keep = gl.load(mask + rr * n + first + cc, valid, 0).to(gl.bfloat16)
        merged = _masked_pair(base, delta, keep)
    else:
        merged = _forward_pair(base, delta)
    fmt: gl.constexpr = _sector(width)
    r = row + gl.arange(0, 64, layout=gl.SliceLayout(1, fmt))[:, None]
    c = gl.arange(0, width, layout=gl.SliceLayout(0, fmt))[None, :]
    index = (r * n + first).to(gl.int64) + c
    live = (r < end) & (first + c < n)
    result = gl.convert_layout(merged, fmt)
    if raw is not None:
        result = _relu_pair(gl.load(raw + index, live, 0), result)
    gl.store(out + index, result, live)


@gluon.jit
def _columns(
    args,
    k: gl.constexpr,
    n: gl.constexpr,
    bm: gl.constexpr,
    dx: gl.constexpr,
    packed: gl.constexpr,
    copied: gl.constexpr,
    ni: gl.constexpr,
    mi: gl.constexpr,
    width: gl.constexpr,
    epoch,
    carry: gl.constexpr,
):
    buffers, bars, row, col, end, out, mask, raw, scale_data = args
    xs, ws, hs, ads = buffers
    full, free, rank = bars
    depth: gl.constexpr = xs.type.shape[0]
    bk: gl.constexpr = xs.type.shape[2]
    bn: gl.constexpr = 16384 // bk
    layout: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[4, 1], instr_shape=[16, width, 32])
    zeros = gl.zeros((64, width), dtype=gl.float32, layout=layout)
    scales, bank_scales, expert, lookup, coefficients = scale_data
    rr = row + mi * 64 + gl.arange(0, 64, layout=gl.SliceLayout(1, layout))
    source_rows = rr if lookup is None else gl.load(lookup + rr, rr < end, 0).to(gl.int32)
    factor = gl.load(scales + source_rows, rr < end, 0.0) * gl.load(bank_scales + expert)
    if coefficients is not None:
        # Only the frozen contraction shares the token gradient. The trainable
        # rank path already uses the weighted upstream gradient.
        factor *= gl.load(coefficients + rr, rr < end, 0.0).to(gl.float32)
    acc = zeros
    for i in range((k + bk - 1) // bk):
        slot = (epoch + i) % depth
        mbarrier.wait(full.index(slot), ((epoch + i) // depth) & 1)
        if copied:
            fence_async_shared()
        b = ws.index(slot).reshape([bn, bk])
        src = xs.index(slot).slice(mi * 64, 64) if bm > 64 else xs.index(slot)
        if bn > width:
            b = b.slice(ni * 128, width, dim=0)
        acc = warpgroup_mma(src, b.permute((1, 0)), acc, is_async=True)
        acc = warpgroup_mma_wait(num_outstanding=1, deps=(acc,))
        _consumer_barrier()
        mbarrier.arrive(free.index((epoch + i + depth - 1) % depth), count=1, pred=i > 0)
    acc = warpgroup_mma_wait(num_outstanding=0, deps=(acc,))
    if carry:
        # The next panel can wrap to the last WGMMA input during this
        # epilogue. Both consumers must release it after the final wait.
        _consumer_barrier()
        mbarrier.arrive(free.index((epoch + (k + bk - 1) // bk - 1) % depth), count=1)
    rounded = (acc * factor[:, None]).to(gl.bfloat16)
    if width == 256:
        # The high column bit is register-local. Return to the original
        # 128-column epilogue after rounding the frozen projection once.
        halves = gl.split(gl.permute(gl.reshape(rounded, (64, 2, 128)), (0, 2, 1)))
        half_layout: gl.constexpr = gl.NVMMADistributedLayout(
            version=[3, 0], warps_per_cta=[4, 1], instr_shape=[16, 128, 16]
        )
        _consumer_barrier()
        mbarrier.wait(rank, 0)
        fmt: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[4, 1], instr_shape=[16, 64, 16])
        for half in gl.static_range(2):
            tile = gl.convert_layout(halves[half], half_layout)
            if dx:
                stripes = gl.split(gl.permute(gl.reshape(tile, (64, 2, 64)), (0, 2, 1)))
                for stripe in gl.static_range(2):
                    _finish(
                        args,
                        gl.convert_layout(stripes[stripe], fmt),
                        n,
                        bm,
                        dx,
                        packed,
                        half,
                        mi,
                        stripe,
                        64,
                    )
                    _consumer_barrier()
            else:
                _finish(args, tile, n, bm, dx, packed, half, mi)
                _consumer_barrier()
    else:
        mbarrier.wait(rank, 0)
        remainder: gl.constexpr = gl.NVMMADistributedLayout(
            version=[3, 0], warps_per_cta=[4, 1], instr_shape=[16, width, 16]
        )
        _finish(args, gl.convert_layout(rounded, remainder), n, bm, dx, packed, ni, mi, 0, width)


@gluon.jit
def _consume(
    buffers,
    bars,
    row,
    col,
    end,
    out,
    mask,
    raw,
    scale_data,
    k: gl.constexpr,
    n: gl.constexpr,
    bm: gl.constexpr,
    dx: gl.constexpr,
    packed: gl.constexpr,
    copied: gl.constexpr,
    mi: gl.constexpr,
    ni: gl.constexpr,
    span: gl.constexpr,
):
    if span == 1:
        _consume_panel(
            buffers, bars, row, col, end, out, mask, raw, scale_data, k, n, bm, dx, packed, copied, mi, ni, 0, False
        )
    else:
        xs, ws, hs, ads = buffers
        bk: gl.constexpr = xs.type.shape[2]
        steps: gl.constexpr = (k + bk - 1) // bk
        for p in range(gl.minimum(span, gl.cdiv(n - col, 256))):
            panel = (xs, ws, hs, ads.index(p))
            _consume_panel(
                panel,
                bars,
                row,
                col + p * 256,
                end,
                out,
                mask,
                raw,
                scale_data,
                k,
                n,
                bm,
                dx,
                packed,
                copied,
                mi,
                ni,
                p * steps,
                True,
            )


@gluon.jit
def _consume_panel(
    buffers,
    bars,
    row,
    col,
    end,
    out,
    mask,
    raw,
    scale_data,
    k: gl.constexpr,
    n: gl.constexpr,
    bm: gl.constexpr,
    dx: gl.constexpr,
    packed: gl.constexpr,
    copied: gl.constexpr,
    mi: gl.constexpr,
    ni: gl.constexpr,
    epoch,
    carry: gl.constexpr,
):
    xs, ws, hs, ads = buffers
    full, free, _ = bars
    depth: gl.constexpr = xs.type.shape[0]
    bk: gl.constexpr = xs.type.shape[2]
    bn: gl.constexpr = 16384 // bk
    gl.static_assert(n % 256 == 64 or n % 256 == 128)
    args = (buffers, bars, row, col, end, out, mask, raw, scale_data)
    if bm == 128 and bn == 256 and row + 64 < end:
        # Split rows across the consumers. Both read the same B panel.
        if col + 128 < n:
            _columns(args, k, n, bm, dx, packed, copied, 0, ni, 256, epoch, carry)
        else:
            # The final B tile has only 64 or 128 valid columns.
            _columns(args, k, n, bm, dx, packed, copied, 0, ni, n % 256, epoch, carry)
    elif row + mi * 64 >= end or col + ni * 128 >= n:
        # The other consumer owns every live output here. Release each
        # unused slot after publication so the producer receives both arrivals.
        for i in range((k + bk - 1) // bk):
            slot = (epoch + i) % depth
            mbarrier.wait(full.index(slot), ((epoch + i) // depth) & 1)
            if carry:
                mbarrier.arrive(free.index(slot), count=1)
            else:
                mbarrier.arrive(free.index(slot), count=1, pred=i + 1 < (k + bk - 1) // bk)
    else:
        _columns(args, k, n, bm, dx, packed, copied, ni, mi, 128, epoch, carry)


@gluon.jit
def _project(
    x,
    w,
    h,
    a,
    offsets,
    ends,
    out,
    mask,
    raw,
    scales,
    bank_scales,
    k: gl.constexpr,
    n: gl.constexpr,
    bm: gl.constexpr,
    dx: gl.constexpr,
    packed: gl.constexpr,
    depth: gl.constexpr,
    source,
    tokens,
    gates,
    span: gl.constexpr,
    experts: gl.constexpr,
):
    tile = gl.program_id(0)
    bn: gl.constexpr = a.block_type.shape[0] if dx else a.block_type.shape[1]
    tiles: gl.constexpr = (n + bn - 1) // bn
    groups: gl.constexpr = (tiles + span - 1) // span
    # The standard endpoint prefix counts single panels. Search it in that
    # unit and convert only the selected expert's start to grouped units.
    probe = tile if span == 1 else (tile // groups) * tiles
    if probe >= gl.load(ends + experts - 1):
        return
    order: gl.constexpr = gl.BlockedLayout([1], [32], [4], [0])
    prefix = gl.load(ends + gl.arange(0, experts, layout=order))
    expert = gl.sum((prefix <= probe).to(gl.int32), 0)
    begin = gl.load(offsets + expert - 1, expert > 0, 0)
    end = gl.load(offsets + expert)
    previous = gl.load(ends + expert - 1, expert > 0, 0)
    local = tile - (previous if span == 1 else (previous // tiles) * groups)
    height = gl.cdiv(end - begin, bm)
    if tokens is None:
        row = begin + (local % height) * bm
        col = (local // height) * bn * span
    else:
        gl.static_assert(bm == 128)
        row = begin + (local // groups) * bm
        col = (local % groups) * bn * span

    xs = gl.allocate_shared_memory(x.dtype, [depth] + x.block_type.shape, x.layout)
    ws = gl.allocate_shared_memory(w.dtype, [depth] + w.block_type.shape, w.layout)
    hs = gl.allocate_shared_memory(h.dtype, h.block_type.shape, h.layout)
    if span == 1:
        ads = gl.allocate_shared_memory(a.dtype, a.block_type.shape, a.layout)
    else:
        gl.static_assert(bn == 256)
        ads = gl.allocate_shared_memory(a.dtype, [span] + a.block_type.shape, a.layout)
    full = gl.allocate_shared_memory(gl.int64, [depth, 1], mbarrier.MBarrierLayout())
    free = gl.allocate_shared_memory(gl.int64, [depth, 1], mbarrier.MBarrierLayout())
    rank = gl.allocate_shared_memory(gl.int64, [1], mbarrier.MBarrierLayout())
    # TMA contributes one arrival. Direct copies contribute one per producer
    # thread, while the inline transpose signals once after its four warps meet.
    inline: gl.constexpr = dx and source is not None and tokens is None
    arrivals: gl.constexpr = 2 if inline else (1 if tokens is None else 129)
    for i in gl.static_range(depth):
        mbarrier.init(full.index(i), count=arrivals)
        mbarrier.init(free.index(i), count=2)
    mbarrier.init(rank, count=1)
    buffers = (xs, ws, hs, ads)
    bars = (full, free, rank)

    gl.static_assert(bn == 256 or (bm == 128 and dx))
    pw: gl.constexpr = 1 if tokens is None and not inline else 4
    pr: gl.constexpr = 56 if inline else 48
    gl.warp_specialize(
        [
            (
                _consume,
                (
                    buffers,
                    bars,
                    row,
                    col,
                    end,
                    out,
                    mask,
                    raw,
                    (scales, bank_scales, expert, tokens, gates),
                    k,
                    n,
                    bm,
                    dx,
                    packed,
                    tokens is not None,
                    0,
                    0,
                    span,
                ),
            ),
            (
                _consume,
                (
                    buffers,
                    bars,
                    row,
                    col,
                    end,
                    out,
                    mask,
                    raw,
                    (scales, bank_scales, expert, tokens, gates),
                    k,
                    n,
                    bm,
                    dx,
                    packed,
                    tokens is not None,
                    1 if bn == 128 else 0,
                    1 if bn == 256 else 0,
                    span,
                ),
            ),
            (
                _produce,
                (
                    (x, w, h, a),
                    buffers,
                    bars,
                    row,
                    col,
                    expert,
                    k,
                    n,
                    dx,
                    span,
                    source,
                    tokens,
                    end,
                ),
            ),
        ],
        [4, pw],
        [
            224 if bm == 128 and bn == 256 else (216 if raw is not None and not packed else 208),
            pr,
        ],
    )
    for j in gl.static_range(depth):
        mbarrier.invalidate(full.index(j))
        mbarrier.invalidate(free.index(j))
    mbarrier.invalidate(rank)


def _descriptor(tensor, shape):
    layout = gl.NVMMASharedLayout.get_default_for(shape, gl.bfloat16)
    return TensorDescriptor.from_tensor(tensor.view(-1, tensor.size(-1)), shape, layout)


@triton.jit
def _encode_values(x, lift, denominator, inverse):
    top = x * lift
    guess = top * inverse
    residual = tl.fma(-guess, denominator, top)
    quotient = tl.fma(residual, inverse, guess)
    quotient = tl.where(quotient == 0.0, guess, quotient)
    clipped = tl.minimum(tl.maximum(quotient, -448.0), 448.0)
    return clipped.to(tl.float8e4nv, fp_downcast_rounding="rtne")


@triton.jit
def _encode_parameters(peak):
    denom = tl.div_rn(peak, 448.0)
    scale = tl.where(peak == 0.0, 1.0, tl.maximum(denom, 1.1754943508222875e-38))
    lift = tl.where(peak < 5.421010862427522e-20, 1.8446744073709552e19, 1.0)
    bot = scale * lift
    return scale, lift, bot, tl.div_rn(1.0, bot)


@triton.jit
def _route_chunk(grad, output, token, row, gate, dot, start: tl.constexpr):
    columns = start + tl.arange(0, 1024)
    live = columns < 2688
    g = tl.load(grad + token * 2688 + columns, live, 0.0).to(tl.float32)
    if output is not None:
        y = tl.load(output + row * 2688 + columns, live, 0.0).to(tl.float32)
        dot += g * y
    staged = (g * gate).to(tl.bfloat16).to(tl.float32)
    return dot, staged


@triton.jit
def _route_and_encode(grad, output, tokens, gates, result, codes, scales):
    row = tl.program_id(0)
    token = tl.load(tokens + row)
    gate = tl.load(gates + row).to(tl.float32)
    dot = tl.zeros((1024,), dtype=tl.float32)
    dot, x0 = _route_chunk(grad, output, token, row, gate, dot, 0)
    dot, x1 = _route_chunk(grad, output, token, row, gate, dot, 1024)
    dot, x2 = _route_chunk(grad, output, token, row, gate, dot, 2048)
    if output is not None:
        tl.store(result + row, tl.sum(dot, axis=0))
    peak = tl.max(tl.maximum(tl.abs(x0), tl.maximum(tl.abs(x1), tl.abs(x2))), axis=0)
    scale, lift, bot, inverse = _encode_parameters(peak)
    index = row * 2688 + tl.arange(0, 1024)
    tl.store(codes + index, _encode_values(x0, lift, bot, inverse))
    tl.store(codes + index + 1024, _encode_values(x1, lift, bot, inverse))
    tl.store(codes + index + 2048, _encode_values(x2, lift, bot, inverse), tl.arange(0, 1024) < 640)
    tl.store(scales + row, scale)


@triton.jit
def _relu2_gate_vjp(raw, adjoint, gates, result, codes=None, scales=None):
    # For a fixed dropout mask F(z) = W2 relu(z)^2 + 2 B A dropout(relu(z)^2)
    # has degree two. With dz = g J_F(z)^T dy the gate VJP is <z, dz> / (2g).
    # This uses the native QAT adjoint, so it differs from the rounded forward dot.
    row = tl.program_id(0)
    column = tl.arange(0, 2048)
    idx = row * 1856 + column
    z = tl.load(raw + idx, column < 1856, 0.0).to(tl.float32)
    dz = tl.load(adjoint + idx, column < 1856, 0.0).to(tl.float32)
    g = tl.load(gates + row).to(tl.float32)
    tl.store(result + row, tl.div_rn(tl.sum(z * dz, axis=0), 2.0 * g))
    if codes is not None:
        peak = tl.max(tl.abs(dz), axis=0)
        scale, lift, bot, inverse = _encode_parameters(peak)
        # Keep the original BF16 gate reduction's eight columns per thread.
        # An unrestricted FP8 store changes the inferred layout to sixteen.
        target = tl.max_contiguous(codes + idx, 8)
        tl.store(target, _encode_values(dz, lift, bot, inverse), column < 1856)
        tl.store(scales + row, scale)


def _weighted_rows(grad, output, tokens, gates, result, codes, scales):
    """Encode weighted dY, optionally reducing the original output dot in the same pass."""
    rows = output.size(0)
    if (
        not grad.is_cuda
        or grad.shape != (rows // 6, 2688)
        or rows != grad.size(0) * 6
        or output.shape != (rows, 2688)
        or gates.shape != (rows,)
        or tokens.shape != (rows,)
        or tokens.dtype != torch.int64
        or output.requires_grad
        or result.shape != gates.shape
        or result.requires_grad
        or output.untyped_storage().data_ptr() == grad.untyped_storage().data_ptr()
        or any(t.dtype != torch.bfloat16 for t in (grad, output, gates, result))
        or any(
            t.device != grad.device or not t.is_contiguous() or t.data_ptr() % 16
            for t in (grad, output, tokens, gates, result)
        )
    ):
        raise ValueError("Expected leased W2 rows and compatible six-way Lightning gradients.")
    if QAT_RELU2_GATE:
        torch._assert_async((gates > 0).all(), "ReLU-squared router gradients require positive selected gates.")
        output = None
    if QAT_SHARED_DY:
        if codes.shape != grad.shape or scales.shape != (grad.size(0),):
            raise ValueError("Shared E4M3 codes require one row per original token.")
        _encode_rows[(grad.size(0),)](grad, codes, scales, 2688, num_warps=4)
    else:
        _route_and_encode[(rows,)](grad, output, tokens, gates, result, codes, scales, num_warps=4)


@triton.jit
def _encode_rows(value, codes, scales, width: tl.constexpr):
    row = tl.program_id(0)
    lane = tl.arange(0, 2048 if width == 1856 else 4096)
    live = lane < width
    pos = row * width + lane
    x = tl.load(value + pos, live, 0.0).to(tl.float32)
    peak = tl.max(tl.abs(x), axis=0)
    scale, lift, bot, inverse = _encode_parameters(peak)
    encoded = _encode_values(x, lift, bot, inverse)
    tl.store(codes + pos, encoded, live)
    tl.store(scales + row, scale)


@cache
def _note(device, rows, k, n, dx, indirect, span):
    logging.getLogger(__name__).info(
        "Nemotron FP8 grouped %s rows=%d k=%d n=%d columns=256 gather=%s panels=%d on %s.",
        "dx" if dx else "fwd",
        rows,
        k,
        n,
        indirect,
        span,
        device,
    )


@cache
def _note_inline(device, rows, k, n):
    logging.getLogger(__name__).info(
        "Lightning transposed E4M3 dX inside TMA rows=%d k=%d n=%d on %s.", rows, k, n, device
    )


@cache
def _note_shared(rows):
    logging.getLogger(__name__).info(
        "Lightning shared the FP8 output gradient for %d tokens across six experts.", rows // 6
    )


def project_fp8(
    x, w, h, a, offsets, ends, out, tiles, bm, bank_scale, *, mask=None, raw=None, tokens=None, gates=None, router=None
):
    """Apply the original BF16 rank-32 epilogue to the E4M3 contraction."""
    rows, k, n = h.size(0), x.size(1), out.size(1)
    dx = mask is not None
    packed = dx and mask.dtype == torch.uint8
    inline = dx and w.shape[1:] == (k, n)
    if inline and (
        bm != 128
        or router is not None
        or rows not in (128, 12288, 24576)
        or packed != QAT_GRAPH_A
        or (raw is not None) != (packed and n == 1856)
    ):
        raise ValueError("Inline E4M3 transpose requires the selected short Lightning mask and activation contract.")
    if (
        w.dtype != torch.float8_e4m3fn
        or w.requires_grad
        or w.shape[0] not in (1, 16, 128)
        or (not inline and w.shape[1:] != (n, k))
        or bank_scale.shape != ((16,) if w.shape[0] == 16 else (128,))
        or bank_scale.dtype != torch.float32
        or bank_scale.requires_grad
        or {k, n} != {1856, 2688}
        or bm not in (64, 128)
        or offsets.shape != bank_scale.shape
        or ends.shape != bank_scale.shape
        or gates is not None
        or (tokens is not None and (dx or k != 2688 or tokens.shape != (rows,) or tokens.dtype != torch.int64))
        or (tokens is None and x.size(0) != rows)
        or (not dx and raw is not None)
        or any(t.device != x.device or not t.is_contiguous() or t.data_ptr() % 16 for t in (w, bank_scale))
        or any(t.dtype != torch.bfloat16 for t in (x, h, a, out))
    ):
        raise ValueError("Expected one frozen contiguous Lightning E4M3 bank and matching FP32 expert scales.")
    bn = 256
    if tiles != ((rows + bm - 1) // bm + offsets.numel() - 1) * ((n + bn - 1) // bn):
        raise ValueError("The Gluon E4M3 schedule requires 256 output columns.")
    shared = router is not None and QAT_SHARED_DY
    source = router[0] if shared else x
    if k == 1856 and rows > 384 and JOINED_ROWS & (2 if dx else 1):
        codes, scales = current_rows(dx).take(x)
    else:
        codes = torch.empty_like(source, dtype=torch.float8_e4m3fn)
        scales = torch.empty((source.size(0),), device=x.device, dtype=torch.float32)
        if router is None:
            _encode_rows[(x.size(0),)](x, codes, scales, k, num_warps=4)
        else:
            if not packed or raw is None or k != 2688 or n != 1856 or bm != 128 or tokens is not None:
                raise ValueError("Integrated router gradient requires the packed Lightning W2 input adjoint.")
            gradient, route, gate, result = router
            _weighted_rows(gradient, x, route, gate, result, codes, scales)
    if packed:
        if mask.shape != (rows, n // 8) or not mask.is_contiguous() or mask.data_ptr() % 16:
            raise ValueError("Unaligned packed gradient mask.")
        mask = mask.view(torch.int32)
    if shared and inline:
        raise ValueError("Shared token gradients require the pre-transposed W2 bank.")
    span = _PANELS[2 * int(dx) + int(k == 1856)]
    if inline and rows == 128 and w.shape[0] == 1:
        # The load-time inline smoke test uses its own one-bank schedule.
        span = 1
    if inline and span != 1:
        raise ValueError("Inline transpose cannot share a Lightning projection ring.")
    execute(
        codes,
        w,
        h,
        a,
        offsets,
        ends,
        out,
        tiles,
        bm,
        mask,
        raw,
        scales,
        bank_scale,
        route if shared else tokens,
        k,
        n,
        dx,
        packed,
        gate if shared else None,
        span,
    )
    if shared and rows > 384:
        _note_shared(rows)
    if router is not None and QAT_RELU2_GATE:
        if JOINED_ROWS & 2:
            dz = torch.empty_like(out, dtype=torch.float8_e4m3fn)
            dy_scale = torch.empty(rows, device=out.device, dtype=torch.float32)
            _relu2_gate_vjp[(rows,)](raw, out, gate, result, dz, dy_scale, num_warps=4)
            if rows > 384:
                current_rows(True).publish(out, dz, dy_scale)
        else:
            _relu2_gate_vjp[(rows,)](raw, out, gate, result, num_warps=4)
    if rows > 384:
        _note(x.device, rows, k, n, dx, tokens is not None or shared, span)
        if inline:
            _note_inline(x.device, rows, k, n)
    return out


def execute(
    codes,
    w,
    h,
    a,
    offsets,
    ends,
    out,
    tiles,
    bm,
    mask,
    raw,
    scales,
    bank_scale,
    tokens,
    k,
    n,
    dx,
    packed,
    gates=None,
    span=1,
):
    bn, bk = 256, 64
    xs = [bm, bk]
    ws = [1, bn, bk]
    inline = dx and w.shape[1:] == (k, n)
    source = codes if tokens is not None else None
    if inline:
        forward = [1, bk, bn]
        source = TensorDescriptor.from_tensor(w, forward, gl.NVMMASharedLayout.get_default_for(forward, gl.float8e4nv))
    if span > 1:
        cols = (n + bn - 1) // bn
        tiles = tiles // cols * ((cols + span - 1) // span)
    _project[(tiles,)](
        TensorDescriptor.from_tensor(codes, xs, gl.NVMMASharedLayout.get_default_for(xs, gl.float8e4nv)),
        TensorDescriptor.from_tensor(w, ws, gl.NVMMASharedLayout.get_default_for(ws, gl.float8e4nv)),
        _descriptor(h, [bm, 32]),
        _descriptor(a, [bn, 32] if dx else [32, bn]),
        offsets,
        ends,
        out,
        mask,
        raw,
        scales,
        bank_scale,
        k,
        n,
        bm,
        dx,
        packed,
        4 if inline else 6,
        source,
        tokens,
        gates,
        span,
        offsets.numel(),
        num_warps=4,
        num_stages=1,
        maxnreg=168,
        enable_fp_fusion=False,
    )
