"""Lightning grouped products with an independent Hopper TMA producer."""

import logging
from functools import cache

import torch
import triton.experimental.gluon as gluon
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

from halo.kernels.nemotron_fp8 import project_fp8

# The pinned Halo and standalone Triton 3.6 wheels expose different names.
_consumer_barrier = gl.barrier if hasattr(gl, "barrier") else gl.thread_barrier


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
    source=None,
    tokens=None,
    gates=None,
    end=None,
):
    x, w, h, a = desc
    xs, ws, hs, ads = buffers
    full, free, rank = bars
    depth: gl.constexpr = xs.type.shape[0]
    bk: gl.constexpr = x.block_type.shape[1]
    if tokens is not None:
        # Use every lane for both the paired W1 gather and the single-column-group W2 gradient.
        gl.static_assert(k == 2688 and n == 1856)
        layout: gl.constexpr = gl.BlockedLayout([1, 8], [1024 // (4 * bk), bk // 8], [4, 1], [1, 0])
        columns = gl.arange(0, bk, layout=gl.SliceLayout(0, layout))
        if gates is None:
            rows = row + gl.arange(0, 128, layout=gl.SliceLayout(1, layout))
            ids = gl.load(tokens + rows, rows < end, 0).to(gl.int32)
    # A separate expert dimension zero-fills the final half-panel for K=1856.
    for i in range((k + bk - 1) // bk):
        slot = i % depth
        mbarrier.wait(free.index(slot), ((i // depth) & 1) ^ 1)
        ready = full.index(slot)
        if tokens is None:
            mbarrier.expect(ready, x.block_type.nbytes + w.block_type.nbytes)
            tma.async_copy_global_to_shared(x, [row, i * bk], ready, xs.index(slot))
        else:
            mbarrier.expect(ready, w.block_type.nbytes)
        if dx:
            tma.async_copy_global_to_shared(w, [expert, col, i * bk], ready, ws.index(slot))
        else:
            tma.async_copy_global_to_shared(w, [expert, i * bk, col], ready, ws.index(slot))

        if tokens is not None:
            if gates is None:
                ptr = source + ids[:, None] * k + (i * bk + columns)[None, :]
                async_copy.async_copy_global_to_shared(xs.index(slot), ptr)
                async_copy.mbarrier_arrive(ready, increment_count=False)
            else:
                for j in gl.static_range(2):
                    rows = row + j * 64 + gl.arange(0, 64, layout=gl.SliceLayout(1, layout))
                    ids = gl.load(tokens + rows, rows < end, 0).to(gl.int32)
                    factors = gl.load(gates + rows, rows < end, 0).to(gl.float32)
                    ptr = source + ids[:, None] * k + (i * bk + columns)[None, :]
                    values = gl.load(ptr)
                    tile = (values.to(gl.float32) * factors[:, None]).to(gl.bfloat16)
                    xs.index(slot).slice(j * 64, 64).store(tile)
                    if j != 1:
                        _consumer_barrier()
                fence_async_shared()
                _consumer_barrier()
                mbarrier.arrive(ready)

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
    buffers, bars, row, col, end, out, mask, raw = args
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
            word = (first >> 5) + cc // 32
            valid = (rr < end) & (word < n // 32)
            flags = gl.load(mask + rr * (n // 32) + word, valid, 0)
            keep = (flags & (1 << (cc % 32))) != 0
        else:
            valid = (rr < end) & (first + cc < n)
            keep = gl.load(mask + rr * n + first + cc, valid, 0)
        merged = _masked_pair(base, delta, keep.to(gl.bfloat16))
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
):
    buffers, bars, row, col, end, out, mask, raw = args
    xs, ws, hs, ads = buffers
    full, free, rank = bars
    depth: gl.constexpr = xs.type.shape[0]
    bk: gl.constexpr = xs.type.shape[2]
    bn: gl.constexpr = 16384 // bk
    layout: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[4, 1], instr_shape=[16, width, 16])
    zeros = gl.zeros((64, width), dtype=gl.float32, layout=layout)
    acc = zeros
    for i in range((k + bk - 1) // bk):
        slot = i % depth
        mbarrier.wait(full.index(slot), (i // depth) & 1)
        if copied:
            fence_async_shared()
        b = ws.index(slot).reshape([bn, bk]) if dx else ws.index(slot).reshape([bk, bn])
        src = xs.index(slot).slice(mi * 64, 64) if bm > 64 else xs.index(slot)
        if bn > width:
            b = b.slice(ni * 128, width, dim=0 if dx else 1)
        acc = warpgroup_mma(src, b.permute((1, 0)) if dx else b, acc, is_async=True)
        acc = warpgroup_mma_wait(num_outstanding=1, deps=(acc,))
        _consumer_barrier()
        mbarrier.arrive(free.index((i + depth - 1) % depth), count=1, pred=i > 0)
    acc = warpgroup_mma_wait(num_outstanding=0, deps=(acc,))
    if width == 256:
        # The high column bit is register-local. Return to the original
        # 128-column epilogue after rounding the frozen projection once.
        rounded = acc.to(gl.bfloat16)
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
        _finish(args, acc, n, bm, dx, packed, ni, mi, 0, width)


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
    k: gl.constexpr,
    n: gl.constexpr,
    bm: gl.constexpr,
    dx: gl.constexpr,
    packed: gl.constexpr,
    copied: gl.constexpr,
    mi: gl.constexpr,
    ni: gl.constexpr,
):
    xs, ws, hs, ads = buffers
    full, free, _ = bars
    depth: gl.constexpr = xs.type.shape[0]
    bk: gl.constexpr = xs.type.shape[2]
    bn: gl.constexpr = 16384 // bk
    gl.static_assert(n % 256 == 64 or n % 256 == 128)
    args = (buffers, bars, row, col, end, out, mask, raw)
    if bm == 128 and bn == 256 and row + 64 < end:
        # Split rows across the consumers. Both read the same B panel.
        if col + 128 < n:
            _columns(args, k, n, bm, dx, packed, copied, 0, ni, 256)
        else:
            # The final B tile has only 64 or 128 valid columns.
            _columns(args, k, n, bm, dx, packed, copied, 0, ni, n % 256)
    elif row + mi * 64 >= end or col + ni * 128 >= n:
        # The other consumer owns every live output here. Release each
        # unused slot after publication so the producer receives both arrivals.
        for i in range((k + bk - 1) // bk):
            slot = i % depth
            mbarrier.wait(full.index(slot), (i // depth) & 1)
            mbarrier.arrive(free.index(slot), count=1, pred=i + 1 < (k + bk - 1) // bk)
    else:
        _columns(args, k, n, bm, dx, packed, copied, ni, mi, 128)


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
    k: gl.constexpr,
    n: gl.constexpr,
    bm: gl.constexpr,
    dx: gl.constexpr,
    packed: gl.constexpr,
    depth: gl.constexpr,
    source,
    tokens,
    gates,
):
    tile = gl.program_id(0)
    if tile >= gl.load(ends + 127):
        return
    bn: gl.constexpr = a.block_type.shape[0] if dx else a.block_type.shape[1]
    order: gl.constexpr = gl.BlockedLayout([1], [32], [4], [0])
    prefix = gl.load(ends + gl.arange(0, 128, layout=order))
    expert = gl.sum((prefix <= tile).to(gl.int32), 0)
    begin = gl.load(offsets + expert - 1, expert > 0, 0)
    end = gl.load(offsets + expert)
    local = tile - gl.load(ends + expert - 1, expert > 0, 0)
    height = gl.cdiv(end - begin, bm)
    if tokens is None:
        row = begin + (local % height) * bm
        col = (local // height) * bn
    else:
        gl.static_assert(bm == 128)
        tiles: gl.constexpr = (n + bn - 1) // bn
        row = begin + (local // tiles) * bm
        col = (local % tiles) * bn

    xs = gl.allocate_shared_memory(x.dtype, [depth] + x.block_type.shape, x.layout)
    ws = gl.allocate_shared_memory(w.dtype, [depth] + w.block_type.shape, w.layout)
    hs = gl.allocate_shared_memory(h.dtype, h.block_type.shape, h.layout)
    ads = gl.allocate_shared_memory(a.dtype, a.block_type.shape, a.layout)
    full = gl.allocate_shared_memory(gl.int64, [depth, 1], mbarrier.MBarrierLayout())
    free = gl.allocate_shared_memory(gl.int64, [depth, 1], mbarrier.MBarrierLayout())
    rank = gl.allocate_shared_memory(gl.int64, [1], mbarrier.MBarrierLayout())
    # TMA contributes one arrival. Direct copies contribute one per producer
    # thread, while a gated store signals once after all four warps meet.
    arrivals: gl.constexpr = 1 if tokens is None else (129 if gates is None else 2)
    for i in gl.static_range(depth):
        mbarrier.init(full.index(i), count=arrivals)
        mbarrier.init(free.index(i), count=2)
    mbarrier.init(rank, count=1)
    buffers = (xs, ws, hs, ads)
    bars = (full, free, rank)

    gl.static_assert(bn == 256 or (bm == 128 and dx))
    pw: gl.constexpr = 1 if tokens is None else 4
    pr: gl.constexpr = 48 if gates is None else 88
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
                    k,
                    n,
                    bm,
                    dx,
                    packed,
                    tokens is not None and gates is None,
                    0,
                    0,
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
                    k,
                    n,
                    bm,
                    dx,
                    packed,
                    tokens is not None and gates is None,
                    1 if bn == 128 else 0,
                    1 if bn == 256 else 0,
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
                    source,
                    tokens,
                    gates,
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


@cache
def _note(device, rows, k, n, dx, indirect, bn):
    if indirect:
        logging.getLogger(__name__).info(
            "Nemotron gathered %s directly for %d routes.",
            "W2 dX" if dx else "W1",
            rows,
        )
    logging.getLogger(__name__).info(
        "Nemotron warp %s rows=%d k=%d n=%d columns=%d groups=2 stripes=shared",
        "dx" if dx else "fwd",
        rows,
        k,
        n,
        bn,
    )


def projection_columns(bm: int, dx: bool, packed: bool = False, *, fp8: bool = False) -> int:
    """Share one forward panel across both output stripes. Share wide packed gradients after W2 staging."""
    return 256


def warp_project(
    x,
    w,
    h,
    a,
    offsets,
    ends,
    out,
    tiles,
    bm,
    *,
    mask=None,
    raw=None,
    tokens=None,
    gates=None,
    bank_scale=None,
    router=None,
):
    """Use only after the Lightning grouped launcher has validated the tensors."""
    if bank_scale is not None:
        return project_fp8(
            x,
            w,
            h,
            a,
            offsets,
            ends,
            out,
            tiles,
            bm,
            bank_scale,
            mask=mask,
            raw=raw,
            tokens=tokens,
            gates=gates,
            router=router,
        )
    if router is not None:
        raise ValueError("A fused W2 gate requires the E4M3 contraction.")
    if w.dtype != torch.bfloat16:
        raise ValueError("FP8 routed weights require their expert scales.")
    rows, k = h.size(0), x.size(1)
    n = out.size(1)
    dx = mask is not None
    packed = dx and mask.size(1) == n // 8
    if packed:
        if mask.dtype != torch.uint8 or not mask.is_contiguous() or mask.data_ptr() % 16:
            raise ValueError("Expected aligned packed BF16 activation mask.")
        mask = mask.view(torch.int32)
    bn = projection_columns(bm, dx, packed)
    bk = 16384 // bn
    ws = [1, bn, bk] if dx else [1, bk, bn]
    # The two consumers share one 32 KiB weight panel or one 64 by 64 input panel.
    _project[(tiles,)](
        _descriptor(x, [bm, bk]),
        TensorDescriptor.from_tensor(w, ws, gl.NVMMASharedLayout.get_default_for(ws, gl.bfloat16)),
        _descriptor(h, [bm, 32]),
        _descriptor(a, [bn, 32] if dx else [32, bn]),
        offsets,
        ends,
        out,
        mask,
        raw,
        k,
        n,
        bm,
        dx,
        packed,
        4 if bn == 256 else 3,
        x if tokens is not None else None,
        tokens,
        gates,
        num_warps=4,
        num_stages=1,
        maxnreg=168,
        enable_fp_fusion=False,
    )
    if rows > 384:
        _note(x.device, rows, k, n, dx, tokens is not None, bn)
    return out
