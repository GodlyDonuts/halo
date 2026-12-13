"""Move Lightning's exact factor of two to the thin operands of both LoRA B adjoints."""

import logging
from functools import cache

import torch
import triton
import triton.language as tl

from halo.env import env_flag

RANK_SCALE = env_flag("HALO_NEMOTRON_RANK_SCALE")
_TILE = 1024
_warm = set()


@triton.jit(do_not_specialize=("nh", "nb", "ng"), do_not_specialize_on_alignment=("nh", "nb", "ng"))
def _checked_double(h, b, g, hh, bb, valid, nh, nb, ng, block: tl.constexpr):
    pid = tl.program_id(0)
    i = pid * block + tl.arange(0, block)
    # No write of the large gradient. Check the domain in which both
    # placements of the scale are finite and the input products agree.
    if pid * block < ng:
        bits = tl.load(g + i, i < ng, 0).to(tl.int32)
    else:
        j = i - tl.cdiv(ng, block) * block
        if pid < tl.cdiv(ng, block) + tl.cdiv(nh, block):
            bits = tl.load(h + j, j < nh, 0).to(tl.int32)
            mag = bits & 0x7FFF
            tl.store(hh + j, (bits + tl.minimum(mag, 128)).to(tl.int16), j < nh)
        else:
            k = j - tl.cdiv(nh, block) * block
            bits = tl.load(b + k, k < nb, 0).to(tl.int32)
            mag = bits & 0x7FFF
            tl.store(bb + k, (bits + tl.minimum(mag, 128)).to(tl.int16), k < nb)
    # Reject exponent 254 (doubling overflows), infinities and NaNs.
    if tl.max(bits & 0x7FFF, 0) >= 0x7F00:
        tl.atomic_xchg(valid, 0)


def _launch(hidden, adapter, gradient):
    hh, bb = torch.empty_like(hidden), torch.empty_like(adapter)
    valid = torch.ones((), device=gradient.device, dtype=torch.int32)
    sizes = (hidden.numel(), adapter.numel(), gradient.numel())
    grid = sum(triton.cdiv(n, _TILE) for n in sizes)
    _checked_double[(grid,)](
        hidden.view(torch.int16),
        adapter.view(torch.int16),
        gradient.view(torch.int16),
        hh.view(torch.int16),
        bb.view(torch.int16),
        valid,
        *sizes,
        _TILE,
        num_warps=4,
    )
    torch._assert_async(valid, "Lightning LoRA scale would overflow a BF16 operand.")
    return hh, bb


@cache
def _report(role, columns):
    logging.getLogger(__name__).info("Lightning doubled rank operands for %s width %d in backward.", role, columns)


def warm_rank_scale(device):
    if not RANK_SCALE or device in _warm:
        return
    with torch.cuda.device(device):
        x = torch.zeros(4096, device=device, dtype=torch.bfloat16)
        _launch(x, x, x)
    _warm.add(device)


def double_rank_inputs(hidden, adapter, gradient):
    device = gradient.device
    if (
        device not in _warm
        or gradient.ndim != 2
        or hidden.shape != (gradient.size(0), 32)
        or any(
            t.device != device
            or t.dtype != torch.bfloat16
            or not t.is_contiguous()
            or t.data_ptr() % 16
            or not 0 < t.numel() < (1 << 30)
            for t in (gradient, hidden, adapter)
        )
    ):
        raise RuntimeError("Rank scaling requires warmed contiguous BF16 Lightning LoRA tensors.")
    width = gradient.size(1)
    if adapter.shape == (128, 32, width) and width in (1856, 2688):
        role = "routed"
    elif adapter.shape == (width, 32) and width in (2688, 10304):
        role = "Mamba"
    else:
        raise ValueError("Unexpected Lightning LoRA B layout.")
    result = _launch(hidden, adapter, gradient)
    _report(role, width)
    return result
