"""Reorient a frozen E4M3 bank for the other grouped product without requantizing it."""

import torch
import triton
import triton.language as tl


@triton.jit
def _transpose_byte(x, y, rows: tl.constexpr, cols: tl.constexpr):
    # Both dimensions are divisible by 64. The inner tile is one contiguous 64-byte vector.
    block = tl.program_id(0)
    n: tl.constexpr = (rows // 64) * (cols // 64)
    base = (block // n) * (rows * cols)
    i = (block % n // (cols // 64)) * 64 + tl.arange(0, 64)
    j = (block % (cols // 64)) * 64 + tl.arange(0, 64)
    data = tl.load(x + base + i[:, None] * cols + j[None, :])
    tl.store(y + base + j[:, None] * rows + i[None, :], tl.trans(data))


def transpose_bank(bank, out=None):
    """Map [experts, output, input] into [experts, input, output] as raw bytes."""
    if (
        not bank.is_cuda
        or bank.dtype != torch.float8_e4m3fn
        or bank.requires_grad
        or not bank.is_contiguous()
        or bank.data_ptr() % 16
        or bank.ndim != 3
        or bank.shape[0] not in (1, 128)
        or set(bank.shape[1:]) != {1856, 2688}
    ):
        raise ValueError("Expected an aligned frozen Lightning E4M3 bank.")
    e, rows, cols = bank.shape
    if out is None:
        out = torch.empty((e, cols, rows), device=bank.device, dtype=bank.dtype)
    elif (
        out.shape != (e, cols, rows)
        or out.dtype != bank.dtype
        or out.device != bank.device
        or not out.is_contiguous()
        or out.data_ptr() == bank.data_ptr()
        or out.data_ptr() % 16
    ):
        raise ValueError("Expected a dedicated Lightning E4M3 panel.")
    _transpose_byte[(bank.numel() // 4096,)](bank.view(torch.uint8), out.view(torch.uint8), rows, cols, num_warps=4)
    return out
