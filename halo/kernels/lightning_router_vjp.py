"""Contract only the six selected Lightning router rows with their FP32 cotangents."""

import torch
import triton
import triton.language as tl


@triton.jit
def _selected_rows(coefficients, ids, weight, result, block: tl.constexpr):
    row = tl.program_id(1)
    col = tl.program_id(0) * block + tl.arange(0, block)
    live = col < 2688
    total = tl.full((block,), 0, tl.float32)
    for slot in tl.static_range(6):
        i = tl.load(ids + row * 6 + slot).to(tl.int32)
        c = tl.load(coefficients + row * 6 + slot)
        w = tl.load(weight + i * 2688 + col, live, 0.0).to(tl.float32)
        total += c * w
    tl.store(result + row * 2688 + col, total, live)


def selected_rows(ds, ids, w):
    """Gather only the six unique rows from the frozen gate. The FP32 sum follows route order."""
    rows = ds.size(0)
    if not (
        ds.shape == ids.shape == (rows, 6)
        and ids.dtype == torch.int64
        and ds.dtype == torch.float32
        and w.shape == (128, 2688)
        and w.dtype == torch.bfloat16
        and w.is_cuda
        and not w.requires_grad
        and 0 < rows <= 32768
        and all(t.is_contiguous() and t.device == w.device and t.data_ptr() % 16 == 0 for t in (ids, ds, w))
    ):
        raise ValueError("Expected six unforced, contiguous Lightning gates and the frozen BF16 bank.")
    result = w.new_empty((rows, 2688))
    _selected_rows[(triton.cdiv(2688, 1024), rows)](ds, ids, w, result, 1024, num_warps=4)
    return result


def warm_selected_rows(device):
    """Use the real launch signature at model load. Row count affects the grid alone."""
    ds = torch.zeros((384, 6), device=device, dtype=torch.float32)
    ids = torch.arange(6, device=device).repeat(384, 1)
    w = torch.zeros((128, 2688), device=device, dtype=torch.bfloat16)
    selected_rows(ds, ids, w)
