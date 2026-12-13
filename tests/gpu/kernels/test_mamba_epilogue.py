#!/usr/bin/env python
"""The fused Mamba output keeps the eager forward and every operand's gradient."""

from functools import partial

import torch
import torch.nn.functional as F

from halo.kernels import mamba_epilogue as kernels
from halo.kernels.mamba_epilogue import mamba_scan_epilogue
from tests.common.harness import gpu_test_main, record_check
from tests.common.numerics import fro_rel_err

_FP32_ERROR = 3e-6
_BF16_ERROR = 3e-3


def _eager(diag, off, decay, hidden, scale):
    batch, chunks, chunk_size, heads, features = diag.shape
    length = hidden.shape[1]
    scaled_off = off.reshape(diag.shape) * decay.exp().permute(0, 2, 3, 1)[..., None]
    padded = F.pad(hidden, (0, 0, 0, 0, 0, chunks * chunk_size - length))
    residual = scale[..., None] * padded
    return ((diag + scaled_off).reshape(batch, -1, heads, features) + residual)[:, :length]


def _inputs(device, batch, length, chunk_size, heads, groups, features, scale_dtype, *, strided):
    rng = torch.Generator(device=device).manual_seed(619)
    chunks = (length + chunk_size - 1) // chunk_size
    diag = torch.randn(batch, chunks, chunk_size, heads, features, device=device, generator=rng)
    off = torch.randn(batch, chunks, groups, chunk_size, heads // groups, features, device=device, generator=rng)
    decay = -torch.rand(batch, chunks, chunk_size, heads, device=device, generator=rng).permute(0, 3, 1, 2)
    scale = torch.randn(heads * 2, dtype=scale_dtype, device=device, generator=rng)[::2]
    if strided:
        hidden = torch.randn(batch, length, features, heads, device=device, generator=rng).transpose(-2, -1)
        grad_output = torch.randn(batch, length, features, heads, device=device, generator=rng).transpose(-2, -1)
    else:
        hidden = torch.randn(batch, length, heads, features, device=device, generator=rng)
        grad_output = torch.randn(batch, length, heads, features, device=device, generator=rng)
    return (diag, off.transpose(2, 3), decay, hidden, scale), grad_output


def _value_and_grads(fn, inputs, grad_output, train_scale):
    leaves = tuple(value.detach().requires_grad_(idx != 4 or train_scale) for idx, value in enumerate(inputs))
    _, _, decay, hidden, _ = leaves
    heads = hidden.shape[-2]
    length = hidden.shape[1]
    output = fn(*leaves)
    # Decay and hidden states also contribute elsewhere in the scan.
    live_decay = decay.permute(0, 2, 3, 1).reshape(hidden.shape[0], -1, heads)[:, :length]
    shared = 0.03 * live_decay.square().sum() + 0.02 * hidden.square().sum()
    grads = torch.autograd.grad(
        (output, shared), leaves if train_scale else leaves[:-1], (grad_output, shared.new_ones(()))
    )
    return output, grads


def _test_parity(device, case, *, strided=False, train_scale=True, flatten_off=False):
    inputs, grad_output = _inputs(device, *case, strided=strided)
    if flatten_off:
        inputs = (inputs[0], inputs[1].reshape(inputs[0].shape), *inputs[2:])
    result, grads = _value_and_grads(mamba_scan_epilogue, inputs, grad_output, train_scale)
    expected, reference_grads = _value_and_grads(_eager, inputs, grad_output, train_scale)
    assert (result.shape, result.dtype) == (expected.shape, expected.dtype)
    assert fro_rel_err(result, expected) <= _FP32_ERROR
    for got, want in zip(grads, reference_grads, strict=True):
        assert (got.shape, got.dtype) == (want.shape, want.dtype)
        error = fro_rel_err(got, want)
        assert error <= (_BF16_ERROR if got.dtype == torch.bfloat16 else _FP32_ERROR), error

    batch, chunks, chunk_size, heads, features = inputs[0].shape
    length = inputs[3].shape[1]
    assert grads[0].reshape(batch, -1, heads, features)[:, length:].count_nonzero().item() == 0
    assert grads[1].reshape(batch, -1, heads, features)[:, length:].count_nonzero().item() == 0
    assert grads[2].reshape(batch, heads, chunks * chunk_size)[:, :, length:].count_nonzero().item() == 0


def _test_warmed_kernel_reuse(device):
    compiled = kernels._epilogue_forward_kernel, kernels._epilogue_backward_kernel
    index = torch.cuda.current_device()
    _test_parity(device, (1, 128, 128, 64, 8, 64, torch.float32))
    warm = [len(kernel.device_caches[index][0]) for kernel in compiled]
    _test_parity(device, (2, 257, 128, 64, 8, 64, torch.float32))
    assert [len(kernel.device_caches[index][0]) for kernel in compiled] == warm


@gpu_test_main(exact_world_size=1, prefix="mamba_epilogue")
def run(ctx):
    device = ctx.device
    checks: dict[str, bool] = {}
    examples = (
        ("lightning_aligned", (1, 1024, 128, 64, 8, 64, torch.float32), {}),
        ("lightning_tail", (2, 129, 128, 64, 8, 64, torch.bfloat16), {"strided": True}),
        ("lightning_frozen_scale", (1, 255, 128, 64, 8, 64, torch.float32), {"train_scale": False}),
        ("odd_chunk_head_and_flat_off", (2, 83, 37, 8, 2, 33, torch.bfloat16), {"flatten_off": True}),
    )
    for name, case, options in examples:
        record_check(checks, name, partial(_test_parity, device, case, **options))
    record_check(checks, "warmed_kernel_reuse", partial(_test_warmed_kernel_reuse, device))
    return {"checks": checks}


if __name__ == "__main__":
    run()
