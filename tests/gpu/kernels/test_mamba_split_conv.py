#!/usr/bin/env python
"""Compare the native causal convolution and both split joins with the Hopper frozen derivative."""

from functools import partial

import torch
from causal_conv1d import causal_conv1d_fn

from halo.kernels import mamba_split_conv as split
from tests.common.harness import gpu_test_main, record_check


def _equal_words(expected, observed):
    assert expected.dtype == observed.dtype == torch.bfloat16
    assert torch.isfinite(observed).all()
    different = expected.view(torch.int16) != observed.view(torch.int16)
    assert not different.any(), f"{different.sum().item()} BF16 words disagree"


def _compare(device, batch, length, boundary):
    rng = torch.Generator(device=device).manual_seed(21360 + length + batch)

    def draw(*shape):
        return torch.randn(shape, generator=rng, device=device).bfloat16()

    projected = draw(batch, length, 10304).requires_grad_()
    weight = draw(6144, 4)
    bias = draw(6144)
    if boundary:
        with torch.no_grad():
            projected[:, ::7] *= 8
    gate, x, dt = projected.split((4096, 6144, 64), -1)
    y = causal_conv1d_fn(x.transpose(1, 2), weight, bias, activation="silu").transpose(1, 2)
    reference = gate, *y.split((4096, 1024, 1024), -1), dt
    grads = [draw(*field.shape) for field in reference]
    if boundary:
        for grad in grads[1:4]:
            grad[:, 4:13] = 0
            grad[:, 18:-4] = 0
    (expected,) = torch.autograd.grad(reference, projected, grads)
    cache = split._projected_dx.device_caches[torch.cuda.current_device()][0]
    signatures = set(cache)
    assert signatures
    trial = split.projected_conv(projected, weight, bias, causal_conv1d_fn)
    for ref, got in zip(reference, trial, strict=True):
        _equal_words(ref, got)
        assert ref.stride() == got.stride()
    (actual,) = torch.autograd.grad(trial, projected, grads)
    _equal_words(expected, actual)
    assert signatures == set(cache)


def _check_device(device):
    if torch.cuda.get_device_capability(device) == (9, 0):
        split.warm_projected_conv(device)
        return
    try:
        split.warm_projected_conv(device)
    except RuntimeError as exc:
        assert "Hopper" in str(exc)
    else:
        raise AssertionError("The split adjoint requires Hopper.")


@gpu_test_main(exact_world_size=1, prefix="mamba_split_conv")
def run(ctx):
    checks = {}
    record_check(checks, "warm_device", partial(_check_device, ctx.device))
    if torch.cuda.get_device_capability(ctx.device) == (9, 0):
        for batch, length, boundary in (
            (1, 128, False),
            (3, 256, True),
            (1, 2048, False),
            (4, 4096, False),
            (1, 32768, False),
        ):
            record_check(checks, f"frozen_{batch}x{length}", partial(_compare, ctx.device, batch, length, boundary))
    return {"checks": checks}


if __name__ == "__main__":
    run()
