#!/usr/bin/env python
"""Check the Hopper routed ReLU-squared kernel against the eager activation."""

from functools import partial

import torch
from transformers import NemotronHConfig
from transformers.models.nemotron_h.modeling_nemotron_h import NemotronHBlock

from halo.kernels.relu_squared import _relu_squared_backward, _relu_squared_forward, relu_squared
from halo.models.families.nemotron_h import apply_nemotron_h_patches
from halo.models.kernel_warmups import warm_registered_kernels
from tests.common.harness import gpu_test_main, record_check
from tests.common.models import TINY_NEMOTRON_H_CONFIG


def _signatures() -> tuple[int, int]:
    device = torch.cuda.current_device()
    return tuple(len(kernel.device_caches[device][0]) for kernel in (_relu_squared_forward, _relu_squared_backward))


def _check_dtype(device: torch.device, dtype: torch.dtype) -> None:
    data = torch.linspace(-40, 40, 1032, dtype=dtype, device=device)
    value = data[1:].requires_grad_()
    incoming = torch.linspace(0, 2, 1032, dtype=dtype, device=device)[1:]
    expected = value.relu().square()
    actual = relu_squared(value)
    assert type(actual.grad_fn).__name__ == "_ReluSquaredBackward"
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)
    (grad,) = torch.autograd.grad(actual, value, incoming, retain_graph=True)
    (reference,) = torch.autograd.grad(expected, value, incoming, create_graph=True)
    torch.testing.assert_close(grad, reference, atol=0, rtol=0)
    (grad_with_graph,) = torch.autograd.grad(actual, value, incoming, create_graph=True)
    torch.testing.assert_close(
        torch.autograd.grad(grad_with_graph.sum(), value)[0],
        torch.autograd.grad(reference.sum(), value)[0],
        atol=0,
        rtol=0,
    )


@gpu_test_main(exact_world_size=1, prefix="relu_squared")
def run(ctx):
    checks: dict[str, bool] = {}
    if torch.cuda.get_device_capability(ctx.device) != (9, 0):
        value = torch.randn(1024, device=ctx.device, dtype=torch.bfloat16, requires_grad=True)
        torch.testing.assert_close(relu_squared(value), value.relu().square(), atol=0, rtol=0)
        return {"checks": {"eager_outside_hopper": True}}
    apply_nemotron_h_patches()
    cfg = NemotronHConfig(**TINY_NEMOTRON_H_CONFIG)
    block = NemotronHBlock(cfg, layer_idx=cfg.layers_block_type.index("moe")).to(ctx.device, torch.bfloat16)
    warm_registered_kernels(block)
    warmed = _signatures()
    for dtype in (torch.bfloat16, torch.float16, torch.float32):
        record_check(checks, str(dtype), partial(_check_dtype, ctx.device, dtype))
    checks["warmup_reuse"] = min(warmed) >= 3 and warmed == _signatures()
    return {"checks": checks}


if __name__ == "__main__":
    run()
