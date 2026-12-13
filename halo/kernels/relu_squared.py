"""Fused ReLU-squared for contiguous expert activations."""

from functools import cache

import torch
import triton
import triton.language as tl

_BLOCK_SIZE = 512
_DTYPES = (torch.bfloat16, torch.float16, torch.float32)


@cache
def supports_relu_squared_device(device: torch.device) -> bool:
    return device.type == "cuda" and torch.cuda.get_device_capability(device) == (9, 0)


@triton.jit(do_not_specialize=["n"], do_not_specialize_on_alignment=["n", "value"])
def _relu_squared_forward(value, result, n, BLOCK: tl.constexpr):
    index = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    x = tl.load(value + index, index < n, 0).to(tl.float32)
    positive = tl.where(x <= 0, 0.0, x)
    tl.store(result + index, positive * positive, index < n)


@triton.jit(do_not_specialize=["n"], do_not_specialize_on_alignment=["n", "value", "grad"])
def _relu_squared_backward(value, grad, result, n, BLOCK: tl.constexpr):
    index = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    x = tl.load(value + index, index < n, 0).to(tl.float32)
    dy = tl.load(grad + index, index < n, 0).to(tl.float32)
    # SquareBackward rounds 2 * relu(x) to the activation dtype before multiplying by the incoming gradient.
    scaled = (x * 2.0).to(value.dtype.element_ty).to(tl.float32)
    tl.store(result + index, tl.where(x <= 0, 0.0, scaled * dy), index < n)


class _ReluSquared(torch.autograd.Function):
    @staticmethod
    def forward(ctx, value):
        ctx.save_for_backward(value)
        result = torch.empty_like(value)
        n = value.numel()
        _relu_squared_forward[(triton.cdiv(n, _BLOCK_SIZE),)](value, result, n, BLOCK=_BLOCK_SIZE)
        return result

    @staticmethod
    def backward(ctx, grad):
        (value,) = ctx.saved_tensors
        if torch.is_grad_enabled():
            return torch.ops.aten.threshold_backward(grad * (2 * value.relu()), value, 0)
        result = torch.empty_like(value)
        n = value.numel()
        _relu_squared_backward[(triton.cdiv(n, _BLOCK_SIZE),)](value, grad.contiguous(), result, n, BLOCK=_BLOCK_SIZE)
        return result


def relu_squared(value: torch.Tensor) -> torch.Tensor:
    if (
        supports_relu_squared_device(value.device)
        and value.is_contiguous()
        and value.numel()
        and value.dtype in _DTYPES
        and not torch.is_autocast_enabled("cuda")
    ):
        return _ReluSquared.apply(value)
    return value.relu().square()


def warm_relu_squared(device: torch.device) -> None:
    if supports_relu_squared_device(device):
        with torch.cuda.device(device), torch.autocast("cuda", enabled=False):
            for dtype in _DTYPES:
                value = torch.zeros(_BLOCK_SIZE, device=device, dtype=dtype, requires_grad=True)
                torch.autograd.grad(relu_squared(value), value, torch.ones_like(value))
