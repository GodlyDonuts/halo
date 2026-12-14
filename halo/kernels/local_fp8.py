"""Frozen rank-local weight copies for eight-way Lightning, with native BF16 adapter gradients."""

import logging

import torch
from torch.autograd.function import once_differentiable

from halo.kernels.lowp.frozen_lightning import encode_frozen_bank
from halo.kernels.nemotron_fp8 import project_fp8
from halo.kernels.nemotron_grouped_lora import _grouped_lora_tile_ends
from halo.kernels.routed_a_adjoint import local_adapter_a_gradient
from halo.kernels.routed_gather_dropout import local_adapter
from halo.kernels.routed_up_b_adjoint import local_adapter_b_gradients


def banks(weight):
    codes, scales = encode_frozen_bank(weight)
    return codes.transpose(1, 2).contiguous(), codes, scales


def _product(x, bank, scales, h, adapter, offsets, mask=None, raw=None):
    rows = x.shape[0]
    width = bank.size(1)
    panels = (width + 255) // 256
    ends = torch.empty_like(offsets)
    _grouped_lora_tile_ends[(1,)](offsets, ends, 16, panels, 128)
    result = x.new_empty((rows, width))
    tiles = ((rows + 127) // 128 + 15) * panels
    project_fp8(x, bank, h, adapter, offsets, ends, result, tiles, 128, scales, mask=mask, raw=raw)
    return result


class LocalProjection(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, a, b, offsets, pair):
        forward, transposed, scales = pair
        source = x
        x, h, mask, schedule = local_adapter(source, a, offsets)
        ctx.save_for_backward(source, mask, a, b, h, offsets, transposed, scales, schedule)
        return _product(x, forward, scales, h, b, offsets)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad):
        source, mask, a, b, h, offsets, transposed, scales, schedule = ctx.saved_tensors
        g = grad.contiguous()
        dh, db = local_adapter_b_gradients(g, b, h, offsets, schedule)
        da = local_adapter_a_gradient(source, mask, dh, offsets, schedule)
        raw = source if source.size(1) == 1856 else None
        dx = _product(g, transposed, scales, dh, a, offsets, mask, raw)
        return dx, da, db, None, None


def prepare(layers):
    device = layers[0].up_proj.device
    with torch.random.fork_rng(devices=[device]), torch.enable_grad():
        for layer in layers:
            layer._local_products = {key: banks(getattr(layer, key)) for key in ("up_proj", "down_proj")}
        for pair in layers[0]._local_products.values():
            _, k, n = pair[1].shape
            args = {"device": device, "dtype": torch.bfloat16, "requires_grad": True}
            x = torch.zeros((512, k), **args)
            a = torch.zeros((16, k, 32), **args)
            b = torch.zeros((16, 32, n), **args)
            offsets = torch.arange(1, 17, device=device, dtype=torch.int32) * 32
            y = LocalProjection.apply(x, a, b, offsets, pair)
            torch.autograd.grad(y, (x, a, b), torch.ones_like(y))
    logging.getLogger(__name__).info("Prepared %d local expert projections in both E4M3 orientations.", len(layers) * 2)
