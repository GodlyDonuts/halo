#!/usr/bin/env python
"""Compare the routed input adjoint and Hopper projections with the native grouped path."""

import os
from unittest.mock import patch

import pytest
import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from halo.kernels import nemotron_fp8
from halo.kernels import nemotron_grouped_lora as grouped
from halo.kernels import routed_gather_dropout as packet_module
from halo.kernels import routed_up_projection as routed_up_module
from halo.kernels.moe_permute import MoEGatherPermute, MoEWeightedUnpermute
from halo.kernels.moe_route_sort import sort_routing_by_expert
from halo.kernels.nemotron_grouped_lora import (
    NEMOTRON_LIGHTNING_DOWN_SHAPE,
    NEMOTRON_LIGHTNING_UP_SHAPE,
    _grouped_lora_kernel,
    _grouped_lora_tile_ends,
    _weight_first_grouped_lora_kernel,
    warm_nemotron_grouped_lora,
)
from halo.kernels.relu_squared import relu_squared, warm_relu_squared
from halo.kernels.routed_gather_dropout import _gather_dropout, routed_gather_dropout
from halo.kernels.routed_up_b_adjoint import _persistent_b_vjp, _row_tile_ends, warm_routed_up_b_adjoint
from halo.kernels.routed_up_cache import (
    NEMOTRON_LIGHTNING_CHECKPOINT_TOKENS,
    PackedRoutedUp,
    _count,
    _pack,
    _restore,
    warm_compact_routed_up,
)
from halo.kernels.routed_up_projection import (
    NEMOTRON_LIGHTNING_TOP_K,
    routed_down_projection,
    routed_up_projection,
    warm_routed_up_projection,
)
from halo.models.gradient_checkpointing import active_recompute_scope, scoped_checkpoint_func
from tests.common.harness import gpu_test_main, record_check


def _check_dropout_gradient(device: torch.device) -> None:
    torch.manual_seed(238)
    experts, tokens, hidden, rank, intermediate = 4, 37, 64, 32, 64
    x = torch.randn(tokens, hidden, device=device, dtype=torch.bfloat16).requires_grad_()
    base = torch.randn(experts, hidden, intermediate, device=device, dtype=torch.bfloat16)
    a = torch.randn(experts, hidden, rank, device=device, dtype=torch.bfloat16).requires_grad_()
    b = torch.randn(experts, rank, intermediate, device=device, dtype=torch.bfloat16).requires_grad_()
    routes = torch.randint(0, experts - 1, (tokens, 2), device=device)
    order = torch.argsort(routes.flatten(), stable=True)
    offsets = routes.flatten().bincount(minlength=experts).cumsum(0, dtype=torch.int32)
    gather = (order // routes.shape[1]).contiguous()
    inverse = order.argsort().reshape_as(routes)
    dy = torch.randn(order.numel(), intermediate, device=device, dtype=torch.bfloat16)
    warm_routed_up_projection(device, hidden, routes.shape[1])

    seed = torch.cuda.get_rng_state(device)
    sorted_x = MoEGatherPermute.apply(x, gather, inverse)
    dropped = F.dropout(sorted_x, p=0.05)
    reference = F.grouped_mm(sorted_x, base, offs=offsets)
    reference = reference + 2 * F.grouped_mm(F.grouped_mm(dropped, a, offs=offsets), b, offs=offsets)
    expected_grads = torch.autograd.grad(reference, (x, a, b), dy)
    expected_rng = torch.cuda.get_rng_state(device)

    torch.cuda.set_rng_state(seed, device)
    actual = routed_up_projection(x, base, a, b, offsets, gather, inverse, 0.05, 2.0)
    actual_grads = torch.autograd.grad(actual, (x, a, b), dy)
    assert torch.equal(torch.cuda.get_rng_state(device), expected_rng)
    torch.testing.assert_close(actual, reference, atol=0, rtol=0)
    for grad, expected in zip(actual_grads, expected_grads, strict=True):
        torch.testing.assert_close(grad, expected, atol=0, rtol=0)


def _check_hopper_grouped_lora(device: torch.device) -> None:
    torch.manual_seed(411)
    top_k = NEMOTRON_LIGHTNING_TOP_K
    warm_routed_up_projection(device, NEMOTRON_LIGHTNING_UP_SHAPE[1], top_k)
    warm_nemotron_grouped_lora(device)

    def signatures():
        return tuple(
            frozenset(kernel.device_caches[torch.cuda.current_device()][0])
            for kernel in (
                _grouped_lora_tile_ends,
                _grouped_lora_kernel,
                _weight_first_grouped_lora_kernel,
            )
        )

    warmed = signatures()
    assert tuple(map(len, warmed)) == (4, 2, 2)
    for up, shape in ((True, NEMOTRON_LIGHTNING_UP_SHAPE), (False, NEMOTRON_LIGHTNING_DOWN_SHAPE)):
        experts, in_features, out_features = shape
        bf16 = {"device": device, "dtype": torch.bfloat16}
        base = torch.randint(-4, 5, shape, device=device, dtype=torch.int8).to(torch.bfloat16).mul_(1 / 32)
        a = (torch.randn(experts, in_features, 32, **bf16) * 0.025).requires_grad_()
        b = (torch.randn(experts, 32, out_features, **bf16) * 0.013).requires_grad_()
        for count in (37, 137, 8192):
            indices = torch.arange(count, device=device)
            routes = (indices[:, None] + torch.arange(top_k, device=device)[None, :]) % 11
            order = torch.argsort(routes.flatten(), stable=True)
            offs = routes.flatten().bincount(minlength=experts).cumsum(0, dtype=torch.int32)
            gather = (order // top_k).contiguous()
            inverse = order.argsort().reshape_as(routes).contiguous()
            x = (torch.randn(count if up else count * top_k, in_features, **bf16) * 0.5).requires_grad_()
            dy = torch.randn(count * top_k, out_features, **bf16) * 0.125
            seed = torch.cuda.get_rng_state(device)
            value = MoEGatherPermute.apply(x, gather, inverse) if up else x
            delta = F.grouped_mm(F.grouped_mm(F.dropout(value, p=0.05), a, offs=offs), b, offs=offs)
            reference = F.grouped_mm(value, base, offs=offs) + 2.0 * delta
            reference_grads = torch.autograd.grad(reference, (x, a, b), dy)
            reference_rng = torch.cuda.get_rng_state(device)
            torch.cuda.set_rng_state(seed, device)
            if up:
                actual = routed_up_projection(x, base, a, b, offs, gather, inverse, 0.05, 2.0, tma_lora=True)
            else:
                actual = routed_down_projection(x, base, a, b, offs, 0.05, 2.0)
            actual_grads = torch.autograd.grad(actual, (x, a, b), dy)
            assert torch.equal(reference_rng, torch.cuda.get_rng_state(device))
            torch.testing.assert_close(actual, reference, atol=0, rtol=0)
            for got, expected in zip(actual_grads, reference_grads, strict=True):
                torch.testing.assert_close(got, expected, atol=0, rtol=0)
    assert signatures() == warmed


def _check_checkpoint_projection_retention(device: torch.device) -> None:
    torch.manual_seed(892)
    experts, in_features, out_features = NEMOTRON_LIGHTNING_UP_SHAPE
    top_k = NEMOTRON_LIGHTNING_TOP_K
    tokens = 137
    bf16 = {"device": device, "dtype": torch.bfloat16}
    base = torch.randint(-4, 5, NEMOTRON_LIGHTNING_UP_SHAPE, device=device, dtype=torch.int8)
    base = base.to(torch.bfloat16).mul_(1 / 32)
    x = torch.randn(tokens, in_features, **bf16) * 0.5
    a = torch.randn(experts, in_features, 32, **bf16) * 0.025
    b = torch.randn(experts, 32, out_features, **bf16) * 0.013
    grad_out = torch.randn(tokens * top_k, out_features, **bf16) * 0.125
    positions = torch.arange(tokens, device=device)
    routes = (positions[:, None] * 3 + torch.arange(top_k, device=device)[None, :]) % 13
    order = torch.argsort(routes.flatten(), stable=True)
    offsets = routes.flatten().bincount(minlength=experts).cumsum(0, dtype=torch.int32)
    gather = (order // top_k).contiguous()
    inverse = order.argsort().reshape_as(routes).contiguous()
    warm_routed_up_projection(device, in_features, top_k)
    warm_nemotron_grouped_lora(device)

    def project(activation, lora_a, lora_b, retained, replay=False, inv_map=inverse):
        return routed_up_projection(
            activation,
            base,
            lora_a,
            lora_b,
            offsets,
            gather,
            inv_map,
            0.05,
            2.0,
            tma_lora=True,
            retention=retained,
            replay=replay,
        )

    def evaluate(seed, retention):
        torch.cuda.set_rng_state(seed, device)
        leaves = tuple(t.detach().requires_grad_() for t in (x, a, b))
        phases = []
        replay_receipt = []

        def checkpointed(activation, lora_a, lora_b):
            replay = torch.is_grad_enabled()
            phases.append(replay)
            result = project(activation, lora_a, lora_b, retention, replay and retention is not None)
            if retention is not None:
                assert len(retention) == (0 if replay else 1)
            if replay:
                replay_receipt.extend((result.detach(), torch.cuda.get_rng_state(device)))
            return result

        with (
            patch.object(
                routed_up_module, "nemotron_grouped_lora", wraps=routed_up_module.nemotron_grouped_lora
            ) as tma,
            patch.object(
                torch.ops.aten.native_dropout, "default", wraps=torch.ops.aten.native_dropout.default
            ) as dropout,
        ):
            result = checkpoint(checkpointed, *leaves, use_reentrant=True)
            assert phases == [False]
            assert tma.call_count == dropout.call_count == 1
            forward_rng = torch.cuda.get_rng_state(device)
            result.backward(grad_out)
            assert phases == [False, True]
            assert tma.call_count == (2 if retention is None else 1)
            assert dropout.call_count == 2
        assert torch.equal(replay_receipt[0].view(torch.int16), result.detach().view(torch.int16))
        assert torch.equal(replay_receipt[1], forward_rng)
        return result.detach(), *(leaf.grad for leaf in leaves), forward_rng, torch.cuda.get_rng_state(device)

    retention = {}
    for seed_value in (913, 914):
        torch.manual_seed(seed_value)
        seed = torch.cuda.get_rng_state(device)
        expected = evaluate(seed, None)
        got = evaluate(seed, retention)
        for actual, reference in zip(got, expected, strict=True):
            torch.testing.assert_close(
                actual.contiguous().view(torch.uint8), reference.contiguous().view(torch.uint8), rtol=0, atol=0
            )
        assert not retention

    with torch.no_grad():
        project(x, a, b, retention)
    assert len(retention) == 1
    with pytest.raises(RuntimeError, match="Routed-up checkpoint replay changed the route shape"):
        project(x, a, b, retention, replay=True, inv_map=inverse[:-1].contiguous())
    assert not retention


def _check_compact_checkpoint_retention(
    device: torch.device, *, fused_b_adjoint: bool = False, gather_dropout: bool = False
) -> None:
    torch.manual_seed(531)
    experts, hidden, intermediate = NEMOTRON_LIGHTNING_UP_SHAPE
    rows, top_k = NEMOTRON_LIGHTNING_CHECKPOINT_TOKENS, NEMOTRON_LIGHTNING_TOP_K
    bf16 = {"device": device, "dtype": torch.bfloat16}

    options = {
        "HALO_NEMOTRON_TMA_GROUPED_LORA": "1",
        "HALO_NEMOTRON_RETAIN_ROUTED_UP": "1",
        "HALO_NEMOTRON_COMPACT_ROUTED_UP": "1",
    }
    rng = torch.cuda.get_rng_state(device)
    with (
        patch.dict(os.environ, options),
        patch.object(routed_up_module, "_FUSED_ROUTED_GATHER_DROPOUT", gather_dropout),
    ):
        warm_routed_up_projection(device, hidden, top_k)
    assert torch.equal(rng, torch.cuda.get_rng_state(device))
    warm_nemotron_grouped_lora(device)
    warm_relu_squared(device)
    warm_compact_routed_up(device, top_k)
    kernels = (_count, _pack, _restore)
    if fused_b_adjoint:
        warm_routed_up_b_adjoint(device)
        kernels += (_row_tile_ends, _persistent_b_vjp)

    def signatures():
        return tuple(frozenset(kernel.device_caches[torch.cuda.current_device()][0]) for kernel in kernels)

    if gather_dropout:
        kernels += (_gather_dropout,)
    warmed = signatures()
    assert tuple(map(len, warmed)) == (1,) * (len(kernels) - int(gather_dropout)) + ((2,) if gather_dropout else ())
    base = torch.empty(NEMOTRON_LIGHTNING_UP_SHAPE, **bf16).normal_(std=0.03125)
    a = torch.empty((experts, hidden, 32), **bf16).normal_(std=0.02)
    b = torch.empty((experts, 32, intermediate), **bf16).normal_(std=0.013)
    x = torch.empty((rows, hidden), **bf16).normal_(std=0.25)
    weights = torch.rand((rows, top_k), device=device)
    indices = torch.arange(rows, device=device)
    columns = torch.arange(top_k, device=device)
    routes = (indices[:, None] + columns) % 53
    dy = torch.empty((rows, intermediate), **bf16).normal_(std=0.125)
    seed = torch.cuda.get_rng_state(device)
    scoped = scoped_checkpoint_func(checkpoint)

    def evaluate(routes, retain, fuse=False, *, gather=False):
        torch.cuda.set_rng_state(seed, device)
        leaves = tuple(t.detach().requires_grad_() for t in (x, a, b, weights))
        passes = []

        def block(activation, lora_a, lora_b, route_weights):
            scope = active_recompute_scope()
            assert scope is not None and scope.reentrant_with_rng
            slot = scope.slot(block, "routed_up") if retain else None
            replay = scope.is_recompute
            gather, gate, _, offsets, inverse = sort_routing_by_expert(routes, route_weights, experts, None)
            value = routed_up_projection(
                activation,
                base,
                lora_a,
                lora_b,
                offsets,
                gather,
                inverse,
                0.05,
                2.0,
                tma_lora=True,
                retention=slot,
                replay=retain and replay,
                compact=retain,
                fuse_b_adjoint=fuse,
            )
            if slot is not None:
                if replay:
                    assert not slot
                else:
                    packed = slot["projection"][0]
                    assert isinstance(packed, PackedRoutedUp)
                    assert packed.payload.nbytes + packed.prefix.nbytes + packed.mask.nbytes < value.nbytes
            value = relu_squared(value)
            # Exercise a later native dropout call after the packed projection is restored.
            value, _ = torch.ops.aten.native_dropout.default(value, 0.05, True)
            passes.append((scope, replay, torch.cuda.get_rng_state(device)))
            return MoEWeightedUnpermute.apply(value, gate.bfloat16(), gather, inverse)

        with (
            patch.object(routed_up_module, "_FUSED_ROUTED_GATHER_DROPOUT", gather),
            patch.object(
                routed_up_module, "routed_gather_dropout", wraps=routed_up_module.routed_gather_dropout
            ) as fused_gather,
            patch.object(
                routed_up_module, "nemotron_grouped_lora", wraps=routed_up_module.nemotron_grouped_lora
            ) as tma,
            patch.object(
                routed_up_module, "routed_up_b_adjoint", wraps=routed_up_module.routed_up_b_adjoint
            ) as b_adjoint,
            patch.object(
                torch.ops.aten.native_dropout, "default", wraps=torch.ops.aten.native_dropout.default
            ) as dropout,
        ):
            result = scoped(block, *leaves, use_reentrant=True)
            assert len(passes) == tma.call_count == 1
            result.backward(dy)
            assert tma.call_count == (1 if retain else 2)
            assert b_adjoint.call_count == int(fuse)
            assert dropout.call_count == (2 if gather else 4)
            assert [call.kwargs["replay"] for call in fused_gather.call_args_list] == ([False, True] if gather else [])
        assert len(passes) == 2
        cold, replay = passes
        assert cold[0] is replay[0] and not cold[1] and replay[1]
        assert not replay[0]._slots and active_recompute_scope() is None
        return result.detach(), *(leaf.grad for leaf in leaves), cold[2], replay[2], torch.cuda.get_rng_state(device)

    layouts = (routes,)
    if fused_b_adjoint:
        group0 = torch.where(indices % 5 == 0, indices % 17, indices % 64)
        group1 = torch.where(indices % 7 == 0, indices % 59, indices % 31)
        layouts = ((group0[:, None] + columns * 7) % experts, (group1[:, None] + columns * 11) % experts)
    for layout in layouts:
        expected = evaluate(layout, fused_b_adjoint)
        got = evaluate(layout, True, fused_b_adjoint, gather=gather_dropout)
        for actual, reference in zip(got, expected, strict=True):
            assert torch.equal(actual.contiguous().view(torch.uint8), reference.contiguous().view(torch.uint8))
        seed = expected[-1]
    if gather_dropout:
        index = sort_routing_by_expert(layouts[-1], weights, experts, None)[0]
        initial_rng = torch.cuda.get_rng_state(device)
        expected_clean = x.index_select(0, index)
        expected_dropped, expected_mask = torch.ops.aten.native_dropout.default(expected_clean, 0.05, True)
        expected_rng = torch.cuda.get_rng_state(device)
        for replay in (False, True):
            torch.cuda.set_rng_state(initial_rng, device)
            clean, dropped, mask = routed_gather_dropout(x, index, replay=replay)
            if replay:
                assert clean is None
            else:
                assert torch.equal(clean.view(torch.int16), expected_clean.view(torch.int16))
                assert clean.data_ptr() != dropped.data_ptr()
            assert torch.equal(dropped.view(torch.int16), expected_dropped.view(torch.int16))
            assert torch.equal(mask, expected_mask)
            assert torch.equal(torch.cuda.get_rng_state(device), expected_rng)
            del clean, dropped, mask
    assert signatures() == warmed


def _check_input_tiles(device):
    torch.manual_seed(241)
    rows = 384
    offsets = torch.full((128,), rows, dtype=torch.int32, device=device)
    offsets[:4] = torch.tensor([0, 63, 63, 192], device=device)

    def values(*shape):
        return torch.empty(*shape, device=device, dtype=torch.bfloat16).normal_(std=0.2)

    with (
        patch.object(grouped, "TMA_UP_DX", True),
        patch.object(grouped, "TMA_DOWN_DX", True),
        patch.dict(os.environ, {"HALO_NEMOTRON_TMA_GROUPED_LORA": "1"}),
    ):
        for packed, activation in ((False, False), (False, True), (True, True)):
            grouped.warm_grouped_input(device, packed=packed, activation=activation)
            keys = frozenset(grouped._grouped_input_adjoint.device_caches[torch.cuda.current_device()][0])
            for experts, n, k in (NEMOTRON_LIGHTNING_UP_SHAPE, NEMOTRON_LIGHTNING_DOWN_SHAPE):
                dy, bank = values(rows, k), values(experts, n, k)
                latent, a = values(rows, 32), values(experts, n, 32)
                x = values(rows, n) if activation and n == 1856 else None
                delta = F.grouped_mm(latent, a.transpose(-1, -2), offs=offsets)
                dropped, keep = torch.ops.aten.native_dropout.default(delta, 0.05, True)
                mask = keep
                if packed:
                    mask = (keep.view(rows, -1, 8).byte() << torch.arange(8, device=device)).sum(-1).byte()
                expected = F.grouped_mm(
                    dy, bank.transpose(-1, -2), offs=offsets
                ) + torch.ops.aten.native_dropout_backward.default(delta, keep, 1 / 0.95)
                del dropped
                if x is not None:
                    expected = torch.where(x <= 0, 0.0, (x * 2).float() * expected.float()).bfloat16()
                got = grouped.grouped_input_adjoint(dy, bank, latent, a, mask, x, offsets)
                assert torch.equal(got.view(torch.int16), expected.view(torch.int16))
                assert frozenset(grouped._grouped_input_adjoint.device_caches[torch.cuda.current_device()][0]) == keys
                del bank


def _check_expert_mask_words(device):
    # Each lane sees each possible pair, with partial rows and both panel tails.
    rows = 384
    counts = torch.zeros(128, dtype=torch.int32, device=device)
    counts[:7] = torch.tensor([1, 63, 64, 65, 126, 1, 64], device=device)
    offsets = counts.cumsum(0, dtype=torch.int32)
    latent = torch.zeros((rows, 32), dtype=torch.bfloat16, device=device)
    latent[:, 0] = 1
    for k, n in ((2688, 1856), (1856, 2688)):
        cols = (n + 255) // 256
        ends = (((counts + 127) // 128) * cols).cumsum(0, dtype=torch.int32)
        row = torch.arange(rows, device=device)
        feature = torch.arange(n, device=device)
        keep = ((row[:, None] + feature[None, :] // 2) >> (feature[None, :] % 2)) & 1
        bits = torch.arange(32, device=device)
        words = (keep.view(rows, -1, 32) << bits).sum(-1).to(torch.int32)
        x = torch.zeros((rows, k), device=device, dtype=torch.float8_e4m3fn)
        w = torch.zeros((7, n, k), device=device, dtype=torch.float8_e4m3fn)
        a = latent.new_ones((7, n, 32))
        out = latent.new_full((rows, n), float("nan"))
        scales = torch.ones(rows, device=device)
        nemotron_fp8.execute(
            x,
            w,
            latent,
            a,
            offsets,
            ends,
            out,
            (rows // 128 + 127) * cols,
            128,
            words,
            None,
            scales,
            scales[:128],
            None,
            k,
            n,
            True,
            True,
            span=3,
        )
        expected = torch.ops.aten.native_dropout_backward.default(torch.ones_like(out), keep.bool(), 1 / 0.95)
        assert torch.equal(out.view(torch.int16), expected.view(torch.int16))


def _check_paired_dropout(device):
    threads = packet_module._native_threads(device)
    counts = torch.tensor([0, 1, 31, 32, 63, 64, 65, 127, 128, 129] * 12 + [0] * 8, dtype=torch.int32, device=device)
    rows = 12288
    counts[-1] = rows - counts.sum()
    offsets = counts.cumsum(0, dtype=torch.int32)
    shifts = torch.arange(8, device=device, dtype=torch.uint8)
    seed, offset = 0xD1231234AAAABBBB, (1 << 34) - 8
    with torch.random.fork_rng(devices=[device]):
        generator = torch.cuda.default_generators[device.index]
        for width in (1856, 2688):
            up = width == 2688
            order = torch.randperm(rows, device=device) // 6 if up else None
            source = torch.randn((rows // 6 if up else rows, width), dtype=torch.bfloat16, device=device)
            w = torch.randn((128, width, 32), dtype=source.dtype, device=device)
            clean = source.new_empty((rows, width)) if up else None
            generator.manual_seed(seed)
            generator.set_offset(offset)
            reference = source[order] if up else source.relu().square()
            _, mask = torch.ops.aten.native_dropout.default(reference, 0.05, True)
            bits = (mask.view(rows, -1, 8).byte() << shifts).sum(-1).byte()
            before = torch.cuda.get_rng_state(device)
            result = []
            for wide in (False, True):
                got = torch.full_like(bits, 255 if wide else 0)
                with patch.object(packet_module, "_WIDE_PACKET", wide), patch.object(packet_module, "JOINED_ROWS", 1):
                    result.append(
                        packet_module._launch_cold_a(source, order, clean, w, offsets, threads, seed, offset, got)
                    )
                assert torch.equal(bits, got)
                if up:
                    assert torch.equal(clean.view(torch.int16), reference.view(torch.int16))
            assert torch.equal(result[0].view(torch.int16), result[1].view(torch.int16))
            assert torch.equal(before, torch.cuda.get_rng_state(device))


@gpu_test_main(exact_world_size=1, prefix="routed_up_projection")
def run(ctx):
    checks: dict[str, bool] = {}
    if torch.cuda.get_device_capability(ctx.device) == (9, 0):
        if torch.cuda.get_device_name(ctx.device) == "NVIDIA H100 80GB HBM3" and torch.cuda.device_count() == 1:
            record_check(checks, "paired_dropout", lambda: _check_paired_dropout(ctx.device))
        record_check(checks, "packed_mask_words", lambda: _check_expert_mask_words(ctx.device))
        record_check(checks, "input_adjoint_tiles", lambda: _check_input_tiles(ctx.device))
        record_check(checks, "dropout_merge_and_unpermute", lambda: _check_dropout_gradient(ctx.device))
        record_check(checks, "hopper_grouped_lora", lambda: _check_hopper_grouped_lora(ctx.device))
        record_check(
            checks, "checkpoint_projection_retention", lambda: _check_checkpoint_projection_retention(ctx.device)
        )
        record_check(checks, "compact_checkpoint_retention", lambda: _check_compact_checkpoint_retention(ctx.device))
        record_check(
            checks,
            "routed_up_b_adjoint_ragged_checkpoint_replay",
            lambda: _check_compact_checkpoint_retention(ctx.device, fused_b_adjoint=True),
        )
        if torch.cuda.get_device_name(ctx.device) == "NVIDIA H100 PCIe" and torch.__version__ == "2.11.0+cu130":
            record_check(
                checks,
                "routed_gather_native_dropout_and_b_adjoint",
                lambda: _check_compact_checkpoint_retention(ctx.device, fused_b_adjoint=True, gather_dropout=True),
            )
    return {"checks": checks}


if __name__ == "__main__":
    run()
