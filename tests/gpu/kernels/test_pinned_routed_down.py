"""Check the pinned-down ring with reentrant dropout and the weighted router adjoint."""

from unittest.mock import patch

import pytest
import torch
from torch.utils.checkpoint import checkpoint

from halo.kernels import nemotron_grouped_lora as grouped_lora
from halo.kernels import routed_down_activation, routed_down_replay
from halo.kernels.moe_permute import MoEWeightedUnpermute
from halo.kernels.nemotron_grouped_lora import (
    NEMOTRON_LIGHTNING_DOWN_SHAPE,
    is_hopper_grouped_lora_device,
    warm_nemotron_grouped_lora,
)
from halo.kernels.relu_squared import relu_squared
from halo.kernels.routed_down_activation import _activation_adjoint, pinned_down_activation_adjoint
from halo.kernels.routed_down_replay import (
    PINNED_ROUTED_DOWN_TOKENS,
    PinnedRoutedDownArena,
    pinned_routed_down_projection,
)
from halo.kernels.routed_output_gradient import (
    RoutedDownGradientEdges,
    _weighted_down_backward,
    _weighted_down_gradients,
    warm_weighted_down_gradient,
    weighted_routed_down_unpermute,
)
from halo.kernels.routed_up_projection import NEMOTRON_LIGHTNING_TOP_K, routed_down_projection
from tests.common.harness import gpu_test_main, record_check


def _bits_equal(actual, expected):
    assert torch.equal(actual.contiguous().view(torch.uint8), expected.contiguous().view(torch.uint8))


def _check_dual_gradients(device):
    torch.manual_seed(553)
    experts, _, hidden = NEMOTRON_LIGHTNING_DOWN_SHAPE
    tokens, top_k = PINNED_ROUTED_DOWN_TOKENS, NEMOTRON_LIGHTNING_TOP_K
    warm_weighted_down_gradient(device)
    signatures = _weighted_down_backward.device_caches[device.index][0]
    loaded = frozenset(signatures)
    assert len(loaded) == 1
    row = torch.arange(tokens, device=device)
    slot = torch.arange(top_k, device=device)
    options = {"device": device, "dtype": torch.bfloat16}
    expert = torch.empty(tokens * top_k, hidden, **options).normal_(std=0.2).requires_grad_()
    weight = (torch.rand(tokens * top_k, **options) / top_k).requires_grad_()
    for layout in (experts, 23):
        order = ((row[:, None] + 3 * slot[None, :]) % layout).flatten().argsort(stable=True)
        selected = order // top_k
        inverse = order.argsort().reshape(tokens, top_k).contiguous()
        # Keep the same BF16 values in a padded upstream view and exercise the runtime row stride.
        dy = torch.empty(tokens, hidden + 32, **options).normal_(std=0.125)[:, :hidden]
        fp32_weight = weight.detach().float().requires_grad_()
        native = MoEWeightedUnpermute.apply(expert, fp32_weight, selected, inverse)
        expected, expected_weights = torch.autograd.grad(native, (expert, fp32_weight), dy)
        actual, scaled, actual_weights = _weighted_down_gradients(dy, expert.detach(), weight.detach(), inverse)
        _bits_equal(actual, expected)
        _bits_equal(scaled, expected * 2.0)
        _bits_equal(actual_weights, expected_weights)
        _bits_equal(actual_weights.bfloat16(), expected_weights.bfloat16())
    assert frozenset(signatures) == loaded


def _check_activation_edge_values(device):
    bits = (0, 32768, 1, 32769, 127, 32895, 128, 32896, 16320, 49088, 32639, 65407, 32640, 65408, 32705, 65473)
    words = torch.tensor(bits, dtype=torch.int32, device=device).to(torch.int16).view(torch.bfloat16)
    keep = torch.tensor([0, 1], dtype=torch.bfloat16, device=device)
    base, adapter, raw, mask = (
        operand.contiguous() for operand in torch.meshgrid(words, words, words, keep, indexing="ij")
    )
    mask = mask.bool()
    with torch.autocast("cuda", enabled=False):
        raw = raw.requires_grad_()
        merged = base + torch.ops.aten.native_dropout_backward.default(adapter, mask, 1.0 / (1.0 - 0.05))
        (reference,) = torch.autograd.grad(relu_squared(raw), raw, merged)
    actual = pinned_down_activation_adjoint(base, adapter, mask, raw)
    assert torch.equal(actual.isnan(), reference.isnan())
    finite_or_infinite = ~reference.isnan()
    assert torch.equal(actual.view(torch.int16)[finite_or_infinite], reference.view(torch.int16)[finite_or_infinite])


def _grouped_signatures(device):
    kernels = (
        grouped_lora._grouped_lora_tile_ends,
        grouped_lora._grouped_lora_kernel,
        grouped_lora._weight_first_grouped_lora_kernel,
    )
    return tuple(frozenset(kernel.device_caches[device.index][0]) for kernel in kernels)


def _run(device, *, share_staging=False, layer_count=3, fuse_activation=False, tokens=PINNED_ROUTED_DOWN_TOKENS):
    torch.manual_seed(164)
    experts, width, hidden = NEMOTRON_LIGHTNING_DOWN_SHAPE
    top_k = NEMOTRON_LIGHTNING_TOP_K
    warm_nemotron_grouped_lora(device)
    grouped_signatures = _grouped_signatures(device)
    assert all(grouped_signatures)
    warm_weighted_down_gradient(device)

    arena = PinnedRoutedDownArena(
        device,
        layer_count,
        share_staging=share_staging,
        fuse_activation_adjoint=fuse_activation,
        sequence_tokens=tokens,
    )
    signatures = _activation_adjoint.device_caches[device.index][0] if fuse_activation else None
    if signatures is not None:
        warmed = frozenset(signatures)
        assert len(warmed) == 1
        _check_activation_edge_values(device)
    assert arena._cold[0].data_ptr() != arena._cold[1].data_ptr()
    assert (arena._cold is arena._replay) is share_staging
    assert all(view.shape == (tokens * top_k, hidden) for view in arena._cold)
    assert all(frame.is_pinned() and frame.nbytes == arena._cold[0].nbytes for frame in arena._host)
    row = torch.arange(tokens, device=device)
    slot = torch.arange(top_k, device=device)
    routes = (row[:, None] + 3 * slot[None, :]) % 23
    order = routes.flatten().argsort(stable=True)
    selected = order // top_k
    offsets = routes.flatten().bincount(minlength=experts).cumsum(0, dtype=torch.int32)
    inverse = order.argsort().reshape(tokens, top_k).contiguous()
    kw = {"device": device, "dtype": torch.bfloat16}
    base = torch.randint(-4, 5, (experts, width, hidden), device=device, dtype=torch.int8).to(torch.bfloat16)
    base.mul_(1.0 / 128)
    a = (torch.randn(experts, width, 32, **kw) * 0.002).requires_grad_()
    b = (torch.randn(experts, 32, hidden, **kw) * 0.002).requires_grad_()
    inputs = torch.randn(tokens, hidden, **kw).requires_grad_()
    weights = (torch.rand(tokens * top_k, **kw) / top_k).requires_grad_()
    dy = torch.randn_like(inputs) * 0.01
    rng = torch.cuda.get_rng_state(device)

    def path(pinned, *, dual=False, keep_graph=False):
        for leaf in (inputs, weights, a, b):
            leaf.grad = None
        torch.cuda.set_rng_state(rng, device)
        output = inputs
        for layer in range(layer_count):

            def block(x, gate, layer=layer):
                ordered = x.index_select(0, selected)[:, :width].contiguous()
                if fuse_activation and not pinned:
                    with torch.autocast("cuda", enabled=False):
                        ordered = relu_squared(ordered)
                replay = torch.is_grad_enabled()
                delay_consumer = pinned and share_staging and not replay and layer + 2 >= layer_count
                if pinned:
                    if delay_consumer:
                        with torch.cuda.stream(arena._d2h):
                            torch.cuda._sleep(20_000_000)
                    projected = pinned_routed_down_projection(
                        ordered, base, a, b, offsets, selected, arena, layer, replay=replay, dual_gradient=dual
                    )
                else:
                    projected = routed_down_projection(ordered, base, a, b, offsets, 0.05, 2.0, dual_gradient=dual)
                if delay_consumer:
                    # The H2D stream must wait while the final cold router reads the reused slot.
                    torch.cuda._sleep(20_000_000)
                    if layer == layer_count - 1:
                        with pytest.raises(RuntimeError, match="unprefetched or out-of-order"):
                            arena.take(layer, offsets, selected)
                if dual:
                    assert isinstance(projected, RoutedDownGradientEdges)
                    assert projected.value.data_ptr() == projected.scale_edge.data_ptr()
                    mixed = weighted_routed_down_unpermute(projected, gate, selected, inverse)
                else:
                    mixed = MoEWeightedUnpermute.apply(projected, gate, selected, inverse)
                if pinned and not replay:
                    arena.cold_consumer_finished(layer)
                return mixed

            with torch.autocast("cuda", dtype=torch.bfloat16):
                output = checkpoint(block, output, weights, use_reentrant=True)
        output.backward(dy, retain_graph=keep_graph)
        return output, (output.detach(), inputs.grad, weights.grad, a.grad, b.grad, torch.cuda.get_rng_state(device))

    with pytest.raises(RuntimeError, match="in-order cold microbatch"):
        arena.cold_buffer(1)
    with pytest.raises(RuntimeError, match="unprefetched or out-of-order"):
        arena.take(layer_count - 1, offsets, selected)
    with pytest.raises(RuntimeError, match="stale or unconsumed"):
        arena.release_after_router_adjoint(layer_count - 1, 0)
    with pytest.raises(RuntimeError, match="reentrant Lightning"):
        pinned_routed_down_projection(inputs[:1], base, a, b, offsets, selected, arena, 0, replay=False)
    _, expected = path(False)
    weighted = tokens == PINNED_ROUTED_DOWN_TOKENS
    if weighted:
        _, dual_result = path(False, dual=True)
        for got, reference in zip(dual_result, expected, strict=True):
            _bits_equal(got, reference)
    else:
        with pytest.raises(RuntimeError, match="dual gradients require 8,192"):
            pinned_routed_down_projection(
                inputs[:1], base, a, b, offsets, selected, arena, 0, replay=False, dual_gradient=True
            )
    retained = []
    for microbatch, dual in enumerate((False, weighted, weighted), start=1):
        graph, actual = path(True, dual=dual, keep_graph=share_staging)
        if share_staging:
            retained.append((graph, actual))
        assert arena.microbatch == microbatch
        for got, reference in zip(actual, expected, strict=True):
            # Router weights need the saved expert output. Equality catches early slot reuse.
            _bits_equal(got, reference)
        with pytest.raises(RuntimeError, match="stale or unconsumed"):
            arena.release_after_router_adjoint(0, microbatch - 1)
    for _, actual in retained:
        for got, reference in zip(actual, expected, strict=True):
            _bits_equal(got, reference)
    if retained:
        with pytest.raises(RuntimeError, match="unprefetched or out-of-order"):
            retained[0][0].backward(dy, retain_graph=True)
    torch.cuda.synchronize(device)
    assert _grouped_signatures(device) == grouped_signatures
    if signatures is not None:
        assert frozenset(signatures) == warmed


def _check_philox_dropout(device):
    with patch.object(routed_down_replay, "_FUSED_NATIVE_DROPOUT", True):
        _run(device, share_staging=True, layer_count=4, fuse_activation=True)


def _staging_memory(device, metrics, *, tokens=PINNED_ROUTED_DOWN_TOKENS):
    stats = {}
    for shared in (False, True):
        torch.cuda.synchronize(device)
        torch.cuda.empty_cache()
        before = torch.cuda.memory_allocated(device), torch.cuda.memory_reserved(device)
        arena = PinnedRoutedDownArena(device, 4, share_staging=shared, sequence_tokens=tokens)
        active = torch.cuda.memory_allocated(device) - before[0]
        reserved = torch.cuda.memory_reserved(device) - before[1]
        slots = arena._cold if shared else (*arena._cold, *arena._replay)
        assert active == sum(tensor.nbytes for tensor in slots)
        stats["shared" if shared else "separate"] = {"active_bytes": active, "reserved_bytes": reserved}
        del arena
    assert stats["shared"]["active_bytes"] * 2 == stats["separate"]["active_bytes"]
    assert stats["shared"]["reserved_bytes"] < stats["separate"]["reserved_bytes"]
    key = "staging_memory" if tokens == PINNED_ROUTED_DOWN_TOKENS else f"staging_memory_{tokens}"
    metrics[key] = stats


@torch.no_grad()
def _check_packed_w2(device):
    torch.manual_seed(617)
    mod = routed_down_activation
    with patch.object(mod, "PACKED_W2_ADJOINT", True):
        mod.warm_pinned_down_activation_adjoint(device, packed=True)
    loaded = frozenset(mod._adapter_input_activation.device_caches[device.index][0])
    assert len(loaded) == 1

    def rand(*shape):
        return torch.randn(*shape, device=device, dtype=torch.bfloat16)

    a = rand(128, 1856, 32)
    for rows, experts in ((98304, 128), (104448, 99), (110592, 32), (196608, 127)):
        # Irregular lengths, trailing empty groups and an expert crossing a 64-row tile.
        ends = (torch.arange(1, 129, device=device).clamp(max=experts) * rows // experts).int()
        ends[0] -= 1
        hidden = rand(rows, 32)
        raw = rand(rows, 1856)
        bits = torch.randint(0, 256, (rows, 232), dtype=torch.uint8, device=device)
        base = rand(rows, 1856)
        version = base._version
        state = torch.cuda.get_rng_state(device)
        adapter = torch.nn.functional.grouped_mm(hidden, a.transpose(-2, -1), offs=ends)
        want = pinned_down_activation_adjoint(base, adapter, bits, raw)
        actual = mod.packed_down_adjoint_(base, hidden, a, bits, raw, ends)
        assert actual is base and base._version == version + 1
        _bits_equal(actual, want)
        assert torch.equal(state, torch.cuda.get_rng_state(device))
        assert frozenset(mod._adapter_input_activation.device_caches[device.index][0]) == loaded
        del raw, bits, base, adapter, want, actual


@gpu_test_main(exact_world_size=1, prefix="pinned_routed_down")
def run(ctx):
    checks: dict[str, bool] = {}
    metrics = {}
    if is_hopper_grouped_lora_device(ctx.device):
        record_check(checks, "weighted_bf16_cotangents_and_fp32_router", lambda: _check_dual_gradients(ctx.device))
        record_check(checks, "router_adjoint_parity_and_microbatch_reuse", lambda: _run(ctx.device))
        record_check(
            checks,
            "shared_staging_with_delayed_consumers_and_retained_graph",
            lambda: _run(ctx.device, share_staging=True, layer_count=4),
        )
        record_check(checks, "shared_staging_device_allocation", lambda: _staging_memory(ctx.device, metrics))
        record_check(
            checks,
            "activation_adjoint_and_replay_parity",
            lambda: _run(ctx.device, share_staging=True, layer_count=4, fuse_activation=True),
        )
        if torch.cuda.get_device_name(ctx.device) == "NVIDIA H100 PCIe":
            record_check(checks, "native_philox_cold_and_checkpoint_replay", lambda: _check_philox_dropout(ctx.device))
            record_check(checks, "packed_w2_gradient_and_buffer_reuse", lambda: _check_packed_w2(ctx.device))
        for tokens in (4096, 16384):
            record_check(
                checks,
                f"pinned_{tokens}_exact_replay",
                lambda tokens=tokens: _run(ctx.device, share_staging=True, layer_count=4, tokens=tokens),
            )
            record_check(
                checks,
                f"pinned_{tokens}_staging_memory",
                lambda tokens=tokens: _staging_memory(ctx.device, metrics, tokens=tokens),
            )
    return {"checks": checks, "metrics": metrics}


if __name__ == "__main__":
    run()
