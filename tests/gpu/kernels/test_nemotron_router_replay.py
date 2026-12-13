"""Compare native Lightning router replay with the frozen-logits checkpoint slot."""

from unittest.mock import patch

import pytest
import torch
import torch.nn as nn
from torch.utils.checkpoint import checkpoint

from halo.distributed.expert_parallel.families import nemotron_h
from halo.distributed.expert_parallel.families.nemotron_h import EPNemotronHMoELayer
from halo.kernels.nemotron_grouped_lora import NEMOTRON_LIGHTNING_UP_SHAPE, is_hopper_grouped_lora_device
from halo.kernels.routed_up_cache import NEMOTRON_LIGHTNING_CHECKPOINT_TOKENS
from halo.kernels.routed_up_projection import NEMOTRON_LIGHTNING_TOP_K
from halo.models.gradient_checkpointing import active_recompute_scope, scoped_checkpoint_func
from tests.common.harness import gpu_test_main, record_check


def _layer(device):
    experts, hidden, _ = NEMOTRON_LIGHTNING_UP_SHAPE
    layer = EPNemotronHMoELayer.__new__(EPNemotronHMoELayer)
    nn.Module.__init__(layer)
    layer.gate = nn.Module()
    gate = torch.randn(experts, hidden, device=device, dtype=torch.bfloat16) * 0.015625
    gate[1:4].copy_(gate[0].expand(3, -1))
    layer.gate.weight = nn.Parameter(gate, requires_grad=False)
    bias = torch.linspace(-0.15, 0.2, experts, device=device)
    bias[:4] = bias[0]
    layer.gate.register_buffer("e_score_correction_bias", bias)
    layer.num_experts = experts
    layer.top_k = NEMOTRON_LIGHTNING_TOP_K
    layer.n_group = 1
    layer.norm_topk_prob = True
    layer.routed_scaling_factor = 2.5
    layer.ep_size = layer.expert_tp_size = 1
    layer._forced_topk_indices = None
    layer._retain_router_logits = True
    return layer


def _exact_router(device):
    torch.manual_seed(941)
    torch.set_float32_matmul_precision("highest")
    layer = _layer(device)
    tokens, experts = NEMOTRON_LIGHTNING_CHECKPOINT_TOKENS, layer.num_experts
    x = torch.randn(tokens, layer.gate.weight.size(1), device=device, dtype=torch.bfloat16).requires_grad_()
    # Keep the router cotangent FP32, as the live weighted unpermute returns it.
    dy = torch.randn(tokens, layer.top_k, device=device, dtype=torch.float32)
    transient = torch.linspace(0.15, -0.25, experts, device=device)
    rng = torch.cuda.get_rng_state(device)
    checkpoint_scoped = scoped_checkpoint_func(checkpoint)

    def run(cached, bias):
        observations, scopes = [], []
        x.grad = None
        layer.balancing_biases = torch.zeros_like(transient)

        def route(flat):
            logits = layer._router_logits(flat)
            ids, weights = layer.route_tokens_to_experts(logits)
            observations.append((logits.detach(), ids, weights.detach()))
            scopes.append(active_recompute_scope())
            return weights

        with patch.object(nemotron_h, "_RETAIN_ROUTER_LOGITS", cached):
            weights = checkpoint_scoped(route, x, use_reentrant=True, preserve_rng_state=True)
            # Replay must use the live bias and selection math even when logits are cached.
            layer.balancing_biases = bias
            weights.backward(dy, retain_graph=True)
        assert len(observations) == 2 and scopes[0] is scopes[1] and not scopes[0]._slots
        assert layer.gate.weight.grad is None and torch.equal(torch.cuda.get_rng_state(device), rng)
        return observations, x.grad

    for bias in (torch.zeros_like(transient), transient):
        native, native_grad = run(False, bias)
        cached, cached_grad = run(True, bias)
        assert cached[0][0].data_ptr() == cached[1][0].data_ptr()
        assert cached[0][0].nbytes == 4 * 1024**2
        if bias is transient:
            assert not torch.equal(cached[0][1], cached[1][1])
        for native_phase, cached_phase in zip(native, cached, strict=True):
            for expected, observed in zip(native_phase, cached_phase, strict=True):
                assert torch.equal(expected.contiguous().view(torch.uint8), observed.contiguous().view(torch.uint8))
        assert torch.equal(native_grad.view(torch.int16), cached_grad.view(torch.int16))


def _lifetime_guards(device):
    layer = _layer(device)
    x = torch.zeros(
        NEMOTRON_LIGHTNING_CHECKPOINT_TOKENS,
        layer.gate.weight.size(1),
        device=device,
        dtype=torch.bfloat16,
        requires_grad=True,
    )
    checkpoint_scoped = scoped_checkpoint_func(checkpoint)
    with patch.object(nemotron_h, "_RETAIN_ROUTER_LOGITS", True):
        with pytest.raises(RuntimeError, match="requires reentrant checkpointing"):
            layer._router_logits(x)
        with pytest.raises(RuntimeError, match="reentrant 8K Lightning"):
            checkpoint_scoped(layer._router_logits, x, use_reentrant=False)
        layer.gate.weight.requires_grad_(True)
        with pytest.raises(RuntimeError, match="reentrant 8K Lightning"):
            checkpoint_scoped(layer._router_logits, x, use_reentrant=True)
        layer.gate.weight.requires_grad_(False)
        for replace in (False, True):
            logits = checkpoint_scoped(layer._router_logits, x, use_reentrant=True)
            with torch.no_grad():
                if replace:
                    layer.gate.weight = nn.Parameter(layer.gate.weight.clone(), requires_grad=False)
                else:
                    layer.gate.weight.add_(0)
            with pytest.raises(RuntimeError, match="router weight changed"):
                logits.sum().backward()
        with torch.no_grad():
            assert layer._router_logits(x).dtype == torch.float32


@gpu_test_main(exact_world_size=1, prefix="nemotron_router_replay")
def run(ctx):
    checks: dict[str, bool] = {}
    if is_hopper_grouped_lora_device(ctx.device):
        record_check(checks, "frozen_logits_routes_router_cotangent_and_rng", lambda: _exact_router(ctx.device))
        record_check(checks, "frozen_router_checkpoint_lifetime_guards", lambda: _lifetime_guards(ctx.device))
    return {"checks": checks}


if __name__ == "__main__":
    run()
