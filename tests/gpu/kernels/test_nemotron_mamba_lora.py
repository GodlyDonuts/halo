#!/usr/bin/env python
"""Lightning's warmed rank-32 residual preserves the native BF16 PEFT step and dropout stream."""

from os import environ
from unittest.mock import patch

import torch
from peft import LoraConfig, get_peft_model
from transformers import NemotronHConfig
from transformers.models.nemotron_h.modeling_nemotron_h import NemotronHForCausalLM

from halo.kernels import mamba_lora_residual
from halo.kernels.lowp import mamba_fp8
from halo.models.families.nemotron_h import apply_nemotron_h_patches
from halo.models.families.nemotron_mamba_lora import install_nemotron_mamba_lora
from halo.models.introspection.module_tree import backbone_with_layers, decoder_layers
from halo.models.kernel_warmups import warm_registered_kernels
from tests.common.harness import gpu_test_main, record_check
from tests.common.nemotron_h import nemotron_h_lightning_config

_ROLE_NAMES = ("in_proj", "out_proj")
_FLAG = "HALO_NEMOTRON_MAMBA_RANK32_LORA"
_INPUT_ADJOINT_FLAG = "HALO_NEMOTRON_MAMBA_LORA_INPUT_ADJOINT"
_ADAPTER = "default"
_TOKENS = 8192


def _inputs(layer, device, tokens, batch=1):
    hidden = torch.randn(
        (batch, tokens, layer.in_features),
        device=device,
        dtype=torch.bfloat16,
        requires_grad=True,
    )
    grad = torch.randn((batch, tokens, layer.out_features), device=device, dtype=torch.bfloat16)
    return hidden, grad


def _forward_and_vjp(layer, hidden, dy):
    result = layer(hidden)
    params = hidden, layer.lora_A[_ADAPTER].weight, layer.lora_B[_ADAPTER].weight
    return result, *torch.autograd.grad(result, params, dy)


def _compare(layer, inputs, device, *, uses_kernel):
    start = torch.cuda.get_rng_state(device)
    with patch.dict(layer.lora_variant, clear=True):
        reference = _forward_and_vjp(layer, *inputs)
    reference_rng = torch.cuda.get_rng_state(device)
    torch.cuda.set_rng_state(start, device)
    with patch.object(
        mamba_lora_residual.MambaLoraResidual,
        "apply",
        wraps=mamba_lora_residual.MambaLoraResidual.apply,
    ) as call:
        observed = _forward_and_vjp(layer, *inputs)
    assert call.call_count == uses_kernel
    assert torch.equal(torch.cuda.get_rng_state(device), reference_rng)
    for before, after in zip(reference, observed, strict=True):
        torch.testing.assert_close(after, before, rtol=0, atol=0)


def _check_cold_forward(layer, inputs, device):
    start = torch.cuda.get_rng_state(device)
    hidden, _ = inputs
    with torch.no_grad():
        with patch.dict(layer.lora_variant, clear=True):
            reference = layer(hidden)
        reference_rng = torch.cuda.get_rng_state(device)
        torch.cuda.set_rng_state(start, device)
        with patch.object(
            mamba_lora_residual.MambaLoraResidual,
            "apply",
            wraps=mamba_lora_residual.MambaLoraResidual.apply,
        ) as call:
            observed = layer(hidden)
    assert call.call_count == 1
    assert torch.equal(torch.cuda.get_rng_state(device), reference_rng)
    torch.testing.assert_close(observed, reference, rtol=0, atol=0)


def test_mamba_lora_residual(device):
    config = NemotronHConfig(
        **{
            **nemotron_h_lightning_config(),
            "layers_block_type": ["mamba"],
            "num_hidden_layers": 1,
            "vocab_size": 128,
        }
    )
    apply_nemotron_h_patches()
    base = NemotronHForCausalLM(config).to(device=device, dtype=torch.bfloat16)
    backbone = backbone_with_layers(base)
    assert backbone is not None
    layers = decoder_layers(backbone)
    assert layers is not None and len(layers) == 1
    mixer = layers[0].mixer
    with patch.dict(
        environ,
        {_FLAG: "1", _INPUT_ADJOINT_FLAG: "1", "HALO_NEMOTRON_MAMBA_KERNELS": "0"},
    ):
        rng = torch.cuda.get_rng_state(device)
        warm_registered_kernels(base)
        assert torch.equal(torch.cuda.get_rng_state(device), rng)
        wrapped = get_peft_model(
            base,
            LoraConfig(r=32, lora_alpha=64, lora_dropout=0.05, target_modules=list(_ROLE_NAMES)),
        )
        projections = [getattr(mixer, role).train() for role in _ROLE_NAMES]
        for layer in projections:
            layer.lora_A[_ADAPTER].to(dtype=torch.bfloat16)
            layer.lora_B[_ADAPTER].to(dtype=torch.bfloat16)
            with torch.no_grad():
                layer.lora_B[_ADAPTER].weight.normal_(std=0.013)
        ids = {name: id(param) for name, param in wrapped.named_parameters()}
        install_nemotron_mamba_lora(wrapped)
        assert ids == {name: id(param) for name, param in wrapped.named_parameters()}

    hopper = torch.cuda.get_device_capability(device) == (9, 0)
    if not hopper:
        assert all(not layer.lora_variant for layer in projections)
        return

    kernel = mamba_lora_residual._rank_residual
    cache = kernel.device_caches[device.index][0]
    warmed = set(cache)
    assert len(warmed) == len(projections)
    adjoint = mamba_lora_residual._rank_input_adjoint.device_caches[device.index][0]
    warm_adjoint = set(adjoint)
    assert len(warm_adjoint) == len(projections)
    for layer in projections:
        assert _ADAPTER in layer.lora_variant
        assert "forward" not in vars(layer)
        inputs = _inputs(layer, device, _TOKENS)
        with torch.autocast("cuda", enabled=False):
            _compare(layer, inputs, device, uses_kernel=True)
            _check_cold_forward(layer, inputs, device)
            with (
                patch.dict(environ, {_INPUT_ADJOINT_FLAG: "1"}),
                patch.object(
                    mamba_lora_residual.MambaLoraInputAdjoint,
                    "apply",
                    wraps=mamba_lora_residual.MambaLoraInputAdjoint.apply,
                ) as input_adjoint,
            ):
                _compare(layer, inputs, device, uses_kernel=True)
                assert input_adjoint.call_count == 1
                _check_cold_forward(layer, inputs, device)
                assert input_adjoint.call_count == 1
                shapes = (
                    (1, 1024),
                    (17, 1024),
                    (1, 2048),
                    (9, 2048),
                    (1, 4096),
                    (4, 4096),
                    (2, 8192),
                    (1, 16384),
                    (2, 16384),
                    (1, 32768),
                )
                for batch, length in shapes:
                    case = _inputs(layer, device, length, batch)
                    _compare(layer, case, device, uses_kernel=True)
                    _check_cold_forward(layer, case, device)
                assert input_adjoint.call_count == len(shapes) + 1
            _compare(layer, _inputs(layer, device, 129), device, uses_kernel=False)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            _compare(layer, inputs, device, uses_kernel=False)
    with patch.object(mamba_fp8, "FP8_MAMBA", 3), patch.dict(environ, {_INPUT_ADJOINT_FLAG: "1"}):
        for layer in projections:
            inputs = _inputs(layer, device, _TOKENS)
            state = torch.cuda.get_rng_state(device)
            with patch.object(mamba_fp8, "FP8_MAMBA", 0):
                control = _forward_and_vjp(layer, *inputs)
            advanced = torch.cuda.get_rng_state(device)
            torch.cuda.set_rng_state(state, device)
            mamba_fp8.install_frozen_product(layer.base_layer, _TOKENS, warm=True)
            trial = _forward_and_vjp(layer, *inputs)
            assert torch.equal(advanced, torch.cuda.get_rng_state(device))
            torch.cuda.set_rng_state(state, device)
            repeat = _forward_and_vjp(layer, *inputs)
            for x, y in zip(trial, repeat, strict=True):
                torch.testing.assert_close(x, y, rtol=0, atol=0)
            for x, y in zip(trial[2:], control[2:], strict=True):
                torch.testing.assert_close(x, y, rtol=0, atol=0)
            for x, y in zip(trial[:2], control[:2], strict=True):
                assert (x.float() - y.float()).norm() < 0.06 * y.float().norm()
    assert set(cache) == warmed
    assert set(adjoint) == warm_adjoint


@gpu_test_main(exact_world_size=1, prefix="nemotron_mamba_lora")
def run(ctx):
    checks: dict[str, bool] = {}
    record_check(checks, "mamba_lora_residual", lambda: test_mamba_lora_residual(ctx.device))
    return {"checks": checks}


if __name__ == "__main__":
    run()
