"""Load and attach Lightning's eager BF16 Mamba LoRA residual."""

import logging
from functools import cache

import torch
from peft.tuners.lora.layer import Linear
from torch import nn
from transformers.models.nemotron_h.modeling_nemotron_h import NemotronHMamba2Mixer

from halo.env import env_flag
from halo.kernels.lowp.mamba_fp8 import DENSE_DTYPE, FP8_MAMBA, enabled_mamba_product, install_frozen_product
from halo.kernels.mamba_lora_residual import (
    MAMBA_LORA_RANK,
    MAMBA_LORA_SCALE,
    MambaLoraInputAdjoint,
    MambaLoraResidual,
    is_mamba_lora_input_adjoint_warm,
    is_mamba_lora_residual_warm,
    warm_mamba_lora_input_adjoint,
    warm_mamba_lora_residual,
)
from halo.kernels.mamba_scan_norm import EP8_DENSE
from halo.models.families.nemotron_dense_scope import local_mixer
from halo.models.peft_adapters import LoraLinearForwardVariant
from halo.runtime.ranks import get_global_world_size, is_global_main_process

logger = logging.getLogger(__name__)

_RANK32_LORA_ENV = "HALO_NEMOTRON_MAMBA_RANK32_LORA"
_INPUT_ADJOINT_ENV = "HALO_NEMOTRON_MAMBA_LORA_INPUT_ADJOINT"
_MAX_ROWS = 49152 if EP8_DENSE else 32768
_PROJECTIONS = (("in_proj", 2688, 10304), ("out_proj", 4096, 2688))


@cache
def _is_hopper(device: torch.device) -> bool:
    return device.type == "cuda" and torch.cuda.get_device_capability(device) == (9, 0)


def _is_dense_bf16(tensor: torch.Tensor, device: torch.device) -> bool:
    return (
        type(tensor) in (torch.Tensor, nn.Parameter)
        and tensor.device == device
        and tensor.dtype == torch.bfloat16
        and tensor.is_contiguous()
    )


class _RankVariant(LoraLinearForwardVariant):
    """Fuse the BF16 residual and optionally join its two input cotangents."""

    @staticmethod
    def forward(layer, *, active_adapter, x, result, **kwargs):
        a = layer.lora_A[active_adapter]
        b = layer.lora_B[active_adapter]
        scale = layer.scaling[active_adapter]
        dropout = layer.lora_dropout[active_adapter]
        device = result.device
        columns = b.out_features
        if (
            not torch.compiler.is_compiling()
            and layer.training
            and not torch.is_autocast_enabled("cuda")
            and not torch.is_inference_mode_enabled()
            and len(layer.active_adapters) == 1
            and scale == MAMBA_LORA_SCALE
            and b.bias is None
            and all(value is None for value in kwargs.values())
            and x.ndim == 3
            and x.shape[-1] == a.in_features
            and x.shape[1] % 128 == 0
            and 0 < x.shape[0] * x.shape[1] <= _MAX_ROWS
            and x.dtype == torch.bfloat16
            and result.shape == (*x.shape[:-1], columns)
            and a.weight.shape == (MAMBA_LORA_RANK, a.in_features)
            and b.weight.shape == (columns, MAMBA_LORA_RANK)
            and is_mamba_lora_residual_warm(device, columns)
            and all(_is_dense_bf16(tensor, device) and tensor.data_ptr() % 16 == 0 for tensor in (result, b.weight))
        ):
            base = layer.get_base_layer()
            if (
                env_flag(_INPUT_ADJOINT_ENV)
                and torch.is_grad_enabled()
                and type(dropout) is nn.Dropout
                and dropout.training
                and dropout.p == 0.05
                and not dropout.inplace
                and type(base) is nn.Linear
                and base.bias is None
                and not base.weight.requires_grad
                and a.bias is None
                and is_mamba_lora_input_adjoint_warm(device, a.in_features)
                and type(base.weight) is nn.Parameter
                and base.weight.dtype == DENSE_DTYPE
                and base.weight.device == device
                and base.weight.is_contiguous()
                and base.weight.data_ptr() % 16 == 0
                and all(_is_dense_bf16(tensor, device) for tensor in (x, a.weight))
            ):
                frozen, hidden = MambaLoraInputAdjoint.apply(
                    result.flatten(0, -2), x.flatten(0, -2), base.weight, a.weight
                )
            else:
                if torch.is_grad_enabled() and (enabled_mamba_product(base.weight.shape) or EP8_DENSE):
                    raise RuntimeError("Missing frozen Mamba input adjoint owner.")
                hidden = a(dropout(x))
                if (
                    hidden.shape != (*x.shape[:-1], MAMBA_LORA_RANK)
                    or not _is_dense_bf16(hidden, device)
                    or hidden.data_ptr() % 16
                ):
                    if EP8_DENSE:
                        raise RuntimeError("Unsupported rank-local Lightning LoRA tensor layout.")
                    return result + b(hidden) * scale
                frozen, hidden = result.flatten(0, -2), hidden.flatten(0, -2)
            fused = MambaLoraResidual.apply(frozen, hidden, b.weight)
            return fused.reshape_as(result)
        if FP8_MAMBA or EP8_DENSE:
            raise RuntimeError("Unexpected projection outside the Lightning training path.")
        return result + b(a(dropout(x))) * scale


def warm_nemotron_mamba_lora(model: nn.Module) -> None:
    """Warm the plain Hopper base projection geometries before PEFT wraps them."""
    if not env_flag(_RANK32_LORA_ENV) or not local_mixer(get_global_world_size()):
        return
    for mixer in model.modules():
        if not isinstance(mixer, NemotronHMamba2Mixer):
            continue
        for role, width, columns in _PROJECTIONS:
            base = getattr(mixer, role)
            if (
                type(base) is nn.Linear
                and base.weight.shape == (columns, width)
                and _is_hopper(base.weight.device)
                and _is_dense_bf16(base.weight, base.weight.device)
            ):
                warm_mamba_lora_residual(base.weight.device, columns)
                if env_flag(_INPUT_ADJOINT_ENV):
                    warm_mamba_lora_input_adjoint(base.weight.device, width)


def _install_projection(projection: nn.Module, width: int, columns: int) -> bool:
    if type(projection) is not Linear or projection.merged or len(projection.active_adapters) != 1:
        return False
    (adapter,) = projection.active_adapters
    if (
        adapter not in projection.lora_A
        or adapter not in projection.lora_B
        or adapter in projection.lora_variant
        or projection.r.get(adapter) != MAMBA_LORA_RANK
        or projection.scaling.get(adapter) != MAMBA_LORA_SCALE
    ):
        return False
    base = projection.get_base_layer()
    a, b = projection.lora_A[adapter], projection.lora_B[adapter]
    if type(base) is not nn.Linear or type(a) is not nn.Linear or type(b) is not nn.Linear:
        return False
    device = base.weight.device
    if (
        not _is_hopper(device)
        or base.weight.requires_grad
        or any(part.bias is not None for part in (base, a, b))
        or not all(
            part.weight.shape == shape and _is_dense_bf16(part.weight, device)
            for part, shape in zip(
                (base, a, b),
                (
                    (columns, width),
                    (MAMBA_LORA_RANK, width),
                    (columns, MAMBA_LORA_RANK),
                ),
                strict=True,
            )
        )
    ):
        return False
    if not is_mamba_lora_residual_warm(device, columns):
        raise RuntimeError(
            "Lightning's rank-32 Mamba LoRA residual is cold. Set HALO_NEMOTRON_MAMBA_RANK32_LORA=1 before "
            "loading the model through Halo so finalize_loaded_model warms its projections."
        )
    projection.lora_variant[adapter] = _RankVariant()
    return True


def install_nemotron_mamba_lora(model: nn.Module, *, lowp=None, rows=None) -> None:
    """Attach the already warmed variant to eligible SFT adapters after Halo's BF16 cast."""
    if not env_flag(_RANK32_LORA_ENV) or not local_mixer(get_global_world_size()):
        return
    if FP8_MAMBA and (
        FP8_MAMBA not in (1, 2, 3)
        or not env_flag("HALO_NEMOTRON_QAT_FP8")
        or not env_flag(_INPUT_ADJOINT_ENV)
        or not env_flag("HALO_NEMOTRON_RESIDENT_MAMBA")
        or lowp is None
        or not lowp.native
        or lowp.precision != "fp8"
        or lowp.backward_precision != "fp8"
        or lowp.keep_first_blocks
        or lowp.keep_last_blocks
    ):
        raise ValueError("Frozen Mamba E4M3 products require full native Lightning QAT and rank-32 input adjoints.")
    installed = {}
    attached = 0
    for mixer in model.modules():
        if isinstance(mixer, NemotronHMamba2Mixer):
            for role, width, columns in _PROJECTIONS:
                projection = getattr(mixer, role)
                attached += _install_projection(projection, width, columns)
                if enabled_mamba_product((columns, width)):
                    install_frozen_product(projection.base_layer, rows, warm=role not in installed)
                    installed[role] = installed.get(role, 0) + 1
    if EP8_DENSE and get_global_world_size() == 8 and attached != 46:
        raise RuntimeError("Expected 46 rank-local Lightning Mamba LoRA projections.")
    if FP8_MAMBA:
        if attached != 46 or len(installed) != FP8_MAMBA.bit_count() or set(installed.values()) != {23}:
            raise RuntimeError("Frozen native Mamba QAT requires all 23 rank-32 Lightning mixers.")
        logger.info("Lightning warmed %d frozen E4M3 Mamba products at %d tokens.", sum(installed.values()), rows)
    if attached and is_global_main_process():
        logger.info(
            "Enabled the BF16 rank-32 residual on %d Lightning Mamba LoRA projections",
            attached,
        )
