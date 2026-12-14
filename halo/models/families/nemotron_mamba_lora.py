"""Load and attach Lightning's eager BF16 Mamba LoRA residual."""

import logging
from functools import cache

import torch
from peft.tuners.lora.layer import Linear
from torch import nn
from transformers.models.nemotron_h.modeling_nemotron_h import (
    NemotronHAttention,
    NemotronHMamba2Mixer,
)

from halo.env import env_flag
from halo.kernels.lowp.mamba_fp8 import (
    ATTENTION_QO,
    DENSE_DTYPE,
    FP8_MAMBA,
    enabled_attention_product,
    enabled_mamba_product,
    install_frozen_product,
)
from halo.kernels.mamba_adapter_mask import COLD_MAMBA, cold_adapter
from halo.kernels.mamba_lora_residual import (
    ATTENTION_MASK,
    MAMBA_LORA_RANK,
    MAMBA_LORA_SCALE,
    AttentionLoraInputAdjoint,
    AttentionLoraResidual,
    MambaLoraInputAdjoint,
    MambaLoraResidual,
    is_mamba_lora_input_adjoint_warm,
    is_mamba_lora_residual_warm,
    warm_mamba_lora_input_adjoint,
    warm_mamba_lora_residual,
)
from halo.models.peft_adapters import LoraLinearForwardVariant
from halo.runtime.ranks import get_global_world_size, is_global_main_process

logger = logging.getLogger(__name__)

_RANK32_LORA_ENV = "HALO_NEMOTRON_MAMBA_RANK32_LORA"
_INPUT_ADJOINT_ENV = "HALO_NEMOTRON_MAMBA_LORA_INPUT_ADJOINT"
_MAX_ROWS = 32768
_ATTENTION = (("q_proj", 2688, 4096), ("k_proj", 2688, 256), ("v_proj", 2688, 256), ("o_proj", 4096, 2688))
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


def _unobserved(*modules):
    """Only elide calls when the module and global observer registries are empty."""
    hooks = nn.modules.module
    return not (
        hooks._global_forward_hooks
        or hooks._global_forward_pre_hooks
        or hooks._global_backward_hooks
        or hooks._global_backward_pre_hooks
        or any(m._forward_hooks or m._forward_pre_hooks or m._backward_hooks or m._backward_pre_hooks for m in modules)
    )


class _RankVariant(LoraLinearForwardVariant):
    """Fuse the BF16 residual and optionally join its two input cotangents."""

    @staticmethod
    def forward(layer, *, active_adapter, x, result, **kwargs):
        attention = ATTENTION_MASK and type(layer.lora_variant[active_adapter]) is _AttentionVariant
        a = layer.lora_A[active_adapter]
        b = layer.lora_B[active_adapter]
        scale = layer.scaling[active_adapter]
        dropout = layer.lora_dropout[active_adapter]
        if attention and not _unobserved(a, b, dropout):
            # A hook on a no-grad checkpoint pass must see ordinary PEFT dropout.
            # Only the differentiable replay needs the explicit frozen input edge.
            if torch.is_grad_enabled() and enabled_attention_product(layer.get_base_layer().weight.shape):
                raise RuntimeError("Frozen Q/O adjoints cannot bypass adapter hooks.")
            return result + b(a(dropout(x))) * scale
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
                and base.weight.dtype
                == (torch.bfloat16 if attention and not enabled_attention_product(base.weight.shape) else DENSE_DTYPE)
                and base.weight.device == device
                and base.weight.is_contiguous()
                and base.weight.data_ptr() % 16 == 0
                and all(_is_dense_bf16(tensor, device) for tensor in (x, a.weight))
            ):
                operation = AttentionLoraInputAdjoint if attention else MambaLoraInputAdjoint
                frozen, hidden = operation.apply(
                    result.detach().flatten(0, -2), x.flatten(0, -2), base.weight, a.weight
                )
            else:
                if torch.is_grad_enabled() and (attention or enabled_mamba_product(base.weight.shape)):
                    raise RuntimeError("Missing frozen Mamba E4M3 adjoint owner.")
                if COLD_MAMBA:
                    if not (
                        type(dropout) is nn.Dropout
                        and dropout.p == 0.05
                        and dropout.training
                        and not dropout.inplace
                        and a.bias is None
                        and FP8_MAMBA == 3
                    ):
                        raise ValueError(
                            "Cold Lightning adapters require ordinary 5% dropout and both frozen products."
                        )
                    variant = layer.lora_variant[active_adapter]
                    layout = (x.device, tuple(x.shape), x.stride(), id(dropout), id(a))
                    if getattr(variant, "validated_layout", None) != layout:
                        hidden = cold_adapter(x, a.weight, reference=lambda: a(dropout(x)))
                        variant.validated_layout = layout
                    elif _unobserved(a, dropout):
                        hidden = cold_adapter(x, a.weight)
                    else:
                        hidden = a(dropout(x))
                else:
                    hidden = a(dropout(x))
                if (
                    hidden.shape != (*x.shape[:-1], MAMBA_LORA_RANK)
                    or not _is_dense_bf16(hidden, device)
                    or hidden.data_ptr() % 16
                ):
                    return result + b(hidden) * scale
                frozen, hidden = result.flatten(0, -2), hidden.flatten(0, -2)
            residual = AttentionLoraResidual if attention else MambaLoraResidual
            fused = residual.apply(frozen, hidden, b.weight)
            return fused.reshape_as(result)
        if FP8_MAMBA:
            raise RuntimeError("Unexpected E4M3 projection outside the Lightning training path.")
        return result + b(a(dropout(x))) * scale


class _AttentionVariant(_RankVariant):
    """Reuse rank-32 kernels while preserving four separate native RNG reservations."""


def warm_nemotron_mamba_lora(model: nn.Module) -> None:
    """Warm the plain Hopper base projection geometries before PEFT wraps them."""
    if not env_flag(_RANK32_LORA_ENV) or get_global_world_size() != 1:
        return
    for mixer in model.modules():
        if ATTENTION_MASK and isinstance(mixer, NemotronHAttention):
            for role, width, columns in _ATTENTION:
                device = getattr(mixer, role).weight.device
                if not _is_hopper(device):
                    raise RuntimeError("Lightning attention adjoints require Hopper.")
                warm_mamba_lora_residual(device, columns)
                warm_mamba_lora_input_adjoint(device, width)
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


def _install_projection(projection: nn.Module, width: int, columns: int, *, attention=False) -> bool:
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
    projection.lora_variant[adapter] = _AttentionVariant() if attention else _RankVariant()
    return True


def install_nemotron_mamba_lora(model: nn.Module, *, lowp=None, rows=None) -> None:
    """Attach the already warmed variant to eligible SFT adapters after Halo's BF16 cast."""
    if not env_flag(_RANK32_LORA_ENV) or get_global_world_size() != 1:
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
    attention_count = 0
    attention_banks = 0
    for mixer in model.modules():
        if ATTENTION_MASK and isinstance(mixer, NemotronHAttention):
            for role, width, columns in _ATTENTION:
                projection = getattr(mixer, role)
                attention_count += _install_projection(projection, width, columns, attention=True)
                if enabled_attention_product((columns, width)):
                    install_frozen_product(projection.base_layer, rows, warm=attention_banks < 2, attention=True)
                    attention_banks += 1
        if isinstance(mixer, NemotronHMamba2Mixer):
            for role, width, columns in _PROJECTIONS:
                projection = getattr(mixer, role)
                attached += _install_projection(projection, width, columns)
                if enabled_mamba_product((columns, width)):
                    install_frozen_product(projection.base_layer, rows, warm=role not in installed)
                    installed[role] = installed.get(role, 0) + 1
    if ATTENTION_QO:
        if attention_banks != 12:
            raise RuntimeError("Expected all six Lightning Q and O products.")
        logger.info("Lightning warmed twelve frozen Q/O contracts at %d tokens.", rows)
    if ATTENTION_MASK and (attention_count != 24 or FP8_MAMBA != 3):
        raise RuntimeError("Expected six complete Lightning attention modules and both native QAT Mamba products.")
    if FP8_MAMBA:
        if attached != 46 or len(installed) != FP8_MAMBA.bit_count() or set(installed.values()) != {23}:
            raise RuntimeError("Frozen native Mamba QAT requires all 23 rank-32 Lightning mixers.")
        logger.info("Lightning warmed %d frozen E4M3 Mamba products at %d tokens.", sum(installed.values()), rows)
    if attached and is_global_main_process():
        logger.info(
            "Enabled the BF16 rank-32 residual on %d Lightning Mamba LoRA projections",
            attached,
        )
