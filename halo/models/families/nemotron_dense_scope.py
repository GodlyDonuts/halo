"""Rank-local Lightning kernels for native eight-way expert parallel SFT."""

from halo.env import env_flag, env_non_negative_int
from halo.kernels.local_fp8 import prepare
from halo.kernels.mamba_scan_norm import EP8_DENSE, ep8_scan_shapes

# No EP1 buffers, routing, dynamic weight replacement or collective hooks.
REQUIRED = (
    "HALO_NEMOTRON_MAMBA_KERNELS",
    "HALO_NEMOTRON_MAMBA_EPILOGUE",
    "HALO_NEMOTRON_MAMBA_FUSED_DIAGONAL",
    "HALO_NEMOTRON_MAMBA_BF16_DIAGONAL",
    "HALO_NEMOTRON_MAMBA_BF16_STATE_PROJECTIONS",
    "HALO_NEMOTRON_MAMBA_SCAN_NORM",
    "HALO_NEMOTRON_MAMBA_EXTENDED_SCAN_NORM",
    "HALO_NEMOTRON_MAMBA_BF16_OFF_ADJOINT",
    "HALO_NEMOTRON_MAMBA_BF16_SUMMARY_ADJOINT",
    "HALO_NEMOTRON_MAMBA_DUAL_CARRY_PACK",
    "HALO_NEMOTRON_MAMBA_RANK32_LORA",
    "HALO_NEMOTRON_MAMBA_LORA_INPUT_ADJOINT",
)
INCOMPATIBLE = (
    "HALO_NEMOTRON_QAT_FP8",
    "HALO_NEMOTRON_QAT_STATIC_STEP",
    "HALO_NEMOTRON_QAT_DENSE_STORAGE",
    "HALO_NEMOTRON_QAT_DENSE_MASK",
    "HALO_NEMOTRON_QAT_SPLIT_CONV",
    "HALO_NEMOTRON_RESIDENT_MAMBA",
    "HALO_NEMOTRON_TMA_GROUPED_LORA",
    "HALO_NEMOTRON_QAT_TURN_DX",
    "HALO_NEMOTRON_QAT_SCAN_INPUTS",
    "HALO_NEMOTRON_QAT_COMPACT_SCAN",
    "HALO_NEMOTRON_QAT_PREFIX_SCAN",
)


def local_mixer(world):
    """The per-rank dense activation layout is unchanged for pure EP."""
    return world == 1 or (EP8_DENSE and world == 8)


def require_layout(parallel, args, world):
    if (
        (world, parallel.world_size, parallel.gpus_per_node, parallel.nvlink_domain_size) != (8, 8, 8, 8)
        or (parallel.ep_size, parallel.ep_group_size, parallel.data_parallel_size) != (8, 8, 8)
        or (parallel.tp_size, parallel.expert_tp_size, parallel.cp_size, parallel.pp_size) != (1, 1, 1, 1)
        or parallel.lowp.native
        or env_non_negative_int("HALO_NEMOTRON_QAT_HEAD", 0)
        or env_non_negative_int("HALO_NEMOTRON_FP8_MAMBA", 0)
        or args.do_eval
        or not args.gradient_checkpointing
        or not (args.gradient_checkpointing_kwargs or {}).get("use_reentrant", True)
        or (args.per_device_train_batch_size, args.max_length) not in ep8_scan_shapes()
    ):
        raise ValueError("Lightning local kernels require reentrant SFT on one eight-rank EP group with full rows.")
    for flag in REQUIRED:
        if not env_flag(flag):
            raise ValueError(f"Missing rank-local Mamba setting {flag}.")
    for flag in INCOMPATIBLE:
        if env_flag(flag):
            raise ValueError(f"EP1 setting {flag} cannot share the EP8 dense path.")


def require_experts(layers):
    if len(layers) != 23 or any(
        layer.ep_size != 8
        or layer.expert_tp_size != 1
        or layer.top_k != 6
        or not layer._use_grouped_mm
        or not layer._uses_relu_squared
        or layer.up_proj.shape != (16, 2688, 1856)
        or layer.down_proj.shape != (16, 1856, 2688)
        or layer.up_proj.requires_grad
        or layer.down_proj.requires_grad
        for layer in layers
    ):
        raise RuntimeError("Lightning EP8 requires 23 native routed layers, each with sixteen frozen local experts.")
    prepare(layers)


def lightning_retained_layers(types, rows):
    """Keep the same parameter and collective owners. Only skip decoder recomputation."""
    if (len(types), types.count("moe"), types.count("linear_attention"), types.count("full_attention")) != (52, 23, 23, 6):
        raise ValueError("Unexpected Lightning decoder layout.")
    if not 0 < rows <= 49152:
        raise ValueError("Expected full rows in the EP8 activation budget.")
    if rows <= 8192:
        return list(range(len(types)))
    # Keep the shared, relatively small attention states as the per-rank batch grows.
    dense = [i for i, kind in enumerate(types) if kind == "full_attention"]
    if rows <= 16384:
        dense.extend(i for i, kind in enumerate(types) if kind == "linear_attention")
    return sorted(dense) if rows <= 32768 else []
