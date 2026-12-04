"""Check complete rank-eight attention/Mamba coverage before merging an ordinary adapter."""

import json
import math
import re
import struct
from pathlib import Path

from competition.recovery.training.prepare_bundle import MODEL

REVISION = "a9904d24bcc1d289a1950fa9d2b978c47cf903b9"
TARGETS = ("q_proj", "k_proj", "v_proj", "o_proj", "in_proj", "out_proj")
PROFILE = "compact-attention-mamba-r8-smoke"


def expected_shapes(config: dict) -> dict[tuple[int, str, str], list[int]]:
    """Derive every LoRA matrix shape from the pinned full-depth Lightning configuration."""
    layers = config["layers_block_type"]
    if len(layers) != 52 or {kind: layers.count(kind) for kind in set(layers)} != {
        "mamba": 23,
        "moe": 23,
        "attention": 6,
    }:
        raise ValueError("The compact profile requires the complete 52-layer Lightning trunk")
    hidden = config["hidden_size"]
    inner = config["mamba_num_heads"] * config["mamba_head_dim"]
    projections = {
        "attention": {
            "q_proj": (hidden, config["num_attention_heads"] * config["head_dim"]),
            "k_proj": (hidden, config["num_key_value_heads"] * config["head_dim"]),
            "v_proj": (hidden, config["num_key_value_heads"] * config["head_dim"]),
            "o_proj": (config["num_attention_heads"] * config["head_dim"], hidden),
        },
        "mamba": {
            "in_proj": (
                hidden,
                2 * inner + 2 * config["n_groups"] * config["ssm_state_size"] + config["mamba_num_heads"],
            ),
            "out_proj": (inner, hidden),
        },
    }
    shapes = {}
    for layer, kind in enumerate(layers):
        for target, (width_in, width_out) in projections.get(kind, {}).items():
            shapes[layer, target, "A"] = [8, width_in]
            shapes[layer, target, "B"] = [width_out, 8]
    return shapes


def inspect_adapter(path: Path, model_config: dict) -> dict:
    config = json.loads((path / "adapter_config.json").read_text())
    if (
        config.get("base_model_name_or_path") != MODEL
        or config.get("revision") != REVISION
        or config.get("r") != 8
        or config.get("lora_alpha") != 16
        or set(config.get("target_modules", [])) != set(TARGETS)
        or config.get("modules_to_save")
        or config.get("use_dora")
        or config.get("use_rslora")
        or config.get("rank_pattern")
        or config.get("alpha_pattern")
    ):
        raise ValueError("Saved adapter differs from the compact profile or pinned base")
    if any(path.glob("model*.safetensors")) or (path / "resume_adapter").exists():
        raise ValueError("Expected an ordinary adapter, not a folded or partial model")
    weights = path / "adapter_model.safetensors"
    with weights.open("rb") as handle:
        prefix = handle.read(8)
        if len(prefix) != 8:
            raise ValueError("Truncated adapter header")
        length = struct.unpack("<Q", prefix)[0]
        if length > 1024 * 1024:
            raise ValueError("Oversized adapter header")
        header = json.loads(handle.read(length))
    expected = expected_shapes(model_config)
    observed = {}
    bytes_per_dtype = {"BF16": 2, "F32": 4}
    extents = []
    pattern = re.compile(
        r"(?:^|\.)(?:model|backbone)\.layers\.(\d+)\.mixer\.([a-z_]+)\.lora_([AB])(?:\.default)?\.weight$"
    )
    for key, entry in header.items():
        if key == "__metadata__":
            continue
        match = pattern.search(key)
        if not match:
            raise ValueError(f"Unexpected adapter tensor: {key}")
        identity = int(match[1]), match[2], match[3]
        if identity in observed or expected.get(identity) != entry["shape"]:
            raise ValueError(f"Missing, duplicate or wrong-shaped projection: {key}")
        if entry["dtype"] not in bytes_per_dtype:
            raise ValueError(f"Unexpected adapter dtype: {key}")
        start, end = entry["data_offsets"]
        size = math.prod(entry["shape"]) * bytes_per_dtype[entry["dtype"]]
        if start < 0 or end - start != size:
            raise ValueError(f"Invalid adapter tensor extent: {key}")
        extents.append((start, end))
        observed[identity] = entry["shape"]
    if observed != expected:
        raise ValueError("Adapter does not cover every declared attention and Mamba projection")
    cursor = 0
    for start, end in sorted(extents):
        if start != cursor:
            raise ValueError("Adapter tensor storage overlaps or has a gap")
        cursor = end
    if weights.stat().st_size != 8 + length + cursor:
        raise ValueError("Adapter tensor payload is truncated or has trailing bytes")
    for name in ("tokenizer_config.json", "router_balancing_biases.pt", "trainer_state.json"):
        if not (path / name).is_file():
            raise ValueError(f"Adapter checkpoint is missing {name}")
    return {
        "profile": PROFILE,
        "tensors": len(observed),
        "parameters": sum(math.prod(shape) for shape in observed.values()),
        "adapter_bytes": weights.stat().st_size,
        "coverage": "all declared attention/Mamba projections; no expert adapters",
    }
