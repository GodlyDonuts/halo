"""Inspect folded Lightning checkpoint headers; this does not prove numerical parity."""

import argparse
import json
import struct
import sys
from pathlib import Path


def inspect_checkpoint(path: Path) -> dict:
    config = json.loads((path / "config.json").read_text())
    if config.get("model_type") != "nemotron_h":
        raise ValueError("Expected native nemotron_h export")
    layers = config.get("layers_block_type")
    depth = len(layers) if isinstance(layers, list) else config.get("num_hidden_layers")
    if depth != 52:
        raise ValueError(f"Expected full-depth 52-layer Lightning; found {depth}")
    if isinstance(layers, list) and set(layers) & {"linear_attention", "full_attention"}:
        raise ValueError("Export has Transformers-only layer spellings, rejected by pinned SGLang")
    index = json.loads((path / "model.safetensors.index.json").read_text())
    if index.get("metadata", {}).get("format") == "ep_sharded":
        raise ValueError("Per-rank EP shards are not a servable gathered model")
    mapping = index["weight_map"]
    if any(".shard_" in key or "lora_" in key for key in mapping):
        raise ValueError("Export still contains shard or adapter tensors")
    if any(key.startswith("mtp.") or ".mtp." in key for key in mapping):
        raise ValueError("This trunk-only recipe should not export an MTP head")
    if "lm_head.weight" not in mapping:
        raise ValueError("Missing language-model head")
    routers = [key for key in mapping if key.endswith("e_score_correction_bias")]
    if len(routers) != 23:
        raise ValueError(f"Expected 23 Lightning router biases, found {len(routers)}")
    headers = {}
    total = 0
    for relative in sorted(set(mapping.values())):
        shard = (path / relative).resolve()
        if not shard.is_relative_to(path.resolve()) or not shard.is_file():
            raise ValueError(f"Missing/invalid weight shard: {relative}")
        total += shard.stat().st_size
        with shard.open("rb") as handle:
            length = struct.unpack("<Q", handle.read(8))[0]
            if length > 64 * 1024 * 1024:
                raise ValueError("Unexpectedly large safetensors header")
            headers[relative] = json.loads(handle.read(length))
        extent = max(
            (value["data_offsets"][1] for key, value in headers[relative].items() if key != "__metadata__"), default=0
        )
        if shard.stat().st_size < 8 + length + extent:
            raise ValueError(f"Truncated safetensors payload: {relative}")
    for key, relative in mapping.items():
        if key not in headers[relative]:
            raise ValueError(f"Index names a missing tensor: {key}")
    for key in routers:
        if headers[mapping[key]][key]["dtype"] != "F32":
            raise ValueError(f"Router bias lost fp32 precision: {key}")
    if not (path / "tokenizer_config.json").is_file():
        raise ValueError("Missing tokenizer configuration")
    return {
        "checkpoint": str(path),
        "tensor_count": len(mapping),
        "bytes": total,
        "router_biases_fp32": len(routers),
        "mtp_present": False,
        "header_inspection": "passed",
        "numerical_parity": "not established",
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    sys.stdout.write(json.dumps(inspect_checkpoint(parser.parse_args().checkpoint), indent=2) + "\n")
