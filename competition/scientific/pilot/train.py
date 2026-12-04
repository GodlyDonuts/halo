"""Run and verify a frozen scientific repair SFT recipe."""

import argparse
import hashlib
import importlib.metadata
import json
import math
import os
import signal
import sys
from datetime import UTC, datetime
from pathlib import Path

import torch
import yaml
from datasets import Dataset, DatasetDict, load_from_disk
from safetensors.torch import load_file
from transformers import AutoConfig, AutoTokenizer, GenerationConfig

from competition.recovery.training.prepare_bundle import MODEL, digest
from competition.recovery.training.tokenizer_contract import token_summary, validate_tokenizer_rows
from competition.scientific.pilot import expanded_data, rationale_data, tensor_contract_data, tensor_contract_rationale
from competition.scientific.pilot.train_data import build_rows, verify_rows
from competition.scientific.training.check_adapter import REVISION, inspect_adapter
from competition.scientific.training.run_smoke import artifact_manifest, run_bounded, validate_config, write_json
from halo.data.collators.factory import select_data_collator
from halo.data.pipeline.text_rows import build_chat_row_processor
from halo.data.turn_markers import resolve_eos_token_ids
from halo.kernels.logprobs import LABEL_IGNORE_INDEX

STEPS = 96
WARMUP_STEPS = 5
TRAIN_TIMEOUT_SECONDS = 25 * 60
DATA_SHA256 = "250ece20d6aa15dcd274877f4e59641128a4de1b164129bb96c9c61d3b28feb9"
EXPANDED_STEPS = 480
EXPANDED_WARMUP_STEPS = 24
TENSOR_STEPS = 544
TENSOR_WARMUP_STEPS = 27
EXPANDED_DATA_SHA256 = "4372c454f5631a5f048b9174784063e1a38e07b594ca1663388969df06acfac0"
EXPECTED_VERSIONS = {"torch": "2.11.0+cu130", "transformers": "5.24.1", "trl": "1.14.2", "peft": "0.22.0"}


def verify_loss_masks(rows: list[dict], tokenizer, config: dict) -> dict:
    """Check the normal Halo row processor and padded completion collator for each row."""
    model_config = AutoConfig.from_pretrained(MODEL, revision=REVISION, trust_remote_code=False, token=False)
    generation_config = GenerationConfig.from_pretrained(MODEL, revision=REVISION, token=False)
    tokenizer.pad_token = config["pad_token"]
    tokenizer.padding_side = "right"
    marker = config["assistant_message_template"]
    marker_ids = tokenizer.encode(marker, add_special_tokens=False)
    eos_token_ids = resolve_eos_token_ids(tokenizer, model_config, generation_config)
    processor = build_chat_row_processor(
        tokenizer,
        config["max_length"],
        config["conversation_field"],
        eos_token_ids=eos_token_ids,
    )
    collator = select_data_collator(
        tokenizer,
        train_on_completions_only=config["train_on_completions_only"],
        packing=config["packing"],
        assistant_message_template=marker,
        train_on_last_assistant_only=config["train_on_last_assistant_only"],
        model_config=model_config,
        generation_config=generation_config,
        per_device_train_batch_size=config["per_device_train_batch_size"],
        per_device_eval_batch_size=config["per_device_eval_batch_size"],
        emit_varlen_one_document=True,
    )
    counts = []
    for row in rows:
        encoded = dict(processor({"prompt": row["prompt"]}))
        batch = collator([encoded])
        tokens = batch["input_ids"][0].tolist()
        rendered = tokenizer.apply_chat_template(row["prompt"], tokenize=False)
        rendered_ids = tokenizer.encode(rendered, add_special_tokens=False)
        if tokens != rendered_ids:
            raise ValueError(f"Halo row processor changed the validated token sequence for {row['id']}")
        marker_start = next(i for i in range(len(tokens)) if tokens[i : i + len(marker_ids)] == marker_ids)
        end = tokens.index(tokenizer.eos_token_id, marker_start + len(marker_ids))
        expected = [LABEL_IGNORE_INDEX] * marker_start + tokens[marker_start : end + 1]
        expected.extend([LABEL_IGNORE_INDEX] * (len(tokens) - len(expected)))
        if batch["labels"][0].tolist() != expected:
            raise ValueError(
                f"Halo completion labels do not select exactly assistant marker through EOS for {row['id']}"
            )
        counts.append(end + 1 - marker_start)
    return {"rows": len(rows), "supervised_tokens": token_summary(counts), "exact_marker_through_eos": True}


def verify_checkpoint(checkpoint: Path, root: Path, steps: int) -> dict:
    state = json.loads((checkpoint / "trainer_state.json").read_text())
    if state["global_step"] != steps or state["max_steps"] != steps:
        raise ValueError("Final pilot checkpoint is incomplete")
    optimizer_files = [checkpoint / name for name in ("optimizer.pt", "optimizer.bin")]
    resume_files = [
        next((path for path in optimizer_files if path.is_file()), None),
        checkpoint / "scheduler.pt",
        *checkpoint.glob("rng_state*.pth"),
    ]
    if len(resume_files) < 3 or any(
        path is None or not path.is_file() or not path.stat().st_size for path in resume_files
    ):
        raise ValueError("Final checkpoint lacks nonempty optimizer, scheduler, or RNG state")
    training = [item for item in state.get("log_history", []) if "grad_norm" in item]
    gradients = [item["grad_norm"] for item in training]
    rates = [item["learning_rate"] for item in training]
    if (
        [item["step"] for item in training] != list(range(1, steps + 1))
        or not all(math.isfinite(value) and value >= 0 for value in gradients)
        or not any(value > 0 for value in gradients)
        or not all(math.isfinite(value) and value >= 0 for value in rates)
        or not any(value > 0 for value in rates)
    ):
        raise ValueError("Pilot lacks finite, nonzero gradient and learning-rate evidence")
    model_config = json.loads((root / "tests/common/nemotron_h_lightning_config.json").read_text())
    report = inspect_adapter(checkpoint, model_config)
    weights = load_file(str(checkpoint / "adapter_model.safetensors"), device="cpu")
    if not all(torch.isfinite(value).all() for value in weights.values()):
        raise ValueError("Adapter contains nonfinite weights")
    updated = sum(bool(torch.count_nonzero(value)) for key, value in weights.items() if ".lora_B." in key)
    if not updated:
        raise ValueError("No targeted adapter B matrix moved from its zero initialization")
    sidecar = torch.load(checkpoint / "router_balancing_biases.pt", map_location="cpu", weights_only=True)
    if len(sidecar) != 23 or any(
        value.dtype != torch.float32 or value.shape != (128,) or not torch.isfinite(value).all()
        for value in sidecar.values()
    ):
        raise ValueError("Checkpoint lacks all 23 finite FP32 router biases")
    return {
        **report,
        "trainer_steps": steps,
        "logged_nonzero_gradient_steps": sum(value > 0 for value in gradients),
        "logged_nonzero_learning_rate_steps": sum(value > 0 for value in rates),
        "updated_lora_b_matrices": updated,
        "complete_resume_files_present": True,
        "optimizer_resume_executed": False,
    }


def execute(
    output: Path, root: Path, status: dict, *, preflight_only: bool, profile: str, input_corpus: Path | None = None
) -> None:
    expanded = profile == "expanded"
    rationale = profile in {"rationale", "tensor-rationale"}
    tensor = profile in {"tensor", "tensor-rationale"}
    external = profile in {"sql", "massive"}
    corpus = input_corpus if input_corpus is not None else Path(__file__).parent
    recipe = {
        "compact": (STEPS, WARMUP_STEPS, DATA_SHA256),
        "expanded": (EXPANDED_STEPS, EXPANDED_WARMUP_STEPS, EXPANDED_DATA_SHA256),
        "rationale": (EXPANDED_STEPS, EXPANDED_WARMUP_STEPS, rationale_data.DATA_SHA256),
        "tensor": (TENSOR_STEPS, TENSOR_WARMUP_STEPS, tensor_contract_data.DATA_SHA256),
        "tensor-rationale": (TENSOR_STEPS, TENSOR_WARMUP_STEPS, tensor_contract_rationale.DATA_SHA256),
    }
    if external:
        quality = json.loads((corpus / f"{profile}_train_manifest.json").read_text())
        passes = 1 if profile == "massive" else 2
        steps = quality["rows"] * passes
        warmup_steps = round(steps * 0.05)
        expected_hash = quality["train_sha256"]
    else:
        steps, warmup_steps, expected_hash = recipe[profile]
    versions = {name: importlib.metadata.version(name) for name in EXPECTED_VERSIONS}
    if versions != EXPECTED_VERSIONS:
        raise ValueError(f"Runtime differs from the pinned Hopper training stack: {versions}")
    write_json(output / "versions.json", versions)
    torch.set_num_threads(1)
    if external:
        raw = (corpus / f"{profile}_train.jsonl").read_bytes()
        if hashlib.sha256(raw).hexdigest() != expected_hash:
            raise ValueError(f"{profile} JSONL differs from its frozen corpus")
        rows = [json.loads(line) for line in raw.splitlines()]
        if len(rows) != quality["rows"] or len({row["id"] for row in rows}) != len(rows):
            raise ValueError(f"{profile} dataset count or unique row identities differ")
    elif tensor:
        rows = tensor_contract_rationale.build_rows() if rationale else tensor_contract_data.build_rows()
    elif rationale:
        rows = rationale_data.build_rows()
    else:
        rows = build_rows() + (expanded_data.build_rows() if expanded else [])
    data = b"".join((json.dumps(row, sort_keys=True) + "\n").encode() for row in rows)
    data_sha = hashlib.sha256(data).hexdigest()
    if data_sha != expected_hash:
        raise ValueError(f"Frozen training data hash mismatch: {data_sha}")
    (output / "train.jsonl").write_bytes(data)
    if not external:
        quality = tensor_contract_data.verify_rows() if tensor else verify_rows()
    write_json(
        output / "data_validation.json",
        {
            **quality,
            "additional_families": expanded_data.verify_rows() if profile in {"expanded", "rationale"} else None,
            "rows": len(rows),
            "families": sorted({row["family"] for row in rows}),
            "preservation_rows": sum(row["kind"] == "preservation" for row in rows),
            "sha256": data_sha,
        },
    )
    source = root / "competition/scientific/training/compact_smoke.yaml"
    config = yaml.safe_load(source.read_text())
    validate_config(config)
    tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=REVISION, trust_remote_code=False, token=False)
    if rationale:
        annotated = tensor_contract_rationale if tensor else rationale_data
        token_report = annotated.validate_tokenizer(rows, tokenizer, max_length=config["max_length"])
    else:
        token_report = validate_tokenizer_rows(
            rows, tokenizer, config["max_length"], config["assistant_message_template"]
        )
    dataset = output / "dataset"
    examples = [{"prompt": row["prompt"]} for row in rows]
    if rationale:
        examples = [{"prompt": [{"reasoning_content": None, **message} for message in row["prompt"]]} for row in rows]
    DatasetDict({"train": Dataset.from_list(examples)}).save_to_disk(str(dataset))
    restored = load_from_disk(str(dataset))
    if not isinstance(restored, DatasetDict) or list(restored) != ["train"] or restored["train"].to_list() != examples:
        raise ValueError("Serialized training DatasetDict differs from the checked examples")
    loaded_rows = [
        {"id": row["id"], **example} for row, example in zip(rows, restored["train"].to_list(), strict=True)
    ]
    token_report["halo_loss_mask"] = verify_loss_masks(loaded_rows, tokenizer, config)
    write_json(output / "tokenizer_contract.json", token_report)
    write_json(
        output / "dataset_manifest.json",
        {"split": "train", "rows": len(examples), "roundtrip_exact": True, "files": artifact_manifest(dataset)},
    )
    config.update(
        dataset=str(dataset),
        output_dir=str(output / "checkpoints"),
        max_steps=steps,
        save_steps=steps,
        warmup_steps=warmup_steps,
    )
    resolved = output / "resolved.yaml"
    resolved.write_text(yaml.safe_dump(config, sort_keys=False))
    if preflight_only:
        return
    status["phase"] = "training"
    write_json(output / "status.json", status)
    command = [sys.executable, "scripts/training/sft.py", str(resolved)]
    write_json(output / "training_command.json", {"command": command, "timeout_seconds": TRAIN_TIMEOUT_SECONDS})
    run_bounded(command, TRAIN_TIMEOUT_SECONDS, output / "training.log", root)
    status["phase"] = "checkpoint_verification"
    checkpoint = output / f"checkpoints/checkpoint-{steps}"
    write_json(output / "adapter_inspection.json", verify_checkpoint(checkpoint, root, steps))
    write_json(output / "checkpoint_manifest.json", artifact_manifest(checkpoint))
    status["checkpoint"] = f"checkpoints/{checkpoint.name}"
    files = (
        "train.jsonl",
        "data_validation.json",
        "tokenizer_contract.json",
        "dataset_manifest.json",
        "resolved.yaml",
        "training.log",
    )
    write_json(
        output / "training_artifacts.json",
        {name: {"bytes": (output / name).stat().st_size, "sha256": digest(output / name)} for name in files},
    )


def interrupted(_signum, _frame) -> None:
    raise InterruptedError("Scientific repair training received a termination signal")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    profiles = parser.add_mutually_exclusive_group()
    profiles.add_argument("--expanded", dest="profile", action="store_const", const="expanded")
    profiles.add_argument("--rationale", dest="profile", action="store_const", const="rationale")
    profiles.add_argument("--tensor-contract", dest="profile", action="store_const", const="tensor")
    profiles.add_argument("--tensor-rationale", dest="profile", action="store_const", const="tensor-rationale")
    profiles.add_argument("--sql", dest="profile", action="store_const", const="sql")
    profiles.add_argument("--massive", dest="profile", action="store_const", const="massive")
    parser.set_defaults(profile="compact")
    parser.add_argument("--sql-corpus", type=Path, help="Directory containing the frozen SQL dataset and manifest")
    parser.add_argument(
        "--massive-corpus", type=Path, help="Directory containing the frozen MASSIVE dataset and manifest"
    )
    parser.add_argument("--preflight-only", action="store_true", help="Validate and serialize inputs without training")
    args = parser.parse_args()
    if args.sql_corpus is not None and args.profile != "sql":
        parser.error("--sql-corpus requires --sql")
    if args.massive_corpus is not None and args.profile != "massive":
        parser.error("--massive-corpus requires --massive")
    root = Path(__file__).resolve().parents[3]
    output = args.output.resolve()
    if not args.output.is_absolute() or output.is_relative_to(root):
        parser.error("--output must be an absolute directory outside the checkout")
    output.mkdir(parents=True, exist_ok=True)
    if any(output.iterdir()):
        parser.error("--output must be empty")
    os.environ["HF_HUB_DISABLE_IMPLICIT_TOKEN"] = "1"
    for secret in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "WANDB_API_KEY"):
        os.environ.pop(secret, None)
    status = {
        "status": "running",
        "phase": "preflight",
        "started_utc": datetime.now(UTC).isoformat(),
        "preflight_only": args.preflight_only,
        "profile": args.profile,
    }
    write_json(output / "status.json", status)
    signal.signal(signal.SIGTERM, interrupted)
    try:
        execute(
            output,
            root,
            status,
            preflight_only=args.preflight_only,
            profile=args.profile,
            input_corpus=args.sql_corpus or args.massive_corpus,
        )
        status.update(status="complete", phase="preflight_complete" if args.preflight_only else "complete")
    except BaseException as error:
        status.update(status="failed", error={"type": type(error).__name__, "message": str(error)})
        raise
    finally:
        status["finished_utc"] = datetime.now(UTC).isoformat()
        write_json(output / "status.json", status)


if __name__ == "__main__":
    main()
