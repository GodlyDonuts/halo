"""Run eight Halo SFT steps, retain a compact adapter, merge it and reload the native trunk."""

import argparse
import importlib.metadata
import json
import math
import os
import shutil
import signal
import subprocess
import sys
import tarfile
from datetime import UTC, datetime
from pathlib import Path

import torch
import yaml
from datasets import Dataset, DatasetDict
from safetensors.torch import load_file
from transformers import AutoTokenizer

from competition.recovery.training.inspect_checkpoint import inspect_checkpoint
from competition.recovery.training.prepare_bundle import BASE, MODEL, digest
from competition.recovery.training.tokenizer_contract import validate_tokenizer_rows
from competition.scientific.training.check_adapter import PROFILE, REVISION, TARGETS, inspect_adapter


def validate_config(config: dict) -> None:
    required = {
        "model_name_or_path": MODEL,
        "model_revision": REVISION,
        "use_peft": True,
        "merge_expert_lora_on_save": False,
        "lora_r": 8,
        "lora_alpha": 16,
        "lora_target_modules": list(TARGETS),
        "expert_parallel_size": 1,
        "use_grouped_gemm": True,
        "max_steps": 8,
        "max_length": 1024,
        "packing": False,
        "gradient_accumulation_steps": 1,
        "per_device_train_batch_size": 1,
        "save_steps": 8,
        "save_only_model": False,
        "moe_balancing": "bias_update",
        "push_to_hub": False,
    }
    for key, value in required.items():
        if type(config.get(key)) is not type(value) or config[key] != value:
            raise ValueError(f"The compact smoke requires {key}={value!r}")


def write_json(path: Path, value: dict) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")
    os.replace(temporary, path)


def artifact_manifest(path: Path) -> dict:
    return {
        str(file.relative_to(path)): {"bytes": file.stat().st_size, "sha256": digest(file)}
        for file in sorted(path.rglob("*"))
        if file.is_file()
    }


def run_bounded(command: list[str], seconds: int, log: Path, cwd: Path) -> None:
    with log.open("w") as handle:
        process = subprocess.Popen(command, cwd=cwd, stdout=handle, stderr=subprocess.STDOUT, start_new_session=True)
        try:
            code = process.wait(timeout=seconds)
            if code:
                raise RuntimeError(f"Phase exited {code}; inspect {log}")
        except BaseException:
            if process.poll() is None:
                os.killpg(process.pid, signal.SIGTERM)
                try:
                    process.wait(timeout=20)
                except subprocess.TimeoutExpired:
                    os.killpg(process.pid, signal.SIGKILL)
                    process.wait(timeout=5)
            raise


def deadline_expired(_signum, _frame) -> None:
    raise TimeoutError("Compact smoke reached its 3540-second end-to-end cap")


def interrupted(_signum, _frame) -> None:
    raise InterruptedError("Compact smoke received a termination signal")


def execute(payload: Path, output: Path, status: dict) -> None:
    root = Path(__file__).resolve().parents[3]
    manifest = json.loads((payload / "manifest.json").read_text())
    if (manifest["profile"], manifest["base_commit"], manifest["model"], manifest["model_revision"]) != (
        PROFILE,
        BASE,
        MODEL,
        REVISION,
    ):
        raise ValueError("Payload identity does not match the declared compact smoke")
    if output.is_relative_to(root) or output.is_relative_to(payload):
        raise ValueError("Write outputs outside source and payload trees")
    for section in ("source_sha256", "overlay_sha256"):
        for relative, expected in manifest[section].items():
            if digest(root / relative) != expected:
                raise ValueError(f"Pinned source changed: {relative}")
    if digest(payload / "fixture.jsonl") != manifest["fixture"]["sha256"]:
        raise ValueError("Smoke fixture changed")
    versions = {name: importlib.metadata.version(name) for name in ("torch", "transformers", "trl", "peft")}
    if versions != {"torch": "2.11.0+cu130", "transformers": "5.24.1", "trl": "1.14.2", "peft": "0.22.0"}:
        raise ValueError(f"The runtime is not the pinned Hopper training stack: {versions}")
    write_json(output / "versions.json", versions)
    hardware = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=name,memory.total,memory.used", "--format=csv,noheader,nounits"],
        text=True,
        timeout=15,
    )
    devices = [line.split(",") for line in hardware.splitlines() if line.strip()]
    if len(devices) != 1 or "H200" not in devices[0][0] or int(devices[0][2]) > 1024:
        raise ValueError("The compact smoke requires one otherwise idle H200")
    if shutil.disk_usage(output).free < 180 * 1024**3:
        raise ValueError("The model cache and merged export require 180 GiB free")
    available_kib = int(
        next(
            line.split()[1]
            for line in Path("/proc/meminfo").read_text().splitlines()
            if line.startswith("MemAvailable:")
        )
    )
    if available_kib < 120 * 1024**2:
        raise ValueError("The training and merge smoke requires 120 GiB available host RAM")
    (output / "hardware.csv").write_text(hardware)
    shutil.copyfile(payload / "manifest.json", output / "input_manifest.json")
    cache = output / "cache"
    cache.mkdir()
    for directory in (cache / "tmp", cache / "uv", cache / "xdg"):
        directory.mkdir(parents=True)
    os.environ.update(
        HF_HOME=str(cache),
        HF_HUB_CACHE=str(cache / "hub"),
        HF_XET_CACHE=str(cache / "xet"),
        HF_HUB_DISABLE_IMPLICIT_TOKEN="1",
        HF_DATASETS_CACHE=str(cache / "datasets"),
        TMPDIR=str(cache / "tmp"),
        UV_CACHE_DIR=str(cache / "uv"),
        XDG_CACHE_HOME=str(cache / "xdg"),
        PYTHONPATH=str(root),
        CUDA_VISIBLE_DEVICES="0",
    )
    for key in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "WANDB_API_KEY"):
        os.environ.pop(key, None)
    here = Path(__file__).resolve().parent
    config = yaml.safe_load((here / "compact_smoke.yaml").read_text())
    validate_config(config)
    rows = [json.loads(line) for line in (payload / "fixture.jsonl").read_text().splitlines()]
    tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=REVISION, trust_remote_code=False)
    contract = validate_tokenizer_rows(rows, tokenizer, config["max_length"], config["assistant_message_template"])
    write_json(output / "tokenizer_contract.json", contract)
    DatasetDict({"train": Dataset.from_list([{"prompt": row["prompt"]} for row in rows])}).save_to_disk(
        str(output / "dataset")
    )
    config.update(dataset=str(output / "dataset"), output_dir=str(output / "checkpoints"))
    (output / "resolved.yaml").write_text(yaml.safe_dump(config, sort_keys=False))
    command = [sys.executable, "scripts/training/sft.py", str(output / "resolved.yaml")]
    write_json(output / "training_command.json", {"command": command, "timeout_seconds": 2100})
    run_bounded(command, 2100, output / "training.log", root)
    status["completed_phases"].append("eight_step_halo_sft")
    checkpoint = output / "checkpoints/checkpoint-8"
    trainer_state = json.loads((checkpoint / "trainer_state.json").read_text())
    if trainer_state["global_step"] != 8 or trainer_state["max_steps"] != 8:
        raise ValueError("The final eight-step checkpoint is incomplete")
    if not any((checkpoint / name).is_file() for name in ("optimizer.pt", "optimizer.bin")):
        raise ValueError("Ordinary one-process checkpoint did not retain optimizer state")
    if not (checkpoint / "scheduler.pt").is_file() or not list(checkpoint.glob("rng_state*.pth")):
        raise ValueError("Ordinary checkpoint did not retain scheduler and RNG state")
    history = trainer_state.get("log_history", [])
    gradients = [row["grad_norm"] for row in history if "grad_norm" in row]
    if (
        len(gradients) < 8
        or not all(math.isfinite(value) for value in gradients)
        or not any(value > 0 for value in gradients)
    ):
        raise ValueError("The eight updates lack finite, nonzero gradient evidence")
    model_config = json.loads((root / "tests/common/nemotron_h_lightning_config.json").read_text())
    report = inspect_adapter(checkpoint, model_config)
    weights = load_file(str(checkpoint / "adapter_model.safetensors"), device="cpu")
    if not all(torch.isfinite(value).all() for value in weights.values()):
        raise ValueError("The compact adapter contains nonfinite weights")
    if not any(torch.count_nonzero(value) for key, value in weights.items() if ".lora_B." in key):
        raise ValueError("No adapter B matrix moved from its zero initialization")
    del weights
    sidecar = torch.load(checkpoint / "router_balancing_biases.pt", map_location="cpu", weights_only=True)
    if len(sidecar) != 23 or any(
        value.dtype != torch.float32 or value.shape != (128,) or not torch.isfinite(value).all()
        for value in sidecar.values()
    ):
        raise ValueError("The compact checkpoint lacks all 23 finite FP32 router biases")
    report["nonzero_adapter_update"] = True
    report["complete_resume_files_present"] = True
    report["optimizer_resume_executed"] = False
    write_json(output / "adapter_inspection.json", report)
    write_json(output / "checkpoint_manifest.json", artifact_manifest(checkpoint))
    archive_path = output / "checkpoint-8.tar.xz"
    with tarfile.open(archive_path, "w:xz") as archive:
        archive.add(checkpoint, arcname="checkpoint-8")
    write_json(
        output / "checkpoint-8.tar.xz.json",
        {
            "bytes": archive_path.stat().st_size,
            "sha256": digest(archive_path),
            "contains_optimizer_state": True,
            "remote_byte_recovery": "not yet performed",
        },
    )
    status["completed_phases"].append("ordinary_adapter_and_full_resume_state_archived")
    merge = [
        sys.executable,
        "-m",
        "competition.scientific.training.merge_and_probe",
        "--adapter",
        str(checkpoint),
        "--output",
        str(output / "merged"),
        "--reference",
        str(output / "merged_reference.pt"),
    ]
    write_json(output / "merge_command.json", {"command": merge, "timeout_seconds": 600})
    run_bounded(merge, 600, output / "merge.log", root)
    write_json(output / "merged_inspection.json", inspect_checkpoint(output / "merged"))
    write_json(output / "merged_manifest.json", artifact_manifest(output / "merged"))
    status["completed_phases"].append("halo_in_memory_peft_merge")
    run_bounded(
        [
            sys.executable,
            "-m",
            "competition.scientific.training.reload_merged",
            "--checkpoint",
            str(output / "merged"),
            "--reference",
            str(output / "merged_reference.pt"),
            "--manifest",
            str(output / "merged_manifest.json"),
            "--output",
            str(output / "reload.json"),
        ],
        420,
        output / "reload.log",
        root,
    )
    status["completed_phases"].append("native_merged_reload")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--payload", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    status = {
        "started_utc": datetime.now(UTC).isoformat(),
        "status": "running",
        "completed_phases": [],
        "model_quality_claim": False,
    }
    write_json(output / "status.json", status)
    signal.signal(signal.SIGALRM, deadline_expired)
    signal.signal(signal.SIGTERM, interrupted)
    signal.alarm(3540)
    try:
        execute(args.payload.resolve(), output, status)
        status["status"] = "technical_smoke_complete"
    except BaseException as error:
        status.update(status="failed", error={"type": type(error).__name__, "message": str(error)})
        raise
    finally:
        signal.alarm(0)
        status["finished_utc"] = datetime.now(UTC).isoformat()
        write_json(output / "status.json", status)


if __name__ == "__main__":
    main()
