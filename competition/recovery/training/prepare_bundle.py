"""Create a clean pinned-source job payload; never copy .git or credentials."""

import argparse
import hashlib
import json
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
from pathlib import Path

if __package__:
    from .profiles import DEFAULT_PROFILE, PROFILES, get_profile
else:
    from profiles import DEFAULT_PROFILE, PROFILES, get_profile

BASE = "2e91de0e3aab1387d608845ecc3ec119c7924775"
MODEL = "nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16"


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_rows(path: Path) -> list[dict]:
    rows = []
    for number, line in enumerate(path.read_text().splitlines(), 1):
        if not line.strip():
            continue
        row = json.loads(line)
        messages = row.get("prompt")
        if not isinstance(messages, list) or [m.get("role") for m in messages] != ["system", "user", "assistant"]:
            raise ValueError(f"{path}:{number}: expected system/user/assistant prompt")
        if any(not isinstance(m.get("content"), str) or not m["content"].strip() for m in messages):
            raise ValueError(f"{path}:{number}: content must be nonempty text")
        action = json.loads(messages[-1]["content"])
        if (
            not isinstance(action, dict)
            or set(action) != {"tool", "arguments"}
            or not isinstance(action["tool"], str)
            or not action["tool"]
            or not isinstance(action["arguments"], dict)
        ):
            raise ValueError(f"{path}:{number}: expected canonical JSON action")
        rows.append(row)
    if not rows:
        raise ValueError(f"Empty split: {path}")
    return rows


def prompt_hash(row: dict) -> str:
    encoded = json.dumps(row["prompt"][:-1], sort_keys=True, ensure_ascii=False).encode()
    return hashlib.sha256(encoded).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--profile", choices=tuple(PROFILES), default=DEFAULT_PROFILE)
    parser.add_argument(
        "--model-revision", default="auto", help="Immutable HF commit, or resolve current sha with huggingface_hub"
    )
    args = parser.parse_args()
    profile = get_profile(args.profile)
    here = Path(__file__).resolve().parent
    root = here.parents[2]
    revision = args.model_revision
    if revision == "auto":
        from huggingface_hub import HfApi  # noqa: PLC0415 - Offline preparation with an explicit sha needs no SDK.

        revision = HfApi().model_info(MODEL).sha
    if not isinstance(revision, str) or not re.fullmatch("[0-9a-f]{40}", revision):
        raise ValueError("--model-revision must resolve to a full HF commit sha")
    splits = {name: load_rows(args.data_dir / f"{name}.jsonl") for name in ("train", "validation")}
    overlap = {prompt_hash(r) for r in splits["train"]} & {prompt_hash(r) for r in splits["validation"]}
    if overlap:
        raise ValueError(f"{len(overlap)} exact prompt/action overlaps across splits")
    output = args.out.resolve()
    if output.exists():
        raise ValueError(f"Refusing to replace existing bundle: {output}")
    if output.is_relative_to(root):
        raise ValueError("Put the bundle outside the checkout")
    output.mkdir(parents=True)
    source = output / "source"
    source.mkdir()
    with tempfile.TemporaryFile() as archive:
        subprocess.run(["git", "-C", str(root), "archive", BASE], stdout=archive, check=True)
        archive.seek(0)
        with tarfile.open(fileobj=archive) as stream:
            stream.extractall(source, filter="data")
    overlay = source / "competition/recovery/training"
    overlay.mkdir(parents=True)
    files = {}
    for path in sorted(here.iterdir()):
        if path.is_file() and path.suffix in {".py", ".yaml", ".json"}:
            shutil.copy2(path, overlay / path.name)
            files[path.name] = digest(path)
    data = output / "data"
    data.mkdir()
    data_info = {}
    for name, rows in splits.items():
        path = args.data_dir / f"{name}.jsonl"
        shutil.copy2(path, data / path.name)
        data_info[name] = {"file": path.name, "rows": len(rows), "sha256": digest(path)}
    generation = args.data_dir / "generation.json"
    if generation.is_file():
        shutil.copy2(generation, data / generation.name)
    manifest = {
        "base_commit": BASE,
        "model": MODEL,
        "model_revision": revision,
        "training_profile": profile.name,
        "training_gpu_count": profile.gpu_count,
        "data": data_info,
        "training_overlay_sha256": files,
        "thinking": {"enable_thinking": False},
        "status": "prepared; no GPU job launched",
    }
    (output / "bundle.json").write_text(json.dumps(manifest, indent=2) + "\n")
    sys.stdout.write(
        json.dumps(
            {
                "bundle": str(output),
                "model_revision": revision,
                "training_profile": profile.name,
                "training_gpu_count": profile.gpu_count,
                "rows": {k: len(v) for k, v in splits.items()},
                "gpu_job_launched": False,
            },
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
