"""Score a frozen zero-shot MMLU panel as a general-capability regression check."""

import argparse
import hashlib
import io
import json
import math
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path
from urllib.request import Request, urlopen

import pyarrow.parquet as parquet
import torch

DATASET = "cais/mmlu"
REVISION = "c30699e8356da336a370243923dbaf21066bb9fe"
SUBJECTS = (
    "abstract_algebra",
    "formal_logic",
    "high_school_geography",
    "high_school_mathematics",
    "high_school_us_history",
    "philosophy",
    "professional_accounting",
    "sociology",
)
QUESTIONS_PER_SUBJECT = 6
FINAL_QUESTIONS_PER_SUBJECT = 24
FINAL_PANEL_SHA256 = "ccbbe738420cac8b3f5fea2fa02f8dba963d96b9bff71b81b60473218741e9e3"
LABELS = ("A", "B", "C", "D")
SALT = "halo-numerics-mmlu-regression-v1"
SYSTEM = "Answer the multiple-choice question by returning exactly one letter: A, B, C, or D."
PANEL_SHA256 = "ce232a4d5e1ebb01f886f74c533115ad29d0e4138a0dcced46f9b79cdf9fa754"


def digest(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def json_bytes(value) -> bytes:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False).encode()


def read_subject(subject: str, *, start: int, count: int) -> tuple[list[dict], dict]:
    relative = f"{subject}/test-00000-of-00001.parquet"
    url = f"https://huggingface.co/datasets/{DATASET}/resolve/{REVISION}/{relative}"
    request = Request(url, headers={"User-Agent": "halo-mmlu-regression/1"})
    with urlopen(request, timeout=30) as response:
        raw = response.read(2 * 1024 * 1024 + 1)
    if not raw or len(raw) > 2 * 1024 * 1024:
        raise ValueError(f"Unexpected size for MMLU test parquet {relative}")
    dataset = parquet.read_table(io.BytesIO(raw), columns=["question", "subject", "choices", "answer"]).to_pylist()
    for index, row in enumerate(dataset):
        if (
            row["subject"] != subject
            or not isinstance(row["question"], str)
            or not row["question"].strip()
            or not isinstance(row["choices"], list)
            or len(row["choices"]) != len(LABELS)
            or not all(isinstance(choice, str) and choice.strip() for choice in row["choices"])
            or type(row["answer"]) is not int
            or not 0 <= row["answer"] < len(LABELS)
        ):
            raise ValueError(f"Unexpected MMLU row at {relative}:{index}")
    ordered = sorted(range(len(dataset)), key=lambda index: digest(f"{SALT}:{subject}:{index}".encode()))
    if len(ordered) < start + count:
        raise ValueError(f"Too few test rows in {relative}")
    selected = [
        {"id": f"{subject}:{index}", "parquet_row": index, **dataset[index]}
        for index in ordered[start : start + count]
    ]
    return selected, {"path": relative, "sha256": digest(raw), "bytes": len(raw), "test_rows": len(dataset)}


def load_panel(*, final: bool = False) -> tuple[list[dict], dict]:
    """Load the same subject shards and select by row identity without choosing on answers or outputs."""
    start = QUESTIONS_PER_SUBJECT if final else 0
    count = FINAL_QUESTIONS_PER_SUBJECT if final else QUESTIONS_PER_SUBJECT
    expected_sha = FINAL_PANEL_SHA256 if final else PANEL_SHA256
    load_subject = partial(read_subject, start=start, count=count)
    with ThreadPoolExecutor(max_workers=4) as workers:
        groups = list(workers.map(load_subject, SUBJECTS))
    rows = [row for selected, _ in groups for row in selected]
    panel_hash = digest(json_bytes(rows))
    if panel_hash != expected_sha:
        raise ValueError(f"Frozen MMLU panel SHA-256 mismatch: {panel_hash}")
    if len({row["id"] for row in rows}) != len(SUBJECTS) * count:
        raise ValueError("Missing or duplicate panel identities")
    manifest = {
        "dataset": DATASET,
        "revision": REVISION,
        "dataset_card": f"https://huggingface.co/datasets/{DATASET}/tree/{REVISION}",
        "license": "MIT",
        "attribution": "Hendrycks et al., Measuring Massive Multitask Language Understanding, ICLR 2021",
        "paper": "https://arxiv.org/abs/2009.03300",
        "split": "test",
        "selection": "ascending SHA-256 of salt:subject:zero-based parquet row",
        "selection_salt": SALT,
        "selection_start": start,
        "questions_per_subject": count,
        "selected_rows_sha256": panel_hash,
        "items": [{"id": row["id"], "sha256": digest(json_bytes(row))} for row in rows],
        "shards": [shard for _, shard in groups],
        "prompt": {
            "system": SYSTEM,
            "user_layout": "question, blank line, four lines formatted A. <choice> through D. <choice>",
            "enable_thinking": False,
            "add_generation_prompt": True,
            "metric": "argmax among the four exact single-token continuation logits",
        },
    }
    return rows, manifest


def prepare_prompt(row: dict, tokenizer) -> tuple[list[int], list[int]]:
    choices = "\n".join(f"{label}. {choice}" for label, choice in zip(LABELS, row["choices"], strict=True))
    return encode_choice_prompt(tokenizer, SYSTEM, row["question"] + "\n\n" + choices, row["id"])


def encode_choice_prompt(tokenizer, system: str, user: str, prompt_id: str) -> tuple[list[int], list[int]]:
    messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]
    prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    if not prompt.endswith("<|im_start|>assistant\n<think></think>"):
        raise ValueError(f"Unexpected nonthinking chat boundary for {prompt_id}")
    prefix = tokenizer.encode(prompt, add_special_tokens=False)
    answer_tokens = []
    for label in LABELS:
        full = tokenizer.encode(prompt + label, add_special_tokens=False)
        if len(full) != len(prefix) + 1 or full[:-1] != prefix:
            raise ValueError(f"Label {label} is not one context-preserving token for {prompt_id}")
        answer_tokens.append(full[-1])
    if len(set(answer_tokens)) != len(LABELS):
        raise ValueError(f"Label continuations are not distinct for {prompt_id}")
    return prefix, answer_tokens


def write_json(path: Path, payload: dict) -> None:
    with path.open("x", encoding="utf-8") as stream:
        stream.write(json.dumps(payload, indent=2, ensure_ascii=False, sort_keys=True, allow_nan=False) + "\n")


@torch.inference_mode()
def score_general(model, tokenizer, output: Path, *, final: bool = False) -> dict:
    """Write item logits and summary for the currently loaded base or trained model."""
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    if model.training:
        raise ValueError("Load the regression model in evaluation mode")
    rows, manifest = load_panel(final=final)
    prompts = [prepare_prompt(row, tokenizer) for row in rows]
    manifest["label_token_ids"] = dict(zip(LABELS, prompts[0][1], strict=True))
    if any(ids != prompts[0][1] for _, ids in prompts):
        raise ValueError("MMLU label IDs changed across production prompts")
    write_json(output / "general_manifest.json", manifest)
    device = model.get_input_embeddings().weight.device
    successes: Counter = Counter()
    totals: Counter = Counter()
    with (output / "general_items.jsonl").open("x", encoding="utf-8") as stream:
        for row, (prefix, label_tokens) in zip(rows, prompts, strict=True):
            answer = LABELS[row["answer"]]
            result = {"id": row["id"], "subject": row["subject"], "answer": answer, "prompt_tokens": len(prefix)}
            try:
                input_ids = torch.tensor([prefix], device=device)
                logits = model(input_ids=input_ids, use_cache=False, logits_to_keep=1).logits
                values = logits[0, -1, label_tokens].float().tolist()
                if not all(math.isfinite(value) for value in values):
                    raise ValueError("Nonfinite regression logits")
            except Exception as error:
                result.update(status="infrastructure_failure", error=type(error).__name__)
                stream.write(json_bytes(result).decode() + "\n")
                stream.flush()
                raise
            prediction = LABELS[max(range(len(LABELS)), key=values.__getitem__)]
            result.update(
                status="scored",
                prediction=prediction,
                correct=answer == prediction,
                logits=dict(zip(LABELS, values, strict=True)),
            )
            stream.write(json_bytes(result).decode() + "\n")
            stream.flush()
            totals[row["subject"]] += 1
            successes[row["subject"]] += result["correct"]
    total = sum(totals.values())
    correct = sum(successes.values())
    summary = {
        "correct": correct,
        "total": total,
        "accuracy": correct / total,
        "by_subject": {subject: {"correct": successes[subject], "total": totals[subject]} for subject in SUBJECTS},
        "selected_rows_sha256": manifest["selected_rows_sha256"],
        "selection_has_model_outputs": False,
    }
    write_json(output / "general_summary.json", summary)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepare", action="store_true", required=True, help="Verify the frozen panel on CPU")
    parser.add_argument("--output", type=Path, help="Write the dataset manifest to a new file")
    parser.add_argument("--final", action="store_true", help="Use the separate 192-item regression panel")
    args = parser.parse_args()
    _, manifest = load_panel(final=args.final)
    if args.output is not None:
        write_json(args.output, manifest)
    else:
        sys.stdout.write(json.dumps(manifest, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
