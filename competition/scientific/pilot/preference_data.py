"""Derive Halo SMPO preference pairs from the verified scientific training controls."""

import argparse
import ast
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

from competition.recovery.training.prepare_bundle import MODEL, digest
from competition.recovery.training.tokenizer_contract import ASSISTANT_MARKER, token_summary, validate_tokenizer_rows
from competition.scientific.pilot.expanded_data import build_rows as build_expanded_rows
from competition.scientific.pilot.train_data import build_rows as build_pilot_rows
from competition.scientific.training.check_adapter import REVISION

SOURCE_SHA256 = "4372c454f5631a5f048b9174784063e1a38e07b594ca1663388969df06acfac0"
TOKENIZER_FILES = {
    "tokenizer.json": "623c34567aebb18582765289fbe23d901c62704d6518d71866e0e58db892b5b7",
    "tokenizer_config.json": "10f93eabcb9b1602fbb991d6308e787ce1df28ee9cd7a1c6d1e8c3f338b957bc",
    "chat_template.jinja": "58933db77d3099b4f78c55a38347a72e1ea05b97d6bd8f38775303dc0194e0a9",
}


def json_line(row: dict) -> bytes:
    return (json.dumps(row, sort_keys=True) + "\n").encode()


def source_code(row: dict) -> str:
    """Extract the exact code embedded in the authored user prompt."""
    _, separator, source = row["prompt"][1]["content"].partition("\n\n")
    if not separator or not source.startswith("def solution("):
        raise ValueError(f"Source prompt does not embed one solution for {row['id']}")
    return source


def validate_source(source: str, row_id: str) -> None:
    if not source or source != source.rstrip():
        raise ValueError(f"Empty continuation or trailing whitespace in {row_id}")
    statements = ast.parse(source).body
    if len(statements) != 1 or not isinstance(statements[0], ast.FunctionDef) or statements[0].name != "solution":
        raise ValueError(f"Preference continuation must define only solution for {row_id}")


def build_rows() -> list[dict]:
    """Pair every verified target with an original defective numerical control."""
    source = build_pilot_rows() + build_expanded_rows()
    if hashlib.sha256(b"".join(map(json_line, source))).hexdigest() != SOURCE_SHA256:
        raise ValueError("The frozen scientific training source has changed")
    controls = {row["id"]: row for row in source if row["kind"] == "repair"}
    result = []
    for row in source:
        row_id = row["id"]
        family, scale, variant = row_id.rsplit("-", 2)
        chosen = row["prompt"][-1]
        if row["family"] != family or [m["role"] for m in row["prompt"]] != ["system", "user", "assistant"]:
            raise ValueError(f"Unexpected authored source schema for {row_id}")
        if row["kind"] == "preservation":
            if variant != "keep" or source_code(row) != chosen["content"]:
                raise ValueError(f"Preservation row should already contain the verified target for {row_id}")
            control = controls[f"{family}-{scale}-{int(scale) // 2}"]
        else:
            control = controls[row_id]
        rejected = source_code(control)
        if chosen != control["prompt"][-1] or chosen["content"] == rejected:
            raise ValueError(
                f"Preference target or negative control differs from the verified counterpart for {row_id}"
            )
        validate_source(chosen["content"], row_id)
        validate_source(rejected, row_id)
        pair = {
            "id": row_id,
            "family": family,
            "kind": row["kind"],
            "source_row_sha256": hashlib.sha256(json_line(row)).hexdigest(),
            "rejected_control_id": control["id"],
            "rejected_control_row_sha256": hashlib.sha256(json_line(control)).hexdigest(),
            "provenance": row["provenance"],
            "prompt": row["prompt"][:-1],
            "chosen": [chosen],
            "rejected": [{"role": "assistant", "content": rejected}],
        }
        pair["pair_sha256"] = hashlib.sha256(json_line(pair)).hexdigest()
        result.append(pair)
    counts = Counter(row["kind"] for row in result)
    if len({row["id"] for row in result}) != 170 or counts != {"repair": 136, "preservation": 34}:
        raise ValueError(f"Preference data lost an authored row or category: {counts}")
    return result


def validate_tokenizer(rows: list[dict], tokenizer, max_length: int, max_prompt_length: int) -> dict:
    """Verify untruncated prompt/completion token boundaries for both branches of every pair."""
    max_completion_length = max_length - max_prompt_length
    if min(max_prompt_length, max_completion_length) < 1:
        raise ValueError("Prompt and completion must each have a positive token budget")
    sides = ("chosen", "rejected")
    branch_reports = {
        side: validate_tokenizer_rows(
            [{"prompt": row["prompt"] + row[side]} for row in rows], tokenizer, max_length, ASSISTANT_MARKER
        )
        for side in sides
    }
    prompt_lengths = []
    completion_lengths = {side: [] for side in sides}
    eos = tokenizer.eos_token_id
    for row in rows:
        prompt_text = tokenizer.apply_chat_template(row["prompt"], tokenize=False)
        prompt_ids = tokenizer.encode(prompt_text, add_special_tokens=False)
        if not 0 < len(prompt_ids) <= max_prompt_length:
            raise ValueError(f"Prompt exceeds preference prompt share for {row['id']}")
        prompt_lengths.append(len(prompt_ids))
        pair_ids = []
        for side in sides:
            full_text = tokenizer.apply_chat_template(row["prompt"] + row[side], tokenize=False)
            full_ids = tokenizer.encode(full_text, add_special_tokens=False)
            if not full_text.startswith(prompt_text) or full_ids[: len(prompt_ids)] != prompt_ids:
                raise ValueError(f"Preference {side} shares neither an exact text nor token boundary for {row['id']}")
            continuation = full_ids[len(prompt_ids) :]
            if not 0 < len(continuation) <= max_completion_length or continuation.count(eos) != 1:
                raise ValueError(
                    f"Preference {side} exceeds its completion share or lost its terminator for {row['id']}"
                )
            completion_lengths[side].append(len(continuation))
            pair_ids.append(continuation)
        if pair_ids[0] == pair_ids[1]:
            raise ValueError(f"Chosen and rejected become identical after tokenization for {row['id']}")
    return {
        "model": MODEL,
        "model_revision": REVISION,
        "max_length": max_length,
        "max_prompt_length": max_prompt_length,
        "max_completion_length": max_completion_length,
        "exact_shared_prompt_text_and_tokens": True,
        "distinct_continuation_token_ids": True,
        "preference_prompt_tokens": token_summary(prompt_lengths),
        "preference_completion_tokens": {side: token_summary(lengths) for side, lengths in completion_lengths.items()},
        "chat_boundaries": branch_reports,
    }


def load_pinned_tokenizer(path: Path):
    """Read the exact pinned NVIDIA metadata snapshot from disk without downloading weights."""
    from transformers import AutoTokenizer  # noqa: PLC0415 - only needed for tokenizer validation

    for filename, expected in TOKENIZER_FILES.items():
        if digest(path / filename) != expected:
            raise ValueError(f"Tokenizer snapshot differs from the pinned model for {filename}")
    return AutoTokenizer.from_pretrained(path, local_files_only=True, trust_remote_code=False, token=False)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, help="Write canonical preference JSONL to a new file")
    parser.add_argument(
        "--tokenizer-dir", type=Path, help="Verify both sides against the local pinned tokenizer snapshot"
    )
    parser.add_argument("--max-length", type=int, default=1024)
    parser.add_argument("--max-prompt-length", type=int, default=512)
    args = parser.parse_args()
    rows = build_rows()
    raw = b"".join(map(json_line, rows))
    report = {
        "preference_data_sha256": hashlib.sha256(raw).hexdigest(),
        "source_data_sha256": SOURCE_SHA256,
        "rows": len(rows),
        "families": sorted({row["family"] for row in rows}),
        "kinds": dict(Counter(row["kind"] for row in rows)),
    }
    if args.tokenizer_dir is not None:
        tokenizer = load_pinned_tokenizer(args.tokenizer_dir)
        report["tokenizer"] = validate_tokenizer(rows, tokenizer, args.max_length, args.max_prompt_length)
    if args.out is not None:
        with args.out.open("xb") as stream:
            stream.write(raw)
    sys.stdout.write(json.dumps(report, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
