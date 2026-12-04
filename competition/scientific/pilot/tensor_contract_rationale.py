"""Add index-role reasoning to the frozen tensor-contraction training corpus."""

import argparse
import hashlib
import json
import sys
from pathlib import Path

from competition.recovery.training.prepare_bundle import MODEL
from competition.recovery.training.tokenizer_contract import ASSISTANT_MARKER, token_summary
from competition.scientific.pilot import tensor_contract_data
from competition.scientific.pilot.preference_data import load_pinned_tokenizer
from competition.scientific.pilot.rationale_data import CLOSE_THINK, OPEN_THINK, TURN_END
from competition.scientific.training.check_adapter import REVISION

DATA_SHA256 = "ae9a7d7fe9118406b64b30abb4b1eb0508753bb48bdefb320527efd3e4492035"
MAX_REASONING_TOKENS = 96


def rationale_for(workload, operands, output_roles, target: str) -> str:
    """Describe the actual axis roles, shared labels, reduction and output order."""
    input_labels, output_labels = target.split("->")
    groups = input_labels.split(",")
    by_role = {}
    for (_, roles), indices in zip(operands, groups, strict=True):
        for role, index in zip(roles, indices, strict=True):
            if by_role.setdefault(role, index) != index:
                raise ValueError(f"Inconsistent index for a shared coordinate in {workload.family}")
    if len(set(by_role.values())) != len(by_role):
        raise ValueError(f"Distinct coordinates share an index in {workload.family}")
    if "".join(by_role[role] for role in output_roles) != output_labels:
        raise ValueError(f"Output index order does not match the requested roles in {workload.family}")
    names = workload.labels()
    assignments = ", ".join(
        f"{index}={names[role]}" for role, index in sorted(by_role.items(), key=lambda pair: pair[1])
    )
    reduced = ", ".join(sorted(set(by_role.values()) - set(output_labels)))
    diagonal = (
        " Repeated labels within an input take its diagonal." if any(len(set(g)) < len(g) for g in groups) else ""
    )
    reduction = f" Sum {reduced}." if reduced else " Retain all indices."
    output = f" Output {', '.join(output_labels)} in that order." if output_labels else " Output a scalar."
    return f"Use {assignments}. Input axes in order are {', '.join(groups)}.{diagonal}{reduction}{output}"


def build_rows() -> list[dict]:
    """Add one executable-contract justification while leaving source fields unchanged."""
    canonical = tensor_contract_data.build_rows()
    layouts = (
        (workload, operands, output)
        for workload in tensor_contract_data.WORKLOADS
        for operands, output in tensor_contract_data.layouts(workload)
    )
    result = []
    for row, (workload, operands, output) in zip(canonical, layouts, strict=True):
        if row["family"] != workload.family:
            raise ValueError(f"Layout order differs from the frozen source at {row['id']}")
        original = row["prompt"][-1]
        reasoning = rationale_for(workload, operands, output, original["content"])
        assistant = {**original, "reasoning_content": reasoning}
        result.append({**row, "prompt": [*row["prompt"][:-1], assistant]})
    if hashlib.sha256(tensor_contract_data.jsonl_bytes(result)).hexdigest() != DATA_SHA256:
        raise ValueError("The frozen annotated tensor corpus changed")
    return result


def validate_tokenizer(
    rows: list[dict], tokenizer, max_length: int = 1024, max_reasoning_tokens: int = MAX_REASONING_TOKENS
) -> dict:
    """Verify the exact tensor reasoning, unchanged equation, reasoning-enabled prefix and one EOS."""
    canonical = tensor_contract_data.build_rows()
    if len(rows) != len(canonical) or max_length < 1 or not 0 < max_reasoning_tokens <= MAX_REASONING_TOKENS:
        raise ValueError("Require all frozen rows and positive length limits within the reasoning cap")
    if hashlib.sha256(tensor_contract_data.jsonl_bytes(rows)).hexdigest() != DATA_SHA256:
        raise ValueError("Expected the exact frozen rationale rows for tokenizer validation")
    if tokenizer.eos_token != "<|im_end|>":
        raise ValueError("Unexpected assistant EOS for the pinned model")
    reasoning_lengths, prefix_lengths, total_lengths = [], [], []
    for row, source in zip(rows, canonical, strict=True):
        messages = row["prompt"]
        assistant = messages[-1]
        reason = assistant["reasoning_content"]
        answer = assistant["content"]
        source_assistant = {key: value for key, value in assistant.items() if key != "reasoning_content"}
        if {**row, "prompt": [*messages[:-1], source_assistant]} != source or answer != answer.rstrip():
            raise ValueError(f"Frozen tensor row or equation changed at {row['id']}")
        prefix = tokenizer.apply_chat_template(
            messages[:-1], tokenize=False, add_generation_prompt=True, enable_thinking=True
        )
        rendered = tokenizer.apply_chat_template(messages, tokenize=False)
        before_close = prefix + reason
        before_answer = before_close + CLOSE_THINK
        if not prefix.endswith(ASSISTANT_MARKER + OPEN_THINK) or rendered != before_answer + answer + TURN_END:
            raise ValueError(f"Pinned chat template changed the reasoning or equation at {row['id']}")
        parts = [tokenizer.encode(text, add_special_tokens=False) for text in (prefix, before_close, before_answer)]
        tokens = tokenizer.encode(rendered, add_special_tokens=False)
        if any(tokens[: len(part)] != part for part in parts):
            raise ValueError(f"Reasoning or final answer crosses an unstable token boundary at {row['id']}")
        start, close, final = map(len, parts)
        reason_tokens = tokens[start:close]
        rendered_reason = tokenizer.decode(
            reason_tokens, skip_special_tokens=False, clean_up_tokenization_spaces=False
        )
        rendered_answer = tokenizer.decode(
            tokens[final:], skip_special_tokens=False, clean_up_tokenization_spaces=False
        )
        if (
            rendered_reason != reason
            or rendered_answer != answer + TURN_END
            or tokens[start:].count(tokenizer.eos_token_id) != 1
        ):
            raise ValueError(f"Reasoning, equation or assistant EOS mismatch at {row['id']}")
        if not 0 < len(reason_tokens) <= max_reasoning_tokens or len(tokens) > max_length:
            raise ValueError(f"Reasoning or complete row exceeds its token cap at {row['id']}")
        reasoning_lengths.append(len(reason_tokens))
        prefix_lengths.append(start)
        total_lengths.append(len(tokens))
    return {
        "model": MODEL,
        "model_revision": REVISION,
        "rows": len(rows),
        "max_length": max_length,
        "max_reasoning_tokens": max_reasoning_tokens,
        "reasoning_tokens": token_summary(reasoning_lengths),
        "reasoning_prompt_tokens": token_summary(prefix_lengths),
        "rendered_tokens": token_summary(total_lengths),
        "exact_reasoning_and_terminal_code": True,
        "stable_reasoning_and_code_boundaries": True,
        "one_assistant_eos": True,
        "unchanged_source_fields_and_code": True,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, help="Write the frozen canonical JSONL to a new file")
    parser.add_argument(
        "--tokenizer-dir", type=Path, help="Validate all rows against the exact local pinned tokenizer"
    )
    parser.add_argument("--max-length", type=int, default=1024)
    args = parser.parse_args()
    rows = build_rows()
    raw = tensor_contract_data.jsonl_bytes(rows)
    report = {
        "data_sha256": hashlib.sha256(raw).hexdigest(),
        "source_data_sha256": tensor_contract_data.DATA_SHA256,
        "rows": len(rows),
        "families": len({row["family"] for row in rows}),
    }
    if args.tokenizer_dir is not None:
        report["tokenizer"] = validate_tokenizer(rows, load_pinned_tokenizer(args.tokenizer_dir), args.max_length)
    if args.out is not None:
        with args.out.open("xb") as stream:
            stream.write(raw)
    sys.stdout.write(json.dumps(report, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
