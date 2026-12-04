"""Compare two completed scientific evaluations and retain every paired outcome."""

import argparse
import json
import statistics
import sys
from pathlib import Path

MATCHED_FIELDS = ("evaluation_sha256", "base_revision", "temperature", "top_p", "seeds", "policy_tokens")


def load_attempts(output: Path):
    manifest = json.loads((output / "summary.json").read_text())
    rows = [json.loads(line) for line in (output / "attempts.jsonl").read_text().splitlines()]
    indexed = {(row["id"], row["policy"], row["seed"]): row for row in rows}
    if len(rows) != len(indexed) or len(rows) != manifest["attempted"]:
        raise ValueError(f"Attempt count or identity mismatch in {output}")
    return manifest, indexed


def summarise(rows):
    complete = sum(row["status"] == "complete" for row in rows)
    passed = sum(row.get("score", {}).get("pass", False) for row in rows)
    tokens = sum(row.get("output_tokens", 0) for row in rows)
    count = len(rows)
    return {
        "attempted": count,
        "complete": complete,
        "passed": passed,
        "total_output_tokens": tokens,
        "passes_per_1000_output_tokens": 1000 * passed / tokens if tokens else None,
        "total_seconds": sum(row["seconds"] for row in rows),
        "median_seconds": statistics.median(row["seconds"] for row in rows),
        "statuses": {
            status: sum(row["status"] == status for row in rows) for status in sorted({row["status"] for row in rows})
        },
    }


def compare(base: Path, trained: Path):
    base_meta, before = load_attempts(base)
    trained_meta, after = load_attempts(trained)
    differences = [field for field in MATCHED_FIELDS if base_meta[field] != trained_meta[field]]
    if base_meta.get("fixture_source_sha256") != trained_meta.get("fixture_source_sha256"):
        differences.append("fixture_source_sha256")
    if base_meta.get("scorer_sha256") != trained_meta.get("scorer_sha256"):
        differences.append("scorer_sha256")
    if base_meta.get("references_sha256") != trained_meta.get("references_sha256"):
        differences.append("references_sha256")
    if base_meta.get("forced_thinking_limit") != trained_meta.get("forced_thinking_limit"):
        differences.append("forced_thinking_limit")
    if base_meta.get("thinking_limits") != trained_meta.get("thinking_limits"):
        differences.append("thinking_limits")
    if differences or before.keys() != after.keys():
        raise ValueError(f"Evaluations used unequal protocols or task sets: {differences}")
    pairs = []
    for identity, base_row in before.items():
        trained_row = after[identity]
        fields = ("input_tokens", "prompt_sha256", "case_seed", "family", "role")
        if any(base_row[field] != trained_row[field] for field in fields):
            raise ValueError(f"Unmatched generation inputs for {identity}")
        pairs.append(
            {
                "id": base_row["id"],
                "family": base_row["family"],
                "role": base_row["role"],
                "policy": base_row["policy"],
                "seed": base_row["seed"],
                "base": base_row,
                "trained": trained_row,
            }
        )
    groups = {}
    for partition in ("role", "family", "seed"):
        for policy, member in sorted({(pair["policy"], pair[partition]) for pair in pairs}):
            selected = [pair for pair in pairs if pair["policy"] == policy and pair[partition] == member]
            groups[f"{partition}/{policy}/{member}"] = {
                "base": summarise([pair["base"] for pair in selected]),
                "trained": summarise([pair["trained"] for pair in selected]),
                "repaired": sum(
                    not pair["base"].get("score", {}).get("pass", False)
                    and pair["trained"].get("score", {}).get("pass", False)
                    for pair in selected
                ),
                "regressed": sum(
                    pair["base"].get("score", {}).get("pass", False)
                    and not pair["trained"].get("score", {}).get("pass", False)
                    for pair in selected
                ),
            }
    return {"base": base_meta, "trained": trained_meta, "groups": groups, "paired": pairs}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", required=True, type=Path)
    parser.add_argument("--trained", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    report = compare(args.base, args.trained)
    with args.output.open("x") as stream:
        stream.write(json.dumps(report, indent=2, allow_nan=False) + "\n")
    sys.stdout.write(json.dumps(report["groups"], indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
