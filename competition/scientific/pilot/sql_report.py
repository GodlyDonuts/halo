"""Summarize paired analytical SQL results at task and schema-family resolution."""

import argparse
import json
import random
import statistics
import sys
from collections import defaultdict
from pathlib import Path

from competition.scientific.pilot.compare import compare


def paired_language_regression(base, trained):
    def load(directory):
        path = directory / "general" / "general_items.jsonl"
        manifest = json.loads((path.parent / "general_manifest.json").read_text())
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        if any(row["status"] != "scored" for row in rows) or len({row["id"] for row in rows}) != len(rows):
            raise ValueError("Incomplete or duplicate general-capability attempts")
        return manifest, {row["id"]: row for row in rows}

    base_manifest, before = load(base)
    candidate_manifest, after = load(trained)
    if base_manifest != candidate_manifest or before.keys() != after.keys():
        raise ValueError("The general-capability panels differ")
    comparisons = []
    for item, row in before.items():
        observed = after[item]
        if row["answer"] != observed["answer"]:
            raise ValueError(f"Mismatched regression labels for {item}")
        comparisons.append((row["correct"], observed["correct"]))
    return {
        "n": len(comparisons),
        "baseline_passed": sum(prior for prior, _ in comparisons),
        "candidate_passed": sum(current for _, current in comparisons),
        "improved": sum(current and not prior for prior, current in comparisons),
        "regressed": sum(prior and not current for prior, current in comparisons),
    }


def summarize(records):
    base = [row["base"] for row in records]
    trained = [row["trained"] for row in records]
    before = [row["score"]["pass"] for row in base]
    after = [row["score"]["pass"] for row in trained]
    totals = {
        "n": len(records),
        "baseline_passed": sum(before),
        "candidate_passed": sum(after),
        "improved": sum(current and not prior for prior, current in zip(before, after, strict=True)),
        "regressed": sum(prior and not current for prior, current in zip(before, after, strict=True)),
        "baseline_valid": sum(row["score"]["valid"] for row in base),
        "candidate_valid": sum(row["score"]["valid"] for row in trained),
        "baseline_tokens": sum(row["output_tokens"] for row in base),
        "candidate_tokens": sum(row["output_tokens"] for row in trained),
        "baseline_median_seconds": statistics.median(row["seconds"] for row in base),
        "candidate_median_seconds": statistics.median(row["seconds"] for row in trained),
    }
    return totals


def bootstrap_gain(families):
    gains = [
        (group["candidate_passed"] - group["baseline_passed"], group["n"]) for _, group in sorted(families.items())
    ]
    rng = random.Random(20261204)
    deltas = []
    for _ in range(10_000):
        sample = rng.choices(gains, k=len(gains))
        deltas.append(100 * sum(gain for gain, _ in sample) / sum(total for _, total in sample))
    deltas.sort()
    return {"low": deltas[249], "high": deltas[9749], "replicates": len(deltas), "family_count": len(gains)}


def report(base, trained):
    matched = compare(base, trained)
    policies = defaultdict(list)
    for row in matched["paired"]:
        policies[row["policy"]].append(row)
    results = {}
    for policy, records in policies.items():
        seeds, families, roles = defaultdict(list), defaultdict(list), defaultdict(list)
        for row in records:
            seeds[row["seed"]].append(row)
            families[row["family"]].append(row)
            roles[row["role"]].append(row)
        by_seed = {seed: summarize(group) for seed, group in sorted(seeds.items())}
        by_family = {family: summarize(group) for family, group in sorted(families.items())}
        gain = [(r["candidate_passed"] - r["baseline_passed"]) * 100 / r["n"] for r in by_seed.values()]
        results[policy] = {
            **summarize(records),
            "mean_seed_gain_percentage_points": statistics.mean(gain),
            "seed_gain_sd_percentage_points": statistics.stdev(gain) if len(gain) > 1 else None,
            "family_cluster_bootstrap_95_percentage_points": bootstrap_gain(by_family),
            "by_seed": by_seed,
            "by_family": by_family,
            "by_role": {role: summarize(group) for role, group in sorted(roles.items())},
        }
    return {"policies": results, "general_capability": paired_language_regression(base, trained)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--trained", type=Path, required=True)
    args = parser.parse_args()
    sys.stdout.write(json.dumps(report(args.base, args.trained), indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
