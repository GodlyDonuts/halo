"""Summarize paired multilingual whole-utterance and slot accuracy."""

import argparse
import json
import random
import statistics
import sys
from collections import defaultdict
from pathlib import Path

from competition.scientific.pilot.compare import compare
from competition.scientific.pilot.sql_report import paired_language_regression


def generation_metrics(records):
    scores = [row["score"] for row in records]
    tp = sum(score["slot_tp"] for score in scores)
    fp = sum(score["slot_fp"] for score in scores)
    fn = sum(score["slot_fn"] for score in scores)
    denominator = 2 * tp + fp + fn
    return {
        "attempted": len(records),
        "complete": sum(row["status"] == "complete" for row in records),
        "valid": sum(score["valid"] for score in scores),
        "passed": sum(score["pass"] for score in scores),
        "intent_passed": sum(score["intent_pass"] for score in scores),
        "slots_passed": sum(score["slots_pass"] for score in scores),
        "slot_tp": tp,
        "slot_fp": fp,
        "slot_fn": fn,
        "slot_micro_f1": 2 * tp / denominator if denominator else None,
        "output_tokens": sum(row["output_tokens"] for row in records),
        "seconds": sum(row["seconds"] for row in records),
    }


def paired_summary(rows):
    baseline = [row["base"] for row in rows]
    candidate = [row["trained"] for row in rows]
    before = [row["score"]["pass"] for row in baseline]
    after = [row["score"]["pass"] for row in candidate]
    return {
        "baseline": generation_metrics(baseline),
        "candidate": generation_metrics(candidate),
        "improved": sum(new and not old for old, new in zip(before, after, strict=True)),
        "regressed": sum(old and not new for old, new in zip(before, after, strict=True)),
    }


def stratified_paired_interval(rows):
    by_locale = defaultdict(lambda: defaultdict(list))
    for row in rows:
        baseline = row["base"]
        candidate = row["trained"]
        if baseline["source_id"] != candidate["source_id"] or baseline["locale"] != candidate["locale"]:
            raise ValueError("Evaluation source identities are unmatched")
        gain = int(candidate["score"]["pass"]) - int(baseline["score"]["pass"])
        by_locale[baseline["locale"]][baseline["source_id"]].append(gain)
    values = [
        [statistics.mean(utterances[key]) for key in sorted(utterances)] for _, utterances in sorted(by_locale.items())
    ]
    rng = random.Random(20261204)
    trials = []
    total = sum(map(len, values))
    for _ in range(10_000):
        trials.append(100 * sum(sum(rng.choices(locale, k=len(locale))) for locale in values) / total)
    trials.sort()
    return {"low": trials[249], "high": trials[9749], "independent_utterance_ids": total, "replicates": len(trials)}


def report(base, trained):
    matched = compare(base, trained)
    by_policy = defaultdict(list)
    for row in matched["paired"]:
        by_policy[row["policy"]].append(row)
    result = {}
    for policy, rows in sorted(by_policy.items()):
        seeds, locales = defaultdict(list), defaultdict(list)
        for row in rows:
            seeds[row["seed"]].append(row)
            locales[row["base"]["locale"]].append(row)
        by_seed = {key: paired_summary(group) for key, group in sorted(seeds.items())}
        gains = [
            100 * (group["candidate"]["passed"] - group["baseline"]["passed"]) / group["baseline"]["attempted"]
            for group in by_seed.values()
        ]
        result[policy] = {
            **paired_summary(rows),
            "mean_seed_gain_percentage_points": statistics.mean(gains),
            "seed_gain_sd_percentage_points": statistics.stdev(gains) if len(gains) > 1 else None,
            "paired_bootstrap_interval_95_percentage_points": stratified_paired_interval(rows),
            "by_locale": {key: paired_summary(group) for key, group in sorted(locales.items())},
            "by_seed": by_seed,
        }
    return {"policies": result, "general_capability": paired_language_regression(base, trained)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--trained", type=Path, required=True)
    args = parser.parse_args()
    sys.stdout.write(json.dumps(report(args.base, args.trained), indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
