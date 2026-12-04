"""Measure fixed simple alternatives and slot-count strata alongside the raw MASSIVE scores."""

import argparse
import json
import sys
import unicodedata
from collections import defaultdict
from pathlib import Path

from competition.scientific.pilot import massive_dev
from competition.scientific.pilot.compare import compare
from competition.scientific.pilot.massive_report import generation_metrics


def load_references(path):
    if path is None:
        return {case.id: case for case in massive_dev.build_cases()}
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    cases = {
        row["id"]: massive_dev.MassiveCase(
            row["id"],
            row["locale"],
            row["locale"],
            row["source_id"],
            row["utterance"],
            row["intent"],
            tuple(map(tuple, row["slots"])),
        )
        for row in rows
    }
    if len(rows) != len(cases):
        raise ValueError("Duplicate MASSIVE reference IDs")
    return cases


def control_scores(row, case):
    if not row["score"]["valid"]:
        return row, row
    intent, slots = massive_dev._parse(row["answer"])
    utterance = unicodedata.normalize("NFC", case.utterance)
    literal_slots = [pair for pair in slots.elements() if pair[0] in massive_dev.SLOT_TYPES and pair[1] in utterance]
    controls = (
        json.dumps({"intent": intent, "slots": []}, ensure_ascii=False),
        json.dumps({"intent": intent, "slots": literal_slots}, ensure_ascii=False),
    )
    return tuple({**row, "score": massive_dev.score_candidate(output, case)} for output in controls)


def diagnostics(base, trained, references):
    cases = load_references(references)
    pairs = compare(base, trained)["paired"]
    if set(cases) != {pair["id"] for pair in pairs}:
        raise ValueError("Diagnostic references and scored requests differ")
    groups = defaultdict(lambda: defaultdict(list))
    for pair in pairs:
        case = cases[pair["id"]]
        base_row, trained_row = pair["base"], pair["trained"]
        if case.source_id != base_row["source_id"] or case.locale != base_row["locale"]:
            raise ValueError("Diagnostic source ID or locale differs from the scored request")
        for row in (base_row, trained_row):
            score = row["score"]
            if score["slot_tp"] + score["slot_fn"] != len(case.slots):
                raise ValueError("Recorded gold slot count differs from the reference")
        empty, literal = control_scores(base_row, case)
        for stratum in ("all", str(min(2, len(case.slots)))):
            groups[(pair["policy"], stratum)]["base"].append(base_row)
            groups[(pair["policy"], stratum)]["base_intent_only"].append(empty)
            groups[(pair["policy"], stratum)]["base_literal_filter"].append(literal)
            groups[(pair["policy"], stratum)]["trained"].append(trained_row)
    metrics = {}
    for (policy, stratum), arms in sorted(groups.items()):
        metrics.setdefault(policy, {})[stratum] = {name: generation_metrics(rows) for name, rows in arms.items()}
    return {
        "purpose": "Supplementary offline controls on unchanged base predictions; the primary reports use raw model output.",
        "slot_count_strata": {"0": "none", "1": "one", "2": "two or more"},
        "base_intent_only": "Keep the base intent and emit no slots, retaining all invalid generations as failures.",
        "base_literal_filter": "Keep the base intent and remove predicted slots outside the catalog or utterance, retaining all invalid generations as failures.",
        "metrics": metrics,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", required=True, type=Path)
    parser.add_argument("--trained", required=True, type=Path)
    parser.add_argument("--references", type=Path, help="Exact final references; default is pinned validation")
    args = parser.parse_args()
    sys.stdout.write(
        json.dumps(diagnostics(args.base, args.trained, args.references), indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    main()
