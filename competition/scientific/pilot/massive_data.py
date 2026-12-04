"""Prepare intent and exact slot extraction training from pinned Amazon MASSIVE 1.1."""

import argparse
import hashlib
import json
import re
import sys
import unicodedata
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.request import urlopen

from competition.recovery.training.tokenizer_contract import ASSISTANT_MARKER, validate_tokenizer_rows
from competition.scientific.pilot.preference_data import load_pinned_tokenizer
from competition.scientific.pilot.sql_data import jsonl_bytes

REPO = "AmazonScience/massive"
REVISION = "d290831d292650b04db593497d5fa1b912d8a7d5"
SOURCE_LOCALES = ("en-US", "de-DE", "es-ES", "id-ID", "hi-IN", "sw-KE")
DEV_LOCALES = ("ar-SA", "ja-JP", "tr-TR")
FINAL_LOCALES = ("fi-FI", "th-TH", "ur-PK")
TRAIN_SHA = {
    "en-US": "5d34f9c1cdfb1cd87934479fd23b50fc992699a035bc968a13d18e7ea8b73dbc",
    "de-DE": "908e8e79d79d734f4530d5615a8059c1c398c7faacbb86207e664159ded1030c",
    "es-ES": "4cc0e93ebf87d335a4f0414086d9f3cafe4967663ed173f9127bf617d8dcb53f",
    "id-ID": "37f35975f732171953664d96d06d09463e6558d797a60fcc54f9967d45d60ca2",
    "hi-IN": "3806dfc7d98266ec621ea69e0051d3ff9aa7e5a46b50b9abd58d2f3c41d94ac8",
    "sw-KE": "749329563116ee38bac8699a2c09224636b223a7180a6f39f498d90fb4d78a4c",
}
TRAIN_ROWS_PER_LOCALE = 11514
WITH_SLOTS = 100
WITHOUT_SLOTS = 50
MAX_LENGTH = 1024
SALT = "halo-massive-train-source-id-v1"
SCALE_SALT = "halo-massive-scale-source-id-v1"
SCALE_WITH_SLOTS = 85
SCALE_WITHOUT_SLOTS = 15
DATA_SHA256 = "952f12756038efc6eb3125adc2a97f0bd9afd13436b09396c015165ba496f609"
SOURCE_IDS_SHA256 = "9ba30789c3bb9b0faa5ca265a44a083473d97b6c3fb5655fc83f2ed5f4b1084b"
SYSTEM_SHA256 = "4c2b7eef9986f6448b9fe324968bd2f422ebc6f00b800f44e8fdd9ac95053b25"
SCALE_DATA_SHA256 = "59b464d72af413e814dd591e3526851f75252d57b4841b6e4b2e4bb133028124"
SCALE_SOURCE_IDS_SHA256 = "0138914544d7780bc72a7bad1d9bba1df76818b8f8fce9077dddc87e5c381328"
FIELD_NAMES = ("id", "locale", "partition", "scenario", "intent", "utt", "annot_utt")
SLOT = re.compile(r"\[([a-z][a-z0-9_]*) : ([^\[\]]+)\]")


def system_for(intent_labels, slot_labels):
    """Build the fixed complete label-catalog prompt shared with evaluation."""
    return (
        "Parse the assistant request in its original language using the MASSIVE intent and slot catalog. Return only one JSON "
        'object with keys "intent" and "slots". Choose one intent. Each slot is a pair [type, exact text from the request]. '
        "Copy the span as written without translating, changing spelling, or inferring missing values. Retain repeated slots. "
        "Return an empty slot list if there are none.\n\n"
        f"Intent labels: {', '.join(intent_labels)}\nSlot types: {', '.join(slot_labels)}"
    )


def digest(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def fetch_shard(directory: Path, locale: str) -> None:
    """Retrieve only the pinned public training shard for this allowed source locale."""
    if locale not in SOURCE_LOCALES:
        raise ValueError("This builder only retrieves the six declared source locales")
    target = directory / f"{locale}.train.parquet"
    if target.exists():
        if digest(target.read_bytes()) != TRAIN_SHA[locale]:
            raise ValueError(f"Existing training file is not the pinned shard for {locale}")
        return
    url = f"https://huggingface.co/datasets/{REPO}/resolve/{REVISION}/{locale}/massive-train.parquet"
    with urlopen(url, timeout=30) as response:
        raw = response.read(10_000_001)
    if digest(raw) != TRAIN_SHA[locale]:
        raise ValueError(f"Downloaded training file is not the author-owned pinned shard for {locale}")
    with target.open("xb") as stream:
        stream.write(raw)


def exact_slots(utterance: str, annotated: str) -> list[list[str]]:
    """Require lossless reconstruction and return repeated raw spans in annotation order."""
    matches = SLOT.findall(annotated)
    if SLOT.sub(lambda item: item.group(2), annotated) != utterance:
        raise ValueError("Training annotation does not reconstruct the original utterance exactly")
    if any(not text.strip() for _, text in matches):
        raise ValueError("Training annotation contains an empty slot")
    return [[slot, text] for slot, text in matches]


def read_train(directory: Path):
    """Load only pinned train fields, checking complete original-ID alignment across the source locales."""
    import pyarrow.parquet as parquet  # noqa: PLC0415 - required only for reading the official shards

    aligned = None
    candidates = {}
    slot_types, intent_types = set(), set()
    alignment = {}
    for locale in SOURCE_LOCALES:
        path = directory / f"{locale}.train.parquet"
        if digest(path.read_bytes()) != TRAIN_SHA[locale]:
            raise ValueError(f"Official train shard bytes differ for {locale}")
        shard = parquet.ParquetFile(path)
        typenames = json.loads(shard.schema_arrow.metadata[b"huggingface"])["info"]["features"]
        scenario_labels = typenames["scenario"]["names"]
        intent_labels = typenames["intent"]["names"]
        records = shard.read(columns=list(FIELD_NAMES)).to_pylist()
        current = {}
        eligible = []
        failed_projection = 0
        for source in records:
            source_id = source["id"]
            if (
                not isinstance(source_id, str)
                or not source_id
                or source_id in current
                or source["locale"] != locale
                or source["partition"] != "train"
            ):
                raise ValueError(f"Duplicate original ID or wrong split/locale in shard {locale}")
            scenario = scenario_labels[source["scenario"]]
            intent = intent_labels[source["intent"]]
            current[source_id] = (scenario, intent)
            intent_types.add(intent)
            annotated = source["annot_utt"]
            slot_types.update(slot for slot, _ in SLOT.findall(annotated))
            utterance = source["utt"]
            try:
                slots = exact_slots(utterance, annotated)
            except ValueError:
                failed_projection += 1
                continue
            eligible.append(
                {
                    "source_id": source_id,
                    "locale": locale,
                    "intent": intent,
                    "scenario": scenario,
                    "utt": utterance,
                    "slots": slots,
                }
            )
        if len(current) != TRAIN_ROWS_PER_LOCALE or (aligned is not None and current != aligned):
            raise ValueError(f"Original-ID to intent/scenario map differs across train locales at {locale}")
        if aligned is None:
            aligned = current
        alignment[locale] = {
            "train_rows": len(current),
            "rows_exactly_projected": len(eligible),
            "strict_projection_rejections": failed_projection,
        }
        candidates[locale] = eligible
    if len(slot_types) != 55 or len(intent_types) != 60:
        raise ValueError("The pinned supported label catalog unexpectedly changed")
    return candidates, sorted(intent_types), sorted(slot_types), alignment, aligned


def assigned_locale(source_id: str) -> str:
    value = int.from_bytes(hashlib.sha256(f"{SALT}:assign:{source_id}".encode()).digest()[:8])
    return SOURCE_LOCALES[value % len(SOURCE_LOCALES)]


def select_locale(candidates, locale):
    scoped = [row for row in candidates if assigned_locale(row["source_id"]) == locale]
    ordered = sorted(scoped, key=lambda row: digest(f"{SALT}:sample:{locale}:{row['source_id']}".encode()))
    counts = Counter()
    used_ids, used_text = set(), set()
    selected = []
    for wants_slots, requested in ((True, WITH_SLOTS), (False, WITHOUT_SLOTS)):
        for _ in range(requested):
            eligible = (
                row
                for row in ordered
                if bool(row["slots"]) == wants_slots
                and row["source_id"] not in used_ids
                and " ".join(row["utt"].casefold().split()) not in used_text
            )
            candidate = min(eligible, key=lambda row: counts[row["intent"]], default=None)
            if candidate is None:
                raise ValueError(f"Could not satisfy the frozen train quota in {locale}")
            counts[candidate["intent"]] += 1
            selected.append(candidate)
            used_ids.add(candidate["source_id"])
            used_text.add(" ".join(candidate["utt"].casefold().split()))
    return selected


def has_literal_span(row):
    """Use decimal digits or Unicode punctuation in at least one annotated span."""
    return any(
        character.isdecimal() or unicodedata.category(character).startswith("P")
        for _, span in row["slots"]
        for character in span
    )


def select_scale_additions(candidates, original, slots):
    """Append rare and multiple spans from globally distinct, fixed-locale train IDs."""

    def text_key(row):
        return row["locale"], " ".join(row["utt"].casefold().split())

    used_ids = {row["source_id"] for row in original}
    used_text = {text_key(row) for row in original}
    original_counts = Counter(slot for row in original for slot, _ in row["slots"])
    total_counts = original_counts.copy()
    locale_intents = Counter((row["locale"], row["intent"]) for row in original)
    pools = {}
    slot_types, literal, rank = {}, {}, {}
    for locale in SOURCE_LOCALES:
        pool = [
            row
            for row in candidates[locale]
            if row["source_id"] not in used_ids
            and assigned_locale(row["source_id"]) == locale
            and text_key(row) not in used_text
        ]
        pools[locale] = pool
        for row in pool:
            source_id = row["source_id"]
            slot_types[source_id] = {slot for slot, _ in row["slots"]}
            literal[source_id] = has_literal_span(row)
            rank[source_id] = digest(f"{SCALE_SALT}:{source_id}".encode())

    added = []
    locale_slotful = Counter()

    def available(row):
        return row["source_id"] not in used_ids and text_key(row) not in used_text

    def add(row):
        added.append(row)
        used_ids.add(row["source_id"])
        used_text.add(text_key(row))
        locale_intents[(row["locale"], row["intent"])] += 1
        locale_slotful[row["locale"]] += bool(row["slots"])
        total_counts.update(slot for slot, _ in row["slots"])

    missing = sorted(set(slots) - original_counts.keys())
    supporters = {
        slot: [row for pool in pools.values() for row in pool if slot in slot_types[row["source_id"]]]
        for slot in missing
    }
    support_by_locale = {
        slot: dict(sorted(Counter(row["locale"] for row in supporters[slot]).items())) for slot in missing
    }
    for slot in sorted(missing, key=lambda slot: (len(supporters[slot]), slot)):
        for row in sorted(supporters[slot], key=lambda row: rank[row["source_id"]]):
            if available(row) and locale_slotful[row["locale"]] < SCALE_WITH_SLOTS:
                add(row)
        if total_counts[slot] == 0:
            raise ValueError(f"No eligible source ID for previously absent slot {slot}")

    def score_slotful(row):
        source_id = row["source_id"]
        rarity = sum(max(12 - total_counts[slot], 0) for slot in slot_types[source_id])
        return (
            -rarity,
            -len(slot_types[source_id]),
            -int(literal[source_id]),
            locale_intents[(row["locale"], row["intent"])],
            rank[source_id],
        )

    for locale, pool in pools.items():
        for wants_slots, requested in (
            (True, SCALE_WITH_SLOTS - locale_slotful[locale]),
            (False, SCALE_WITHOUT_SLOTS),
        ):
            eligible = [row for row in pool if bool(row["slots"]) == wants_slots]
            for _ in range(requested):
                best = min(
                    (row for row in eligible if available(row)),
                    key=score_slotful,
                    default=None,
                )
                if best is None:
                    raise ValueError(f"Could not satisfy the scale quota in {locale}")
                add(best)
    addition_counts = Counter(slot for row in added for slot, _ in row["slots"])
    audit = {
        "preserved_original_rows": len(original),
        "preserved_original_sha256": DATA_SHA256,
        "added_rows": len(added),
        "added_with_multiple_spans": sum(len(row["slots"]) > 1 for row in added),
        "added_with_literal_spans": sum(has_literal_span(row) for row in added),
        "added_slot_type_counts": dict(sorted(addition_counts.items())),
        "previously_absent_slot_candidate_support_by_locale": support_by_locale,
        "added_quota_per_locale": {"with_slots": SCALE_WITH_SLOTS, "without_slots": SCALE_WITHOUT_SLOTS},
        "selection_salt": SCALE_SALT,
    }
    return sorted(added, key=lambda row: rank[row["source_id"]]), audit


def chat_rows(ordered, system):
    return [
        {
            "id": f"massive-1.1-train:{row['source_id']}",
            "family": row["locale"],
            "kind": "intent-slot",
            "prompt": [
                {"role": "system", "content": system},
                {"role": "user", "content": f"Locale: {row['locale']}\nRequest: {row['utt']}"},
                {
                    "role": "assistant",
                    "content": json.dumps(
                        {"intent": row["intent"], "slots": row["slots"]}, ensure_ascii=False, separators=(",", ":")
                    ),
                },
            ],
        }
        for row in ordered
    ]


def prepare(directory: Path, *, scale_challenger=False):
    candidates, intents, slots, alignment, official_ids = read_train(directory)
    selected = [row for locale in SOURCE_LOCALES for row in select_locale(candidates[locale], locale)]
    ordered = sorted(selected, key=lambda row: digest(f"{SALT}:output:{row['source_id']}".encode()))
    ids = sorted(row["source_id"] for row in ordered)
    if len(ids) != 900 or len(set(ids)) != 900:
        raise ValueError("The corpus must include 900 distinct original utterance IDs")
    if {row["intent"] for row in ordered} != set(intents):
        raise ValueError("The fixed corpus does not cover all 60 official intents")
    system = system_for(intents, slots)
    rows = chat_rows(ordered, system)
    train_sha = digest(jsonl_bytes(rows))
    ids_sha = digest(jsonl_bytes(ids))
    system_sha = digest(system.encode())
    if (train_sha, ids_sha, system_sha) != (DATA_SHA256, SOURCE_IDS_SHA256, SYSTEM_SHA256):
        raise ValueError("Frozen MASSIVE corpus, original IDs, or evaluator prompt changed")
    if scale_challenger:
        additions, scale_audit = select_scale_additions(candidates, ordered, slots)
        ordered.extend(additions)
        rows.extend(chat_rows(additions, system))
        ids = sorted(row["source_id"] for row in ordered)
        if len(rows) != 1500 or len(set(ids)) != 1500:
            raise ValueError("The scaled corpus must include 1,500 distinct original utterance IDs")
        if {slot for row in ordered for slot, _ in row["slots"]} != set(slots):
            raise ValueError("The scaled corpus must train all 55 slot types")
        train_sha = digest(jsonl_bytes(rows))
        ids_sha = digest(jsonl_bytes(ids))
        if (train_sha, ids_sha) != (SCALE_DATA_SHA256, SCALE_SOURCE_IDS_SHA256):
            raise ValueError("Frozen scaled MASSIVE corpus or original IDs changed")
    repeated = sum(len({tuple(pair) for pair in row["slots"]}) < len(row["slots"]) for row in ordered)
    manifest = {
        "rows": len(rows),
        "train_sha256": train_sha,
        "provenance": {
            "dataset": "MASSIVE 1.1",
            "owner": "Amazon.com Inc. or its affiliates",
            "publication": "FitzGerald et al., MASSIVE, ACL 2023",
            "paper_url": "https://aclanthology.org/2023.acl-long.235/",
            "official_repository": "https://github.com/alexa/massive",
            "official_dataset_revision": f"https://huggingface.co/datasets/{REPO}/tree/{REVISION}",
            "revision": REVISION,
            "license": "CC-BY-4.0",
            "license_url": "https://creativecommons.org/licenses/by/4.0/",
            "changes": "Balanced official train rows by source locale and slot quota. Converted bracket annotations to exact raw slot-pair JSON.",
        },
        "split": {
            "source_id_key": "MASSIVE id, corresponding to the original SLURP utterance across translations",
            "train": {"partition": "train", "locales": SOURCE_LOCALES},
            "development": {"partition": "validation", "locales": DEV_LOCALES},
            "final": {"partition": "test", "locales": FINAL_LOCALES},
            "official_count_per_locale": {"train": 11514, "validation": 2033, "test": 2974},
            "downloaded_splits": ["train"],
            "cross_locale_train_id_and_label_alignment": True,
            "complete_train_id_set_sha256": digest(jsonl_bytes(sorted(official_ids))),
            "selected_source_ids_sha256": ids_sha,
            "train_shards": TRAIN_SHA,
        },
        "validation": {
            "source_locale_audit": alignment,
            "selected_original_ids_distinct": len(set(ids)),
            "selected_rows_by_locale": dict(sorted(Counter(row["locale"] for row in ordered).items())),
            "selected_with_slots": sum(bool(row["slots"]) for row in ordered),
            "selected_without_slots": sum(not row["slots"] for row in ordered),
            "selected_with_repeated_pairs": repeated,
            "selected_intent_counts": dict(sorted(Counter(row["intent"] for row in ordered).items())),
            "selected_slot_type_counts": dict(
                sorted(Counter(slot for row in ordered for slot, _ in row["slots"]).items())
            ),
            "selected_scenarios": sorted({row["scenario"] for row in ordered}),
            "intent_catalog": intents,
            "slot_catalog": slots,
            "system_sha256": system_sha,
            "selection_salt": SALT,
            "slot_extraction_normalization": "None. Exact raw utterance reconstruction and verbatim slot strings.",
            "worker_fields_in_corpus": 0,
        },
    }
    id_manifest = {
        "source_ids": ids,
        "source_revision": REVISION,
        "source_partition": "train",
        "source_id_set_sha256": manifest["split"]["selected_source_ids_sha256"],
        "train_sha256": manifest["train_sha256"],
        "train_locales": SOURCE_LOCALES,
    }
    if scale_challenger:
        manifest["challenger"] = scale_audit
        manifest["provenance"]["changes"] += (
            " Appended 600 train rows using fixed locale quotas, rare slot coverage and exact multiple or literal spans."
        )
    return rows, manifest, id_manifest


def write_json(path: Path, payload: dict) -> None:
    with path.open("x", encoding="utf-8") as stream:
        json.dump(payload, stream, indent=2, sort_keys=True)
        stream.write("\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-dir", type=Path, required=True)
    parser.add_argument("--fetch-train", action="store_true")
    parser.add_argument("--scale-challenger", action="store_true")
    parser.add_argument("--tokenizer-dir", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--ids-out", type=Path, required=True)
    args = parser.parse_args()
    if args.fetch_train:
        args.train_dir.mkdir(parents=True, exist_ok=True)
        with ThreadPoolExecutor(max_workers=len(SOURCE_LOCALES)) as threads:
            list(threads.map(lambda locale: fetch_shard(args.train_dir, locale), SOURCE_LOCALES))
    if args.scale_challenger and args.tokenizer_dir is None:
        parser.error("--scale-challenger requires --tokenizer-dir")
    rows, manifest, ids = prepare(args.train_dir, scale_challenger=args.scale_challenger)
    if args.tokenizer_dir is not None:
        tokenizer = load_pinned_tokenizer(args.tokenizer_dir)
        manifest["tokenizer"] = validate_tokenizer_rows(rows, tokenizer, MAX_LENGTH, ASSISTANT_MARKER)
    with args.out.open("xb") as stream:
        stream.write(jsonl_bytes(rows))
    write_json(args.manifest, manifest)
    write_json(args.ids_out, ids)
    summary = {
        "rows": manifest["rows"],
        "train_sha256": manifest["train_sha256"],
        "id_sha256": manifest["split"]["selected_source_ids_sha256"],
        "locales": manifest["validation"]["selected_rows_by_locale"],
        "intents": len(manifest["validation"]["selected_intent_counts"]),
        "with_slots": manifest["validation"]["selected_with_slots"],
        "without_slots": manifest["validation"]["selected_without_slots"],
        "tokenizer": manifest.get("tokenizer"),
    }
    sys.stdout.write(json.dumps(summary, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
