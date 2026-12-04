"""Sealed, source-disjoint MASSIVE test selection after candidate freeze."""

import argparse
import hashlib
import io
import json
import re
import sys
import unicodedata
from collections import Counter
from pathlib import Path
from urllib.request import Request, urlopen

import pyarrow.parquet as parquet

from competition.scientific.pilot import massive_dev

MassiveCase = massive_dev.MassiveCase
prompt_packet = massive_dev.prompt_packet
score_candidate = massive_dev.score_candidate

_TEST_SHARDS = {
    "fi-FI": {
        "sha256": "5a937e821f50faf4c31f71cee6600a49f881844f827a3cf033b438330b1c04b4",
        "size": 218713,
        "pointer_blob": "4e8f7e3ceaf13b9dd8dd9df05d3ebe66a938c39b",
    },
    "th-TH": {
        "sha256": "5d9ad9ffabf6e1d0deb7227e44c0b3735e144262114f108bedd0635b25801da9",
        "size": 287967,
        "pointer_blob": "ddffa2174ebe3698f7105dc12bc711dc084df8bc",
    },
    "ur-PK": {
        "sha256": "e18a17a7f367b6b7e02aee8024c311d353bacc6d40ae9ca900b77d24fca677c5",
        "size": 261660,
        "pointer_blob": "beb5e992495802827e210e3ac3fec1dc9dc493d4",
    },
}
_TEST_ROWS_PER_LOCALE = 2974
_TRAIN_IDS_FILE_SHA256 = "fcb3ace413e2c44696c9290d4054ba99aa4f990e32be26bcde29db4750e156af"
_EXPANDED_TRAIN_IDS_FILE_SHA256 = "c1aea4f5ced94fe69511503ceeb6341f98eaf039c3c29016251bd21981826a10"
_TRAIN_ID_MANIFESTS = {_TRAIN_IDS_FILE_SHA256: 900, _EXPANDED_TRAIN_IDS_FILE_SHA256: 1500}
_VALIDATION_IDS = 2033
_VALIDATION_IDS_SHA256 = "7d26aba2ce2051c11e1c230acce4d45a4f8d6e5fcce2878db59dbf0c1fa69491"
_SCORER_SOURCE_SHA256 = "09b0b1e95f3b068018f2b4d17259dd191f1dbb0a6ca68fb0ac4510d0b9d8e35a"
_POLICIES = {"compact": False, "schema-example": True}


class HoldoutInstrumentError(ValueError):
    """A frozen data or scoring condition failed before model comparisons."""


def _digest(raw):
    return hashlib.sha256(raw).hexdigest()


def _train_id_count(manifest_sha256):
    if not isinstance(manifest_sha256, str) or manifest_sha256 not in _TRAIN_ID_MANIFESTS:
        raise HoldoutInstrumentError("Training source-ID manifest is outside the frozen provenance whitelist")
    return _TRAIN_ID_MANIFESTS[manifest_sha256]


def protocol_manifest(train_id_manifest_sha256=_TRAIN_IDS_FILE_SHA256):
    """Return the complete preregistered protocol without opening any dataset files."""
    return {
        "role": "final_evaluation_only",
        "dataset": massive_dev.DATASET,
        "dataset_version": "1.1",
        "dataset_revision": massive_dev.REVISION,
        "dataset_license": "CC BY 4.0",
        "partition": "test",
        "test_shards": _TEST_SHARDS,
        "locales": massive_dev.FINAL_TEST_LOCALES,
        "publisher_metadata": f"https://huggingface.co/api/datasets/{massive_dev.DATASET}/tree/{massive_dev.REVISION}",
        "publisher_lfs_oid_sha256": True,
        "full_validation_source_id_count": _VALIDATION_IDS,
        "full_validation_source_id_sha256": _VALIDATION_IDS_SHA256,
        "training_source_id_count": _train_id_count(train_id_manifest_sha256),
        "train_id_manifest_sha256": train_id_manifest_sha256,
        "scorer_source_sha256": _SCORER_SOURCE_SHA256,
        "official_test_rows_per_locale": _TEST_ROWS_PER_LOCALE,
        "selection_salt": massive_dev.SALT,
        "selection": "Intent round robin of salted source IDs within each locale and slot-count stratum",
        "slot_count_strata": [0, 1, "2+"],
        "per_locale_per_stratum": massive_dev.FINAL_PER_STRATUM,
        "selected_cases": len(_TEST_SHARDS) * 3 * massive_dev.FINAL_PER_STRATUM,
        "deduplication": ["original SLURP source ID", "raw utterance after Unicode NFC"],
        "final_eval_seeds": massive_dev.FINAL_SEEDS,
        "policy_system_sha256": {
            name: _digest(prompt_packet((), example=example)["system"].encode()) for name, example in _POLICIES.items()
        },
        "metrics": "joint intent plus exact slot multiset; intent, slot exact, and micro slot F1 separately",
        "malformed_annotation": "stop before any model evaluation and report an instrument error",
    }


def protocol_sha256(train_id_manifest_sha256=_TRAIN_IDS_FILE_SHA256):
    """Return the hash to store in the candidate lock's panel_sha256 field."""
    return _digest(massive_dev._json_bytes(protocol_manifest(train_id_manifest_sha256)))


def _verify_lock(lock):
    manifest_sha256 = lock.get("train_id_manifest_sha256")
    if (
        lock.get("panel_sha256") != protocol_sha256(manifest_sha256)
        or lock.get("seeds") != list(massive_dev.FINAL_SEEDS)
        or lock.get("primary_policy") not in _POLICIES
        or re.fullmatch(r"[0-9a-f]{64}", str(lock.get("adapter_sha256"))) is None
    ):
        raise HoldoutInstrumentError(
            "Candidate lock does not bind the frozen adapter, protocol, training IDs, policy, and seeds"
        )
    return manifest_sha256


def _load_train_ids(path, manifest_sha256):
    expected_count = _train_id_count(manifest_sha256)
    raw = Path(path).read_bytes()
    if _digest(raw) != manifest_sha256:
        raise HoldoutInstrumentError("Training source-ID manifest differs from the frozen release")
    source_ids = json.loads(raw)["source_ids"]
    if (
        not isinstance(source_ids, list)
        or len(source_ids) != expected_count
        or any(not isinstance(value, str) or not value for value in source_ids)
        or len(set(source_ids)) != expected_count
    ):
        raise HoldoutInstrumentError(f"Training manifest does not contain {expected_count} unique original source IDs")
    return set(source_ids)


def _load_validation_ids(directory):
    sources = [
        {case.source_id for case in massive_dev._read_validation(locale, directory)}
        for locale in massive_dev.DEV_LOCALES
    ]
    first = sources[0]
    if (
        len(first) != _VALIDATION_IDS
        or _digest(massive_dev._json_bytes(sorted(first))) != _VALIDATION_IDS_SHA256
        or any(source != first for source in sources[1:])
    ):
        raise HoldoutInstrumentError("Full validation source-ID sets differ from their frozen receipt")
    return first


def _parse_case(locale, row, labels):
    identifier = row.get("id")
    utterance = row.get("utt")
    intent = row.get("intent")
    if (
        row.get("locale") != locale
        or row.get("partition") != "test"
        or not isinstance(identifier, str)
        or not identifier
        or not isinstance(utterance, str)
        or not utterance.strip()
        or type(intent) is not int
        or not 0 <= intent < len(labels)
    ):
        raise HoldoutInstrumentError(f"Unexpected final selector metadata for {locale} / {identifier}")
    try:
        slots = massive_dev.annotation_slots(row["annot_utt"], utterance)
    except (KeyError, TypeError, ValueError) as error:
        raise HoldoutInstrumentError(
            f"Invalid literal slot annotation in {locale} / source ID {identifier}"
        ) from error
    if any(name not in massive_dev.SLOT_TYPES for name, _ in slots):
        raise HoldoutInstrumentError(f"Unknown final slot type for {locale} / source ID {identifier}")
    return MassiveCase(f"{locale}:{identifier}", locale, locale, identifier, utterance, labels[intent], slots)


def _read_test(locale, directory):
    metadata = _TEST_SHARDS[locale]
    name = f"{locale}/massive-test.parquet"
    if directory is None:
        endpoint = f"https://huggingface.co/datasets/{massive_dev.DATASET}/resolve/{massive_dev.REVISION}/{name}"
        request = Request(endpoint, headers={"User-Agent": "halo-massive-final/1"})
        with urlopen(request, timeout=30) as response:
            raw = response.read(metadata["size"] + 1)
    else:
        with (Path(directory) / name).open("rb") as stream:
            raw = stream.read(metadata["size"] + 1)
    if len(raw) != metadata["size"] or _digest(raw) != metadata["sha256"]:
        raise HoldoutInstrumentError(f"Test shard does not match publisher LFS metadata for {locale}")
    table = parquet.read_table(io.BytesIO(raw), columns=list(massive_dev._FIELDS))
    features = json.loads(table.schema.metadata[b"huggingface"])["info"]["features"]
    labels = features["intent"]["names"]
    if tuple(sorted(labels)) != massive_dev.INTENTS or table.num_rows != _TEST_ROWS_PER_LOCALE:
        raise HoldoutInstrumentError(f"Unexpected taxonomy or source row count for {locale}")
    cases = tuple(_parse_case(locale, row, labels) for row in table.to_pylist())
    if len({case.source_id for case in cases}) != len(cases):
        raise HoldoutInstrumentError(f"The final shard repeats an original source ID within {locale}")
    return cases


def _verify_partition_ids(shards, train_ids, validation_ids):
    first = {case.source_id for case in shards[massive_dev.FINAL_TEST_LOCALES[0]]}
    if any({case.source_id for case in rows} != first for rows in shards.values()):
        raise HoldoutInstrumentError("Final locale shards disagree on the complete set of parallel source IDs")
    if first & (train_ids | validation_ids):
        raise HoldoutInstrumentError("Final partition overlaps training or validation global source IDs")


def _select(shards):
    used_ids, used_text = set(), set()
    selected = []
    count = massive_dev.FINAL_PER_STRATUM
    for locale in massive_dev.FINAL_TEST_LOCALES:
        for bucket in range(3):
            initially = len(selected)
            for case in massive_dev._round_robin(shards[locale], bucket):
                normalized = unicodedata.normalize("NFC", case.utterance)
                if case.source_id in used_ids or normalized in used_text:
                    continue
                selected.append(case)
                used_ids.add(case.source_id)
                used_text.add(normalized)
                if len(selected) == initially + count:
                    break
            if len(selected) != initially + count:
                raise HoldoutInstrumentError(
                    f"Cannot form the complete fixed final stratum for {locale} / slots {bucket}"
                )
    return tuple(selected)


def build_cases(*, candidate_lock, train_id_manifest, directory=None, validation_dir=None):
    """Read and validate the sealed panel only after a verified candidate-lock contract."""
    lock = json.loads(Path(candidate_lock).read_text())
    manifest_sha256 = _verify_lock(lock)
    if _digest(Path(massive_dev.__file__).read_bytes()) != _SCORER_SOURCE_SHA256:
        raise HoldoutInstrumentError("Shared prompt and scorer source differ from the preregistered revision")
    train_ids = _load_train_ids(train_id_manifest, manifest_sha256)
    validation_ids = _load_validation_ids(validation_dir)
    if train_ids & validation_ids:
        raise HoldoutInstrumentError("Training source IDs overlap official validation")
    shards = {locale: _read_test(locale, directory) for locale in massive_dev.FINAL_TEST_LOCALES}
    _verify_partition_ids(shards, train_ids, validation_ids)
    cases = _select(shards)
    massive_dev._audit_cases(cases)
    return cases


def _invented_shards():
    shards = {}
    for locale in massive_dev.FINAL_TEST_LOCALES:
        cases = []
        for bucket in range(3):
            for index in range(30):
                identifier = f"invented-{bucket}-{index}"
                utterance = f"made-up audit text {locale} {bucket} {index}"
                if index == 0:
                    utterance = "decomposition e\u0301" if locale == "th-TH" else "decomposition é"
                slots = tuple(("time", "audit") for _ in range(bucket))
                cases.append(
                    MassiveCase(
                        f"{locale}:{identifier}",
                        locale,
                        locale,
                        identifier,
                        utterance,
                        massive_dev.INTENTS[index],
                        slots,
                    )
                )
        shards[locale] = tuple(cases)
    return shards


def synthetic_controls():
    """Verify sampling and failure gates from invented rows without opening any release shard."""
    shards = _invented_shards()
    _verify_partition_ids(shards, {"other-train"}, {"other-validation"})
    picked = _select(shards)
    reordered = {locale: tuple(reversed(rows)) for locale, rows in shards.items()}
    ids = {case.source_id for case in picked}
    exact = {unicodedata.normalize("NFC", case.utterance) for case in picked}
    strata = Counter((case.locale, min(len(case.slots), 2)) for case in picked)
    if (
        picked != _select(reordered)
        or len(ids) != len(picked)
        or len(exact) != len(picked)
        or len(strata) != 9
        or set(strata.values()) != {massive_dev.FINAL_PER_STRATUM}
    ):
        raise HoldoutInstrumentError("Synthetic panel was not deterministic, unique, and fully balanced")

    lock = {
        "panel_sha256": protocol_sha256(),
        "seeds": list(massive_dev.FINAL_SEEDS),
        "primary_policy": "compact",
        "train_id_manifest_sha256": _TRAIN_IDS_FILE_SHA256,
        "adapter_sha256": "5" * 64,
    }
    _verify_lock(lock)
    expanded = {
        **lock,
        "panel_sha256": protocol_sha256(_EXPANDED_TRAIN_IDS_FILE_SHA256),
        "train_id_manifest_sha256": _EXPANDED_TRAIN_IDS_FILE_SHA256,
    }
    _verify_lock(expanded)
    failures = (
        lambda: _verify_lock({**lock, "adapter_sha256": ""}),
        lambda: _verify_lock({**lock, "train_id_manifest_sha256": "0" * 64}),
        lambda: _verify_lock({**lock, "train_id_manifest_sha256": expanded["train_id_manifest_sha256"]}),
        lambda: _verify_lock({**expanded, "train_id_manifest_sha256": lock["train_id_manifest_sha256"]}),
        lambda: _verify_partition_ids(shards, {"invented-0-1"}, set()),
        lambda: _verify_partition_ids(shards, set(), {"invented-0-1"}),
        lambda: _select({**shards, "th-TH": tuple(case for case in shards["th-TH"] if case.slots)}),
        lambda: _parse_case(
            "fi-FI",
            {
                "id": "invented",
                "locale": "fi-FI",
                "partition": "test",
                "intent": 0,
                "utt": "one",
                "annot_utt": "[time: missing]",
            },
            massive_dev.INTENTS,
        ),
    )
    for attempt in failures:
        try:
            attempt()
        except HoldoutInstrumentError:
            continue
        raise HoldoutInstrumentError("A synthetic negative instrument control was accepted")
    return {
        "invented_cases_selected": len(picked),
        "balanced_strata": len(strata),
        "negative_controls_rejected": len(failures),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--train-id-manifest-sha256",
        choices=sorted(_TRAIN_ID_MANIFESTS),
        default=_TRAIN_IDS_FILE_SHA256,
        help="Choose the training-ID provenance for the metadata receipt",
    )
    parser.add_argument("--self-test", action="store_true", help="Run invented controls without opening dataset files")
    args = parser.parse_args()
    manifest_sha256 = args.train_id_manifest_sha256
    output = {"protocol_sha256": protocol_sha256(manifest_sha256), "manifest": protocol_manifest(manifest_sha256)}
    if args.self_test:
        output["synthetic_controls"] = synthetic_controls()
    sys.stdout.buffer.write(massive_dev._json_bytes(output))


if __name__ == "__main__":
    main()
