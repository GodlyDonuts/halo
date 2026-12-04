"""Validation-only MASSIVE intent and verbatim slot evaluation."""

import argparse
import hashlib
import io
import json
import re
import sys
import unicodedata
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from urllib.request import Request, urlopen

import pyarrow.parquet as parquet

DATASET = "AmazonScience/massive"
REVISION = "d290831d292650b04db593497d5fa1b912d8a7d5"
DEV_LOCALES = ("ar-SA", "ja-JP", "tr-TR")
FINAL_TEST_LOCALES = ("fi-FI", "th-TH", "ur-PK")
TRAIN_LOCALES = ("en-US", "de-DE", "es-ES", "id-ID", "hi-IN", "sw-KE")
FINAL_SEEDS = (42, 391, 2026)
DEV_PER_STRATUM = 8
FINAL_PER_STRATUM = 8
ANSWER_TOKEN_BUDGET = 160
THINKING_TOKEN_BUDGET = 96
SALT = "halo-massive-1.1-source-disjoint-v1"
_SHARD_HASHES = {
    "ar-SA": "d37970ec59036dd52142d83e6bdde442a2cc3e44d1cff9b4182fb95e6287295c",
    "ja-JP": "711a5a280a0f384ab1e12a59b00058ab007522fa929574fcc6b839d3cdcb8a58",
    "tr-TR": "4fdacab5caf74d84ab57968855572d440b415d8eaf4262f4cb5dcec7be9d23dc",
}
_FIELDS = ("id", "locale", "partition", "intent", "utt", "annot_utt")
_ANNOTATED_SLOT = re.compile(r"\[([A-Za-z_]+)\s*:\s*([^\]\r\n]*?)\s*\]")
_LABEL = re.compile(r"[A-Za-z_]+")
_FENCE = re.compile(r"\A\s*```(?:json)?[ \t]*\r?\n(.*?)\r?\n?[ \t]*```\s*\Z", re.IGNORECASE | re.DOTALL)

INTENTS = (
    "alarm_query",
    "alarm_remove",
    "alarm_set",
    "audio_volume_down",
    "audio_volume_mute",
    "audio_volume_other",
    "audio_volume_up",
    "calendar_query",
    "calendar_remove",
    "calendar_set",
    "cooking_query",
    "cooking_recipe",
    "datetime_convert",
    "datetime_query",
    "email_addcontact",
    "email_query",
    "email_querycontact",
    "email_sendemail",
    "general_greet",
    "general_joke",
    "general_quirky",
    "iot_cleaning",
    "iot_coffee",
    "iot_hue_lightchange",
    "iot_hue_lightdim",
    "iot_hue_lightoff",
    "iot_hue_lighton",
    "iot_hue_lightup",
    "iot_wemo_off",
    "iot_wemo_on",
    "lists_createoradd",
    "lists_query",
    "lists_remove",
    "music_dislikeness",
    "music_likeness",
    "music_query",
    "music_settings",
    "news_query",
    "play_audiobook",
    "play_game",
    "play_music",
    "play_podcasts",
    "play_radio",
    "qa_currency",
    "qa_definition",
    "qa_factoid",
    "qa_maths",
    "qa_stock",
    "recommendation_events",
    "recommendation_locations",
    "recommendation_movies",
    "social_post",
    "social_query",
    "takeaway_order",
    "takeaway_query",
    "transport_query",
    "transport_taxi",
    "transport_ticket",
    "transport_traffic",
    "weather_query",
)
SLOT_TYPES = (
    "alarm_type",
    "app_name",
    "artist_name",
    "audiobook_author",
    "audiobook_name",
    "business_name",
    "business_type",
    "change_amount",
    "coffee_type",
    "color_type",
    "cooking_type",
    "currency_name",
    "date",
    "definition_word",
    "device_type",
    "drink_type",
    "email_address",
    "email_folder",
    "event_name",
    "food_type",
    "game_name",
    "game_type",
    "general_frequency",
    "house_place",
    "ingredient",
    "joke_type",
    "list_name",
    "meal_type",
    "media_type",
    "movie_name",
    "movie_type",
    "music_album",
    "music_descriptor",
    "music_genre",
    "news_topic",
    "order_type",
    "person",
    "personal_info",
    "place_name",
    "player_setting",
    "playlist_name",
    "podcast_descriptor",
    "podcast_name",
    "radio_name",
    "relation",
    "song_name",
    "sport_type",
    "time",
    "time_zone",
    "timeofday",
    "transport_agency",
    "transport_descriptor",
    "transport_name",
    "transport_type",
    "weather_descriptor",
)
SYSTEM = (
    "Parse the assistant request in its original language using the MASSIVE intent and slot catalog. Return only one JSON "
    'object with keys "intent" and "slots". Choose one intent. Each slot is a pair [type, exact text from the request]. '
    "Copy the span as written without translating, changing spelling, or inferring missing values. Retain repeated slots. "
    "Return an empty slot list if there are none.\n\n"
    f"Intent labels: {', '.join(INTENTS)}\nSlot types: {', '.join(SLOT_TYPES)}"
)
FORMAT_EXAMPLE = (
    "\n\nFormat example, made up for this instruction.\n"
    "Request: dim the lights in the west reading nook\n"
    'JSON: {"intent":"iot_hue_lightdim","slots":[["house_place","west reading nook"]]}'
)


@dataclass(frozen=True)
class MassiveCase:
    id: str
    family: str
    locale: str
    source_id: str
    utterance: str
    intent: str
    slots: tuple[tuple[str, str], ...]


def _digest(raw):
    return hashlib.sha256(raw).hexdigest()


def _nfc(value):
    return unicodedata.normalize("NFC", value)


def annotation_slots(annotated, utterance):
    """Read literal slot pairs from MASSIVE markup; keep repeated slots."""
    slots = tuple(_ANNOTATED_SLOT.findall(annotated))
    projected = _ANNOTATED_SLOT.sub(lambda match: match[2], annotated)
    if "[" in projected or "]" in projected:
        raise ValueError("Unparsed MASSIVE slot notation")
    if any(not value or _nfc(value) not in _nfc(utterance) for _, value in slots):
        raise ValueError("MASSIVE slot is not a literal utterance span")
    return slots


def _read_validation(locale, directory):
    if locale not in _SHARD_HASHES:
        raise ValueError("Only the three pinned development shards may be opened")
    name = f"{locale}/massive-validation.parquet"
    if directory is None:
        request = Request(
            f"https://huggingface.co/datasets/{DATASET}/resolve/{REVISION}/{name}",
            headers={"User-Agent": "halo-massive-dev/1"},
        )
        with urlopen(request, timeout=30) as response:
            raw = response.read(2 * 1024 * 1024 + 1)
    else:
        raw = (directory / name).read_bytes()
    if _digest(raw) != _SHARD_HASHES[locale]:
        raise ValueError(f"Validation shard hash differs for {locale}")
    table = parquet.read_table(io.BytesIO(raw), columns=list(_FIELDS))
    features = json.loads(table.schema.metadata[b"huggingface"])["info"]["features"]
    labels = features["intent"]["names"]
    if tuple(sorted(labels)) != INTENTS or len(labels) != 60:
        raise ValueError("The canonical MASSIVE intent taxonomy differs")
    if table.num_rows != 2033:
        raise ValueError(f"Unexpected development row count for {locale}")
    cases = []
    for row in table.to_pylist():
        identifier, utterance = row["id"], row["utt"]
        if row["locale"] != locale or row["partition"] != "dev" or not isinstance(identifier, str):
            raise ValueError("A row does not belong to its official locale and development split")
        slots = annotation_slots(row["annot_utt"], utterance)
        if any(name not in SLOT_TYPES for name, _ in slots):
            raise ValueError("Unexpected slot type in the frozen taxonomy")
        cases.append(
            MassiveCase(f"{locale}:{identifier}", locale, locale, identifier, utterance, labels[row["intent"]], slots)
        )
    if len({case.source_id for case in cases}) != len(cases):
        raise ValueError(f"Repeated source IDs within validation locale {locale}")
    return tuple(cases)


def _priority(value):
    return _digest(f"{SALT}:{value}".encode())


def _round_robin(cases, bucket):
    intents = defaultdict(list)
    for case in cases:
        if min(len(case.slots), 2) == bucket:
            intents[case.intent].append(case)
    order = sorted(intents, key=lambda intent: _priority(f"{bucket}:{intent}"))
    pending = [iter(sorted(intents[intent], key=lambda case: _priority(case.id))) for intent in order]
    while pending:
        remaining = []
        for group in pending:
            case = next(group, None)
            if case is not None:
                remaining.append(group)
                yield case
        pending = remaining


def _select(shards):
    exact = set()
    source_ids = set()
    selected = []
    for locale in DEV_LOCALES:
        for bucket in range(3):
            taken = 0
            for case in _round_robin(shards[locale], bucket):
                utterance = _nfc(case.utterance)
                if case.source_id in source_ids or utterance in exact:
                    continue
                selected.append(case)
                source_ids.add(case.source_id)
                exact.add(utterance)
                taken += 1
                if taken == DEV_PER_STRATUM:
                    break
            if taken != DEV_PER_STRATUM:
                raise ValueError(f"Insufficient distinct source rows for {locale} / slot bucket {bucket}")
    return tuple(selected)


def build_cases(directory=None):
    """Build the fixed validation cases without downloading or reading another partition."""
    return _select({locale: _read_validation(locale, directory) for locale in DEV_LOCALES})


def prompt_packet(cases, *, example=False):
    """Expose only locale, raw utterance and stable case identities to model evaluation."""
    return {
        "system": SYSTEM + (FORMAT_EXAMPLE if example else ""),
        "cases": [
            {
                "id": case.id,
                "family": case.family,
                "locale": case.locale,
                "source_id": case.source_id,
                "user": f"Locale: {case.locale}\nRequest: {case.utterance}",
            }
            for case in cases
        ],
    }


def _unique_object(pairs):
    value = dict(pairs)
    if len(value) != len(pairs):
        raise ValueError("Duplicate JSON object key")
    return value


def _parse(answer):
    if not isinstance(answer, str) or len(answer) > 8192:
        raise ValueError("Answer is not bounded text")
    fence = _FENCE.fullmatch(answer)
    parsed = json.loads(fence[1] if fence else answer, object_pairs_hook=_unique_object)
    if not isinstance(parsed, dict) or set(parsed) != {"intent", "slots"}:
        raise ValueError("Expected exactly intent and slots keys")
    intent, slots = parsed["intent"], parsed["slots"]
    if not isinstance(intent, str) or not _LABEL.fullmatch(intent) or not isinstance(slots, list):
        raise ValueError("Expected a label and slot list")
    pairs = []
    for pair in slots:
        if not isinstance(pair, list) or len(pair) != 2 or any(not isinstance(value, str) for value in pair):
            raise ValueError("Expected [slot type, literal span] strings")
        name, span = pair
        if not _LABEL.fullmatch(name) or not span.strip():
            raise ValueError("Empty or malformed slot label or span")
        pairs.append((name, _nfc(span)))
    return intent, Counter(pairs)


def score_candidate(answer, case):
    """Score strict JSON intent and exact typed slot values as a multiset."""
    expected = Counter((name, _nfc(span)) for name, span in case.slots)
    try:
        intent, observed = _parse(answer)
    except (ValueError, RecursionError):
        return {
            "valid": False,
            "pass": False,
            "intent_pass": False,
            "slots_pass": False,
            "slot_tp": 0,
            "slot_fp": 0,
            "slot_fn": expected.total(),
        }
    intent_pass = intent == case.intent
    slots_pass = observed == expected
    return {
        "valid": True,
        "pass": intent_pass and slots_pass,
        "intent_pass": intent_pass,
        "slots_pass": slots_pass,
        "slot_tp": (observed & expected).total(),
        "slot_fp": (observed - expected).total(),
        "slot_fn": (expected - observed).total(),
    }


def _json_bytes(value):
    return (json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n").encode()


def _audit_cases(cases):
    for case in cases:
        correct = json.dumps({"intent": case.intent, "slots": case.slots}, ensure_ascii=False, separators=(",", ":"))
        reordered = json.dumps({"intent": case.intent, "slots": list(reversed(case.slots))}, ensure_ascii=False)
        if (
            not score_candidate(correct, case)["pass"]
            or not score_candidate(f"```json\n{reordered}\n```", case)["pass"]
        ):
            raise ValueError(f"Valid semantic control rejected for {case.id}")
        another = next(intent for intent in INTENTS if intent != case.intent)
        wrong_intent = score_candidate(json.dumps({"intent": another, "slots": case.slots}), case)
        wrong_slots = score_candidate(
            json.dumps({"intent": case.intent, "slots": [*case.slots, ["person", "unseen span"]]}), case
        )
        duplicate_key = correct.replace('"intent":', f'"intent":"{another}","intent":', 1)
        if (
            wrong_intent["pass"]
            or not wrong_intent["slots_pass"]
            or wrong_slots["pass"]
            or not wrong_slots["intent_pass"]
        ):
            raise ValueError(f"Incorrect semantic separation for {case.id}")
        if score_candidate(duplicate_key, case)["valid"]:
            raise ValueError(f"Duplicate JSON key was accepted for {case.id}")


def _audit(cases, shards, train_ids):
    _audit_cases(cases)
    source_sets = {locale: {case.source_id for case in rows} for locale, rows in shards.items()}
    first = source_sets[DEV_LOCALES[0]]
    if any(ids != first for ids in source_sets.values()):
        raise ValueError("Validation shards differ in global source IDs")
    if train_ids is not None and first & train_ids:
        raise ValueError("Training and validation overlap by global utterance source ID")
    return {
        "role": "development_only",
        "dataset": DATASET,
        "revision": REVISION,
        "license": "CC BY 4.0",
        "validation_shards": _SHARD_HASHES,
        "development_locales": DEV_LOCALES,
        "unopened_final_locales": FINAL_TEST_LOCALES,
        "training_locales": TRAIN_LOCALES,
        "selection_salt": SALT,
        "slot_buckets": [0, 1, "2+"],
        "development_per_locale_and_slot_bucket": DEV_PER_STRATUM,
        "final_per_locale_and_slot_bucket": FINAL_PER_STRATUM,
        "final_seeds": FINAL_SEEDS,
        "validation_source_ids": len(first),
        "validation_source_id_sha256": _digest(_json_bytes(sorted(first))),
        "train_source_ids_checked": None if train_ids is None else len(train_ids),
        "source_id_overlap_with_training": None if train_ids is None else 0,
        "cases": len(cases),
        "selected_source_ids": len({case.source_id for case in cases}),
        "per_locale": dict(sorted(Counter(case.locale for case in cases).items())),
        "unique_intents": len({case.intent for case in cases}),
        "control_pairs_checked": len(cases),
        "compact_prompt_packet_sha256": _digest(_json_bytes(prompt_packet(cases))),
        "example_prompt_packet_sha256": _digest(_json_bytes(prompt_packet(cases, example=True))),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--validation-dir", type=Path, help="Use local copies of the three immutable validation shards"
    )
    parser.add_argument(
        "--train-id-manifest", type=Path, help="Verify training ID exclusion against all validation rows"
    )
    parser.add_argument("--prompt-only", action="store_true", help="Emit the model-facing packet without references")
    parser.add_argument("--example", action="store_true", help="Include one original format example")
    args = parser.parse_args()
    shards = {locale: _read_validation(locale, args.validation_dir) for locale in DEV_LOCALES}
    cases = _select(shards)
    train_ids = None
    if args.train_id_manifest:
        ids = json.loads(args.train_id_manifest.read_text())["source_ids"]
        if not isinstance(ids, list) or not ids or any(not isinstance(value, str) for value in ids):
            raise ValueError("The training manifest must identify source IDs as a list of strings")
        train_ids = set(ids)
    receipt = _audit(cases, shards, train_ids)
    sys.stdout.buffer.write(_json_bytes(prompt_packet(cases, example=args.example) if args.prompt_only else receipt))


if __name__ == "__main__":
    main()
