"""Build a train-only, execution-checked SQLite SFT subset from official Spider 1.0."""

import argparse
import hashlib
import json
import re
import shutil
import sqlite3
import sys
import tempfile
import time
import zipfile
from collections import Counter
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path

from competition.recovery.training.tokenizer_contract import ASSISTANT_MARKER, validate_tokenizer_rows
from competition.scientific.pilot.preference_data import load_pinned_tokenizer

SYSTEM = (
    "Write one read-only SQLite SELECT statement that answers the question using the given schema. "
    "Return only the SQL statement, with no Markdown or explanation."
)
PROJECT_URL = "https://yale-lily.github.io/spider"
OFFICIAL_ARCHIVE_URL = "https://drive.google.com/file/d/1403EGqzIDoHMdQF4c9Bkyl7dZLZ5Wt6J/view"
SPIDER_ARCHIVE_SHA256 = "00636695dabed6b5f4b8328a16b13e069a2f16591d5efcce57660669c85b121b"
DATA_SHA256 = "4e311341e13fb4981290e69f7d156bb9bfafd4b1e13b211a3dc81f7eab0c1d49"
TRAIN_MEMBER = "spider_data/train_spider.json"
LICENSE_URL = "https://creativecommons.org/licenses/by-sa/4.0/"
PAPER_URL = "https://aclanthology.org/D18-1425/"
SALT = "halo-spider-train-v1"
TARGET_ROWS = 600
MAX_LENGTH = 1024
MAX_DB_ROWS = 32
MAX_TEMPLATE_ROWS = 2
MAX_RESULT_ROWS = 4096
MAX_VM_CALLBACKS = 2500
VM_CALLBACK_INTERVAL = 1000
GOALS = {
    "set_operation": 45,
    "nested": 55,
    "grouped": 115,
    "join": 155,
    "ordered": 80,
    "aggregate": 65,
    "filter": 60,
    "projection": 25,
}
# Positive allowlist selected outside the six independently authored evaluation domains.
DATABASES = (
    "assets_maintenance",
    "body_builder",
    "cinema",
    "climbing",
    "coffee_shop",
    "company_office",
    "device",
    "entertainment_awards",
    "film_rank",
    "formula_1",
    "game_1",
    "gymnast",
    "machine_repair",
    "manufactory_1",
    "movie_1",
    "music_1",
    "music_2",
    "music_4",
    "musical",
    "party_host",
    "product_catalog",
    "race_track",
    "soccer_2",
    "sports_competition",
    "store_product",
    "swimming",
    "theme_gallery",
    "tracking_orders",
    "tracking_software_problems",
    "wedding",
    "wine_1",
    "wrestler",
)
FUNCTIONS = frozenset(
    (
        "avg",
        "count",
        "sum",
        "min",
        "max",
        "round",
        "length",
        "lower",
        "upper",
        "abs",
        "trim",
        "substr",
        "substring",
        "coalesce",
        "ifnull",
        "nullif",
        "replace",
        "date",
        "datetime",
        "strftime",
        "julianday",
        "like",
        "glob",
        "instr",
        "typeof",
        "total",
        "group_concat",
        "printf",
    )
)
SQL_START = re.compile(r"^(?:SELECT|WITH)\b", re.IGNORECASE)


@dataclass(frozen=True)
class Candidate:
    row: dict
    operation: str
    template: tuple[str, ...]
    result_rows: int
    result_columns: int
    result_sha256: str


def digest(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def file_digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def jsonl_bytes(rows):
    return b"".join((json.dumps(row, sort_keys=True) + "\n").encode() for row in rows)


def rank(row_id: str) -> str:
    return digest(f"{SALT}:{row_id}".encode())


def operation_for(template: tuple[str, ...]) -> str:
    terms = set(template)
    if terms & {"union", "except", "intersect"}:
        return "set_operation"
    if template.count("select") > 1:
        return "nested"
    if terms & {"group", "having"}:
        return "grouped"
    if "join" in terms:
        return "join"
    if "order" in terms:
        return "ordered"
    if terms & {"avg", "count", "max", "min", "sum"}:
        return "aggregate"
    return "filter" if "where" in terms else "projection"


def sqlite_connection(path: Path):
    connection = sqlite3.connect(f"{path.resolve().as_uri()}?mode=ro&immutable=1", uri=True)
    connection.execute("PRAGMA query_only = ON")
    return connection


def describe(connection) -> tuple[str, frozenset[str]]:
    definitions = connection.execute(
        "SELECT name, sql FROM sqlite_master WHERE type = 'table' AND name NOT GLOB 'sqlite_*' ORDER BY name COLLATE BINARY"
    ).fetchall()
    if not definitions or any(not ddl for _, ddl in definitions):
        raise ValueError("Official schema has missing CREATE TABLE definitions")
    return "\n".join(ddl.strip().rstrip(";") + ";" for _, ddl in definitions), frozenset(
        name for name, _ in definitions
    )


def query_authorizer(tables):
    def authorize(action, first, second, database, _trigger):
        allowed = (
            action in (sqlite3.SQLITE_SELECT, sqlite3.SQLITE_RECURSIVE)
            or (action == sqlite3.SQLITE_READ and first in tables and database in (None, "main"))
            or (action == sqlite3.SQLITE_FUNCTION and second in FUNCTIONS)
        )
        return sqlite3.SQLITE_OK if allowed else sqlite3.SQLITE_DENY

    return authorize


def run_query(connection, query: str) -> tuple[int, int, str]:
    if not SQL_START.match(query):
        raise ValueError("not_a_select")
    remaining = MAX_VM_CALLBACKS

    def progress():
        nonlocal remaining
        remaining -= 1
        return remaining <= 0

    connection.set_progress_handler(progress, VM_CALLBACK_INTERVAL)
    try:
        cursor = connection.execute(query)
        result = cursor.fetchmany(MAX_RESULT_ROWS + 1)
        if len(result) > MAX_RESULT_ROWS:
            raise ValueError("result_row_cap")
        serial = sorted(
            json.dumps(row, ensure_ascii=True, default=lambda value: {"blob_hex": value.hex()}) for row in result
        )
        return len(result), len(cursor.description), digest(jsonl_bytes(serial))
    finally:
        connection.set_progress_handler(None, 0)


def row_for(db: str, index: int, schema: str, question: str, query: str, operation: str) -> dict:
    return {
        "id": f"spider-train:{db}:{index:04d}",
        "family": db,
        "kind": "text-to-sql",
        "operation": operation,
        "prompt": [
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": f"SQLite schema\n{schema}\n\nQuestion\n{question}"},
            {"role": "assistant", "content": query},
        ],
    }


def tokenizer_length(row, tokenizer) -> int:
    messages = row["prompt"]
    rendered = tokenizer.apply_chat_template(messages, tokenize=False)
    return len(tokenizer.encode(rendered, add_special_tokens=False))


def inspect_candidates(archive: Path, tokenizer):
    if file_digest(archive) != SPIDER_ARCHIVE_SHA256:
        raise ValueError("Spider archive bytes differ from the official source pin")
    with zipfile.ZipFile(archive) as source, tempfile.TemporaryDirectory(prefix="spider-train-") as scratch:
        raw_train = source.read(TRAIN_MEMBER)
        official = json.loads(raw_train)
        if len(official) != 7000 or not set(DATABASES) <= {row["db_id"] for row in official}:
            raise ValueError("The official labeled training split differs from its recorded identity")
        pool, rejected, schemas = [], [], {}
        seen_queries, seen_prompts = set(), set()
        eligible = [(index, record) for index, record in enumerate(official) if record["db_id"] in DATABASES]
        indexed = {db: [] for db in DATABASES}
        for index, record in eligible:
            indexed[record["db_id"]].append((index, record))
        for db in DATABASES:
            path = Path(scratch) / f"{db}.sqlite"
            with source.open(f"spider_data/database/{db}/{db}.sqlite") as zipped, path.open("xb") as destination:
                shutil.copyfileobj(zipped, destination)
            with closing(sqlite_connection(path)) as connection:
                schema, tables = describe(connection)
                schemas[db] = {"database_sha256": file_digest(path), "schema_sha256": digest(schema.encode())}
                connection.set_authorizer(query_authorizer(tables))
                for index, record in sorted(indexed[db], key=lambda item: rank(f"{db}:{item[0]}")):
                    query = record["query"].strip()
                    question = record["question"].strip()
                    template = tuple(token.casefold() for token in record["query_toks_no_value"])
                    actual_tokens = tuple(record["query_toks"])
                    row = row_for(db, index, schema, question, query, operation_for(template))
                    row_id = row["id"]
                    sql_key = (db, actual_tokens)
                    q_key = (db, " ".join(question.casefold().split()))
                    if not question or not query:
                        rejected.append({"id": row_id, "reason": "empty_annotation"})
                    elif sql_key in seen_queries or q_key in seen_prompts:
                        rejected.append({"id": row_id, "reason": "exact_query_or_question_duplicate"})
                    elif tokenizer_length(row, tokenizer) > MAX_LENGTH:
                        rejected.append({"id": row_id, "reason": "token_length"})
                    else:
                        try:
                            result = run_query(connection, query)
                        except sqlite3.Error as error:
                            reason = "sqlite_authorizer" if str(error) == "not authorized" else "sqlite_execution"
                            rejected.append({"id": row_id, "reason": reason, "error": str(error)})
                            continue
                        except ValueError as error:
                            rejected.append({"id": row_id, "reason": str(error)})
                            continue
                        seen_queries.add(sql_key)
                        seen_prompts.add(q_key)
                        pool.append(Candidate(row, operation_for(template), template, *result))
        return pool, rejected, schemas, digest(raw_train), len(eligible)


def select_candidates(pool: list[Candidate]) -> list[Candidate]:
    """Stratify complexity while spreading rows across databases and capping repeated templates."""
    counts, templates = Counter(), Counter()
    selected, used = [], set()
    ordered = sorted(pool, key=lambda item: rank(item.row["id"]))

    def take(operation=None):
        eligible = (
            item
            for item in ordered
            if (operation is None or item.operation == operation)
            and item.row["id"] not in used
            and counts[item.row["family"]] < MAX_DB_ROWS
            and templates[(item.row["family"], item.template)] < MAX_TEMPLATE_ROWS
        )
        candidate = min(eligible, key=lambda item: counts[item.row["family"]], default=None)
        if candidate is None:
            return False
        row = candidate.row
        selected.append(candidate)
        used.add(row["id"])
        counts[row["family"]] += 1
        templates[(row["family"], candidate.template)] += 1
        return True

    for operation, desired in GOALS.items():
        for _ in range(desired):
            if not take(operation):
                break
    while len(selected) < TARGET_ROWS:
        if not take():
            raise ValueError(f"Reached only {len(selected)} valid rows under the frozen selection rules")
    return sorted(selected, key=lambda item: rank(item.row["id"]))


def prepare(archive: Path, tokenizer):
    """Return canonical rows and a full licensing and execution receipt."""
    started = time.monotonic()
    pool, rejected, schemas, train_sha, eligible_count = inspect_candidates(archive, tokenizer)
    data = select_candidates(pool)
    rows = [item.row for item in data]
    train_data_sha = digest(jsonl_bytes(rows))
    if train_data_sha != DATA_SHA256:
        raise ValueError(f"The verified SQL training subset changed: {train_data_sha}")
    tokenizer_receipt = validate_tokenizer_rows(rows, tokenizer, MAX_LENGTH, ASSISTANT_MARKER)
    families = dict(sorted(Counter(row["family"] for row in rows).items()))
    validation = {
        "official_split_total": 7000,
        "allowlisted_source_rows": eligible_count,
        "executable_unique_pool_rows": len(pool),
        "selected_executable_rows": len(rows),
        "selected_nonempty_results": sum(item.result_rows > 0 for item in data),
        "selected_max_result_rows": max(item.result_rows for item in data),
        "rejection_counts": dict(sorted(Counter(item["reason"] for item in rejected).items())),
        "rejected_rows": rejected,
        "unused_eligible_pool_rows": len(pool) - len(rows),
        "sqlite": sqlite3.sqlite_version,
        "result_row_cap": MAX_RESULT_ROWS,
        "sqlite_vm_instruction_budget": VM_CALLBACK_INTERVAL * MAX_VM_CALLBACKS,
        "notes": (
            "The executable official SQL labels were not independently re-annotated for semantic intent. "
            "Read-only authorizer refusals can include valid labels using table spellings that differ in case from the DDL."
        ),
    }
    manifest = {
        "rows": len(rows),
        "train_sha256": train_data_sha,
        "provenance": {
            "dataset": "Spider 1.0",
            "attribution": "Tao Yu et al., Spider, EMNLP 2018",
            "project_url": PROJECT_URL,
            "paper_url": PAPER_URL,
            "official_archive_url": OFFICIAL_ARCHIVE_URL,
            "official_archive_sha256": SPIDER_ARCHIVE_SHA256,
            "source_member": TRAIN_MEMBER,
            "source_member_sha256": train_sha,
            "license": "CC-BY-SA-4.0",
            "license_url": LICENSE_URL,
            "modifications": "Filtered and stratified official training rows, attached actual SQLite DDL and chat formatting.",
        },
        "selection": {
            "salt": SALT,
            "database_allowlist": list(DATABASES),
            "selected_rows_by_database": families,
            "database_row_cap": MAX_DB_ROWS,
            "value_free_sql_template_cap_per_database": MAX_TEMPLATE_ROWS,
            "target_operations": GOALS,
            "selected_operations": dict(sorted(Counter(row["operation"] for row in rows).items())),
        },
        "schema_identities": {family: schemas[family] for family in families},
        "execution": validation,
        "tokenizer": tokenizer_receipt,
        "selected_receipts": [
            {
                "id": item.row["id"],
                "result_rows": item.result_rows,
                "result_columns": item.result_columns,
                "multiset_result_sha256": item.result_sha256,
            }
            for item in data
        ],
        "elapsed_cpu_wall_seconds": time.monotonic() - started,
    }
    return rows, manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True, help="Official Spider 1.0 archive")
    parser.add_argument("--tokenizer-dir", type=Path, required=True, help="Local pinned Nemotron tokenizer snapshot")
    parser.add_argument("--out", type=Path, required=True, help="Write the canonical JSONL to a new file")
    parser.add_argument("--manifest", type=Path, required=True, help="Write execution, licensing and content receipt")
    args = parser.parse_args()
    rows, manifest = prepare(args.archive, load_pinned_tokenizer(args.tokenizer_dir))
    with args.out.open("xb") as stream:
        stream.write(jsonl_bytes(rows))
    with args.manifest.open("x", encoding="utf-8") as stream:
        json.dump(manifest, stream, sort_keys=True, indent=2)
        stream.write("\n")
    summary = {
        "rows": manifest["rows"],
        "train_sha256": manifest["train_sha256"],
        "elapsed_cpu_wall_seconds": manifest["elapsed_cpu_wall_seconds"],
        "databases": len(manifest["selection"]["selected_rows_by_database"]),
        "operations": manifest["selection"]["selected_operations"],
        "rejection_counts": manifest["execution"]["rejection_counts"],
        "rendered_tokens": manifest["tokenizer"]["rendered_tokens"],
    }
    sys.stdout.write(json.dumps(summary, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
