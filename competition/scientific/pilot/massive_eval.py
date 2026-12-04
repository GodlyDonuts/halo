"""Evaluate Nemotron intent and literal slot extraction on frozen multilingual utterances."""

import argparse
import hashlib
import importlib
import json
import time
from pathlib import Path

import torch
from transformers import AutoTokenizer, GenerationConfig

from competition.scientific.pilot import massive_dev
from competition.scientific.pilot.evaluate import (
    add_weights_arguments,
    answer_for,
    inference_checkpoint,
    load_model,
    prewarm_public_base,
)
from competition.scientific.pilot.general_regression import score_general, write_json
from competition.scientific.pilot.massive_report import generation_metrics
from competition.scientific.training.check_adapter import MODEL, REVISION

POLICIES = {"compact": 160, "schema-example": 160}
DEFAULT_SEEDS = [42]
FINAL_SEEDS = [42, 391, 2026]
INFERENCE_FILES = {
    "adapter_config.json",
    "adapter_model.safetensors",
    "chat_template.jinja",
    "router_balancing_biases.pt",
    "tokenizer.json",
    "tokenizer_config.json",
}
DEVELOPMENT_PACKETS = {
    "compact": "aa40b85b423dcd65fe063bc87254a7379d43c75f8b3eef8e1d2fdce2857d1cde",
    "schema-example": "5543e51a663d543dd9e45a52849d00e954ded1faf58841e61576f9fcad926e63",
}


def stable_hash(value):
    raw = json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False).encode()
    return hashlib.sha256(raw).hexdigest()


def generate_answer(model, tokenizer, case, row, system, seed, policy, config):
    messages = [{"role": "system", "content": system}, {"role": "user", "content": row["user"]}]
    prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    batch = tokenizer(prompt, return_tensors="pt", add_special_tokens=False).to(
        model.get_input_embeddings().weight.device
    )
    prefix = batch["input_ids"].shape[1]
    case_seed = int.from_bytes(hashlib.sha256(f"{seed}:{row['id']}".encode()).digest()[:4], "little")
    torch.manual_seed(case_seed)
    started = time.monotonic()
    with torch.inference_mode():
        tokens = model.generate(**batch, generation_config=config)[0, prefix:].tolist()
    duration = time.monotonic() - started
    answer = answer_for(tokens, tokenizer, reasoning=False)
    complete = bool(tokens and tokens[-1] == tokenizer.eos_token_id and answer)
    if complete:
        score = massive_dev.score_candidate(answer, case)
    else:
        score = {
            "valid": False,
            "pass": False,
            "intent_pass": False,
            "slots_pass": False,
            "slot_tp": 0,
            "slot_fp": 0,
            "slot_fn": len(case.slots),
        }
    return {
        "id": row["id"],
        "family": row["family"],
        "locale": row["locale"],
        "source_id": row["source_id"],
        "role": "intent-and-slots",
        "policy": policy,
        "seed": seed,
        "case_seed": case_seed,
        "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest(),
        "input_tokens": prefix,
        "output_tokens": len(tokens),
        "status": "complete" if complete else "generation_failure",
        "seconds": duration,
        "raw_tokens": tokens,
        "raw_text": tokenizer.decode(tokens, skip_special_tokens=False),
        "answer": answer,
        "score": score,
    }


def evaluate(model_id, output, seeds, policies, general, lock, train_id_manifest, weights):
    source = massive_dev
    if lock:
        source = importlib.import_module("competition.scientific.pilot.massive_holdout")
        if (
            hashlib.sha256(Path(source.__file__).read_bytes()).hexdigest()
            != json.loads(lock.read_bytes())["holdout_source_sha256"]
        ):
            raise ValueError("The holdout selector differs from the frozen implementation")
        cases = source.build_cases(candidate_lock=lock, train_id_manifest=train_id_manifest)
    else:
        cases = massive_dev.build_cases()
    massive_dev._audit_cases(cases)
    panels = {policy: massive_dev.prompt_packet(cases, example=policy == "schema-example") for policy in policies}
    packet_digests = {
        policy: hashlib.sha256(massive_dev._json_bytes(panel)).hexdigest() for policy, panel in panels.items()
    }
    if len(cases) != 72 or (
        not lock and any(digest != DEVELOPMENT_PACKETS[policy] for policy, digest in packet_digests.items())
    ):
        raise ValueError("The MASSIVE validation prompts differ from the frozen protocol")
    write_json(output / "panels.json", panels)
    write_json(output / "scorer_controls.json", {"cases": len(cases), "packet_sha256": packet_digests})
    tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=REVISION, trust_remote_code=False, token=False)
    started = time.monotonic()
    model = load_model(model_id)
    summary = {
        "evaluation_sha256": stable_hash(panels),
        "fixture_source_sha256": hashlib.sha256(Path(source.__file__).read_bytes()).hexdigest(),
        "weights": weights,
        "base_revision": REVISION,
        "seeds": seeds,
        "policy_tokens": {policy: POLICIES[policy] for policy in policies},
        "temperature": 0.2,
        "top_p": 0.95,
        "weight_load_seconds": time.monotonic() - started,
        "metrics": {},
    }
    with (output / "attempts.jsonl").open("x") as stream:
        for policy in policies:
            panel = panels[policy]
            config = GenerationConfig(
                max_new_tokens=POLICIES[policy],
                do_sample=True,
                temperature=summary["temperature"],
                top_p=summary["top_p"],
                eos_token_id=tokenizer.eos_token_id,
                pad_token_id=tokenizer.eos_token_id,
                use_cache=True,
            )
            attempts = []
            for seed in seeds:
                for case, row in zip(cases, panel["cases"], strict=True):
                    try:
                        record = generate_answer(model, tokenizer, case, row, panel["system"], seed, policy, config)
                    except Exception as error:
                        failed = {
                            "id": row["id"],
                            "policy": policy,
                            "seed": seed,
                            "status": "infrastructure_failure",
                            "error": type(error).__name__,
                        }
                        stream.write(json.dumps(failed) + "\n")
                        stream.flush()
                        raise
                    stream.write(json.dumps(record, allow_nan=False, ensure_ascii=False) + "\n")
                    stream.flush()
                    attempts.append(record)
            locales = sorted({record["locale"] for record in attempts})
            summary["metrics"][policy] = {
                **generation_metrics(attempts),
                "by_locale": {
                    locale: generation_metrics([r for r in attempts if r["locale"] == locale]) for locale in locales
                },
            }
    summary["attempted"] = sum(row["attempted"] for row in summary["metrics"].values())
    if lock:
        references = [
            {
                "id": case.id,
                "locale": case.locale,
                "source_id": case.source_id,
                "utterance": case.utterance,
                "intent": case.intent,
                "slots": case.slots,
            }
            for case in cases
        ]
        raw = b"".join(
            (json.dumps(row, ensure_ascii=False, sort_keys=True, allow_nan=False) + "\n").encode()
            for row in references
        )
        (output / "references.jsonl").write_bytes(raw)
        summary["references_sha256"] = hashlib.sha256(raw).hexdigest()
    if general:
        summary["general_regression"] = score_general(model, tokenizer, output / "general", final=bool(lock))
    write_json(output / "summary.json", summary)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_weights_arguments(parser)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", action="append", type=int)
    parser.add_argument("--policy", action="append", choices=tuple(POLICIES))
    parser.add_argument("--general-regression", action="store_true")
    parser.add_argument("--candidate-lock", type=Path)
    parser.add_argument("--train-id-manifest", type=Path)
    parser.add_argument("--prewarm-base", action="store_true")
    args = parser.parse_args()
    if bool(args.candidate_lock) != bool(args.train_id_manifest):
        parser.error("Provide the candidate lock and training IDs together for final evaluation")
    if args.candidate_lock:
        lock = json.loads(args.candidate_lock.read_bytes())
        if args.seed != FINAL_SEEDS or args.policy != [lock["primary_policy"]]:
            parser.error("Final evaluation requires the three fixed seeds and the locked inference policy")
        inference_sha256 = lock["inference_sha256"]
        if (
            set(inference_sha256) != INFERENCE_FILES
            or inference_sha256["adapter_model.safetensors"] != lock["adapter_sha256"]
        ):
            parser.error("The lock must bind the six exact released inference artifacts")
        args.expected_inference_sha256 = inference_sha256
    args.output.mkdir()
    if args.prewarm_base:
        prewarm_public_base()
    weights = (
        {"adapter": args.adapter, "adapter_revision": args.adapter_revision} if args.adapter else {"model": args.model}
    )
    with inference_checkpoint(args) as model:
        evaluate(
            model,
            args.output,
            args.seed or DEFAULT_SEEDS,
            args.policy or list(POLICIES),
            args.general_regression,
            args.candidate_lock,
            args.train_id_manifest,
            weights,
        )


if __name__ == "__main__":
    main()
