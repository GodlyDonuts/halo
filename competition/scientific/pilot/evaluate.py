"""Generate and score one Nemotron model on the frozen numerical task panel."""

import argparse
import hashlib
import json
import os
import subprocess
import sys
import tempfile
import time
from contextlib import contextmanager
from pathlib import Path

import torch
from huggingface_hub import snapshot_download
from transformers import AutoTokenizer, GenerationConfig, LogitsProcessor, LogitsProcessorList

from competition.scientific.pilot.general_regression import score_general
from competition.scientific.pilot.score import score_candidate
from competition.scientific.pilot.train_data import SYSTEM
from competition.scientific.training.check_adapter import MODEL, REVISION
from halo.checkpoint.tools.adapter_merge import DEFAULT_NUM_LABELS, load_task_base_model
from halo.model_loading.finalization import finalize_loaded_model
from halo.model_loading.model_preparation import apply_family_patches

ADAPTER_FILES = (
    "adapter_config.json",
    "adapter_model.safetensors",
    "router_balancing_biases.pt",
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "chat_template.jinja",
    "chat_templates/*.jinja",
)
THINKING_LIMIT = 96
POLICIES = {"compact": 384, "reasoning": 3072, "review": 384, "bounded-reasoning": THINKING_LIMIT + 1 + 384}
THINKING_POLICIES = frozenset({"reasoning", "bounded-reasoning"})
REVIEW = (
    " Check the supplied code for floating-point overflow, cancellation, and incorrect autograd at domain extremes. "
    "If the implementation fails the stated contract, change its arithmetic to address the failure."
)
GENERAL_CHECKS = (
    ("unit-rate", "A pump moves 45 liters in 6 minutes. At that rate how many liters in 14 minutes?", "105"),
    ("weighted-average", "The weighted mean of 8 (weight 2) and 20 (weight 1) is what integer?", "12"),
    ("python-negative-index", "What integer does this Python expression return? [3, 8, 13, 21][-2]", "13"),
    ("divisibility", "What is the smallest positive integer divisible by both 18 and 24?", "72"),
)


class ClosingReasoningBudget(LogitsProcessor):
    """Close an open thinking segment at the matched hard token limit."""

    def __init__(self, prompt_length, closing_token, thinking_limit=THINKING_LIMIT):
        self.prompt_length = prompt_length
        self.closing_token = closing_token
        self.thinking_limit = thinking_limit

    def __call__(self, input_ids, scores):
        if input_ids.shape[1] - self.prompt_length < self.thinking_limit:
            return scores
        closed = (input_ids[:, self.prompt_length :] == self.closing_token).any(dim=1)
        forced = torch.full_like(scores, float("-inf"))
        forced[:, self.closing_token] = 0
        return torch.where(closed[:, None], scores, forced)


def answer_for(tokens, tokenizer, reasoning):
    decoded = tokenizer.decode(tokens, skip_special_tokens=False)
    eos = tokenizer.eos_token
    if eos and decoded.endswith(eos):
        decoded = decoded[: -len(eos)]
    if reasoning:
        _, marker, decoded = decoded.partition("</think>")
        if not marker:
            return ""
    elif "</think>" in decoded:
        decoded = decoded.split("</think>", 1)[1]
    return decoded.strip()


def prompt_for(task, tokenizer, policy):
    if task["role"] == "general":
        messages = [
            {"role": "system", "content": "Answer with only the requested integer."},
            {"role": "user", "content": task["user"]},
        ]
    else:
        messages = [
            {"role": "system", "content": SYSTEM + (REVIEW if policy == "review" else "")},
            {"role": "user", "content": task["user"]},
        ]
    return tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True, enable_thinking=policy in THINKING_POLICIES
    )


def load_model(model_id):
    model = load_task_base_model(
        model_id,
        task="causal_lm",
        dtype=torch.bfloat16,
        device_map="cuda:0",
        num_labels=DEFAULT_NUM_LABELS,
        revision=REVISION if model_id == MODEL else None,
    )
    finalize_loaded_model(model, model_id)
    apply_family_patches(model.config, None)
    model.eval()
    return model


def evaluate(model_id, panel, output, policies, seeds, general_regression=False):
    raw = panel.read_bytes()
    tasks = json.loads(raw)
    tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=REVISION, trust_remote_code=False)
    load_start = time.monotonic()
    model = load_model(model_id)
    metadata = {
        "evaluation_sha256": hashlib.sha256(raw).hexdigest(),
        "model": model_id,
        "base_revision": REVISION,
        "weight_load_seconds": time.monotonic() - load_start,
        "temperature": 0.2,
        "top_p": 0.95,
        "seeds": seeds,
        "policy_tokens": {policy: POLICIES[policy] for policy in policies},
        "forced_thinking_limit": THINKING_LIMIT if "bounded-reasoning" in policies else None,
    }
    records = []
    for policy in policies:
        reasoning = policy in THINKING_POLICIES
        bounded = policy == "bounded-reasoning"
        if bounded:
            closing_tokens = tokenizer.encode("</think>", add_special_tokens=False)
            if len(closing_tokens) != 1:
                raise ValueError("The pinned tokenizer must encode the reasoning closer as one token")
            closing_token = closing_tokens[0]
        if policy == "reasoning":
            work = [task for task in tasks if task["role"] == "repair"]
        elif policy in {"review", "bounded-reasoning"}:
            work = tasks
        else:
            work = tasks + [
                {"id": name, "family": name, "role": "general", "user": text, "gold": answer}
                for name, text, answer in GENERAL_CHECKS
            ]
        generation = GenerationConfig(
            max_new_tokens=POLICIES[policy],
            do_sample=True,
            temperature=0.2,
            top_p=0.95,
            eos_token_id=tokenizer.eos_token_id,
            pad_token_id=tokenizer.eos_token_id,
            use_cache=True,
        )
        for seed in seeds:
            for task in work:
                prompt = prompt_for(task, tokenizer, policy)
                encoded = tokenizer(prompt, return_tensors="pt", add_special_tokens=False).to("cuda:0")
                size = encoded["input_ids"].shape[1]
                case_seed = int.from_bytes(hashlib.sha256(f"{seed}:{task['id']}".encode()).digest()[:4], "little")
                torch.manual_seed(case_seed)
                started = time.monotonic()
                record = {
                    "id": task["id"],
                    "family": task["family"],
                    "role": task["role"],
                    "policy": policy,
                    "seed": seed,
                    "case_seed": case_seed,
                    "input_tokens": size,
                    "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest(),
                }
                try:
                    processors = (
                        LogitsProcessorList([ClosingReasoningBudget(size, closing_token)]) if bounded else None
                    )
                    with torch.inference_mode():
                        generated = model.generate(
                            **encoded, generation_config=generation, logits_processor=processors
                        )[0, size:].tolist()
                    if bounded:
                        end = generated.index(closing_token) if closing_token in generated else None
                        record.update(thinking_tokens=end, forced_thinking_close=end == THINKING_LIMIT)
                    record.update(
                        output_tokens=len(generated),
                        raw_tokens=generated,
                        raw_text=tokenizer.decode(generated, skip_special_tokens=False),
                    )
                    answer = answer_for(generated, tokenizer, reasoning)
                    record["answer"] = answer
                    complete = bool(generated and generated[-1] == tokenizer.eos_token_id and answer)
                    record["status"] = "complete" if complete else "generation_failure"
                    if complete:
                        record["score"] = (
                            {"pass": answer == task["gold"]}
                            if task["role"] == "general"
                            else score_candidate(answer, task)
                        )
                except (RuntimeError, ValueError) as error:
                    record.update(status="infrastructure_failure", error=str(error))
                record["seconds"] = time.monotonic() - started
                records.append(record)
                with (output / "attempts.jsonl").open("a") as stream:
                    stream.write(json.dumps(record, allow_nan=False) + "\n")
                    stream.flush()
                    os.fsync(stream.fileno())
                if record["status"] == "infrastructure_failure":
                    raise RuntimeError(f"Generation failed for {task['id']}: {record['error']}")
    metadata["attempted"] = len(records)
    metadata["metrics"] = {}
    for policy in policies:
        for role in ("repair", "preserve", "general"):
            group = [record for record in records if (record["policy"], record["role"]) == (policy, role)]
            if group:
                metadata["metrics"][f"{policy}/{role}"] = {
                    "attempted": len(group),
                    "complete": sum(record["status"] == "complete" for record in group),
                    "passed": sum(record.get("score", {}).get("pass", False) for record in group),
                    "total_output_tokens": sum(record.get("output_tokens", 0) for record in group),
                    "total_seconds": sum(record["seconds"] for record in group),
                }
    if general_regression:
        metadata["general_regression"] = score_general(model, tokenizer, output / "general")
    (output / "summary.json").write_text(json.dumps(metadata, indent=2, allow_nan=False) + "\n")


def add_weights_arguments(parser):
    weights = parser.add_mutually_exclusive_group()
    weights.add_argument("--model", default=MODEL, help="Base model ID or native merged checkpoint")
    weights.add_argument("--adapter", help="Local Halo adapter directory or public Hub repository")
    parser.add_argument("--adapter-revision", help="Exact Hub commit when --adapter is a public repository")
    parser.add_argument("--scratch", type=Path, help="Writable scratch for a temporary native adapter merge")


def prewarm_public_base():
    """Populate the pinned public weights cache outside the bounded native merge."""
    snapshot_download(
        MODEL,
        revision=REVISION,
        token=False,
        allow_patterns=("*.safetensors", "*.safetensors.index.json", "*.json", "*.jinja", "*.model"),
    )


@contextmanager
def inference_checkpoint(args):
    """Yield a native base, checkpoint, or scratch merge of an exact Halo adapter."""
    if not args.adapter:
        yield args.model
        return
    local_adapter = Path(args.adapter)
    if local_adapter.is_dir():
        adapter = local_adapter.resolve()
    else:
        if (
            not args.adapter_revision
            or len(args.adapter_revision) != 40
            or any(character not in "0123456789abcdef" for character in args.adapter_revision)
        ):
            raise ValueError("A public adapter requires its exact lowercase --adapter-revision")
        adapter = Path(
            snapshot_download(
                repo_id=args.adapter,
                revision=args.adapter_revision,
                allow_patterns=ADAPTER_FILES,
                token=False,
            )
        )
    for name in ADAPTER_FILES[:3]:
        if not (adapter / name).is_file():
            raise FileNotFoundError(f"Required Halo adapter file is missing: {name}")
    expected_files = getattr(args, "expected_inference_sha256", None)
    expected_adapter = getattr(args, "expected_adapter_sha256", None)
    if expected_files is None and expected_adapter:
        expected_files = {"adapter_model.safetensors": expected_adapter}
    for name, digest in (expected_files or {}).items():
        if name not in ADAPTER_FILES or "*" in name:
            raise ValueError(f"Unexpected frozen adapter filename: {name}")
        with (adapter / name).open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != digest:
                raise ValueError(f"The inference adapter differs from the frozen file: {name}")
    with tempfile.TemporaryDirectory(prefix="halo-judge-merge-", dir=args.scratch) as workspace:
        scratch = Path(workspace)
        merged = scratch / "native"
        with (args.output / "adapter_merge.log").open("w") as log:
            subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "competition.scientific.training.merge_and_probe",
                    "--adapter",
                    str(adapter),
                    "--output",
                    str(merged),
                    "--reference",
                    str(scratch / "reference.pt"),
                ],
                stdout=log,
                stderr=subprocess.STDOUT,
                timeout=900,
                check=True,
            )
        yield str(merged)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_weights_arguments(parser)
    parser.add_argument("--panel", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--policy", choices=POLICIES, action="append")
    parser.add_argument("--seed", type=int, action="append")
    parser.add_argument("--general-regression", action="store_true")
    args = parser.parse_args()
    args.output.mkdir()
    policies, seeds = args.policy or ["compact", "reasoning"], args.seed or [42]
    with inference_checkpoint(args) as model:
        evaluate(model, args.panel, args.output, policies, seeds, args.general_regression)


if __name__ == "__main__":
    main()
