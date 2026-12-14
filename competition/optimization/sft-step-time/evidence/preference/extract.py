"""Reduce three H100 evidence bundles to a public timing receipt."""

import argparse
import ast
import hashlib
import json
import statistics as stats
import tarfile
from pathlib import Path


def require(condition, context):
    if not condition:
        raise ValueError(context)


def read_json(path):
    return json.loads(path.read_text())


def text(bundle, name):
    return bundle.extractfile(name).read().decode()


def rows(bundle, arm):
    require(text(bundle, arm + ".exit").strip() == "0", f"{arm} failed")
    return [json.loads(line) for line in text(bundle, arm + ".log").splitlines()
            if line.startswith('{"')]


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_grpo(base):
    source = base / "offline-grpo-long-retained-h100"
    result = read_json(source / "result.json")
    archive = source / "launches.tar.gz"
    expected = read_json(source / "artifact-sha256.json")["hashes"]
    require(digest(archive) == expected["launches.tar.gz"], "GRPO archive digest")
    require(digest(source / "result.json") == expected["result.json"], "GRPO summary digest")
    output = {}
    with tarfile.open(archive) as bundle:
        for name, summary in result["runs"].items():
            records = [ast.literal_eval(line) for line in text(bundle, name + "/run.log").splitlines()
                       if line.startswith(("{'loss':", "{'train_runtime':"))]
            steps, tail = records[:-1], records[-1]
            status = json.loads(text(bundle, name + "/status.json"))
            dispatch = json.loads(text(bundle, name + "/dispatch.json"))
            require(status["status"] == 0 and len(steps) == dispatch["counts"]["completed_steps"] == 128,
                    f"{name} launch and update count")
            require(dispatch["cuda"] == "NVIDIA H100 PCIe" and tail["parallelism/ep_size"] == 1,
                    f"{name} hardware and EP")
            rate, runtime = float(tail["avg_tokens_per_second"]), float(tail["train_runtime"])
            require(rate == summary["tokens_per_second"] and runtime == summary["train_runtime_seconds"],
                    f"{name} trainer summary")
            states = [[int(s["num_input_tokens_seen"]), int(s["num_unmasked_output_tokens_seen"]),
                       float(s["loss"])] for s in steps]
            require(all(a[:2] == [int(b["num_input_tokens_seen"]), int(b["num_unmasked_output_tokens_seen"])]
                        and a[2] == float(b["loss"]) for a, b in zip(states, summary["steps"], strict=True)),
                    f"{name} per-update token counts and loss")
            output[name] = dict(steady_input_tokens_per_second=rate, trainer_seconds=runtime,
                                launch_seconds=status["whole_launch_ns"] / 1e9, updates=states)
    a, b = (output[x]["updates"] for x in ("stock-retained", "compound-retained"))
    require(all(x[:2] == y[:2] for x, y in zip(a, b, strict=True)), "paired GRPO token counts")
    drift = max(abs(x[2] - y[2]) for x, y in zip(a, b, strict=True))
    require(drift == result["comparisons"]["compound_vs_stock_retained"]["max_abs_loss_difference"], "GRPO loss delta")
    return dict(control_commit=result["base"], input_fixture_sha256=result["same_fixture_sha256"],
                archive_sha256=digest(archive), maximum_paired_loss_delta=drift, runs=output)


def read_heads(base):
    archive = base / "nemotron-ep8-activation-balance/scored-head/h100-sxm/receipts.tar.gz"
    with tarfile.open(archive) as bundle:
        smpo = rows(bundle, "reallm")
        moments = [r for r in rows(bundle, "moment") if r.get("exact")]
        require([(r["window"], r["update"]) for r in moments] ==
                [(w, i) for w in (0, 216) for i in range(1, 5)], "SMPO optimizer proof")
        windows = []
        for window in (0, 216):
            exact = [r for r in smpo if r["window"] == window and r.get("exact")]
            timing = next(r for r in smpo if r["window"] == window and "times" in r)
            shape = next(r for r in smpo if r["window"] == window and "rows" in r)
            a, b = (timing["times"][k] for k in ("0", "1"))
            require(len(exact) == 1 and len(a) == len(b) == 8, "SMPO paired exactness and samples")
            require(stats.median(a) / stats.median(b) == timing["ratio"], "SMPO median")
            windows.append(dict(**shape, exact_metrics=exact[0]["metrics"],
                                stock_wall_ms=a, candidate_wall_ms=b))
        dpo = rows(bundle, "aligned")
        arms = {}
        for name in ("stock", "ordered_sparse"):
            exact = next(r for r in dpo if r.get("arm") == name and "exact" in r)
            timing = next(r for r in dpo if r.get("arm") == name and "wall_ms" in r)
            require(exact["exact"] and exact["checks"] == 14 and len(timing["wall_ms"]) == 5,
                    f"{name} DPO exactness and samples")
            arms[name] = dict(wall_ms=timing["wall_ms"], exact_checks=exact["checks"])
        shape = next(r for r in dpo if "padded" in r)
        require(shape["method"] == "dpo", "DPO input receipt")
    return dict(archive_sha256=digest(archive),
                smpo=dict(windows=windows, exact_fused_adamw_updates=len(moments)),
                dpo=dict(shape=shape, arms=arms))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("evidence", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    result = dict(grpo=read_grpo(args.evidence), head=read_heads(args.evidence))
    args.output.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
