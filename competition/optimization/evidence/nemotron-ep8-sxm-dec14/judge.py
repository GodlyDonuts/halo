"""Apply the unmodified row checks to single pairs, without creating a result block."""
import json
import statistics
from pathlib import Path
import sys

from scripts.benchmarks.reference import judging as kit
from scripts.benchmarks.reference.rows import Point, load_rows


def check(root, suffix):
    row = load_rows()["nemotron-3.5-lightning-sft-lora-ep8"]
    results = {}
    for path in sorted(root.glob("*/measure.json")):
        arm, shape, run = path.parent.name.split("-")
        if arm == "base" or (suffix=="r") != (run=="r"):
            continue
        point = Point(*map(int, shape.split("x")))
        control = root / f"base-{shape}-{suffix}"
        if not (control / "measure.json").exists():
            raise ValueError(f"No matching stock for {path}")
        a, b = (json.loads((folder / "measure.json").read_bytes()) for folder in (control, path.parent))
        for key in ("row", "kit", "point", "world_size", "gpu_name", "data_sha256", "batch_digests_sha256"):
            assert a[key] == b[key], key
        assert a["row"] == row["id"] and a["world_size"] == row["nproc"] == 8
        stock, head = (json.loads((folder / "recording.json").read_bytes()) for folder in (control, path.parent))
        assert len(stock["losses"]) == len(head["losses"]) == 25
        assert point.key == shape
        assert set(row["checks"]) == {"batch_digests", "step1_loss", "loss_band", "loss_mean"}
        losses, other = stock["losses"], head["losses"]
        start = kit.LOSS_BAND_FROM_STEP - 1
        checks = {
            **kit._digest_and_order_checks([stock], [head]),
            "finite_loss": kit.check_finite_losses([stock], [head]),
            "step1_loss": kit.check_step1_loss([losses[0]], [other[0]]),
            "loss_band": kit.check_loss_band([losses], other, row.get("loss_band_floor", {}).get(shape)),
        }
        drift = abs(statistics.fmean(other[start:]) / statistics.fmean(losses[start:]) - 1)
        results[path.parent.name] = {
            "control": control.name,
            "one_pair": True,
            "rate_ratio": b["rate"] / a["rate"],
            "checks": checks,
            "relative_mean_drift": drift,
            "within_static_floor": drift <= kit.LOSS_MEAN_FLOOR,
            "loss_mean": "unscored, requires three runs per arm",
            "noise": "unscored, requires repeats",
        }
        print(arm, shape, round(b["rate"] / a["rate"], 4), len(checks),
              [k for k, v in checks.items() if not v["pass"]], drift <= kit.LOSS_MEAN_FLOOR, file=sys.stderr)
    return results


if __name__ == "__main__":
    print(json.dumps(check(Path(sys.argv[1]), sys.argv[2]), indent=2))
