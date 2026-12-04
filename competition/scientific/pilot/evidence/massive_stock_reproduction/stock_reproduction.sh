set -eu
work=$(mktemp -d "${HALO_SCRATCH:?}/massive-stock.XXXXXX")
curl -q -fsSL --retry 3 "${MASSIVE_JSONL_URL:?}" -o "$work/massive_train.jsonl"
curl -q -fsSL --retry 3 "${MASSIVE_RECIPE_URL:?}" -o "$work/resolved.yaml"
(cd "$work" && sha256sum --check <<'SHA256'
952f12756038efc6eb3125adc2a97f0bd9afd13436b09396c015165ba496f609  massive_train.jsonl
457411d7c2cda6040d1beefac9a319252dfaeaba6e0ae676b58020830ed6573d  resolved.yaml
SHA256
)
python - "$work" <<'PY'
import json
import sys
from pathlib import Path

from datasets import Dataset, DatasetDict
from yaml import safe_dump, safe_load

work = Path(sys.argv[1])
dataset = work / "dataset"
with (work / "massive_train.jsonl").open() as source:
    rows = [{"prompt": json.loads(line)["prompt"]} for line in source]
if len(rows) != 900:
    raise ValueError("Expected 900 training rows")
DatasetDict({"train": Dataset.from_list(rows)}).save_to_disk(str(dataset))

with (work / "resolved.yaml").open() as source:
    recipe = safe_load(source)
recipe["dataset"] = str(dataset)
recipe["output_dir"] = str(work / "checkpoints")
(work / "judge.yaml").write_text(safe_dump(recipe))
PY
HF_HUB_DISABLE_IMPLICIT_TOKEN=1 HF_HUB_DISABLE_TELEMETRY=1 WANDB_MODE=disabled \
    python scripts/training/sft.py "$work/judge.yaml"
