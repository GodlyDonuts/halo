# Submission

Private draft. Public Hub URLs and the X post must be filled from the authorized release before submission.

## Track

- `ft-nemotron`
- Model `nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16`
- Team lead @GodlyDonuts
- Public fork branch `ft-nemotron-massive`
- Best-use track Modal

## What changed and why

Supervised fine-tuning in Halo teaches Nemotron Lightning to identify an assistant request's intent and copy typed slot values from the original utterance. Training uses the official MASSIVE train partition. The frozen evaluation uses independent original source IDs and held-out locales.

## Result

Joint exact intent and slot accuracy was **13/216** on the base and **64/216** on the adapter. On changed pairs, the adapter fixed 57 and regressed on 6.

- Seed 42 scored 4/72 on base and 21/72 on trained weights.
- Seed 391 scored 5/72 on base and 21/72 on trained weights.
- Seed 2026 scored 4/72 on base and 22/72 on trained weights.
- fi-FI scored 6/72 on base and 12/72 on trained weights.
- th-TH scored 4/72 on base and 24/72 on trained weights.
- ur-PK scored 3/72 on base and 28/72 on trained weights.

General capability was 134/192 on base and 129/192 on trained weights, with 8 gains and 13 regressions. The manifest records intent, slots, completion, token use, and latency.

## How to reproduce

```bash
bash -c 'HALO_SCRATCH="${HALO_SCRATCH:-${TMPDIR:-/tmp}}"
MASSIVE_JSONL_URL=https://huggingface.co/datasets/Godlydonuts/halo-nemotron-massive-train/resolve/main/massive_train.jsonl
MASSIVE_RECIPE_URL=https://huggingface.co/datasets/Godlydonuts/halo-nemotron-massive-train/resolve/main/resolved.yaml
set -eu
work=$(mktemp -d "${HALO_SCRATCH:?}/massive-stock.XXXXXX")
curl -q -fsSL --retry 3 "${MASSIVE_JSONL_URL:?}" -o "$work/massive_train.jsonl"
curl -q -fsSL --retry 3 "${MASSIVE_RECIPE_URL:?}" -o "$work/resolved.yaml"
(cd "$work" && sha256sum --check <<'"'"'SHA256'"'"'
952f12756038efc6eb3125adc2a97f0bd9afd13436b09396c015165ba496f609  massive_train.jsonl
457411d7c2cda6040d1beefac9a319252dfaeaba6e0ae676b58020830ed6573d  resolved.yaml
SHA256
)
python - "$work" <<'"'"'PY'"'"'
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
    python scripts/training/sft.py "$work/judge.yaml"'
```

The stock command uses one H200 and took 6.56 minutes in the verified run. Set `HALO_SCRATCH` to a writable directory outside the checkout if the default scratch directory is too small. Run `finetune.eval_command` for the paired comparison or append `base` or `trained` to score one model. Adapter revision `main`. Both arms use the same prompt, training-ID manifest, and seeds 42, 391, 2026.

## What it builds on

- [Halo](https://github.com/whitecircle/halo)
- [NVIDIA Nemotron Lightning](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16/tree/a9904d24bcc1d289a1950fa9d2b978c47cf903b9)
- [MASSIVE dataset](https://huggingface.co/datasets/AmazonScience/massive/tree/d290831d292650b04db593497d5fa1b912d8a7d5)
- [MASSIVE paper](https://aclanthology.org/2023.acl-long.235/)
- [SLURP dataset paper](https://aclanthology.org/2020.emnlp-main.588/)
- [MMLU dataset](https://huggingface.co/datasets/cais/mmlu/tree/c30699e8356da336a370243923dbaf21066bb9fe)

## Limits

The final test covers the fixed MASSIVE catalog and three locales held out of post-training. Prior base-model exposure to public MASSIVE data is unknown. MMLU is a limited regression panel. Multi-slot breakdowns and deterministic baseline controls are in the evaluation artifacts.

## Acknowledgment

- Rules read and accepted by: @GodlyDonuts, 2026-12-03
