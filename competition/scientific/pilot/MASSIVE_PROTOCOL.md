# Multilingual intent and literal slot extraction

The model receives an utterance, a locale and a fixed label catalog. It returns a JSON intent and a list of typed, literal slot spans. Whole-utterance success requires both intent accuracy and an exact multiset match for slots. We retain valid completion, intent accuracy, slot exact match, and slot micro-F1 separately, with results by locale and numbers of distinct global utterance IDs. Candidate outputs receive no execution feedback or retries.

Amazon's MASSIVE 1.1 distributes human-translated localizations of original SLURP utterances, so the same original ID can appear across languages. The training corpus uses only the official train Parquets for English, German, Spanish, Indonesian, Hindi, and Swahili. Validation uses official validation Parquets for Arabic, Japanese, and Turkish. The final policy reserves separately held Finnish, Thai and Urdu test shards. Locale, split, and global original ID are recorded. Cross-language versions of an original utterance may enter only one stage, and each selected evaluation ID appears once. There is no model-generated target data. Publisher metadata containing worker information is excluded.

| Experiment | Comparison and decision |
|---|---|
| Unchanged model | Evaluate 72 fixed validation utterances with a compact prompt and an original schema demonstration. Each locale contributes eight requests with zero, one, and at least two slots. One H200 with a 23-minute runtime bound. Proceed if substantive joint and slot accuracy leave headroom. |
| Verified SFT | Use one pass through the exact 900-example train-only corpus with the stock Halo recipe. Compare the unchanged model and the trained adapter on the same compact and demonstration prompts. Record complete-task and semantic accuracy, output coverage, token use, and a general regression panel. One H200 with a 42-minute runtime bound. Retain full verified checkpoint and source manifests. |
| Bounded scale challenger | Append 600 verified train-only requests to the original corpus, emphasizing rare slot types and multi-slot requests. Run the same one-pass Halo recipe and compare against the unchanged model with only the compact policy. Keep the 900-row adapter unless whole-task validation accuracy improves by at least 4/72, slot micro-F1 holds or improves, and MMLU falls by no more than 2/48 from the 900-row adapter. One H200, with a 26-minute bound including a three-minute collection reserve. |
| Locked holdout | If development shows a useful improvement, lock the trained adapter and practical policy before the final test shards are loaded for model scoring. Use the fixed three seeds and same token cap on both sides. Report matched per-utterance regressions and the reserved general-capability panel. |

We use the official [Amazon MASSIVE 1.1 data and CC BY 4.0 license](https://huggingface.co/datasets/AmazonScience/massive/tree/d290831d292650b04db593497d5fa1b912d8a7d5). The source dataset and its human annotation pipeline are described in [FitzGerald and colleagues, ACL 2023](https://aclanthology.org/2023.acl-long.235/).

The companion source dataset is [Bastianelli and colleagues, SLURP, EMNLP 2020](https://aclanthology.org/2020.emnlp-main.588/). The compact validation packet SHA-256 is `aa40b85b423dcd65fe063bc87254a7379d43c75f8b3eef8e1d2fdce2857d1cde`. The format-example packet SHA-256 is `5543e51a663d543dd9e45a52849d00e954ded1faf58841e61576f9fcad926e63`. The reserved final selector protocol SHA-256 is `7d3e568ccd66cadc1af649fee9ce7069e558920d251eff616c4b46b8fd18f124`.

If the 1,500-row challenger is selected, the protocol digest `bb4a98f3e898341b5e6db08b93f4cbb4fed4e1f8cbfa654f276c4ca1bcd38b71` binds its exact training ID manifest. The test shards, source scorer, selection, and evaluation settings are identical.

Supplementary diagnostics group the raw results by the gold slot count. Two simple controls reuse each unchanged-model intent. One emits no slots. The other removes predicted pairs whose type falls outside the catalog or whose value is absent from the utterance after NFC normalization. Invalid or incomplete generations remain failures. These controls use the retained predictions without generating new answers. The primary result continues to score every raw output.

## Rebuild the training data

Run from the submission checkout using the public Hopper image. The builder verifies the hashes of the publisher's train shards and the three tokenizer files. It emits the exact training JSONL, original-ID manifest, and provenance record.

```bash
set -euo pipefail
work=$(mktemp -d "${HALO_SCRATCH:-${TMPDIR:-/tmp}}/massive-data.XXXXXX")
mkdir "$work/tokenizer"
revision=a9904d24bcc1d289a1950fa9d2b978c47cf903b9
model=nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16
for file in tokenizer.json tokenizer_config.json chat_template.jinja; do
  curl -q -fsSL --retry 3 "https://huggingface.co/$model/resolve/$revision/$file" \
    -o "$work/tokenizer/$file"
done
python -m competition.scientific.pilot.massive_data \
  --fetch-train --train-dir "$work/shards" --tokenizer-dir "$work/tokenizer" \
  --out "$work/massive_train.jsonl" --manifest "$work/massive_train_manifest.json" \
  --ids-out "$work/massive_train_ids.json"
```

Add `--scale-challenger` to reproduce the 1,500-row corpus. The canonical hashes for both corpora are checked inside the builder. The source and retained evaluation manifests reproduce the separate final panel with the selected candidate lock.
