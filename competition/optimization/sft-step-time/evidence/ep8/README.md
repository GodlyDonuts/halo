# Separate EP8 experiments on eight H100 SXMs

These are two independent development comparisons on the official Lightning EP8 LoRA workload. Neither is part of the EP1 sweep. Each compares one stock and one optimized run on the same node using the same data, seed 42, 25 optimizer updates and the reference window of updates 6–25. The [six applicable single-pair checks](checks.json) pass. Both repeat-dependent tests remain unscored. No aggregate or qualification claim follows from these two points.

| Sequence × batch per GPU | Stock tokens/s/GPU | Graph tokens/s/GPU | Ratio | Reserved GiB, stock → graph | Warm launch seconds, stock → graph |
|---|---:|---:|---:|---:|---:|
| 1024 × 1 | 1748.28 | 12117.27 | 6.9309× | 15.48 → 52.78 | 82.6 → 76.1 |
| 2048 × 1 | 3654.66 | 14133.39 | 3.8672× | 17.72 → 59.68 | 84.6 → 79.1 |

The router runs each step and preserves bias balancing. On each rank the 23 MoE layers replay DeepEP dispatch, local grouped forward and backward, combine, and the overlapping shared FFN through CUDA graphs. The 23 Mamba mixers use separate graphs. Fixed receive buffers preserve space for every valid assignment. Device prefix sums drive token placement and Philox offsets for independent dropout masks. A final counter transfer reconciles the CUDA generator. Wire values remain BF16. Frozen expert products use approximate E4M3. The second variant shares a pool across the 23 MoE layers and checks reverse order during backward. Both launch logs record 184 expert graph owners across ranks.

## Reproduction

Extract the [source overlays, untouched launch logs and reproducibility checks](ep8.tar.gz) outside the checkout. Set `BASE` to the path to a clean stock checkout and `EP8` to the extracted `ep8` directory. Use clean paths outside the repository on one eight-GPU NVLink domain with the same public Halo image listed in `image`. The recordings in `raw/results` include the model and kit identities. The model is NVIDIA Nemotron 3.5 Lightning 30B A3B BF16 at a9904d24bcc1d289a1950fa9d2b978c47cf903b9. The official HuggingFaceH4 UltraChat 200k training split is at 8049631c405ae6576f93f445c6b8166f76f5505a. Use the untouched Halo competition checkout at 2e91de0e3aab1387d608845ecc3ec119c7924775 for the stock path. With this directory as EP8, run from the root of the accompanying EP1 checkout. The preparation command creates an independent runtime, applies the archived branch delta and graph overlays and verifies the 647 Python source hashes. The reference kit stays unchanged.

```bash
point=1024x1  # or 2048x1
work=$(mktemp -d /tmp/ep8.XXXXXXXX)
bash "$EP8/prepare" "$work/runtime" "$point"
bash "$EP8/run" base "$BASE" "$point" "$work/stock-data" "$work/stock"
bash "$EP8/run" candidate "$work/runtime" "$point" "$work/graph-data" "$work/graph"
PYTHONPATH="$work/runtime" python "$EP8/judge.py" "$EP8/raw/results" r
```

## Attribution and hardware

Spheron provided one eight-H100 node. The implementation uses Halo, DeepEP, PyTorch, Triton and NVIDIA Hopper. We adapted the frozen-weight replication and private mixer graph ideas from [achen2089](https://github.com/achen2089/halo/commit/5f89f1f30669f99455bc5a5869d525488b098b9c). Our GPU prefix protocol and DeepEP graph experiments run independently of the EP1 recipe.
