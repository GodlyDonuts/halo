# Nemotron Lightning — SFT step time

**Team lead:** @GodlyDonuts · **Track:** opt-nemotron · **Public branch:** `submit/opt-nemotron` · **Category:** `sft-step-time`

## Result

On the unchanged official `nemotron-3.5-lightning-sft-lora-ep8` reference row, eight NVLink-connected H100 SXMs ran the same 8,192-token-per-rank batch-one rank-32 LoRA workload.

| Measurement | Original Halo | Optimized trainer |
|---|---:|---:|
| Steady complete-step throughput per GPU | 6,487.84 tokens/s | 19,357.86 tokens/s |
| Throughput ratio | 1.00× | **2.9837×** |
| Warm-cache launch including setup | 102.3 s | 68.6 s |
| Peak reserved memory | 35.67 GiB | 74.52 GiB |

This is one matched pair, not a three-repeat qualified grid. All 25 updates completed; rates cover updates 6–25. All eight rank batch digests, unchanged kit and data hashes, input order, finite loss, step-one loss and loss-band checks matched or passed. Relative mean loss drift was 0.00224%; the official repeat-dependent loss-mean/noise checks are not yet scored. The 4.2882× single-H100 development grid is separate, and no EP1 or tokenizer result is counted toward the EP8 speedup.

## Method

- Rank-local Mamba scan, projection and adjoint kernels and pre-shard LoRA installation.
- Frozen routed E4M3 expert products with packed Philox dropout, rank-32 adapter adjoints and BF16 trainable adapters.
- Layer activation retention and active-label vocabulary projections.
- One FSDP2 root for dense trainable adapters, replicated frozen dense weights, shared expert overlap and native intra-node DeepEP IPC.

The measured runtime is the trial at `692c0798961da25f7b74b6674d3258697e471204` with the ordered `save early jet compact root ipc` patches applied. The source has been reconstructed from that runtime, not from later development experiments. The original benchmark kit, model revision, dataset, LoRA targets and seed are unmodified. The opt-in flags activate the measured candidate in this checkout only.

## Reproduce

```bash
bash -c 'set -e; export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 HF_HUB_DISABLE_IMPLICIT_TOKEN=1 HF_HUB_DISABLE_TELEMETRY=1; if [ -f competition/optimization/evidence/nemotron-ep8-sxm-dec14/flags.turbo ]; then . competition/optimization/evidence/nemotron-ep8-sxm-dec14/flags; . competition/optimization/evidence/nemotron-ep8-sxm-dec14/flags.turbo; fi; exec python -B scripts/benchmarks/reference/compare.py measure nemotron-3.5-lightning-sft-lora-ep8 --point 8192x1 --timeout 390'
```

Run on one node with 8 H100 SXM GPUs and the competition image, with public weights and the official data cache prepared. The same command executes the unmodified reference on the base checkout. The recorded warmed launch took 68.6 seconds on the candidate; full fresh startup can take longer.

[Measurement and raw recordings](optimization/evidence/nemotron-ep8-sxm-dec14/README.md) · [Manifest](submission.yaml)

## Other SFT research

A separate single-H100 SXM rank-32 LoRA QAT build measured 4.2882× geometric mean on 11 matched layouts. Each layout has one pair; these numbers are not an EP8 aggregate and the independent EP1 runtime is not the submitted EP8 build. See [EP1 development summary](optimization/evidence/nemotron-ep8-sxm-dec14/ep1-development.md).

## Materials and scope

Model: `nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16`, revision `a9904d24bcc1d289a1950fa9d2b978c47cf903b9`. Training data: official UltraChat reference. Credits: [achen2089](https://github.com/achen2089/halo/blob/5f89f1f30669f99455bc5a5869d525488b098b9c/competition/SUBMISSION.md), [Profilist](https://github.com/Profilist/halo/blob/7de522b22b4287a7b647b32f8402d21e4e1e95fa/halo/models/recompute_plan.py), and Mevlana Yalcin's workload and Mamba research. Frozen E4M3 is approximate, and peak memory increases.

## Platforms used

Spheron hosted the eight-H100 measurements, GitHub stores source and evidence, and Hugging Face hosts the public writeup. Codex assisted implementation and benchmark analysis. No partner prize is claimed in this manifest.

Public writeup: https://huggingface.co/spaces/Godlydonuts/halo-nemotron-final
