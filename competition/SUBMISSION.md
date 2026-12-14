# Nemotron Lightning SFT step time

## Track

`opt-nemotron` · `sft-step-time` · `nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16`

Team lead: @GodlyDonuts

## Method

Halo converts frozen expert and dense projections to E4M3 during model initialization and keeps BF16 rank-32 adapters trainable. Native Hopper kernels fuse grouped projections, adapter work and Mamba scan operations. Shape-specific retention keeps or reconstructs activations within the memory budget. The native optimizer performs an update to each of the 232 trainable tensors.

## Measurement

On one H100 SXM, the geometric mean of complete-step throughput over [11 matched layouts](optimization/sft-step-time/evidence/h100/results.md) rose from **6,265.01 to 27,490.05 tokens/s/GPU**, or **4.3878×**. Each arm ran once per layout with the same rows and seed. Timing covers updates 6–12. This custom EP1 measurement uses the reference recorder and the organizer FAQ’s single-pair guidance. The standard reference scorer requires more repeats.

The largest absolute mean loss change was **0.3503214%** and the largest mean gradient-norm increase was **26.28%**. QAT changes arithmetic. These short runs measure step time and finite-step behavior.

## Eight GPUs and partner work

**We support EP8 on eight H100 GPUs.** The [EP8 package](optimization/sft-step-time/evidence/ep8/) includes the launch scripts, runtime variants and measured batch-one results from 1K through 32K. The primary EP1 command runs on one H100.

[EP8](optimization/sft-step-time/evidence/ep8/) reaches 6.9309× at 1K, 3.2414× at 8K and 2.5697× at 32K, batch one per GPU. The six lengths use separate builds and do not enter the EP1 result. [Modal](optimization/sft-step-time/evidence/modal/) hosted the earlier Mamba and batch-capacity experiments.

## Additional measurements

[Tokenization and data processing](optimization/sft-step-time/evidence/pipeline/) reached 65.282× and 7.7358× on their own CPU16 clocks. The [preference report](optimization/sft-step-time/evidence/preference/) covers full offline GRPO updates and isolated SMPO and DPO heads. These results come from separate builds.

## Reproduction

The public fork branch is `submit/opt-nemotron`. Run the [manifest command](submission.yaml) from either clean checkout in the public Halo Hopper image. It selects 4K × 4. The [reproduction guide](optimization/sft-step-time/) describes the eleven layouts and archived checks. The [public reproduction](optimization/sft-step-time/evidence/h100/public-check.tar.gz) reached 4.4344×.

## Reuse

We adapted @achen2089’s idea of selecting supervised rows for the loss and Profilist’s ideas for scan replay, gate-gradient placement and gradient-norm reduction to our Hopper kernels. The supplementary experiments credit CETRIS for tokenization and Droptops for the completion-only scoring idea. [Public writeup](https://huggingface.co/spaces/Godlydonuts/halo-nemotron-final)

## Acknowledgment

Rules read and accepted by @GodlyDonuts on 2026-12-03.
