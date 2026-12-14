# Nemotron Lightning on one H100 SXM

Eleven custom EP1 layouts reached **27,490.05 tokens/s/GPU** by geometric mean, up from **6,265.01** or **4.3878×** stock. The median-step ratio was **4.3450×**. The same physical 700 W H100 SXM ran both sides of every layout. [Complete results and logs](evidence/h100/results.md) · [Unrounded results](evidence/h100/timings.json)

![Throughput relative to stock at eleven H100 layouts](ep1-layout.png)

[Step times and loss changes by layout](evidence/h100/steps.png)

## Workload and change

The model is [NVIDIA Nemotron 3.5 Lightning 30B A3B BF16](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16). The model revision is `a9904d24bcc1d289a1950fa9d2b978c47cf903b9`. The seed is 42. The workload uses the [UltraChat train_sft split](https://huggingface.co/datasets/HuggingFaceH4/ultrachat_200k) at `8049631c405ae6576f93f445c6b8166f76f5505a` for completion-only SFT with Lightning’s chat template. Every launch performs twelve rank-32 LoRA optimizer updates with dropout 0.05, and updates 6–12 form the timing window. The six batch-one lengths run from 1K through 32K. Common capacity points add 1K × 17, 2K × 9, 4K × 4, 8K × 2 and 16K × 2.

The optimized runtime converts frozen projections to E4M3 on load. Hopper grouped products fuse rank-32 adapters and their dropout adjoints. Mamba shares operands across scan products, fuses the normalization boundary and uses compact replay. Checkpoint and residency policies fit each layout. Rank-32 adapters and their updates remain BF16. All 232 trainable tensors record updates on all twelve steps. [Runtime revision](https://github.com/GodlyDonuts/halo/commit/8ad870c289c7e9a707d102043f965f4f75030b29)

## Reproduce

Open [the manifest](../../submission.yaml) and run its literal command from a clean checkout of `2e91de0e3aab1387d608845ecc3ec119c7924775` and from the submitted branch. Use the public Halo 1.3.0 Hopper image and the same external scratch location for both. The command fetches a checksummed public launcher, selects `4096x4`, uses public data and model artifacts, and installs nothing. The point selector also accepts every layout in the results table. [Launcher revision](https://github.com/GodlyDonuts/halo/commit/83670c9a3d5094221cc04ac3761abe5a052511b2)

The representative 4K × 4 pair took 86.069303741 s for stock and 79.259144901 s for the candidate with caches populated. A separate cached rehearsal used fresh Git checkouts and the checksummed launcher. Empty-cache download time remains unmeasured. The longest grid pair took 311.70 s. All 22 grid commands together took 1,949.78 s. [Clean-checkout receipts](evidence/h100/clean.tar.gz) · [Launchers and hashes](evidence/h100/launches.tar.gz)

The [public reproduction pair](evidence/h100/public-check.tar.gz) fetched the launcher over HTTPS with the model and rows already cached. Clean Git checkouts ran stock and the submitted runtime at 2,141.96 and 483.03 ms per update. The resulting 4.4344× cross-check is outside the eleven-point mean.

## Parity and scope

Every primary point is a single pair under the organizer FAQ guidance. The standard multi-repeat scorer declines one pair. The eleven pairs passed all applicable one-pair checks, including exact batch digests and optimizer counters. Across updates 2–12, the largest absolute mean loss change was 0.3503214% at 2K × 9. The average recorded gradient norm rose most at 2K × 1, by 26.28%. The same stock run contains a 647 ms eighth update. The table includes the median for each point and exposes the timing variance within the measured window. Repeat variability and convergence remain unmeasured. [Raw records](evidence/h100/results.md) · [Focused GPU tests](evidence/h100/gpu-tests.tar.gz)

## Eight H100s

**We support EP8 on eight H100 GPUs.** The [EP8 package](evidence/ep8/) includes the launch scripts, runtime variants and measured batch-one results from 1K through 32K. The primary EP1 command runs on one H100.

The [EP8 report](evidence/ep8/README.md) covers the official LoRA row at six sequence lengths, batch one on each rank. It includes fresh pair commands, each source overlay, the other tested variants and the run logs. At 4K, the IPC path reached 2.9904×. At 8K, it reached 2.7937× while the Mamba and shared graphs reached 3.2414×. With the shared feed-forward weights resident in E4M3, 16K reached 3.0366× and 32K reached 2.5697×. The archive gives all 20 matched comparisons, including the slower variants. The [earlier EP8 branch](https://github.com/GodlyDonuts/halo/commit/2da8735889f4c49ba9c5691450b2969c8d9e3b79) documents a separate 8K comparison.

![EP8 throughput relative to stock by sequence length](evidence/ep8/ep8-layout.png)

## What happened outside SFT

I wanted to know how much of the work would carry over to the rest of the training pipeline. I timed each stage separately. These experiments used other builds, so none of the ratios below enters the SFT average.

### Tokenization and data preparation

**65.282× tokenizer throughput** still left almost sixteen seconds on the clock. We checked all 104,641,092 token IDs and kept the launch timings next to the operation timings. The separate Unicode-guarded data preparation run reached **7.7358×**. A fresh direct Arrow bake finished in **32 seconds**, down from 71, with all 22,345 packed rows intact.

[![Measured CPU16 tokenizer and data-preparation rates, with launch-to-exit time](evidence/pipeline/pipeline.png)](evidence/pipeline/)

[All CPU16 measurements, clean replays and HyperTok experiments](evidence/pipeline/)

### Preference training

Offline GRPO rose from **2,071 to 2,370 input tokens per second** at the same activation retention. The trainer finished sooner, but startup took back the gain. The complete launches took 129.67 and 130.94 seconds. For SMPO and DPO I isolated the scoring head and its backward pass. The two SMPO windows reached **2.435× and 2.665×**. The synthetic-weight DPO head reached **2.743×**. Full SMPO and DPO step times remain unmeasured.

[![GRPO full updates and separate SMPO and DPO head timings](evidence/preference/preference-h100.png)](evidence/preference/)

[Preference controls, raw timing samples and equality checks](evidence/preference/)

## Platforms used

[Modal](evidence/modal/README.md) hosted six one-H200 experiments for Mamba validation and batch capacity. Sixteen training launches took 44.06 minutes of process time. The [launcher excerpt](evidence/modal/launcher-excerpt.py) shows the image, storage and GPU configuration. Spheron hosted the single-H100 measurements and eight-H100 work. Hugging Face provided the pinned model, training data and Space, and ran three earlier matched 8K pairs on an H200 through Jobs. GitHub hosts the source and evidence.

## Research references

- [achen2089’s supervised-row approach](https://github.com/achen2089/halo/blob/5f89f1f30669f99455bc5a5869d525488b098b9c/halo/kernels/fused_lce.py) motivated skipping ignored targets. We shift within each row, compact the selected hidden states, round to 128 rows with ignored tails and run the QAT vocabulary kernel in 1,024-row chunks with the original loss denominator.
- [Profilist’s published methods](https://github.com/Profilist/halo/blob/7de522b22b4287a7b647b32f8402d21e4e1e95fa/competition/DISCLOSURE.md) informed three changes. Our Halo implementation retains selected scan inputs, writes the gate derivative into its final projection slice and shares a table of BF16 gradients between norm reduction and clipping.

[Public writeup](https://huggingface.co/spaces/Godlydonuts/halo-nemotron-final) · [Organizer FAQ on repeats and scoring](https://whitecircle.notion.site/Discord-FAQ-42bc3dbe979081feb05fee9b655d328c?pvs=25)
