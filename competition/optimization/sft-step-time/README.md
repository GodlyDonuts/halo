# Nemotron Lightning on one H100 SXM

Eleven custom EP1 layouts reached **27,490.05 tokens/s/GPU** by geometric mean, up from **6,265.01** or **4.3878×** stock. The median-step ratio was **4.3450×**. The same physical 700 W H100 SXM ran both sides of every layout. [Complete results and logs](evidence/h100/results.md) · [Unrounded results](evidence/h100/timings.json)

![Whole-step speedups and recorded loss changes across the eleven H100 SXM layouts](evidence/h100/steps.png)

## Workload and change

The model is [NVIDIA Nemotron 3.5 Lightning 30B A3B BF16](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16). The model revision is `a9904d24bcc1d289a1950fa9d2b978c47cf903b9`. The seed is 42. The workload uses the [UltraChat train_sft split](https://huggingface.co/datasets/HuggingFaceH4/ultrachat_200k) at `8049631c405ae6576f93f445c6b8166f76f5505a` for completion-only SFT with Lightning’s chat template. Every launch performs twelve rank-32 LoRA optimizer updates with dropout 0.05, and updates 6–12 form the timing window. The six batch-one lengths run from 1K through 32K. Common capacity points add 1K × 17, 2K × 9, 4K × 4, 8K × 2 and 16K × 2.

The optimized runtime converts frozen projections to E4M3 on load. Hopper grouped products fuse rank-32 adapters and their dropout adjoints. Mamba shares operands across scan products, fuses the normalization boundary and uses compact replay. Checkpoint and residency policies fit each layout. Rank-32 adapters and their updates remain BF16. All 232 trainable tensors record updates on all twelve steps. [Runtime revision](https://github.com/GodlyDonuts/halo/commit/8ad870c289c7e9a707d102043f965f4f75030b29)

## Reproduce

Open [the manifest](../../submission.yaml) and run its literal command from a clean checkout of `2e91de0e3aab1387d608845ecc3ec119c7924775` and from the submitted branch. Use the public Halo 1.3.0 Hopper image and the same external scratch location for both. The command fetches a checksummed public launcher, selects `4096x4`, uses public data and model artifacts, and installs nothing. The point selector also accepts every layout in the results table. [Launcher revision](https://github.com/GodlyDonuts/halo/commit/83670c9a3d5094221cc04ac3761abe5a052511b2)

The representative 4K × 4 pair took 86.069303741 s for stock and 79.259144901 s for the candidate with caches populated. A separate cached rehearsal used fresh Git checkouts and the checksummed launcher. Empty-cache download time remains unmeasured. The longest grid pair took 311.70 s. All 22 grid commands together took 1,949.78 s. [Clean-checkout receipts](evidence/h100/clean.tar.gz) · [Launchers and hashes](evidence/h100/launches.tar.gz)

## Parity and scope

Every primary point is a single pair under the organizer FAQ guidance. The standard multi-repeat scorer declines one pair. The eleven pairs passed all applicable one-pair checks, including exact batch digests and optimizer counters. Across updates 2–12, the largest absolute mean loss change was 0.3503214% at 2K × 9. The average recorded gradient norm rose most at 2K × 1, by 26.28%. The same stock run contains a 647 ms eighth update. The table includes the median for each point and exposes the timing variance within the measured window. Repeat variability and convergence remain unmeasured. [Raw records](evidence/h100/results.md) · [Focused GPU tests](evidence/h100/gpu-tests.tar.gz)

The [separate EP8 experiments](evidence/ep8/README.md) replay local MoE and Mamba graphs across eight GPUs at 1K and 2K. The [earlier EP8 branch](https://github.com/GodlyDonuts/halo/commit/2da8735889f4c49ba9c5691450b2969c8d9e3b79) documents an 8K comparison. Each of these uses a different runtime. Only the eleven single-H100 EP1 pairs enter our mean.

## Research references

- [achen2089’s supervised-row approach](https://github.com/achen2089/halo/blob/5f89f1f30669f99455bc5a5869d525488b098b9c/halo/kernels/fused_lce.py) motivated skipping ignored targets. We shift within each row, compact the selected hidden states, round to 128 rows with ignored tails and run the QAT vocabulary kernel in 1,024-row chunks with the original loss denominator.
- [Profilist’s published methods](https://github.com/Profilist/halo/blob/7de522b22b4287a7b647b32f8402d21e4e1e95fa/competition/DISCLOSURE.md) informed three changes. Our Halo implementation retains selected scan inputs, writes the gate derivative into its final projection slice and shares a table of BF16 gradients between norm reduction and clipping.

[Public writeup](https://huggingface.co/spaces/Godlydonuts/halo-nemotron-final) · [Organizer FAQ on repeats and scoring](https://whitecircle.notion.site/Discord-FAQ-42bc3dbe979081feb05fee9b655d328c?pvs=25)
