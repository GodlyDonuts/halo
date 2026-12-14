# EP8 development comparisons on a single eight-H100 SXM node

[Download the complete EP8 sources and logs](ep8.tar.gz) · [Read the checks](checks.json) · [Plot data](ep8-layout.csv)

![One measured variant at each sequence length on eight H100s](ep8-layout.png)

The chart shows the fastest measured variant at each length. The table below includes the other runs. Combining these variants into a single speedup would misrepresent what we ran.

These experiments are separate from the EP1 grid in the main submission. Each variant uses the same physical Spheron node and a batch of one sequence per rank. There is no single combined build or all-batch sweep here. Each row uses the first complete launch of the named variant against the unchanged control at that length. Controls are shared within a length. Ratios are truncated to four decimal places. The [checks](checks.json) use the six applicable single-pair predicates. Repeat-dependent noise and mean-loss checks remain unscored. Drift is the absolute relative difference between mean losses over the reference loss-band interval.

The workload is the unchanged Halo nemotron-3.5-lightning-sft-lora-ep8 row. Its 25 training steps use LoRA rank 32 with routed up/down adapters. Throughput covers optimizer steps 6–25. Launch includes setup and warmup with public weights already cached. The raw measurements (raw/results in the archive) include launch logs, step timings, gradient norms, loss traces, data identities and memory peaks. The timeline identifies completed, stopped and superseded launches. The -r, -s and -t suffixes identify separate launches. Hardware and networks are shared throughout the reported comparisons.

| Point | Variant | Tokens/s/GPU | Ratio | Allocated / reserved GiB | Launch s | Loss drift | Checks |
|---|---|---:|---:|---:|---:|---:|---|
| 1024x1 | base | 1748.280 | 1.0000× | 13.49 / 15.48 | 82.6 | — | control |
| 1024x1 | device | 3099.151 | 1.7726× | 34.03 / 34.64 | 80.6 | 0.0138% | pass |
| 1024x1 | capture | 4393.382 | 2.5129× | 24.58 / 30.52 | 64.8 | 0.0052% | pass |
| 1024x1 | island | 7000.437 | 4.0041× | 27.25 / 52.51 | 91.5 | 0.0308% | pass |
| 1024x1 | spine | 12117.273 | 6.9309× | 24.02 / 52.78 | 76.1 | 0.0332% | pass |
| 2048x1 | base | 3654.663 | 1.0000× | 14.83 / 17.72 | 84.6 | — | control |
| 2048x1 | spine2k | 14133.394 | 3.8672× | 25.99 / 59.68 | 79.1 | 0.0481% | pass |
| 2048x1 | velocity | 17141.785 | 4.6903× | 26.00 / 57.22 | 62.5 | 0.1171% | pass |
| 4096x1 | base | 6043.371 | 1.0000× | 17.48 / 22.42 | 85.9 | — | control |
| 4096x1 | spine4k | 15826.008 | 2.6187× | 27.54 / 70.95 | 80.4 | 0.0133% | pass |
| 4096x1 | storm | 18072.456 | 2.9904× | 28.76 / 66.16 | 68.3 | 0.0853% | pass |
| 8192x1 | base | 6482.420 | 1.0000× | 22.84 / 33.96 | 104.9 | — | control |
| 8192x1 | blizzard | 18110.170 | 2.7937× | 28.02 / 66.17 | 79.3 | 0.1037% | pass |
| 8192x1 | defer | 18822.943 | 2.9036× | 63.77 / 69.92 | 71.1 | 0.0189% | pass |
| 8192x1 | direct | 19111.012 | 2.9481× | 63.78 / 69.44 | 69.3 | 0.0337% | pass |
| 8192x1 | turbo | 19175.355 | 2.9580× | 65.42 / 74.43 | 72.4 | 0.0260% | pass |
| 8192x1 | full | 20749.339 | 3.2008× | 65.43 / 71.02 | 71.4 | 0.1957% | pass |
| 8192x1 | fixedgraph | 21012.607 | 3.2414× | 41.69 / 66.81 | 73.8 | 0.0932% | pass |
| 16384x1 | base | 6570.434 | 1.0000× | 33.50 / 53.01 | 134.7 | — | control |
| 16384x1 | ranked | 17453.059 | 2.6563× | 61.49 / 69.75 | 83.0 | 0.0073% | pass |
| 16384x1 | opcache | 17475.237 | 2.6596× | 61.61 / 70.28 | 84.7 | 0.0346% | pass |
| 16384x1 | hostbank | 19596.937 | 2.9825× | 61.11 / 69.45 | 94.6 | 0.1080% | pass |
| 16384x1 | wideplus | 19951.791 | 3.0366× | 60.95 / 70.68 | 88.7 | 0.1843% | pass |
| 32768x1 | base | 6353.710 | 1.0000× | 54.88 / 74.49 | 201.1 | — | control |
| 32768x1 | hostbank | 15833.342 | 2.4919× | 65.90 / 76.32 | 113.1 | 0.1605% | pass |
| 32768x1 | wideplus | 16327.578 | 2.5697× | 65.97 / 76.27 | 115.3 | 0.1955% | pass |

## Other attempts

- full-8192x1-s finished at 19593.08 tokens/s/GPU. No matching completed control in this suffix.
- spine-1024x1-s finished at 12054.49 tokens/s/GPU. No matching completed control in this suffix.
- base-1024x1-s. Canceled during a coverage priority change.
- spine8k-8192x1-r. Stopped before a complete measurement. See launch.log.

## Runtime differences

All variants keep the reference training data, optimizer, loss and adapter settings. FP8 frozen projections and BF16 intermediate contractions change numerical precision. No bitwise training equivalence is claimed.

- **device, capture and island** explore device-resident dispatch, dense graph capture and local expert graph capture. The GPU prefix accounts for rank-dependent expert dropout consumption alongside the native dense draws.
- **spine** expands the graph through both DeepEP exchanges and overlapping shared expert computation. Routing and load counting run each update. New input tensors, gate values, assignments and adapter weights feed replay. **spine2k** shares a graph pool across forwards in layer order and backwards in reverse order. **spine4k** replays just the local down projection. **spine8k** replays both local products. It stopped at the post-capture memory guard.
- **velocity, storm and blizzard** use fixed-capacity intra-node CUDA IPC without a host count synchronization. The last source row of the device prefix matrix supplies the live receive count. An independent histogram of local IDs supplies expert boundaries. The weighted adjoint reads the original output gradient. These experiments also apply FP8 Mamba products and compact scan state. Longer variants use selective replay. Blizzard moves the original frozen BF16 banks to CPU before graph capture.
- **turbo, direct, defer and full** explore packed dropout, replicated frozen dense weights, one adapter-only FSDP2 root, direct input reads, deferred gradients and resident Mamba products. **ranked** measures replay on each rank and selects activations locally. **opcache** adds individual expert-product caching. **hostbank** keeps both FP8 orientations resident, parks original BF16 banks in host memory until training finishes and uses a compact scan with shared decay prefixes. **wideplus** also stores two FP8 orientations of each frozen shared-expert weight and logs the first call for each local kernel orientation. **fixedgraph** captures Mamba and shared FFNs separately while leaving variable expert routing eager.

The specifications (specs in the archive) identify the exact overlay sequence. Source checks cover all Python files under halo. The model is nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16 at a9904d24bcc1d289a1950fa9d2b978c47cf903b9. The dataset is HuggingFaceH4/ultrachat_200k at 8049631c405ae6576f93f445c6b8166f76f5505a, train_sft, seed 42. The public Halo image (image in the archive) provides PyTorch, Triton and DeepEP. Published research informing the EP8 experiments included achen2089/halo at 5f89f1f30669f99455bc5a5869d525488b098b9c for frozen replication and mixer graphs, and Profilist/halo at 7de522b22b4287a7b647b32f8402d21e4e1e95fa for recomputation planning.

## Fresh pair

Run from the accompanying EP1 checkout with the same halo tree as 2264f016d9d89095347adedc339097b9ab2e30c4. Extract the archive outside the checkout. Set EP8 to the absolute path of its ep8 directory and BASE to a clean checkout of 2e91de0e3aab1387d608845ecc3ec119c7924775. Select a variant and its point from the same table row. Supply a new writable destination on a large disk. The wrapper copies a separate runtime, verifies the applied source, runs both reference launches with independent scratch paths and judges only their new recordings. Neither checkout is modified.

```bash
bash "$EP8/reproduce" "$BASE" velocity 2048x1 /scratch/new-ep8-pair
```

## Archive readback

These commands check the included files and recompute the single-pair comparisons without starting GPUs.

```bash
(cd "$EP8" && sha256sum -c SHA256SUMS)
PYTHONPATH="$BASE" python -B "$EP8/judge.py" "$EP8/raw/results" r > /tmp/ep8-readback.json
cmp "$EP8/checks.json" /tmp/ep8-readback.json
```

## Shared projections at long context

The last two wideplus runs extend hostbank with resident E4M3 orientations of the shared feed-forward weights in forward and in the input adjoint. The same overlay reports a local projection on first use per bank and tile layout instead of logging each row count. These effects were measured together. Each launch logged 368 forward products and 368 input adjoints at first use, plus restoration of all 46 parked banks on each of eight ranks. This is approximate FP8 arithmetic. The records support the listed loss checks, not bitwise equivalence to BF16.
