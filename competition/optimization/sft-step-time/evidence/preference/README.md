# Preference training and scoring on one H100

These development measurements use NVIDIA Nemotron 3.5 Lightning 30B-A3B. Offline GRPO ran complete optimizer updates. SMPO and DPO measured the output head, objective and gradients in isolation. Each method has its own control and timing scope.

![Offline GRPO throughput of 1,480, 2,071 and 2,370 input tokens per second for stock checkpointed, stock retained and fused Mamba retained. SMPO head medians of 77.74 to 31.91 ms and 69.33 to 26.01 ms. DPO head median of 105.51 to 38.45 ms.](preference-h100.png)

## Offline GRPO

One H100 PCIe ran one launch per arm, each with 128 updates and rank-8 LoRA, batch size one per device, prompt cap 512 and completion cap 1,024. The fixed fixture uses the first 16 valid groups from `openbmb/UltraFeedback` revision `40b436560ca83a8dba36114c22ab3c66e43f6d5e`. All arms used the same recorded input and completion token counts at every update.

| Runtime and activation policy | Steady input tokens/s | Trainer seconds | Launch seconds |
|---|---:|---:|---:|
| Stock Halo, checkpointed | 1,480 | 90.55 | 147.10 |
| Stock Halo, retained | 2,071 | 71.98 | 129.67 |
| Fused Mamba, retained | 2,370 | 56.85 | 130.94 |

Both stock controls use Halo base `2e91de0e3aab1387d608845ecc3ec119c7924775`. The separate development runtime fuses BF16 Mamba state and diagonal work. At equal retention it delivers 1.144× steady throughput with a maximum recorded per-update loss difference of 0.0023. Launch time was 1.28 seconds longer at equal retention. The checkpointed comparison also includes a different memory and replay policy. This EP1 fixture differs from the reference EP8 workload and from the submitted SFT runtime.

## SMPO and DPO head components

Both probes ran separately on one H100 SXM. They use the stock Halo objective with reconstructed preference IDs, synthetic hidden states, and identity metric gathers. The stock head projects the full padded sequence. The experimental head projects the positions with targets and preserves the original weight-gradient reduction layout.

- **SMPO** uses the actual BF16 Lightning output-head weight and eight interleaved measurements per arm in each of two windows. Median head forward and backward fell from 77.74 to 31.91 ms and from 69.33 to 26.01 ms. Loss, metrics and gradients matched exactly. Four head-only fused AdamW updates per window also matched.
- **DPO** uses synthetic weights with the Lightning head dimensions and a separate sparse adjoint. Five observations per arm give a median of 105.51 to 38.45 ms. Fourteen recorded equality checks passed. The decoder and full reference-model compute are outside the timed boundary.

Complete SMPO and DPO trainer timings remain unmeasured in this evidence. The chart and numbers describe these experiments independently of the SFT submission and official eight-GPU reference results.

## Evidence

[Portable proof](proof.json) records the GRPO per-update counts and losses, head samples, equality receipts and source archive digests. Run `python3 plot.py` with Matplotlib to regenerate the chart. With the original receipts available, `python3 extract.py "$EVIDENCE" proof.json` rechecks the source and regenerates the portable proof.

The [Droptops preference writeup](https://github.com/Droptops/halo/blob/4dd772e0e7a9f47591de5d6198162579537f865b/competition/SUBMISSION.md) motivated testing completion-only projection. These head probes keep Halo's objective and use their own ordered gradient layout. They are separate from the submitted SFT method.
