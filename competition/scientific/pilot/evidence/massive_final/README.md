# Held-out MASSIVE comparison

The fixed 900-example adapter ran against the pinned unchanged model on 72 requests from Finnish, Thai, and Urdu across seeds 42, 391, and 2026. Each original source ID was unique and absent from training and validation. Reference bytes matched between both GPU arms and the CPU verifier. All 432 attempts completed and returned scorable JSON.

| Metric | Unchanged | Trained |
|---|---:|---:|
| Exact intent and typed slots | 13/216 | 64/216 |
| Exact intent | 126/216 | 142/216 |
| Exact slot multiset | 21/216 | 78/216 |
| Slot micro-F1 | 21.21% | 33.72% |
| Output tokens | 9,610 | 4,555 |
| Generation wall time | 324.30 s | 155.51 s |
| MMLU | 134/192 | 129/192 |

Joint accuracy gained 23.61 percentage points, with 57 improved and 6 regressed attempts. The 95% paired bootstrap interval is +13.43 to +34.26 percentage points, clustering repeated seeds by the 72 original requests. Each seed and each locale improved. The strongest offline simple control reused the unchanged intent and always emitted no slots, scoring 57/216. It scored zero on requests with slots. The trained model went from 3/72 to 23/72 on one-slot requests and tied 4/72 on requests with two or more slots. MMLU had 8 gains and 13 regressions.

The final job merged exactly the six inference files prepared for release and reloaded with zero maximum probe-logit error and all 23 FP32 router vectors unchanged from merge to reload. The final job ran on one H200 and stopped. Original training and optimizer checkpoints remain hash-verified in two private stores.
