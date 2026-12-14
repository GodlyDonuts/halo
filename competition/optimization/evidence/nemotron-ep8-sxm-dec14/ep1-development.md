# Separate EP1 development measurement

The following table was recorded on an independent H100 SXM single-GPU rank-32 LoRA QAT build, not the submitted EP8 runtime. One matched pair per layout; 4.2882× geometric-mean throughput improvement. Not a qualified three-repeat grid.


Each layout has one stock launch and one launch of the same primary QAT build. Times cover updates 6–12. Loss compares updates 2–12. The norm column uses all twelve steps. The final column shows the additional milliseconds per update needed to reach 5.5× on that layout.

| Layout and raw logs | Stock ms | QAT ms | Mean ratio | Median ratio | Mean loss Δ | Mean gradient norm Δ | QAT reserve GiB | Gap ms |
|:--|--:|--:|--:|--:|--:|--:|--:|--:|
| 1K × 1 | 348.411 | 75.038 | 4.6431× | 4.6152× | -0.2984% | +0.326% | 69.879 | 11.69 |
| 1K × 17 | 2268.423 | 503.297 | 4.5071× | 4.5095× | +0.1490% | +3.150% | 76.951 | 90.86 |
| 2K × 1 | 440.895 | 98.586 | 4.4721× | 4.1589× | +0.0792% | -4.943% | 74.566 | 18.42 |
| 2K × 9 | 2411.675 | 541.026 | 4.4575× | 4.4026× | +0.0927% | +1.320% | 77.307 | 102.54 |
| 4K × 1 | 634.612 | 156.929 | 4.0439× | 4.0453× | +0.0484% | +0.732% | 75.369 | 41.55 |
| 4K × 4 | 2141.660 | 491.640 | 4.3561× | 4.3603× | +0.1757% | +1.756% | 75.527 | 102.25 |
| 8K × 1 | 1152.228 | 283.259 | 4.0677× | 4.0656× | +0.0454% | -0.023% | 77.555 | 73.76 |
| 8K × 2 | 2179.172 | 511.996 | 4.2562× | 4.2562× | +0.0582% | +5.941% | 75.289 | 115.78 |
| 16K × 1 | 2272.357 | 560.195 | 4.0563× | 4.0024× | +0.0795% | +1.014% | 75.328 | 147.04 |
| 16K × 2 | 4917.818 | 1115.071 | 4.4103× | 4.3853× | +0.0519% | +1.762% | 76.812 | 220.92 |
| 32K × 1 | 5122.043 | 1293.097 | 3.9610× | 3.9641× | +0.1282% | +2.763% | 76.676 | 361.82 |

