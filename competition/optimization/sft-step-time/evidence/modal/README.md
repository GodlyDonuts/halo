# How Modal supported Nemotron optimization

We used Modal to validate Halo’s Nemotron Lightning Mamba kernels and find the largest common batch at 32K context. Six experiments each used one H200 and the pinned public Halo Hopper image. The launches exercised native rank-32 LoRA SFT on the same pinned public UltraChat rows within each pair.

| Work | Trainer launches | Completed | Measured launch time |
| --- | ---: | ---: | ---: |
| 32K batches one, two and three | 6 | 6 | 14.81 min |
| 32K batch-four capacity check | 2 | 1 | 4.61 min |
| 32K batch-three compound pilot | 2 | 2 | 6.08 min |
| 32K batch-three compound repeat | 6 | 6 | 18.56 min |
| Total | 16 | 15 | 44.06 min |

The time is the sum of measured trainer process durations, including model loading inside each launch. It excludes worker preparation, the archived data preparation runs and artifact collection. Fifteen trainers completed twelve optimizer updates. One stock batch-four launch ran out of memory while the candidate completed. Batch three was the largest measured common batch for that H200 recipe.

Three compound batch-three pairs reached **1.4732×** stock steady throughput with the original data and loss checks. The work guided the subsequent choice of Mamba kernels and capacity experiments. The H100 result reported in the competition manifest was measured separately.

The [measured receipt](evidence.json) records every elapsed time, completion status, source-file SHA-256, and a fingerprint of each Modal app and call. The [launcher excerpt](launcher-excerpt.py) preserves the H200 binding, public image pin, read-only model mount, function budgets and detached invocation from the actual launcher. Private identifiers are redacted. The excerpt omits the benchmark bodies.
