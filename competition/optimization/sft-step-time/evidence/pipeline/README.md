# Supplementary Nemotron data and tokenizer measurements

These are separate Nemotron Lightning experiments. The SFT manifest reports GPU optimizer steps with its own runtime. The comparisons below use different revisions and clocks.

![Operation throughput and the complete launch clock](pipeline.png)

## CPU16 reference measurements

| Workload and clock | Stock | Candidate | Evidence |
| --- | ---: | ---: | --- |
| FineWeb-Edu tokenizer, text tokens/s | 2,945,699.4 | 192,301,574.9 | [65.282×, three pairs](reference-tokenization.txt) |
| Tokenizer, median launch to exit | 51.3 s | 15.9 s | Same three pairs, 3.226× using the unrounded launch times |
| Unicode-guarded data bake, input rows/s | 2,401.0 | 18,573.6 | [7.7358×, three pairs](reference-data-processing.txt) |
| Unicode-guarded bake, median launch to exit | 56.6 s | 21.2 s | Same three pairs |
| Direct Arrow complete bake, fresh checkout to exit | 71 s | 32 s | [One independent launch per arm](receipts.json) |

All reference measurements used 16 pinned CPU cores on H100 hosts. The tokenizer pairs used a single H100 SXM host and processed the 100,000-document reference sample. All 104,641,092 token IDs matched across 391 blocks, including discarded warmups. The tokenizer uses [Darby Bailey’s public CETRIS](https://github.com/darbybailey/halo/tree/b7bd7630910ecd1ad32d4629b75247c5cd84ec5a) as a foundation. Fresh tokenizer checkouts including sample preparation separately took 113.29 s for stock and 76.13 s for the candidate in one replay per side.

The repeated data bake checked packed IDs and document boundaries on the FineWeb reference row. The independent Direct Arrow run produced the same 22,345 packed rows, 91,192,683 output token IDs and content digest across both arms. Its measured bake window moved from 2,341.4269 to 22,381.3787 input rows/s. This is a separate single-pair replay with a different candidate revision.

## HyperTok development measurements

Devin’s HyperTok component tests used five interleaved repeats on an eight-vCPU AVX2 Xeon VM against earlier HyperTok revisions.

- On 70,622 FineWeb-like ZSTD Parquet rows, the Parquet-to-packed-Arrow path fell from 291.91 to 252.21 ms, or 614.2 to 710.9 million packed tokens/s. Arrow table values matched.
- On 2,000 long 13-turn chat fixtures capped at 4,096 tokens, chat-to-packed-Arrow fell from 107.49 to 31.48 ms. Token IDs, labels and positions matched, yielding 3.42× against the earlier HyperTok build.
- On a separate in-memory fixture, the windowed BFD component fell from 204.29 to 155.77 ms, or 877.7 to 1,151.0 million packed tokens/s. The packed arrays matched the component control.

An independent local HyperTok correctness replay matched all 104,641,092 reference token IDs and all 22,345 ordered TRL packing bins at revision `7b34c7a5c7d0b7484769b87be835e9aa7369c3e7`. [Checks and source receipt fingerprints](receipts.json)

## Raw reference records

[Tokenizer report](tokenization.json) · [All tokenizer launches](tokenization.tar.gz) · [Processing report](processing.json) · [All processing launches](processing.tar.gz)
