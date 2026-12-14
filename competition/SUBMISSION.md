# Submission

## Track

- Track `opt-nemotron`
- Model `nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16`
- Category `tokenization`
- Reference row `nemotron-3.5-lightning-tokenization-cpu16`
- Team lead @GodlyDonuts
- Public fork branch `submit/opt-nemotron`

## Result

The official FineWeb-Edu row increased from **2,502,782.0 to 32,287,546.7 tokens/s**, a **12.900×** gain across three cold pairs on 16 pinned CPU cores on an H100 host. Every official check passed. [Official benchmark report](optimization/evidence/tokenization-direct-arrow-official-h100/report.txt) · [Independent H100 repeat](optimization/evidence/tokenization-direct-arrow-second-host-h100/report.txt)

Halo reads Arrow UTF-8 buffers with the pinned Gigatoken encoder and uses token offsets to build the attention masks. In a single-rank scratch bake, up to eight forked workers inherit the encoder and write Arrow shards in source order. The stock fallback encodes documents with Unicode regex differences. Full token, mask, and packed-row checks passed. [Full-sample parity](optimization/evidence/tokenization-direct-arrow-integration-h100/parity-summary.json) · [Independent text and packing check](optimization/evidence/tokenization-direct-arrow-transfer-h100/transfer-summary.json)

## Reproduction

```bash
python scripts/benchmarks/reference/compare.py measure nemotron-3.5-lightning-tokenization-cpu16
```

The candidate completed the clean-cache command within 1.05 minutes and matched stock. [Clean-cache reproduction](optimization/evidence/tokenization-direct-arrow-official-h100/clean-reproduction.json)

## Materials and scope

The pinned Nemotron tokenizer and FineWeb-Edu sample define the measured workload. The optimized path covers packed raw text on the 16 pinned CPU cores in the reference configuration. [Gigatoken 0.9.0](https://github.com/marcelroed/gigatoken) · [Hugging Face Tokenizers 0.23.1](https://github.com/huggingface/tokenizers/tree/v0.23.1)


## Public writeup

https://huggingface.co/spaces/Godlydonuts/halo-nemotron-final

## Acknowledgment

Rules read and accepted by @GodlyDonuts on December 3, 2026. Extended cutoff: December 13, 11:59 PM Pacific / December 14, 2:59 AM Eastern.

The public manifest includes the sanitized, verified trajectory archive and raw paired benchmark launches.
