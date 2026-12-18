# Data and evaluation policy

Myst does not silently scrape the device or download training data. Collection commands require explicit license acceptance flags.

## Starter sources

- Public GitHub repositories in `config/code_repos.txt`, pinned to commit SHAs. Only MIT/Apache-2.0/BSD repository-level licenses are accepted by the collector. Review per-file notices before redistribution.
- OpenAI GSM8K from the official archived repository. The train split is used for SFT; the official test split is written only to `gsm8k_eval.jsonl`.
- [HuggingFaceFW/fineweb-edu](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu), optionally read with `datasets.load_dataset(..., streaming=True)`. The example uses the pinned `sample-10BT` revision and does not create a corpus JSONL or token-pack download. Hugging Face may still cache small client metadata.

FineWeb-Edu is released under **ODC-BY 1.0** and its use is also subject to [Common Crawl's Terms of Use](https://commoncrawl.org/terms-of-use). Preserve the attribution in `THIRD_PARTY_NOTICES.md` and the stream manifest. Its dataset card warns that code is not prevalent; use a licensed code corpus and instruction data for coding goals.

## Provenance

Prepared records retain source, license and SHA-256. Manifests record input hashes, split counts and skipped records. Token packs record source and tokenizer hashes. Streaming runs instead record the dataset, pinned revision, subset, license, tokenizer hash, split rule, and live record/token counters; they do not claim a hash of the entire remote corpus.

## Limitations

- Exact deduplication is not near-duplicate or benchmark decontamination.
- Repository-level license detection is not a legal audit.
- GSM8K alone does not make a strong reasoning model.
- Coding quality needs diverse, licensed code and instruction data, plus execution-based evaluation in an isolated runner.
- The bundled evaluation harness measures GSM8K numeric exact match, generic exact match and heldout loss. It does not execute generated code.

## No fabricated scores

The repository ships no leaderboard numbers. Evaluation results include checkpoint path, dataset hash, sample count, decoding settings and model status. Compare only under matching protocols.
