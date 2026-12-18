# Training Myst

## Status

This repository contains an architecture and training system, not a competitively pretrained 1B release. `myst init` creates random weights. Useful coding/reasoning behavior requires a large, audited curriculum and substantial compute. Do not publish benchmark claims until measured.

## Pipeline

1. Collect public code with `myst data github --accept-licenses`.
2. Prepare GSM8K with `myst data gsm8k --accept-mit`; only the train split enters SFT.
3. Add more licensed code, math, technical text and instruction data. The starter corpus is far too small for competitive pretraining.
4. Deduplicate and split: `myst data prepare --inputs ... --output data/processed`.
5. Train the tokenizer on the training split only: `myst tokenizer --input data/processed/train.jsonl --output data/tokenizer`.
6. Build token packs: `myst tokenize-data --input data/processed/train.jsonl --tokenizer data/tokenizer --output data/processed/train.bin` and likewise for eval.
7. Pretrain: `myst train --config config/pretrain_1b.example.json`.
8. Instruction-tune with QLoRA or Unsloth using the example recipes.
9. Evaluate heldout loss and task accuracy. Review before loading a candidate as the active model.

Recipes are validated before queueing: integer/boolean fields are type-checked, numeric values must be finite and in range, dataset/tokenizer paths must exist, and mixture weights must be finite, nonnegative, and normalized from a positive sum. Packed data and SFT labels retain the Hugging Face aligned-label convention; the model performs the causal shift internally for native/PEFT compatibility.

## Stream FineWeb-Edu without a corpus download

Install the optional streaming client in the environment that will run training, then use the bounded example recipe:

```bash
python -m pip install -e ".[ml,stream]"
myst train --config config/fineweb_edu_stream.example.json
```

Use a compatible PyTorch/CUDA installation for an NVIDIA run. The recipe selects `sample-10BT` at a full pinned commit SHA, leaves `train_files` and `eval_files` empty, and calls `load_dataset(..., streaming=True)`. Records are tokenized only when a batch is requested; no corpus JSONL or `.bin` token pack is produced. The Hugging Face client can cache small metadata, and training requires network access to Hugging Face.

The example's initial budget is **100 steps × 4 accumulated microbatches × 1 row × 1024 tokens = 409,600 input tokens**. This is deliberately a small baseline, not a usable 1B release. Increase the budget only after measuring loss, throughput, memory, and heldout results. `max_records` defaults to **20,000** and limits raw records read by each independent train/validation iterator; it must be an integer from 1 through 100,000,000, and explicit `null` is rejected. `tokenizer_records` cannot exceed `max_records`.

`max_document_tokens` bounds retained document tokens before one EOS token is appended. Encoder input is also capped at `4 × max_document_tokens` Unicode characters; the backend encodes at most `max_document_tokens + 1` tokens so exact-boundary documents can be distinguished from truncated ones. `truncated_documents` counts character- or token-clipped documents, not an exact-boundary document that needed no clipping. Records over 2,000,000 characters, blank/non-string text, and invalid UTF-8 are skipped. These are encoder-input, token-buffer, and cache bounds—not a guarantee of total process RSS, because the Hugging Face client and each source record still require memory.

The automatic tokenizer reads at most `tokenizer_records` raw records, keeps only usable training-routed documents, applies the same derived character cap, and saves only tokenizer/provenance files under `output_dir/tokenizer`. Supplying `tokenizer_dir` or `base_checkpoint` skips automatic tokenizer creation.

Train/validation routing is a deterministic SHA-256 hash of the pinned revision and record ID (with URL/text fallback). The two iterators therefore route the same record to only one split. A bounded cache of `max_eval_batches × micro_batch_size` validation windows is reused at every evaluation so best-checkpoint comparisons use the same heldout windows. Checkpoint metadata records the remote revision and live counters rather than pretending to hash the whole dataset.

**Coding limitation:** the FineWeb-Edu card explicitly says code is not prevalent and recommends a code dataset. This baseline does not establish coding ability. Add an audited code mixture and instruction-tuning/evaluation stage before calling the assistant useful for coding.

## Resume

The output directory stores `training_state.pt` with optimizer, scheduler, scaler, RNG and global step. Run the same recipe with `--resume`. Changing data or hyperparameters is rejected to prevent misleading resumes. **`max_steps` must remain unchanged** because it determines the cosine schedule; extending it is not a bit-for-bit continuation. Explicit resume fails before model or tokenizer loading if `training_state.pt` is missing. In particular, cancellation before the first checkpoint cannot be resumed as though it were an existing run; choose a fresh output directory for a new attempt. Cancellation otherwise stops at a microbatch boundary and the last periodic checkpoint remains available.

Streaming checkpoints additionally store raw-record cursors, bounded token buffers, and the validation cache. Resume re-reads/skips the pinned stream prefix and restores those cursors; it does not materialize the corpus. State loading rejects impossible record counters, out-of-range tokens, oversized buffers, and disagreement among the token counter, window cursor, and buffer.

## Automatic training

Auto-training is off by default. It requires both the enable switch and explicit consent in Settings, plus a prepared local recipe. On Windows it checks user idle time, AC power and free VRAM before queueing. It starts with `resume=false` for a missing or empty output directory and resumes when `training_state.pt` exists. It refuses to overwrite a nonempty output directory that has no resumable state, and it rejects an explicitly resuming recipe whose checkpoint is missing. Auto-training does not choose a new curriculum or enable streaming itself; a selected streaming recipe still accesses its pinned network source. Linux/macOS idle detection is conservative and does not auto-start.

## Promotion

Training writes `best/` based on heldout loss, but does not automatically replace the active chat model. Load the candidate explicitly after reviewing evaluation. This prevents a background job from silently degrading the assistant.
