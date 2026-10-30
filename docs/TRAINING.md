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

## Resume

The output directory stores `training_state.pt` with optimizer, scheduler, scaler, RNG and global step. Run the same recipe with `--resume`. Changing data or hyperparameters is rejected to prevent misleading resumes. Cancellation stops at a microbatch boundary; the last periodic checkpoint remains available.

## Automatic training

Auto-training is off by default. It requires both the enable switch and explicit consent in Settings, plus a prepared local recipe. On Windows it checks user idle time, AC power and free VRAM before queueing. It never silently downloads a curriculum. Linux/macOS idle detection is conservative and does not auto-start.

## Promotion

Training writes `best/` based on heldout loss, but does not automatically replace the active chat model. Load the candidate explicitly after reviewing evaluation. This prevents a background job from silently degrading the assistant.
