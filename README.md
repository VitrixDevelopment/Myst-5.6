# Myst

**A local-first, from-scratch ~1B transformer workbench for coding and reasoning, with a clean desktop chat UI.**

Myst is an original model implementation and training system—not a renamed pretrained model. The default architecture has **998,344,704 parameters**, a 32K byte-level BPE vocabulary, grouped-query attention, RoPE, SwiGLU, tied embeddings and a 4K context window.

> **Release status:** this repository provides the architecture, trainer, data pipeline, evaluation harness, local API, chat UI and Windows packaging. It does **not** include a competitively pretrained 1B checkpoint. `myst init` creates random weights. Useful coding/reasoning ability requires a large licensed curriculum and a real training run. No benchmark scores are claimed.

## What is included

- **Original transformer:** 24 layers, 2048 hidden, 16 query heads / 4 KV heads, SwiGLU, RMSNorm, RoPE.
- **Training:** resumable pretraining and SFT, gradient accumulation/checkpointing, mixed precision, memory-mapped token packs.
- **Acceleration paths:** PyTorch SDPA, optional FlashAttention-2, PEFT LoRA, bitsandbytes QLoRA, optional Unsloth.
- **Local inference:** streaming generation, preallocated KV cache, CPU dynamic int8, CUDA NF4 loading path.
- **Data pipeline:** explicit public GitHub code collection with license allowlist and commit pinning; GSM8K preparation with heldout test split; provenance manifests.
- **Desktop UI:** chat, model setup, training queue, evaluations, settings, guarded auto-training.
- **Windows `.exe`:** PyInstaller spec and GitHub Actions workflow build a portable CPU desktop folder.

## Quick start: development

Requires Python 3.11 and Node.js 22.

```bash
python -m venv .venv
# Linux/macOS
source .venv/bin/activate
# Windows PowerShell: .\.venv\Scripts\Activate.ps1

pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -e ".[ml,desktop,dev]"
cd frontend && npm install && npm run build && cd ..
myst doctor
myst-desktop
```

For a browser-only local server:

```bash
myst serve --host 127.0.0.1 --port 8000
```

Open `http://127.0.0.1:8000`. The API is loopback-only by default.

## Windows executable

```powershell
.\scripts\setup_windows.ps1
.\scripts\build_windows.ps1
```

Output: `dist/Myst/Myst.exe` plus runtime files. Keep the folder together. The `Windows desktop` GitHub Actions workflow builds the same CPU-only artifact. Model weights are external; load a checkpoint directory in the UI.

For NVIDIA training, run `.\scripts\setup_windows.ps1 -Gpu`, then install optional accelerators in compatible environments. See [docs/WINDOWS.md](docs/WINDOWS.md) and [docs/ACCELERATION.md](docs/ACCELERATION.md).

## Train from scratch

The starter curriculum is intentionally small and is **not sufficient** for a competitive 1B model. Expand it with audited, licensed code, mathematics, technical text and instruction data before a serious run.

```bash
# 1. Prepare public data (explicit license acceptance required)
myst data github --repos-file config/code_repos.txt --output data/raw --accept-licenses
myst data gsm8k --output data/processed/gsm8k --accept-mit

# 2. Deduplicate, split and record provenance
myst data prepare --inputs data/raw/code.jsonl --output data/processed

# 3. Train tokenizer on the training split only
myst tokenizer --input data/processed/train.jsonl --output data/tokenizer --vocab-size 32768

# 4. Build memory-mapped packs
myst tokenize-data --input data/processed/train.jsonl --tokenizer data/tokenizer --output data/processed/train.bin
myst tokenize-data --input data/processed/eval.jsonl --tokenizer data/tokenizer --output data/processed/eval.bin

# 5. Initialize original weights (optional; training can initialize directly)
myst init --output checkpoints/myst-1b-init --tokenizer data/tokenizer --preset 1b

# 6. Pretrain, then instruction-tune
myst train --config config/pretrain_1b.example.json
myst train --config config/sft_qlora.example.json
# or, in an Unsloth-compatible environment:
myst train --config config/sft_unsloth.example.json
```

Recipes are starting points, not measured optima. Full 1B pretraining is a workstation/server job. Low-end devices should consume trained, quantized checkpoints.

## Evaluate honestly

```bash
myst evaluate --checkpoint runs/myst-1b-qlora/best \
  --dataset data/processed/gsm8k/gsm8k_eval.jsonl \
  --task gsm8k --limit 100 --output runs/gsm8k.json
```

The harness records checkpoint path, dataset hash, sample count, decoding settings and model status. It supports GSM8K numeric exact match, generic exact match and heldout loss. It does **not** execute generated code. Add an isolated sandbox before execution-based coding benchmarks.

## Automatic training

Auto-training is **off by default**. Enabling it requires both the switch and explicit consent, plus a prepared local recipe. On Windows, Myst checks idle time, AC power and free VRAM before queueing. It never silently downloads a curriculum or replaces the active chat model. Training writes candidate checkpoints; review evaluation before promotion.

## Verify the plumbing

```bash
myst smoke --output runs/smoke
pytest -q
ruff check src tests
```

`myst smoke` trains a tiny synthetic model end to end. It validates software plumbing only; it is not Myst-1B and not a quality benchmark.

## Repository map

```text
src/myst/model/       Original transformer, config, safe checkpoints
src/myst/data/        Licensed corpus preparation, token packs, SFT datasets
src/myst/training/    Native/LoRA/QLoRA/Unsloth backends and resumable trainer
src/myst/inference.py Streaming local generation
src/myst/server/      FastAPI API, SQLite storage, guarded job queue
frontend/             React chat/training/evaluation UI
packaging/            PyInstaller Windows desktop spec
config/               Example recipes and proposed public code sources
docs/                 Architecture, training, acceleration, data, Windows, security
tests/                CPU tests; GPU tests are marked and skip without CUDA
```

## Documentation

- [Architecture](docs/ARCHITECTURE.md)
- [Training](docs/TRAINING.md)
- [Acceleration](docs/ACCELERATION.md)
- [Data and evaluation policy](docs/DATA.md)
- [Windows desktop](docs/WINDOWS.md)
- [Security and privacy](docs/SECURITY.md)

## License

Code is Polyform noncommercial. Model weights produced from your data are your responsibility; dataset licenses and notices still apply. See [LICENSE](LICENSE) and [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
