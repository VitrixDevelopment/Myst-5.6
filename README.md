# Myst

**A local-first, from-scratch ~1B transformer workbench for verified coding, reasoning, and interactive 3D visualization.**

Myst is an original model implementation and training system—not a renamed pretrained model. The default architecture has **998,344,704 parameters**, a 32K byte-level BPE vocabulary, grouped-query attention, RoPE, SwiGLU, tied embeddings and a 4K context window.

> **Release status:** this repository provides the architecture, trainer, data pipeline, evaluation harness, local API, chat UI and Windows packaging. It does **not** include a competitively pretrained 1B checkpoint. `myst init` creates random weights. Useful coding/reasoning ability requires a large licensed curriculum and a real training run. No benchmark scores are claimed.

## What is included

- **Original transformer:** 24 layers, 2048 hidden, 16 query heads / 4 KV heads, SwiGLU, RMSNorm, RoPE.
- **Training:** resumable pretraining and SFT, gradient accumulation/checkpointing, mixed precision, memory-mapped token packs.
- **Acceleration paths:** PyTorch SDPA, optional FlashAttention-2, PEFT LoRA, bitsandbytes QLoRA, optional Unsloth.
- **Local inference:** streaming generation, preallocated KV cache, CPU dynamic int8, CUDA NF4 loading path.
- **Optional model API:** explicitly configured OpenAI-compatible chat/completions over JSON or SSE, with a bounded four-tool verification loop; no universal proprietary-API support is claimed.
- **Data pipeline:** explicit public GitHub code collection with license allowlist and commit pinning; GSM8K preparation with heldout test split; provenance manifests.
- **Desktop UI:** Auto, Reasoning, Code + tests, and 3D modes; model setup, training queue, evaluations, settings, and guarded auto-training.
- **Per-request Python reports:** structural preflight/response checks for every chat, plus intent-specific arithmetic, code, and scene checks. Skipped and unexecuted behavior is labeled honestly.
- **Interactive 3D Lab:** five Python-generated presets and validated custom scenes with orbit/pan/zoom, PNG export, and data-only JSON export.
- **Opt-in generated Python execution:** off by default; static checks always run, while behavioral execution requires explicit consent in Settings.
- **Windows `Myst.exe`:** branded standalone and portable CPU builds with application metadata, packaged startup smoke tests, ZIP packaging, and SHA-256 checksums.
- **Future MCP/device tools:** a deny-by-default, consent-mediated design is documented in [docs/MCP.md](docs/MCP.md); MCP execution and autonomous device control are **not included** in this release.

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

Outputs:

- `dist/Myst.exe` — standalone launcher with an embedded runtime.
- `dist/Myst-Windows-x64-CPU.zip` — portable `Myst/` folder; extract to an empty folder and run `Myst/Myst.exe`.
- `dist/SHA256SUMS.txt` — hashes for both release files.

The build launches both executables with `--smoke` to verify packaged imports, the loopback API, Myst UI assets, and clean shutdown. The `Windows desktop` GitHub Actions workflow runs the same verification and uploads release-ready assets. Builds are unsigned, so Windows SmartScreen may warn. Model weights are external; load a checkpoint directory in the UI.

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

### Optional FineWeb-Edu streaming baseline

To stream a bounded amount of [FineWeb-Edu](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu) directly into native pretraining instead of preparing a downloaded corpus:

```bash
python -m pip install -e ".[ml,stream]"
myst train --config config/fineweb_edu_stream.example.json
```

The example uses `sample-10BT` at a pinned revision and starts with 100 steps/409,600 input tokens. It creates no corpus JSONL or token-pack files; records are tokenized on demand with bounded encoder input, document tokens, buffers, and evaluation cache. Each train/validation iterator defaults to at most 20,000 raw records. If no tokenizer is supplied, a separately bounded streamed prefix trains one and saves only tokenizer/provenance files. Network access and the optional `datasets` dependency are required. Resume requires an existing checkpoint and the same `max_steps`; auto-training will not overwrite a nonempty incomplete output directory. This small run is an experiment, not a usable 1B checkpoint. FineWeb-Edu contains little code, so coding goals also require an audited code mixture, instruction tuning, and measured evaluations. See [the training guide](docs/TRAINING.md#stream-fineweb-edu-without-a-corpus-download) for exact limits, resume behavior, and licensing.

## Evaluate honestly

```bash
myst evaluate --checkpoint runs/myst-1b-qlora/best \
  --dataset data/processed/gsm8k/gsm8k_eval.jsonl \
  --task gsm8k --limit 100 --output runs/gsm8k.json
```

The harness records checkpoint path, dataset hash, sample count, decoding settings and model status. It supports GSM8K numeric exact match, generic exact match and heldout loss. Benchmark evaluation does **not** execute generated code; the interactive workbench's separate generated-Python option is disabled unless you explicitly enable it.

## Per-request verification and 3D

Every chat request receives request/context preflight and response-contract checks. Auto mode routes requests to explicit capabilities; Reasoning, Code + tests, and 3D scene modes can also be selected directly.

- **Reasoning:** extracts a concise model-provided plan, evaluates independent `myst-check` arithmetic with Python, and compares it with the final numeric answer. A plan or matching calculation is not proof that the problem was interpreted correctly.
- **Code:** parses Python and test fences, applies static API/complexity checks, and reports individual test results. Generated test functions are **not executed by default**. Explicitly enabling `generated_python_consent` in Settings opts new requests into a restricted subprocess with module views, audit hooks, wall-time/RSS/output limits, and timeouts. This reduces accidental impact; it is **not a hostile-code security boundary**. Review generated code and leave the option off when not needed.
- **3D:** parses duplicate-key-safe JSON, validates schema/resources/finite geometry/mesh indices/graph references, and evaluates safe surface expressions. Only normalized data reaches Three.js—never model-provided JavaScript. The 3D Lab works without a loaded model.
- **Honest reports:** `passed`, `failed`, `skipped`, and `unverified` are distinct. Structural validation does not establish semantic correctness, and no reasoning-quality claim is made without training and measured evaluation.

## Optional model API and fixed tools

Open **Model & tools → Model API** to configure an OpenAI-compatible chat/completions base URL or full endpoint, model ID, and optional API key. Myst supports ordinary JSON and streaming SSE responses, including native function calls. An experimental local JSON-fence protocol is separately selectable for checkpoints that actually emit it; arbitrary checkpoints may never produce valid calls.

The fixed registry contains arithmetic evaluation, scene validation, response verification, and generated-Python tests. Arguments are schema-validated and bounded, results are returned as untrusted data to a bounded number of model rounds, and recent calls are audited. Generated-Python behavioral execution still requires its separate explicit consent. There is no shell, filesystem, credential, device, or MCP adapter. Provider prompts/history/results leave the machine, and saved API keys are plaintext at rest; see [Security and privacy](docs/SECURITY.md#optional-model-providers-and-credentials) before configuring a remote service.

## Automatic training

Auto-training is **off by default**. Enabling it requires both the switch and explicit consent, plus a prepared local recipe. On Windows, Myst checks idle time, AC power and free VRAM before queueing. It never silently downloads a curriculum or replaces the active chat model. Training writes candidate checkpoints; review evaluation before promotion.

## Verify the plumbing

```bash
myst smoke --output runs/smoke
pytest -q
ruff check src tests
cd frontend && npm test && npm run build
```

`myst smoke` trains a tiny synthetic model end to end. It validates software plumbing only; it is not Myst-1B and not a quality benchmark.

## Repository map

```text
src/myst/model/       Original transformer, config, safe checkpoints
src/myst/data/        Licensed corpus preparation, token packs, SFT datasets
src/myst/training/    Native/LoRA/QLoRA/Unsloth backends and resumable trainer
src/myst/inference.py Streaming local generation
src/myst/server/      FastAPI/SSE API, SQLite storage, guarded job queue
src/myst/verification/ Request routing, restricted Python checks, validated scenes
frontend/             React chat/3D/training/evaluation UI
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
