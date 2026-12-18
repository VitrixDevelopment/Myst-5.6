# Myst architecture

Myst is an original decoder-only transformer implementation. It does not download or rename pretrained weights. The tensor layout is intentionally compatible with `LlamaForCausalLM` so standard PEFT, bitsandbytes and Unsloth loaders can operate on local Myst checkpoints without `trust_remote_code`.

## Default configuration

| Component | Value |
|---|---:|
| Parameters, tied embeddings counted once | 998,344,704 |
| Layers | 24 |
| Hidden size | 2048 |
| Query heads | 16 |
| KV heads | 4 |
| Head dimension | 128 |
| SwiGLU intermediate size | 4608 |
| Vocabulary | 32,768 byte-level BPE |
| Context | 4096 tokens |
| RoPE theta | 500,000 |
| Normalization | Pre-RMSNorm, epsilon 1e-5 |
| Biases | None in attention/MLP projections |

Parameter count is verified with a meta-device model in `tests/test_model.py`.

## Efficiency choices

- Grouped-query attention reduces KV projection and cache size relative to MHA.
- Tied input/output embeddings avoid a second vocabulary matrix.
- Preallocated KV cache avoids repeated concatenation during decoding.
- PyTorch SDPA selects fused kernels when available; explicit FlashAttention-2 is opt-in.
- Gradient checkpointing, mixed precision, gradient accumulation and memory-mapped token packs support constrained training.
- Optional FineWeb-Edu recipes tokenize pinned, on-demand record streams with bounded buffers instead of materializing a corpus.
- CPU inference can use dynamic int8 linear layers; CUDA inference can use bitsandbytes NF4.

These are engineering choices, not measured speed or quality claims. Benchmark on the target device.

## Compatibility boundary

The native model is original code with a standard tensor layout. QLoRA and Unsloth paths load the exported local checkpoint through Hugging Face/PEFT/Unsloth. They are optional and hardware-dependent. A Llama-compatible layout does not make Myst a derivative of any particular pretrained Llama model; weights are initialized and trained from scratch.

## Streaming pretraining

`TrainConfig.stream` is an explicit native-pretraining alternative to `train_files`/`eval_files`. The lazy Hugging Face datasets import is always called with `streaming=True` and a full revision SHA. Independent train/validation iterators route records by a deterministic hash. `StreamingTokenDataset` clones the tokenizer backend, caps encoder input and document tokens, appends EOS, and retains only sequential window tokens plus a bounded remainder. `CachedEvaluationDataset` reuses a bounded heldout cache for comparable evaluations. Checkpoint state includes record cursors, token buffers, and that cache, with cross-field bounds checks on restore; resume re-reads the pinned prefix rather than creating a local corpus. Automatic tokenizer creation is separately bounded and stores provenance under the run directory. These bounds do not include the Hugging Face client's own metadata or source-record allocations.

## Future MCP and device-tool boundary

MCP and model-controlled device access are not implemented in this release. The planned extension is a deny-by-default broker between structured model proposals and isolated tool adapters, with per-server opt-in, per-action approval for side effects, bounded results, and local audit records. See [Future MCP and device-tool integrations](MCP.md); model output must never grant itself device permissions.

## Verified workbench request flow

1. FastAPI validates the request and acquires the single model-operation lock. Preparation failures release the lock; a started generation worker releases it in `finally`.
2. `VerificationEngine` classifies explicit or automatic intents and builds a compact output contract. Token-measured history trimming retries with a compact contract only after context overflow.
3. The runtime streams decoder deltas over SSE. Replacement events handle byte-level BPE decode revisions; the server and browser both accumulate them using the same replacement rule. Terminal chat buffers the events and prints the final snapshot because a terminal cannot portably erase revised multiline output.
4. After generation, structural checks always run. Intent-specific checks evaluate arithmetic, statically inspect Python, and validate scene data. The UI receives a `verifying` event before the final report.
5. Generated Python behavioral execution requires the default-off `generated_python_consent` setting. Without consent, test functions remain `unverified`; arithmetic and first-party scene validation still run.
6. Valid scenes are normalized to `myst.scene.v1` data. React/Three.js renders primitives, meshes, graphs, lines, and expression-generated surfaces; model-provided JavaScript is never evaluated.

Reports distinguish `passed`, `failed`, `skipped`, and `unverified`. They are reproducible evidence about the checked artifacts, not proof of reasoning quality or real-world correctness.

## Generated Python restriction layers

Static AST checks limit source size/complexity, imports, private attributes, dynamic introspection, and dangerous operations. If execution is explicitly enabled, a separate isolated-interpreter process applies restricted module views, an audit hook, approved-code-only execution, scrubbed environment, wall timeout, RSS polling, and parent-enforced output caps. POSIX adds CPU/address-space/file/file-descriptor rlimits.

This is a restricted convenience for reviewed model output, **not a security boundary for hostile code**. Windows lacks the same OS rlimits and process-tree containment; the portable desktop reports behavioral checks as unverified unless a compatible external Python 3.11 runtime is configured with `MYST_PYTHON` or placed beside the executable. Keep the option off unless needed.

## Frontend packaging

Vite builds the React workbench into `src/myst/server/static` (an ignored generated artifact). Production code is split into app, React, Markdown, Three.js core, and renderer chunks. The FastAPI app serves those assets and the `/api` routes from the same local origin. Node's built-in test runner covers API header precedence, SSE chunk parsing, token replacement, and artifact stripping.
