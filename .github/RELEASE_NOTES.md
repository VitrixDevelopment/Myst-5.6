# Myst 0.1.1 — Developer Preview

Windows x64 CPU developer preview of **Myst**, a local-first AI workbench. This prerelease is built from the source branch and exact commit identified below; it is not a competitively trained model release.

## Download

- **`Myst.exe`** — standalone Windows launcher with an embedded runtime. It extracts runtime files to a temporary directory at launch, so first startup can be slower.
- **`Myst-Windows-x64-CPU.zip`** — portable package. Extract to an empty folder and run **`Myst/Myst.exe`**. Keep the `Myst` folder and its `_internal` runtime together.
- **`SHA256SUMS.txt`** — SHA-256 hashes for the standalone EXE and portable ZIP.
- **`portable-smoke.json`** and **`standalone-smoke.json`** — packaged launch verification reports.

## Included in 0.1.1

- Responsive liquid-glass dark UI, provider/tool controls, and a frameless desktop window with native window controls.
- Explicitly configured OpenAI-compatible chat/completions providers with ordinary JSON and streaming SSE transport. This is not a claim of compatibility with every proprietary model API.
- A bounded four-tool verification loop for native API calls and the experimental local JSON-fence protocol: arithmetic, scene validation, response verification, and consent-gated generated-Python tests.
- Fail-closed tool schemas, bounded valid JSON results, credential redaction, multi-round streaming preservation, local tool-fence display filtering, and active tool-chain context protection.
- Local model loading, streaming chat, reasoning/code modes, interactive 3D lab, training/evaluation queue, guarded auto-training, and checkpoint resume protections.
- Standalone and portable Windows builds with reusable packaging scripts and headless startup checks.

## Verification

The Windows workflow builds the frontend and both executable forms, launches each with `--smoke`, and checks packaged desktop imports, the loopback health API, Myst UI assets, and clean shutdown. The publish job runs only after that build succeeds and additionally verifies the exact artifact source SHA, PE header, portable ZIP entries/CRCs, SHA-256 checksums, packaged smoke reports, and published assets.

Source validation during release preparation covered **171 passed / 3 skipped backend tests**, **5/5 frontend tests**, Ruff, a **1,837-module** production frontend build, and real loopback HTTP checks for UI assets, security headers, cross-origin write rejection, fixed tool schemas, and credential redaction. No external provider was contacted.

## Requirements and limitations

- Windows x64 CPU and Microsoft Edge WebView2 Runtime for the interactive desktop window.
- **Unsigned build:** Windows SmartScreen may warn. Verify the published hashes and do not bypass OS security warnings.
- **No model weights are included.** Load a compatible local checkpoint in Model setup; random/untrained weights are not a useful assistant.
- Optional providers receive prompts, conversation history, and tool results. Remote providers require HTTPS. Saved API keys are plaintext at rest; see `docs/SECURITY.md` for platform permissions and precautions.
- Generated-Python behavioral checks require explicit consent and a compatible external Python 3.11 runtime configured with `MYST_PYTHON` or available beside the EXE; otherwise they are labeled `unverified`.
- CUDA training, FlashAttention-2, Unsloth, and the optional `datasets`/PyArrow streaming stack are not bundled.
- External provider connectivity, interactive browser/WebView rendering, live Hugging Face record streaming, FineWeb-Edu training, CUDA execution, and coding-quality benchmarks were not validated for this release. Headless startup checks are not substitutes for those tests.

## Fixed tools, MCP, and device access

The four verification tools are first-party local checks, **not MCP adapters**. MCP execution, automatic tool installation, shell/filesystem/credential access, and model-controlled device access are not included. Models must never be able to install tools, expand their own permissions, or silently take control of a device. Future MCP integrations require the deny-by-default mediation design in `docs/MCP.md`.
