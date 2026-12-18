# Myst 0.1.0 — Developer Preview

Initial Windows x64 CPU developer preview of **Myst**, a local-first AI workbench. This prerelease is built from the source branch and exact commit identified below; it is not a competitively trained model release.

## Download

- **`Myst.exe`** — standalone Windows launcher with an embedded runtime. It extracts runtime files to a temporary directory at launch, so first startup can be slower.
- **`Myst-Windows-x64-CPU.zip`** — portable package. Extract to an empty folder and run **`Myst/Myst.exe`**. Keep the `Myst` folder and its `_internal` runtime together.
- **`SHA256SUMS.txt`** — SHA-256 hashes for the standalone EXE and portable ZIP.
- **`portable-smoke.json`** and **`standalone-smoke.json`** — packaged launch verification reports.

## Included

- Myst branding, application icon, dark desktop/mobile UI, local model loading, streaming chat, reasoning/code modes, and interactive 3D lab.
- Structural and intent-specific verification reports, with generated-Python behavioral execution disabled unless explicitly enabled.
- Local training/evaluation queue, guarded auto-training, checkpoint resume protections, and an optional pinned FineWeb-Edu streaming template.
- Standalone and portable Windows builds with reusable packaging scripts and headless startup checks.

## Verification

The Windows build launched both EXE forms with `--smoke`, checking packaged desktop imports, the loopback health API, Myst UI assets, and clean shutdown. The publish workflow additionally verifies the artifact source SHA, PE header, portable ZIP entries/CRCs, SHA-256 checksums, packaged smoke reports, and the presence of the published `Myst.exe` release asset. Browser checks covered Myst branding, favicon loading, desktop/mobile overflow, and console errors.

## Requirements and limitations

- Windows x64 CPU and Microsoft Edge WebView2 Runtime for the interactive desktop window.
- **Unsigned build:** Windows SmartScreen may warn. Verify the published hashes and do not bypass OS security warnings.
- **No model weights are included.** Load a compatible local checkpoint in Model setup; random/untrained weights are not a useful assistant.
- CUDA training, FlashAttention-2, Unsloth, and the optional `datasets`/PyArrow streaming stack are not bundled.
- Generated-Python behavioral checks require a compatible external Python 3.11 runtime configured with `MYST_PYTHON` or available beside the EXE; otherwise they are labeled `unverified`.
- Live Hugging Face record streaming, FineWeb-Edu training, CUDA execution, coding-quality benchmarks, and interactive Windows WebView rendering were not validated. Headless startup and Chromium browser rendering are not substitutes for those tests.

## MCP and device access

**MCP execution and model-controlled device access are not included.** The source documentation describes a future deny-by-default broker with structured model proposals, per-server consent, per-action approval for side effects, schema validation, isolated adapters, bounded untrusted results, and audit logs. Models must never be able to install tools, expand their own permissions, or silently take control of a device.
