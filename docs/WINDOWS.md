# Windows desktop

## Development run

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install torch --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe -m pip install -e ".[ml,desktop,dev]"
cd frontend
npm install
npm run build
cd ..
.\.venv\Scripts\myst-desktop.exe
```

For NVIDIA training, use `scripts/setup_windows.ps1 -Gpu`, then install optional accelerators in compatible environments. See `ACCELERATION.md`. To use the FineWeb-Edu template in a development environment, also install the `stream` extra (for example, `.[ml,desktop,dev,stream]`) and allow network access to the pinned Hugging Face source.

## Portable executable

```powershell
.\scripts\build_windows.ps1
```

Output: `dist/Myst/Myst.exe` plus runtime files. Keep the folder together. The GitHub `Windows desktop` workflow builds the same CPU-only artifact on `windows-latest`.

The executable does not include model weights. Load a checkpoint directory from Model setup. CUDA training extras, FlashAttention-2, Unsloth, and the optional `datasets`/PyArrow streaming stack are intentionally not bundled into the CPU desktop artifact. Use a development Python environment with the `stream` extra for FineWeb-Edu streaming; selecting that template in the portable artifact does not install the dependency, and the job will report the missing `datasets` package.

## Python verification on the portable desktop

Request/response structure, arithmetic, and scene validation run inside the app. Generated Python behavioral execution is off by default and requires explicit consent in Settings. The portable executable does not bundle a second command-line Python interpreter; if you enable generated execution, configure a compatible Python 3.11 runtime with `MYST_PYTHON` or place `python.exe` beside `Myst.exe`. Otherwise the report honestly marks behavioral tests as `unverified` while retaining static checks.

The restricted subprocess is not a hostile-code sandbox. Windows receives parent wall-time/RSS/output enforcement but not the POSIX rlimit and process-session protections. Review generated code and leave execution disabled when not needed.

## Signing and distribution

The build is unsigned. Windows SmartScreen may warn. For public distribution, sign with an Authenticode certificate and publish SHA-256 checksums. Do not disable system security to run an unsigned build.
