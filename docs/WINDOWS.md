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

For NVIDIA training, use `scripts/setup_windows.ps1 -Gpu`, then install optional accelerators in compatible environments. See `ACCELERATION.md`.

## Portable executable

```powershell
.\scripts\build_windows.ps1
```

Output: `dist/Myst/Myst.exe` plus runtime files. Keep the folder together. The GitHub `Windows desktop` workflow builds the same CPU-only artifact on `windows-latest`.

The executable does not include model weights. Load a checkpoint directory from Model setup. CUDA training extras, FlashAttention-2 and Unsloth are intentionally not bundled into the CPU desktop artifact.

## Signing and distribution

The build is unsigned. Windows SmartScreen may warn. For public distribution, sign with an Authenticode certificate and publish SHA-256 checksums. Do not disable system security to run an unsigned build.
