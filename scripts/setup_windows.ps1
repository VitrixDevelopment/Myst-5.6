# Run in PowerShell from the repository root. CPU runtime is the safe default.
param([switch]$Gpu)
$ErrorActionPreference = "Stop"
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
if ($Gpu) {
    .\.venv\Scripts\python.exe -m pip install torch --index-url https://download.pytorch.org/whl/cu128
    .\.venv\Scripts\python.exe -m pip install -e ".[gpu,dev]"
    Write-Host "Optional: install flash-attn and Unsloth in separate environments; see docs/ACCELERATION.md."
} else {
    .\.venv\Scripts\python.exe -m pip install torch --index-url https://download.pytorch.org/whl/cpu
    .\.venv\Scripts\python.exe -m pip install -e ".[ml,desktop,dev]"
}
Push-Location frontend
npm install
npm run build
Pop-Location
.\.venv\Scripts\myst.exe doctor
Write-Host "Ready. Run: .\.venv\Scripts\myst-desktop.exe"
