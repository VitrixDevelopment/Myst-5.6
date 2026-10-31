# Builds a CPU-only portable Windows desktop folder. Run after setup_windows.ps1.
$ErrorActionPreference = "Stop"
.\.venv\Scripts\python.exe -m pip install pyinstaller
Push-Location frontend
npm install
npm run build
Pop-Location
.\.venv\Scripts\pyinstaller.exe --noconfirm packaging/myst.spec
Write-Host "Portable app: dist/Myst/Myst.exe"
Write-Host "This bundle does not include model weights, CUDA training extras, FlashAttention-2 or Unsloth."
