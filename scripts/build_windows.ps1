# Build and verify standalone + portable CPU Windows desktop releases.
$ErrorActionPreference = "Stop"
.\.venv\Scripts\python.exe -m pip install -r packaging/requirements.txt
Push-Location frontend
npm install
npm run build
Pop-Location
.\.venv\Scripts\pyinstaller.exe --noconfirm packaging/myst.spec
.\scripts\verify_windows_build.ps1
.\scripts\package_windows_release.ps1
Write-Host "Standalone app: dist/Myst.exe"
Write-Host "Portable app: dist/Myst-Windows-x64-CPU.zip (extract to an empty folder and run Myst/Myst.exe)"
Write-Host "Checksums: dist/SHA256SUMS.txt"
Write-Host "Model weights, CUDA extras, streaming dependencies and Unsloth are not bundled."
