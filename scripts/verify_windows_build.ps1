# Run after PyInstaller. Verifies both executables without opening a GUI.
$ErrorActionPreference = "Stop"
$root = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
Push-Location $root
try {
    $rawStandalone = Join-Path $root "dist/Myst-standalone.exe"
    $finalStandalone = Join-Path $root "dist/Myst.exe"
    if (Test-Path $rawStandalone) {
        if (Test-Path $finalStandalone) { Remove-Item $finalStandalone -Force }
        Move-Item $rawStandalone $finalStandalone
    }

    $required = @(
        "dist/Myst/Myst.exe",
        "dist/Myst.exe",
        "dist/Myst/_internal/myst/server/static/index.html",
        "dist/Myst/_internal/myst/server/static/assets/myst.svg"
    )
    foreach ($path in $required) {
        if (!(Test-Path $path)) { throw "Required build output is missing: $path" }
    }

    $cases = @(
        @{
            Name = "portable"
            Exe = Join-Path $root "dist/Myst/Myst.exe"
            Work = Join-Path $root "dist/Myst"
            Report = Join-Path $root "dist/portable-smoke.json"
        },
        @{
            Name = "standalone"
            Exe = Join-Path $root "dist/Myst.exe"
            Work = Join-Path $root "dist"
            Report = Join-Path $root "dist/standalone-smoke.json"
        }
    )
    foreach ($case in $cases) {
        if (Test-Path $case.Report) { Remove-Item $case.Report -Force }
        $arguments = '--smoke --smoke-report "{0}"' -f $case.Report
        $process = Start-Process -FilePath $case.Exe -ArgumentList $arguments `
            -WorkingDirectory $case.Work -Wait -PassThru -NoNewWindow
        if (Test-Path $case.Report) { Get-Content $case.Report -Raw }
        if ($process.ExitCode -ne 0) { throw "$($case.Name) Myst.exe smoke test failed with exit code $($process.ExitCode)." }
        $result = Get-Content $case.Report -Raw | ConvertFrom-Json
        if ($result.app -ne "Myst" -or $result.status -ne "ok") {
            throw "$($case.Name) smoke report did not confirm Myst startup."
        }
        foreach ($check in @("desktop_imports", "loopback_api", "ui_assets", "clean_shutdown")) {
            if ($result.checks.$check -ne "passed") { throw "$($case.Name) smoke check failed: $check" }
        }
    }
    Write-Host "Verified portable and standalone Myst.exe startup, API, UI assets, and shutdown."
}
finally {
    Pop-Location
}
