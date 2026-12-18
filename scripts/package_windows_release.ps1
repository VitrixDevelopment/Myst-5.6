# Package the verified build as a standalone EXE, portable ZIP, and checksums.
$ErrorActionPreference = "Stop"
$root = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
Push-Location $root
try {
    $source = (Resolve-Path "dist/Myst").Path
    $standalone = (Resolve-Path "dist/Myst.exe").Path
    $zip = Join-Path $root "dist/Myst-Windows-x64-CPU.zip"
    if (Test-Path $zip) { Remove-Item $zip -Force }

    Add-Type -AssemblyName System.IO.Compression
    Add-Type -AssemblyName System.IO.Compression.FileSystem
    $stream = [System.IO.File]::Open($zip, [System.IO.FileMode]::Create)
    $archive = [System.IO.Compression.ZipArchive]::new($stream, [System.IO.Compression.ZipArchiveMode]::Create)
    try {
        $parent = [System.IO.Path]::GetDirectoryName($source)
        foreach ($file in Get-ChildItem -Path $source -Recurse -File) {
            $relative = $file.FullName.Substring($parent.Length).TrimStart('\').Replace('\', '/')
            [System.IO.Compression.ZipFileExtensions]::CreateEntryFromFile(
                $archive, $file.FullName, $relative, [System.IO.Compression.CompressionLevel]::Optimal
            ) | Out-Null
        }
    }
    finally {
        $archive.Dispose()
        $stream.Dispose()
    }

    $checksums = Join-Path $root "dist/SHA256SUMS.txt"
    $lines = foreach ($file in @($standalone, $zip)) {
        $hash = (Get-FileHash -Path $file -Algorithm SHA256).Hash.ToLowerInvariant()
        "{0}  {1}" -f $hash, [System.IO.Path]::GetFileName($file)
    }
    [System.IO.File]::WriteAllLines($checksums, $lines, [System.Text.ASCIIEncoding]::new())
    Get-FileHash -Path @($standalone, $zip, $checksums) -Algorithm SHA256 |
        Select-Object Path, Hash, @{Name = "Bytes"; Expression = {(Get-Item $_.Path).Length}}
}
finally {
    Pop-Location
}
