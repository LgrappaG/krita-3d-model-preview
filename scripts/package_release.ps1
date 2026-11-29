param(
    [string]$Version = "v0.1.0"
)

$ErrorActionPreference = "Stop"

$ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$RepoRoot = Split-Path -Parent $ScriptDir
$LoaderExe = Join-Path $RepoRoot "mesh-loader\target\release\krita_3d_loader.exe"

if (-not (Test-Path $LoaderExe)) {
    throw "Release binary not found at $LoaderExe. Run 'cargo build --release' inside mesh-loader first."
}

$DistDir = Join-Path $RepoRoot "dist"
$StagingDir = Join-Path $DistDir "staging"
$PkgOutDir = Join-Path $StagingDir "krita_3d_bridge"
$BinOutDir = Join-Path $PkgOutDir "bin"
$ZipPath = Join-Path $DistDir "krita-3d-model-preview-$Version-windows-x64.zip"

if (Test-Path $StagingDir) {
    Remove-Item -Path $StagingDir -Recurse -Force
}
New-Item -ItemType Directory -Path $BinOutDir -Force | Out-Null

Copy-Item -Path (Join-Path $RepoRoot "krita-plugin\krita_3d_bridge.desktop") -Destination $StagingDir -Force
Copy-Item -Path (Join-Path $RepoRoot "krita-plugin\install_plugin.ps1") -Destination $StagingDir -Force
Copy-Item -Path (Join-Path $RepoRoot "README.md") -Destination $StagingDir -Force
Copy-Item -Path (Join-Path $RepoRoot "LICENSE") -Destination $StagingDir -Force

Get-ChildItem -Path (Join-Path $RepoRoot "krita-plugin\krita_3d_bridge") -File -Filter "*.py" | ForEach-Object {
    Copy-Item -Path $_.FullName -Destination $PkgOutDir -Force
}

Copy-Item -Path $LoaderExe -Destination (Join-Path $BinOutDir "krita_3d_loader.exe") -Force

if (Test-Path $ZipPath) {
    Remove-Item -Path $ZipPath -Force
}

Compress-Archive -Path (Join-Path $StagingDir "*") -DestinationPath $ZipPath -CompressionLevel Optimal
Remove-Item -Path $StagingDir -Recurse -Force

Write-Host "Packaged release archive: $ZipPath" -ForegroundColor Green
