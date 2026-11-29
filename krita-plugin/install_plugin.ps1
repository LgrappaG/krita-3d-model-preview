$ErrorActionPreference = "Stop"

$ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$RepoRoot = Split-Path -Parent $ScriptDir
$TargetDir = Join-Path $env:APPDATA "krita\pykrita"

if (-not (Test-Path $TargetDir)) {
    New-Item -ItemType Directory -Path $TargetDir -Force | Out-Null
}

$DesktopSrc = Join-Path $ScriptDir "krita_3d_bridge.desktop"
$PkgSrc = Join-Path $ScriptDir "krita_3d_bridge"
$DesktopDst = Join-Path $TargetDir "krita_3d_bridge.desktop"
$PkgDst = Join-Path $TargetDir "krita_3d_bridge"
$BinDst = Join-Path $PkgDst "bin"

# Support both Release ZIP layout (krita_3d_bridge\bin\krita_3d_loader.exe)
# and source repo layout (..\mesh-loader\target\release\krita_3d_loader.exe).
$PrebuiltLoader = Join-Path $PkgSrc "bin\krita_3d_loader.exe"
$SourceBuiltLoader = Join-Path $RepoRoot "mesh-loader\target\release\krita_3d_loader.exe"

if (Test-Path $PrebuiltLoader) {
    $LoaderExeSrc = $PrebuiltLoader
} elseif (Test-Path $SourceBuiltLoader) {
    $LoaderExeSrc = $SourceBuiltLoader
} else {
    throw "krita_3d_loader.exe not found in '$PrebuiltLoader' or '$SourceBuiltLoader'. Build mesh-loader in release mode or use a Release ZIP."
}

Copy-Item -Path $DesktopSrc -Destination $DesktopDst -Force

if (Test-Path $PkgDst) {
    Remove-Item -Path $PkgDst -Recurse -Force
}
New-Item -ItemType Directory -Path $PkgDst -Force | Out-Null
New-Item -ItemType Directory -Path $BinDst -Force | Out-Null

Get-ChildItem -Path $PkgSrc -File -Filter "*.py" | ForEach-Object {
    Copy-Item -Path $_.FullName -Destination (Join-Path $PkgDst $_.Name) -Force
}

$LoaderExeDst = Join-Path $BinDst "krita_3d_loader.exe"
Copy-Item -Path $LoaderExeSrc -Destination $LoaderExeDst -Force

if (-not (Test-Path $DesktopDst) -or -not (Test-Path (Join-Path $PkgDst "__init__.py")) -or -not (Test-Path $LoaderExeDst)) {
    throw "Installation verification failed in $TargetDir"
}

Write-Host "Installed Krita 3D Texture Viewer plugin to: $TargetDir" -ForegroundColor Green
Write-Host "Bundled mesh loader: $LoaderExeDst"
Write-Host ""
Write-Host "Next steps inside Krita:"
Write-Host "  1. Restart Krita (or enable 'Krita 3D Texture Viewer' in Settings -> Configure Krita -> Python Plugin Manager)"
Write-Host "  2. Open Settings -> Dockers -> '3D Model Preview'"
