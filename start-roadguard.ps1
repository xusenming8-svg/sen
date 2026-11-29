param(
    [Parameter(Position = 0)] [string]$Source,
    [switch]$Gray,
    [switch]$NoShow
)

$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot
$env:PYTHONUTF8 = '1'
$env:YOLO_CONFIG_DIR = Join-Path $PSScriptRoot '.yolo'
$env:YOLO_AUTOINSTALL = 'false'

function Test-AssetChecksum([string]$Path, [string]$Sha256) {
    if (-not (Test-Path -LiteralPath $Path -PathType Leaf)) { return $false }
    $stream = [IO.File]::OpenRead($Path)
    $hasher = [Security.Cryptography.SHA256]::Create()
    try {
        ([BitConverter]::ToString($hasher.ComputeHash($stream))).Replace('-', '') -eq $Sha256
    } finally {
        $hasher.Dispose()
        $stream.Dispose()
    }
}

function Get-VerifiedAsset([string]$Url, [string]$Path, [string]$Sha256) {
    if (Test-AssetChecksum $Path $Sha256) { return }

    $partial = "$Path.download"
    Invoke-WebRequest -Uri $Url -UseBasicParsing -OutFile $partial -TimeoutSec 120
    if (-not (Test-AssetChecksum $partial $Sha256)) {
        throw "Download checksum mismatch: $Url"
    }
    Move-Item -LiteralPath $partial -Destination $Path -Force
}

$model = 'roadguard-yolo26s-traffic6.pt'
$imageSize = 960
if ($Gray) {
    $model = 'roadguard-yolo26n-traffic6-gray.pt'
    $imageSize = 640
}
if (-not (Test-Path -LiteralPath (Join-Path 'models' $model) -PathType Leaf)) {
    throw 'The model file is missing. Extract the entire GitHub ZIP before running Road Guard.'
}
if ($Source) {
    if (-not (Test-Path -LiteralPath $Source -PathType Leaf)) { throw "Cannot open input file: $Source" }
    $Source = (Resolve-Path -LiteralPath $Source).Path
}

$cache = Join-Path $PSScriptRoot '.cache'
New-Item -ItemType Directory -Force -Path $cache | Out-Null
$lock = [IO.File]::Open((Join-Path $cache 'quickstart.lock'), 'OpenOrCreate', 'ReadWrite', 'None')
try {
    $venvPython = Join-Path $PSScriptRoot '.venv\Scripts\python.exe'
    $ready = $false
    if (Test-Path -LiteralPath $venvPython -PathType Leaf) {
        try {
            & $venvPython -c 'import cv2, torch, torchvision, ultralytics' *> $null
            $ready = $LASTEXITCODE -eq 0
        } catch {
            $ready = $false
        }
    }

    if (-not $ready) {
        $architecture = $env:PROCESSOR_ARCHITECTURE
        if ($env:PROCESSOR_ARCHITEW6432) { $architecture = $env:PROCESSOR_ARCHITEW6432 }
        if ($architecture -ne 'AMD64') { throw 'Automatic setup supports Windows x64.' }

        $runtime = Join-Path $cache 'python-3.12.16'
        $python = Join-Path $runtime 'python\python.exe'
        $runtimeReady = Join-Path $runtime 'extracted.ok'
        if (-not (Test-Path -LiteralPath $runtimeReady -PathType Leaf) -or
            -not (Test-Path -LiteralPath $python -PathType Leaf)) {
            Write-Host 'Downloading the local Python runtime (first run only)...'
            $archive = Join-Path $cache 'python-3.12.16-windows-x64.tar.gz'
            Get-VerifiedAsset -Url 'https://github.com/astral-sh/python-build-standalone/releases/download/20261124/cpython-3.12.16%2B20261124-x86_64-pc-windows-msvc-install_only.tar.gz' -Path $archive -Sha256 '8152ff5b6c6c044ddbbaa3531dda59cb9ce5bd6cb670d4c9ac2e3ab91afa8778'
            New-Item -ItemType Directory -Force -Path $runtime | Out-Null
            & tar.exe -xf $archive -C $runtime
            if ($LASTEXITCODE -ne 0 -or -not (Test-Path -LiteralPath $python -PathType Leaf)) { throw 'Python extraction failed.' }
            New-Item -ItemType File -Path $runtimeReady | Out-Null
        }

        Write-Host 'Installing Road Guard CPU dependencies (first run only)...'
        & (Join-Path $PSScriptRoot 'setup.ps1') -CpuOnly -PythonExecutable $python
    }

    if (-not $Source) {
        $Source = Join-Path $cache 'bus.jpg'
        Get-VerifiedAsset -Url 'https://raw.githubusercontent.com/ultralytics/assets/b64813c026a0a8924b193afa2badba244696f0ee/im/bus.jpg' -Path $Source -Sha256 'c02019c4979c191eb739ddd944445ef408dad5679acab6fd520ef9d434bfbc63'
    }
} finally {
    $lock.Dispose()
}

$inference = @('infer', '--model', $model, '--source', $Source, '--imgsz', $imageSize, '--device', 'cpu')
if (-not $NoShow) { $inference += '--show' }
& $venvPython (Join-Path $PSScriptRoot 'roadguard.py') @inference
exit $LASTEXITCODE
