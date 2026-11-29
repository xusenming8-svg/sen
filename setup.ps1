param(
    [switch]$CpuOnly,
    [string]$PythonExecutable = 'python'
)

$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot
& $PythonExecutable -m venv .venv
if ($LASTEXITCODE -ne 0) { throw 'Install Python 3.12 (64-bit) first.' }
$torchIndex = 'https://download.pytorch.org/whl/cu128'
if ($CpuOnly) { $torchIndex = 'https://download.pytorch.org/whl/cpu' }
& .\.venv\Scripts\python.exe -m pip install --no-cache-dir torch==2.11.0 torchvision==0.26.0 --index-url $torchIndex
if ($LASTEXITCODE -ne 0) { throw 'PyTorch installation failed.' }
& .\.venv\Scripts\python.exe -m pip install --no-cache-dir ultralytics==8.4.210 opencv-python==4.12.0.88
if ($LASTEXITCODE -ne 0) { throw 'YOLO/OpenCV installation failed.' }
& .\.venv\Scripts\python.exe -m pip install --no-cache-dir PyYAML==6.0.3 scipy==1.17.1 tzdata==2026.6
if ($LASTEXITCODE -ne 0) { throw 'Dataset dependencies installation failed.' }
if ($CpuOnly) {
    & .\.venv\Scripts\python.exe -c 'import cv2, torch, ultralytics; print(torch.__version__)'
} else {
    & .\run.cmd check
}
if ($LASTEXITCODE -ne 0) { throw 'Environment verification failed.' }
Write-Host 'Optional pole demo: install requirements-pole.txt, then run.cmd prepare-pole'
