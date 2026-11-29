$ErrorActionPreference = 'Stop'
$projectRoot = Split-Path -Parent $PSScriptRoot
$controlDir = Join-Path $projectRoot 'control\background_training'
$stateFile = Join-Path $controlDir 'state.json'
if (-not (Test-Path -LiteralPath $stateFile)) {
    throw "No training state found at $stateFile"
}
# Always place the request; process visibility and a Python installation are not required.
$requestFile = Join-Path $controlDir 'STOP.json'
$pendingFile = Join-Path $controlDir ('STOP.' + [guid]::NewGuid().ToString('N') + '.tmp')
@{ requested_at = (Get-Date).ToString('o'); source = 'native_stop_button' } |
    ConvertTo-Json | Set-Content -LiteralPath $pendingFile -Encoding UTF8
Move-Item -LiteralPath $pendingFile -Destination $requestFile -Force
Write-Host 'STOP REQUEST SENT. Waiting for this epoch to finish and save.' -ForegroundColor Yellow
Write-Host 'Do not shut down until SAVED AND STOPPED appears.'
$watch = [Diagnostics.Stopwatch]::StartNew()
while ($watch.Elapsed.TotalMinutes -lt 15) {
    $state = Get-Content -LiteralPath $stateFile -Raw -Encoding UTF8 | ConvertFrom-Json
    if ($state.status -in @('paused','finished')) {
        if ($state.checkpoint -and -not (Test-Path -LiteralPath $state.checkpoint)) {
            throw "Stopped status exists but recovery file is missing: $($state.checkpoint)"
        }
        Write-Host "SAVED AND STOPPED - completed epoch $($state.epoch_saved)" -ForegroundColor Green
        Write-Host 'You can now shut down Windows normally.'
        exit 0
    }
    if ($state.status -eq 'failed') {
        throw "Training reported an error. Earlier checkpoints are retained. $($state.error)"
    }
    Write-Host ("Status: {0}; current epoch: {1}; saved epoch: {2}; waiting {3}s" -f $state.status,$state.current_epoch,$state.epoch_saved,[int]$watch.Elapsed.TotalSeconds)
    Start-Sleep -Seconds 3
}
throw "Stop is still pending. Keep Windows on and inspect $controlDir\console.log"
