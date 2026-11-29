$Host.UI.RawUI.WindowTitle = 'Road Guard - LIVE training progress'
$trainingLog = Join-Path (Split-Path -Parent $PSScriptRoot) 'control\background_training\console.log'
Write-Host 'LIVE TRAINING PROGRESS' -ForegroundColor Green
Write-Host 'This window only displays the log. Closing it does not stop training.'
Write-Host 'Use file 16 to save and stop before shutting down.'
Get-Content -LiteralPath $trainingLog -Encoding UTF8 -Tail 20 -Wait
