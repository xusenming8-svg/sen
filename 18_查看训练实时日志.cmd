@echo off
setlocal
chcp 65001 >nul
set "RG_PROJECT=%~dp0"
powershell.exe -NoProfile -Command "$p = Join-Path $env:RG_PROJECT 'control\background_training\console.log'; if (Test-Path -LiteralPath $p) { Get-Content -LiteralPath $p -Tail 35 -Wait } else { Write-Host 'No background log yet. Run 15 first.'; Read-Host 'Press Enter' }"
