@echo off
setlocal
chcp 65001 >nul
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0scripts\stop_training.ps1"
set "STOP_RESULT=%ERRORLEVEL%"
pause
exit /b %STOP_RESULT%
