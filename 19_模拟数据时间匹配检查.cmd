@echo off
setlocal
chcp 65001 >nul
set "PYTHONUTF8=1"
set "PY=%~dp0..\..\work\.venv\Scripts\python.exe"
if exist "%~dp0.venv\Scripts\python.exe" set "PY=%~dp0.venv\Scripts\python.exe"
"%PY%" "%~dp0scripts\sensor_replay_check.py" demo
if errorlevel 1 echo Replay check failed. See the error above.
echo This is synthetic timing data, not a real sensor or phone experiment.
pause
