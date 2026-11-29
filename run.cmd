@echo off
setlocal
chcp 65001 >nul
set "PYTHONUTF8=1"
set "PYTHONUNBUFFERED=1"
set "PY=%~dp0..\..\work\.venv\Scripts\python.exe"
if exist "%~dp0.venv\Scripts\python.exe" set "PY=%~dp0.venv\Scripts\python.exe"
if not exist "%PY%" set "PY=%~dp0.venv\Scripts\python.exe"
if not exist "%PY%" (
  echo Python environment missing. Run setup.ps1 first.
  exit /b 1
)
pushd "%~dp0"
"%PY%" "%~dp0roadguard.py" %*
set "RESULT=%ERRORLEVEL%"
popd
exit /b %RESULT%
