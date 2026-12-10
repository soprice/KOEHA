@echo off
setlocal
cd /d "%~dp0"

set "FORCE_SYNC="
set "CONSOLE_MODE="
if /I "%~1"=="--sync" (
  set "FORCE_SYNC=1"
  shift
)
if /I "%~1"=="--console" (
  set "CONSOLE_MODE=1"
  shift
)

if defined FORCE_SYNC goto :do_sync
if not exist ".venv\Scripts\pythonw.exe" goto :do_sync
goto :launch

:do_sync
where uv >nul 2>&1
if errorlevel 1 (
  echo Install uv from https://docs.astral.sh/uv/getting-started/installation/ then run again.
  pause
  exit /b 1
)
uv sync --locked
if errorlevel 1 (
  pause
  exit /b 1
)

:launch
if defined CONSOLE_MODE (
  ".venv\Scripts\python.exe" -m koeha %*
  if errorlevel 1 pause
  exit /b %errorlevel%
)
if not "%~1"=="" (
  ".venv\Scripts\python.exe" -m koeha %*
  exit /b %errorlevel%
)
start "" ".venv\Scripts\pythonw.exe" -m koeha
exit /b 0
