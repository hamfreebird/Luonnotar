@echo off
setlocal EnableExtensions
rem Luonnotar one-click OpenAI-compatible server launcher.
rem Configuration: server.conf (KEY=VALUE). Any extra arguments are passed to
rem `python -m luonnotar serve` and override the config-file values.
cd /d "%~dp0"

set "PY=%LUONNOTAR_PYTHON%"
if not defined PY (
  where python >nul 2>nul
  if not errorlevel 1 (
    set "PY=python"
  ) else if exist "D:\Dev\Python\python.exe" (
    set "PY=D:\Dev\Python\python.exe"
  ) else (
    echo [Luonnotar] Python not found. Set LUONNOTAR_PYTHON to python.exe or add Python to PATH.
    exit /b 1
  )
)

"%PY%" "%~dp0scripts\launch_server.py" %*
set "RC=%ERRORLEVEL%"
if not "%RC%"=="0" (
  echo [Luonnotar] Server exited with code %RC%.
  if "%~1"=="" pause
)
exit /b %RC%
