@echo off
setlocal EnableExtensions
chcp 65001 >nul

rem Luonnotar / XeStrata Inkling-2-mini service launcher.
rem Optional environment overrides:
rem   LUONNOTAR_GGUF, LUONNOTAR_STATE_DIR, LUONNOTAR_RUNTIME,
rem   LUONNOTAR_XESTRATA_PYTHON, LUONNOTAR_HOST, LUONNOTAR_PORT, LUONNOTAR_PYTHON
rem Extra arguments after the script name are passed to luonnotar
rem (for example: start-inkling.bat --dry-run).

set "ROOT=%~dp0"
cd /d "%ROOT%"

if not defined LUONNOTAR_GGUF set "LUONNOTAR_GGUF=%ROOT%..\library-inkling-2-mini-26b-a5b\model-cbdf3fa9dc50.gguf"
if not defined LUONNOTAR_STATE_DIR set "LUONNOTAR_STATE_DIR=%ROOT%..\external\luonnotar-xestrata-state"
if not defined LUONNOTAR_RUNTIME set "LUONNOTAR_RUNTIME=%ROOT%..\external\xestrata-custom-runtime"
if not defined LUONNOTAR_XESTRATA_PYTHON set "LUONNOTAR_XESTRATA_PYTHON=%ROOT%..\external\XeStrata-win\extracted\XeStrata-0.2.23-4-windows-x64\python\python.exe"
if not defined LUONNOTAR_HOST set "LUONNOTAR_HOST=127.0.0.1"
if not defined LUONNOTAR_PORT set "LUONNOTAR_PORT=8095"
if not defined LUONNOTAR_PYTHON set "LUONNOTAR_PYTHON=python"

set "PYTHONUTF8=1"
set "PYTHONIOENCODING=utf-8"
set "ENGINE=%LUONNOTAR_RUNTIME%\app\engine\xestrata-engine.exe"
set "CONFIG=%LUONNOTAR_STATE_DIR%\xestrata-inkling-2-mini.json"
set "SERVER_LOG=%LUONNOTAR_STATE_DIR%\inkling-server.out.log"
set "ENGINE_LOG=%LUONNOTAR_STATE_DIR%\xestrata-inkling-2-mini.log"
set "LOGDIR=%LUONNOTAR_STATE_DIR%\logs"

if not exist "%LUONNOTAR_GGUF%" (
  echo [start-inkling] ERROR: model not found: "%LUONNOTAR_GGUF%"
  goto :fail
)
if not exist "%ENGINE%" (
  echo [start-inkling] ERROR: custom XeStrata engine not found: "%ENGINE%"
  goto :fail
)
if not exist "%LUONNOTAR_XESTRATA_PYTHON%" (
  echo [start-inkling] ERROR: XeStrata Python not found: "%LUONNOTAR_XESTRATA_PYTHON%"
  goto :fail
)
if not exist "%LUONNOTAR_STATE_DIR%" mkdir "%LUONNOTAR_STATE_DIR%"
if not exist "%LOGDIR%" mkdir "%LOGDIR%"

for /f "usebackq delims=" %%T in (`powershell -NoProfile -Command "Get-Date -Format 'yyyyMMdd-HHmmss'"`) do set "STAMP=%%T"
set "RUNLOG=%LOGDIR%\start-%STAMP%.log"
set "CONTEXTLOG=%LOGDIR%\context-%STAMP%.log"

rem Preserve the wrapper's previous two log files for this run's audit trail.
if exist "%SERVER_LOG%" copy /Y "%SERVER_LOG%" "%LOGDIR%\previous-%STAMP%-server.log" >nul
if exist "%ENGINE_LOG%" copy /Y "%ENGINE_LOG%" "%LOGDIR%\previous-%STAMP%-engine.log" >nul

(
  echo [%DATE% %TIME%] Luonnotar Inkling-2-mini / XeStrata xe0.2.23-4
  echo mode             : 256K context, usable / UNVERIFIED full-length prompt
  echo repo             : %ROOT%
  echo model            : %LUONNOTAR_GGUF%
  echo state dir        : %LUONNOTAR_STATE_DIR%
  echo runtime          : %LUONNOTAR_RUNTIME%
  echo host Python      : %LUONNOTAR_PYTHON%
  echo XeStrata Python  : %LUONNOTAR_XESTRATA_PYTHON%
  echo host             : %LUONNOTAR_HOST%
  echo port             : %LUONNOTAR_PORT%
  echo config           : %CONFIG%
  echo server console   : %RUNLOG%
  echo wrapper server log: %SERVER_LOG%
  echo engine log       : %ENGINE_LOG%
  echo memory defaults  : 11.2 GiB expert budget, 7168 MiB RAM headroom, Elastic KV pre-grow enabled
  echo prompt path      : FP16 experts (XESTRATA_PLAIN_MMQ=0 via bridge default)
  echo arguments        : %*
) > "%CONTEXTLOG%"
type "%CONTEXTLOG%"
echo [start-inkling] Starting OpenAI-compatible service. Press Ctrl+C to stop.

powershell -NoProfile -ExecutionPolicy Bypass -Command "& '%LUONNOTAR_PYTHON%' -u -m luonnotar serve-xestrata --gguf '%LUONNOTAR_GGUF%' --name inkling-2-mini --context 262144 --state-dir '%LUONNOTAR_STATE_DIR%' --runtime '%LUONNOTAR_RUNTIME%' --python '%LUONNOTAR_XESTRATA_PYTHON%' --host '%LUONNOTAR_HOST%' --port %LUONNOTAR_PORT% %* 2>&1 | Tee-Object -FilePath '%RUNLOG%'; exit $LASTEXITCODE"
set "RC=%ERRORLEVEL%"

echo.
echo [start-inkling] service exited with code %RC%
echo [start-inkling] Logs:
echo   wrapper console : %RUNLOG%
echo   wrapper server  : %SERVER_LOG%
echo   engine          : %ENGINE_LOG%
echo   run context     : %CONTEXTLOG%
echo [start-inkling] Full 262,144-token prompt is UNVERIFIED; see docs/XESTRATA.md.

if not "%RC%"=="0" goto :fail
if /I "%INKLING_NO_PAUSE%"=="1" exit /b 0
pause
exit /b 0

:fail
echo [start-inkling] FAILED. See the paths above.
if /I "%INKLING_NO_PAUSE%"=="1" exit /b 1
pause
exit /b 1
