@echo off
setlocal EnableExtensions
call "%~dp0start_server.bat" --preset 128k %*
set "RC=%ERRORLEVEL%"
if not "%RC%"=="0" pause
exit /b %RC%
