@echo off
setlocal EnableExtensions
rem Build the self-written Luonnotar MoE C++ runtime with Intel icx.
call "D:\Program Files\Microsoft Visual Studio\VC\Auxiliary\Build\vcvars64.bat" >nul
if errorlevel 1 exit /b 1
call "C:\Program Files (x86)\Intel\oneAPI\setvars.bat" intel64 >nul
if errorlevel 1 exit /b 1
cd /d "%~dp0.."
if not exist runtime\CMakeLists.txt exit /b 2
cmake -S runtime -B vendor\luonnotar-runtime-build -G Ninja ^
  -DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_COMPILER=icx ^
  -DCMAKE_CXX_FLAGS="-mavx2 -mfma -mf16c -mavxvnni -fiopenmp"
if errorlevel 1 exit /b %errorlevel%
cmake --build vendor\luonnotar-runtime-build -j 6
exit /b %errorlevel%
