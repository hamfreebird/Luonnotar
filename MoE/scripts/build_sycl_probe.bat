@echo off
setlocal
call "D:\Program Files\Microsoft Visual Studio\VC\Auxiliary\Build\vcvars64.bat" >nul
call "C:\Program Files (x86)\Intel\oneAPI\setvars.bat" intel64 >nul
if not exist "D:\Dev\Luonnotar\Luonnotar\MoE\vendor\luonnotar-sycl-build" mkdir "D:\Dev\Luonnotar\Luonnotar\MoE\vendor\luonnotar-sycl-build"
icpx -fsycl -O3 -DNDEBUG "D:\Dev\Luonnotar\Luonnotar\MoE\runtime\tools\sycl_linear_probe.cpp" -o "D:\Dev\Luonnotar\Luonnotar\MoE\vendor\luonnotar-sycl-build\sycl_linear_probe.exe"
if errorlevel 1 exit /b 1
echo built luonnotar-sycl-build\sycl_linear_probe.exe
