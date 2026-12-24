@echo off
setlocal
call "D:\Program Files\Microsoft Visual Studio\VC\Auxiliary\Build\vcvars64.bat" >nul
call "C:\Program Files (x86)\Intel\oneAPI\setvars.bat" intel64 >nul
set ROOT=D:\Dev\Luonnotar\Luonnotar\MoE
set OUT=%ROOT%\vendor\luonnotar-sycl-build
if not exist "%OUT%" mkdir "%OUT%"
icpx -fsycl -O3 -DNDEBUG -std=c++20 -I"%ROOT%\runtime\include" ^
  "%ROOT%\runtime\src\sycl_gemv.cpp" "%ROOT%\runtime\tools\gdp_state_sycl_probe.cpp" ^
  -Xspirv-translator --spirv-ext=+SPV_KHR_integer_dot_product ^
  -o "%OUT%\sycl_gdp_state_probe.exe"
if errorlevel 1 exit /b 1
echo built luonnotar-sycl-build\sycl_gdp_state_probe.exe
