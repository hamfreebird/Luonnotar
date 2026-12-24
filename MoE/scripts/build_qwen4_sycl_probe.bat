@echo off
setlocal
call "D:\Program Files\Microsoft Visual Studio\VC\Auxiliary\Build\vcvars64.bat" >nul
if errorlevel 1 exit /b 1
call "C:\Program Files (x86)\Intel\oneAPI\setvars.bat" intel64 >nul
if errorlevel 1 exit /b 1
set ROOT=D:\Dev\Luonnotar\Luonnotar\MoE
set OUT=%ROOT%\vendor\luonnotar-sycl-build
if not exist "%OUT%" mkdir "%OUT%"
icpx -fsycl -O3 -DNDEBUG -std=c++20 -mavx2 -mfma -mf16c -mavxvnni -fiopenmp -DLUONNOTAR_USE_SYCL -I"%ROOT%\runtime\include" ^
  "%ROOT%\runtime\src\gguf.cpp" ^
  "%ROOT%\runtime\src\quant_cpu.cpp" ^
  "%ROOT%\runtime\src\linalg_cpu.cpp" ^
  "%ROOT%\runtime\src\mapped_file.cpp" ^
  "%ROOT%\runtime\src\qwen4_model.cpp" ^
  "%ROOT%\runtime\src\qwen4_session.cpp" ^
  "%ROOT%\runtime\src\sycl_gemv.cpp" ^
  -Xspirv-translator --spirv-ext=+SPV_KHR_integer_dot_product ^
  "%ROOT%\runtime\tools\qwen4_session_probe.cpp" ^
  -o "%OUT%\luonnotar_qwen4_sycl_probe.exe"
if errorlevel 1 exit /b 1
echo built luonnotar-sycl-build\luonnotar_qwen4_sycl_probe.exe
