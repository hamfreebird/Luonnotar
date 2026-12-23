@echo off
setlocal
call "D:\Program Files\Microsoft Visual Studio\VC\Auxiliary\Build\vcvars64.bat" >nul
call "C:\Program Files (x86)\Intel\oneAPI\setvars.bat" intel64 >nul
set ROOT=D:\Dev\Luonnotar\Luonnotar\MoE
set OUT=%ROOT%\vendor\luonnotar-sycl-build
if not exist "%OUT%" mkdir "%OUT%"
icpx -fsycl -O3 -DNDEBUG -std=c++20 -mavx2 -mfma -mf16c -mavxvnni -fiopenmp -DLUONNOTAR_USE_SYCL -I"%ROOT%\runtime\include" ^
  "%ROOT%\runtime\src\gguf.cpp" ^
  "%ROOT%\runtime\src\quant_cpu.cpp" ^
  "%ROOT%\runtime\src\linalg_cpu.cpp" ^
  "%ROOT%\runtime\src\mapped_file.cpp" ^
  "%ROOT%\runtime\src\mistral_model.cpp" ^
  "%ROOT%\runtime\src\mistral_frontend.cpp" ^
  "%ROOT%\runtime\src\mistral_gdp.cpp" ^
  "%ROOT%\runtime\src\mistral_dsa.cpp" ^
  "%ROOT%\runtime\src\mistral_moe.cpp" ^
  "%ROOT%\runtime\src\mistral_session.cpp" ^
  "%ROOT%\runtime\src\mistral_chat.cpp" ^
  "%ROOT%\runtime\src\mistral_tokenizer.cpp" ^
  "%ROOT%\runtime\src\sycl_gemv.cpp" ^
  -Xspirv-translator --spirv-ext=+SPV_KHR_integer_dot_product ^
  "%ROOT%\runtime\tools\http_server.cpp" ^
  -o "%OUT%\luonnotar_http_server.exe"
if errorlevel 1 exit /b 1
echo built luonnotar-sycl-build\luonnotar_http_server.exe
