@echo off
setlocal EnableExtensions
call "D:\Program Files\Microsoft Visual Studio\VC\Auxiliary\Build\vcvars64.bat" >nul
if errorlevel 1 exit /b 1
call "C:\Program Files (x86)\Intel\oneAPI\setvars.bat" intel64 >nul
if errorlevel 1 exit /b 1
cd /d "%~dp0.."
cmake -S vendor\llama.cpp -B vendor\llama-build-cpu -G Ninja ^
  -DCMAKE_BUILD_TYPE=Release ^
  -DCMAKE_C_COMPILER=cl -DCMAKE_CXX_COMPILER=icx ^
  -DGGML_SYCL=OFF -DGGML_VULKAN=OFF ^
  -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_SERVER=OFF -DLLAMA_CURL=OFF -DGGML_NATIVE=ON
if errorlevel 1 exit /b %errorlevel%
if /I "%~1"=="configure" exit /b 0
cmake --build vendor\llama-build-cpu --config Release -j 6 --target llama llama-completion llama-bench
exit /b %errorlevel%
