@echo off
setlocal EnableExtensions
rem Build the local baseline llama.cpp source with oneAPI SYCL for Arc A750.
rem The vendored source and build directory are local-only (not committed).
call "D:\Program Files\Microsoft Visual Studio\VC\Auxiliary\Build\vcvars64.bat" >nul
if errorlevel 1 exit /b 1
call "C:\Program Files (x86)\Intel\oneAPI\setvars.bat" intel64 >nul
if errorlevel 1 exit /b 1
cd /d "%~dp0.."
if not exist vendor\llama.cpp\CMakeLists.txt (
  echo [moe-build] vendor\llama.cpp is missing
  exit /b 2
)
cmake -S vendor\llama.cpp -B vendor\llama-build-sycl -G Ninja ^
  -DCMAKE_BUILD_TYPE=Release ^
  -DGGML_SYCL=ON ^
  -DCMAKE_C_COMPILER=cl ^
  -DCMAKE_CXX_COMPILER=icx ^
  -DGGML_SYCL_F16=ON ^
  -DGGML_SYCL_DNN=OFF ^
  -DLLAMA_BUILD_TESTS=OFF ^
  -DLLAMA_BUILD_SERVER=OFF ^
  -DLLAMA_CURL=OFF ^
  -DGGML_NATIVE=ON
if errorlevel 1 exit /b %errorlevel%
if /I "%~1"=="configure" exit /b 0
cmake --build vendor\llama-build-sycl --config Release -j 6 --target llama llama-completion llama-bench
exit /b %errorlevel%
