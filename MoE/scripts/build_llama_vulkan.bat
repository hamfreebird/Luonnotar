@echo off
setlocal EnableExtensions
call "D:\Program Files\Microsoft Visual Studio\VC\Auxiliary\Build\vcvars64.bat" >nul
if errorlevel 1 exit /b 1
set "VULKAN_SDK=C:\VulkanSDK\1.4.363.0"
if exist "%VULKAN_SDK%\Bin" set "PATH=%VULKAN_SDK%\Bin;%PATH%"
if exist "%VULKAN_SDK%\Lib" set "LIB=%VULKAN_SDK%\Lib;%LIB%"
if exist "%VULKAN_SDK%\Include" set "INCLUDE=%VULKAN_SDK%\Include;%INCLUDE%"
cd /d "%~dp0.."
cmake -S vendor\llama.cpp -B vendor\llama-build-vulkan -G Ninja ^
  -DCMAKE_BUILD_TYPE=Release ^
  -DCMAKE_C_COMPILER=cl -DCMAKE_CXX_COMPILER=cl ^
  -DGGML_SYCL=OFF -DGGML_VULKAN=ON ^
  -DGGML_AVX_VNNI=ON ^
  -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_SERVER=ON -DLLAMA_CURL=OFF -DGGML_NATIVE=ON
if errorlevel 1 exit /b %errorlevel%
if /I "%~1"=="configure" exit /b 0
cmake --build vendor\llama-build-vulkan --config Release -j 6 --target llama llama-completion llama-bench llama-server
exit /b %errorlevel%
