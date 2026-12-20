@echo off
setlocal
set "ROOT=%~dp0.."
call "D:\Program Files\Microsoft Visual Studio\VC\Auxiliary\Build\vcvars64.bat" >nul
if errorlevel 1 exit /b %errorlevel%
call "C:\Program Files (x86)\Intel\oneAPI\setvars.bat" >nul
if not exist "%ROOT%\core\build\bin" mkdir "%ROOT%\core\build\bin"
icpx -std=c++20 -O3 -march=alderlake -fiopenmp -fsycl -fno-math-errno -fno-trapping-math ^
  -DLNR_BUILD_DLL -DNOMINMAX -D_CRT_SECURE_NO_WARNINGS -I"%ROOT%\core\include" -I"%ROOT%\core\src" -shared ^
  "%ROOT%\core\src\api.cpp" "%ROOT%\core\src\engine.cpp" "%ROOT%\core\src\gpu_sycl.cpp" "%ROOT%\core\src\prefill.cpp" "%ROOT%\core\src\gguf_reader.cpp" "%ROOT%\core\src\prepare.cpp" ^
  -o "%ROOT%\core\build\bin\luonnotar_core.dll"
if errorlevel 1 exit /b %errorlevel%
copy /Y "C:\Program Files (x86)\Intel\oneAPI\compiler\latest\bin\libiomp5md.dll" "%ROOT%\core\build\bin\" >nul
copy /Y "C:\Program Files (x86)\Intel\oneAPI\compiler\latest\bin\libmmd.dll" "%ROOT%\core\build\bin\" >nul
echo Built %ROOT%\core\build\bin\luonnotar_core.dll
exit /b 0
