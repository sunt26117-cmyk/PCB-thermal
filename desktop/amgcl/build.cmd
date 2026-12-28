@echo off
setlocal
cd /d "%~dp0"
set "REV=99a44ca31adb3434c043e35838d824e642b77de5"
if not exist amgcl\.git (
    git init -q amgcl || exit /b 1
    git -C amgcl remote add origin https://github.com/ddemidov/amgcl.git || exit /b 1
    git -C amgcl fetch --depth=1 origin %REV% || exit /b 1
    git -C amgcl checkout --detach FETCH_HEAD || exit /b 1
)
set "ACTUAL="
for /f %%H in ('git -C amgcl rev-parse HEAD') do set "ACTUAL=%%H"
if not "%ACTUAL%"=="%REV%" exit /b 1
git -C amgcl diff --quiet HEAD -- amgcl || exit /b 1
call "%ProgramFiles%\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat" || exit /b 1
set "TMP=%CD%"
set "TEMP=%CD%"
cl /nologo /std:c++17 /O2 /EHsc /MD /fp:precise /openmp /DNOMINMAX /DAMGCL_NO_BOOST /DNDEBUG /I amgcl /LD amg_cpu.cpp /Fe:amg_cpu.dll || exit /b 1
cl /nologo /std:c++17 /O2 /EHsc /MD /fp:precise /openmp /DNOMINMAX /DNDEBUG /LD raster_cpu.cpp /Fe:raster_cpu.dll || exit /b 1
dumpbin /exports raster_cpu.dll
dumpbin /exports amg_cpu.dll
