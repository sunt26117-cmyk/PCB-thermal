@echo off
chcp 65001 >nul
setlocal EnableDelayedExpansion
cd /d "%~dp0"

echo ============================================================
echo   BLDC PCB Thermal CAE v1.0 - Windows 64-bit EXE Builder
echo ============================================================
echo.

where python >nul 2>nul
if errorlevel 1 (
    echo [ERROR] Python 3.10+ (64-bit) not found in PATH.
    echo Please install Python 3.11 or 3.12 64-bit from https://www.python.org/downloads/
    echo and make sure "Add Python to PATH" is checked.
    pause
    exit /b 1
)

python -c "import struct, sys; assert struct.calcsize('P') == 8, 'Need 64-bit Python'; assert sys.version_info >= (3, 10), 'Need Python 3.10+'"
if errorlevel 1 (
    echo [ERROR] Please use 64-bit Python 3.10 or newer.
    pause
    exit /b 1
)

if not exist ".venv" (
    echo [1/4] Creating isolated virtual environment (.venv)...
    python -m venv .venv
    if errorlevel 1 goto :fail
)

call ".venv\Scripts\activate.bat"
if errorlevel 1 goto :fail

echo [2/4] Installing NumPy, SciPy, pywebview, PyInstaller...
python -m pip install --upgrade pip
pip install -r requirements.txt -i https://pypi.tuna.tsinghua.edu.cn/simple --trusted-host pypi.tuna.tsinghua.edu.cn
if errorlevel 1 (
    echo Mirror failed, retrying default PyPI...
    pip install -r requirements.txt
    if errorlevel 1 goto :fail
)

echo [3/4] Optional: trying Intel MKL Pardiso multi-core SPD accelerator (pypardiso)...
pip install pypardiso -i https://pypi.tuna.tsinghua.edu.cn/simple --trusted-host pypi.tuna.tsinghua.edu.cn >nul 2>nul
if errorlevel 1 (
    echo [Info] pypardiso skipped (using native 64-bit SciPy SuperLU, still 4-8x faster than browser WASM).
) else (
    echo [OK] Intel MKL Pardiso installed! Multi-core 10x+ acceleration enabled.
)

echo [4/4] Building portable single-file EXE (this takes 1-3 minutes)...
pyinstaller --clean --noconfirm BLDC_PCB_Thermal.spec
if errorlevel 1 goto :fail

echo.
echo ============================================================
echo   BUILD SUCCEEDED!
echo   Output: %~dp0dist\BLDC_PCB_Thermal_v1.0.exe
echo ============================================================
explorer "%~dp0dist"
pause
exit /b 0

:fail
echo.
echo [ERROR] Build failed. Check the messages above.
pause
exit /b 1
