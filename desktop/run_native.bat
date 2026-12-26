@echo off
chcp 65001 >nul
setlocal
cd /d "%~dp0"

echo ============================================================
echo   BLDC PCB Thermal CAE v1.0 - Native 64-bit Instant Run
echo ============================================================

where python >nul 2>nul
if errorlevel 1 (
    echo [ERROR] Python 3.10+ (64-bit) not found in PATH.
    pause
    exit /b 1
)

if not exist ".venv" (
    echo Creating .venv and installing NumPy, SciPy, pywebview...
    python -m venv .venv
    call ".venv\Scripts\activate.bat"
    pip install numpy scipy pywebview -i https://pypi.tuna.tsinghua.edu.cn/simple --trusted-host pypi.tuna.tsinghua.edu.cn
    if errorlevel 1 (
        pip install numpy scipy pywebview
    )
    pip install pypardiso -i https://pypi.tuna.tsinghua.edu.cn/simple --trusted-host pypi.tuna.tsinghua.edu.cn >nul 2>nul
) else (
    call ".venv\Scripts\activate.bat"
)

echo Launching Native 64-bit BLDC PCB Thermal Workstation...
python app_desktop.py
if errorlevel 1 pause
