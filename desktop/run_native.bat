@echo off
chcp 65001 >nul
setlocal
cd /d "%~dp0"
python -c "import struct, sys; assert struct.calcsize('P') == 8 and sys.version_info >= (3, 10)"
if errorlevel 1 goto fail
if not exist ".venv\Scripts\python.exe" (
    python -m venv .venv
    if errorlevel 1 goto fail
)
".venv\Scripts\python.exe" -c "import numpy, scipy, shapely, psutil, threadpoolctl, webview, pypardiso, pyamg" >nul 2>nul
if errorlevel 1 (
    ".venv\Scripts\python.exe" -m pip install -r requirements.txt
    if errorlevel 1 goto fail
)
if not defined PCB_THERMAL_NGSPICE if exist ".venv\ngspice\ngspice_con.exe" set "PCB_THERMAL_NGSPICE=%CD%\.venv\ngspice\ngspice_con.exe"
".venv\Scripts\python.exe" app_desktop.py %*
if errorlevel 1 goto fail
exit /b 0

:fail
echo Could not start PCB Thermal. Check that Python x64 and its dependencies are available.
pause
exit /b 1
