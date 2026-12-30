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
".venv\Scripts\python.exe" -m pip install -r requirements.txt
if errorlevel 1 goto fail
".venv\Scripts\python.exe" -m pip install zstandard==0.23.0
if errorlevel 1 goto fail
set "PCB_THERMAL_NGSPICE_ROOT=%CD%\.venv\ngspice"
if exist "wheelhouse\ngspice-exe-41-h295a5eb_0.conda" (
    ".venv\Scripts\python.exe" fetch_ngspice.py "%PCB_THERMAL_NGSPICE_ROOT%" --archive "wheelhouse\ngspice-exe-41-h295a5eb_0.conda"
) else (
    ".venv\Scripts\python.exe" fetch_ngspice.py "%PCB_THERMAL_NGSPICE_ROOT%"
)
if errorlevel 1 goto fail
".venv\Scripts\python.exe" -m PyInstaller --clean --noconfirm BLDC_PCB_Thermal.spec
if errorlevel 1 goto fail
".venv\Scripts\python.exe" verify_manifest.py "dist\BLDC_PCB_Thermal_v1.0.exe"
if errorlevel 1 goto fail
copy /y check_multicore.cmd dist\check_multicore.cmd >nul
if errorlevel 1 goto fail
echo Built dist\BLDC_PCB_Thermal_v1.0.exe
pause
exit /b 0

:fail
echo Build failed. Check Python x64 and the errors above.
pause
exit /b 1
