@echo off
setlocal
cd /d "%~dp0"
set "PY=python"
if exist ".venv\Scripts\python.exe" set "PY=.venv\Scripts\python.exe"
set "REPORT=hardware-%RANDOM%-%RANDOM%.json"
"%PY%" -B -X utf8 verify_hardware.py --gpu --report "%REPORT%"
set "RC=%ERRORLEVEL%"
if exist "%REPORT%" echo Local report: "%REPORT%"
if not "%RC%"=="0" echo Check the output above. Run run_native.bat first to install desktop dependencies.
echo Check individual backend results. Skipped backends were not tested.
if not "%~1"=="--no-pause" pause
exit /b %RC%
