@echo off
setlocal
pushd "%~dp0" || exit /b 1
set "PY=python"
if exist ".venv\Scripts\python.exe" set "PY=.venv\Scripts\python.exe"
set "REPORT=cpu-benchmark-%RANDOM%-%RANDOM%.json"
"%PY%" -B -X utf8 benchmark_cpu.py --report "%REPORT%" %*
set "RC=%ERRORLEVEL%"
if not "%RC%"=="0" echo Check the report or console output. Desktop dependencies must be installed first.
popd
if "%~1"=="" pause
exit /b %RC%
