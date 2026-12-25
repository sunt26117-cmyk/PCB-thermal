@echo off
set OPENBLAS_NUM_THREADS=1
set MKL_NUM_THREADS=1
cd /d "%~dp0"
if exist .venv\Scripts\python.exe goto launch
where py >nul 2>nul && (py -3 -m venv .venv) || (python -m venv .venv)
:launch
if not exist .venv\Scripts\python.exe goto fail
.venv\Scripts\python.exe -c "import numpy, scipy" 2>nul || .venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe app.py
:fail
pause
