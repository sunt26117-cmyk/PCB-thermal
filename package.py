from pathlib import Path
from zipfile import ZipFile,ZIP_DEFLATED
import shutil,hashlib
root=Path('portable')
shutil.copytree('Thermal',root/'Thermal',dirs_exist_ok=True,ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
def bat(f,text):f.write_bytes(text.replace('\n','\r\n').encode('ascii'))
base='''@echo off
setlocal
cd /d "%~dp0"
set OPENBLAS_NUM_THREADS=1
set MKL_NUM_THREADS=1
set OMP_NUM_THREADS=1
set NO_OPEN=
if not exist "runtime\\python.exe" (
 echo Extract the entire ZIP first. Keep the runtime folder.
 pause
 exit /b 1
)
'''
bat(root/'start.bat',base+'''echo PCB Thermal 0.6.1 - offline local server. Close this window to stop.
"runtime\\python.exe" -B -X utf8 "Thermal\\app.py"
if errorlevel 1 pause
''')
bat(root/'selftest.bat',base+'''for %%i in (verify.py verify_v3.py verify_v4.py verify_v5.py test_import.py) do (
 "runtime\\python.exe" -B -X utf8 "Thermal\\%%i"
 if errorlevel 1 goto failed
)
echo PASS
pause
exit /b 0
:failed
echo FAILED
pause
exit /b 1
''')
bat(root/'Thermal/start.bat','@echo off\ncall "%~dp0..\\start.bat"\n')
(root/'使用说明.txt').write_text(Path('Thermal/使用指南.md').read_text(),encoding='utf-8-sig')
(root/'versions.txt').write_text('CPython 3.12.10 embeddable x64 from python.org, NumPy 2.2.6 and SciPy 1.15.3 from PyPI. Original download SHA256:\n'+'\n'.join(f'{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.name}' for p in Path('win').glob('*')))
name='PCB_Thermal_v0.6.1_Win64.zip'
with ZipFile(name,'w',ZIP_DEFLATED,compresslevel=3) as z:
 for f in root.rglob('*'):
  if f.is_file():z.write(f,'PCB_Thermal/'+str(f.relative_to(root)))
with ZipFile(name) as z:
 assert z.testzip() is None
 for k in ['runtime/python.exe','runtime/python312.zip','runtime/scipy/__init__.py','runtime/numpy/__init__.py','Thermal/index.html','start.bat']:
  assert 'PCB_Thermal/'+k in z.namelist()
 print(len(z.namelist()),Path(name).stat().st_size)
