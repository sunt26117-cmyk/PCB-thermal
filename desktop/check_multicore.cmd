@echo off
setlocal
chcp 65001 >nul
set "APP=%~dp0BLDC-PCB-Thermal-x64-Multicore.exe"
if not exist "%APP%" set "APP=%~dp0BLDC_PCB_Thermal_v1.0.exe"
if not exist "%APP%" (
    echo 请把此脚本和新版多核 EXE 放在同一个文件夹。
    pause
    exit /b 1
)
if not defined LOCALAPPDATA exit /b 1
set "REPORTS=%LOCALAPPDATA%\PCB-Thermal\cpu-check"
if not exist "%REPORTS%\" mkdir "%REPORTS%"
if not exist "%REPORTS%\" exit /b 1
set "REPORT=%REPORTS%\CPU-%RANDOM%-%RANDOM%"
echo 正在测试本机多核求解速度与精度。首次启动需要解包，请耐心等待。
start "" /wait "%APP%" --cpu-check --repeats 3 --report "%REPORT%.json" --summary-file "%REPORT%.txt"
set "RC=%ERRORLEVEL%"
if exist "%REPORT%.txt" type "%REPORT%.txt"
if exist "%REPORT%.json" echo 详细报告 "%REPORT%.json"
if not "%RC%"=="0" echo 测试未通过，请保留错误信息和报告。
pause
exit /b %RC%
