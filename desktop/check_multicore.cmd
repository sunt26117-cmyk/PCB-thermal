@echo off
setlocal
chcp 65001 >nul
set "APP=%~dp0BLDC_PCB_Thermal_v1.0.exe"
if not exist "%APP%" set "APP=%~dp0BLDC-PCB-Thermal-x64-Multicore.exe"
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
set "OPTION="
if /i "%~1"=="--large-pulse" goto large
echo 1. 常规网格（10 万节点，默认）
echo 2. 大板脉冲（约 87 万节点，含 2 线程原生求解验证）
choice /c 12 /n /d 1 /t 10 /m "请选择测试 [1/2]，10 秒后自动运行常规网格。"
if errorlevel 3 exit /b 1
if errorlevel 2 goto large
if errorlevel 1 goto run
exit /b 1
:large
set "OPTION=--large-pulse"
:run
echo 正在测试本机多核求解速度与精度。首次启动需要解包，请耐心等待。
start "" /wait "%APP%" --cpu-check %OPTION% --repeats 3 --report "%REPORT%.json" --summary-file "%REPORT%.txt"
set "RC=%ERRORLEVEL%"
if exist "%REPORT%.txt" type "%REPORT%.txt"
if exist "%REPORT%.json" echo 详细报告 "%REPORT%.json"
if not "%RC%"=="0" echo 测试未通过，请保留错误信息和报告。
pause
exit /b %RC%
