BLDC PCB Thermal CAE 1.0.0 · Windows x64

1. 环境
建议 Windows 10/11 x64、Python 3.12 x64。安装 Python 时选择加入 PATH。
双击 run_native.bat 从源码启动。双击 build_exe.bat 会在隔离的 .venv
安装依赖并打包到 dist\BLDC_PCB_Thermal_v1.0.exe。

2. 离线安装
已有 EXE 可在本机离线运行。WebView2 不可用时，可以使用系统浏览器：
BLDC_PCB_Thermal_v1.0.exe --browser

如需在无网机器上从源码构建，请在 Windows x64、相同 Python 版本的联网机器运行：
python -m pip download -r requirements.txt -d wheelhouse

复制 wheelhouse 到套件，在 PowerShell 中设置环境并运行打包：
$env:PIP_NO_INDEX = '1'
$env:PIP_FIND_LINKS = (Resolve-Path .\wheelhouse).Path
.\build_exe.bat

Windows x64 默认安装 Intel MKL Pardiso，最多默认使用 8 个线程。
可通过 MKL_NUM_THREADS 调整线程数。设置 PCB_THERMAL_DISABLE_PARDISO=1 可强制使用 SuperLU。
小于 512 个未知量、非对称矩阵或加速校验失败时自动使用 SuperLU。

3. 运行状态
主进程和求解进程内存显示在顶部状态栏。停止计算会回收活动求解进程。
原生服务监听 127.0.0.1，Gerber 和仿真数据在本机处理。

4. 许可
LICENSE 为项目许可证，solver\LICENSE 为上游 PCB Thermal Lab 授权文本，
vendor\three\LICENSE 为 Three.js MIT 许可。其他组件遵循各自安装包的许可证。
