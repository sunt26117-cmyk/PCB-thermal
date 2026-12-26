======================================================================
  BLDC PCB Thermal CAE v1.0 — Windows 原生 64 位桌面版 / EXE 打包套件
======================================================================

本套件将完整的 FVM 热求解器与 Adaptive Thermal Submodeling（局部热子模型）
运行在本地原生 64 位 Python（NumPy / SciPy / 可选 Intel MKL Pardiso）上，
并完整内置离线 2D/3D 前端界面与 Three.js，无需联网、无浏览器 32 位内存上限，
求解速度通常比网页版（Pyodide WASM）快 5~15 倍。

一、前置条件（仅首次构建需要，打成 EXE 后可拷到任意无 Python 电脑运行）
  1. Windows 10 / 11 64 位系统
  2. 安装 64 位 Python 3.11 或 3.12（推荐 3.11/3.12，可自动启用 MKL Pardiso 多核加速）
     下载地址：https://www.python.org/downloads/
     安装时请勾选 "Add python.exe to PATH"

二、两种使用方式（解压本 ZIP 后双击即可）

  方式 A：一键打包成单个独立可执行文件（推荐）
    - 双击运行：build_exe.bat
    - 脚本会自动创建隔离的 .venv、安装依赖并尝试启用 MKL Pardiso 加速，
      1~3 分钟后生成：
        dist\BLDC_PCB_Thermal_v1.0.exe
    - 该 .exe 为完全离线的单文件桌面程序，可直接拷给同事或在无网内网电脑双击运行。

  方式 B：立刻试跑原生 64 位高速版（不打包，几秒启动）
    - 双击运行：run_native.bat
    - 首次会自动装好依赖，随后直接弹出原生桌面窗口（或自动打开本机浏览器）。

三、高级命令行选项
  - 使用系统默认浏览器打开而不是独立窗口：
      BLDC_PCB_Thermal_v1.0.exe --browser
  - 强制回退 SciPy SuperLU（禁用 MKL Pardiso）：
      set PCB_THERMAL_DISABLE_PARDISO=1

四、安全说明
  - 本地求解服务仅监听 127.0.0.1 随机空闲端口，不对外网或局域网暴露；
  - 每次启动生成独立随机会话令牌校验请求来源；
  - 所有 Gerber、工程文件与计算数据 100% 留在本地电脑，绝不上传。
