# 在 Windows x64 上构建 AMGX 并验证单卡求解

[构建脚本](../scripts/build_amgx_windows.py)只在指定目录准备编译工具、源码、CUDA 文件和生成物。它使用已有的显卡驱动、Visual Studio 2022 C++ x64 工具和 Windows SDK。需要 64 位 Python 3.11 或更高版本、pip、curl.exe 和 tar.exe。目标架构固定为 `sm_120`，本机为 GeForce RTX 5060 Laptop GPU。

## 复现

在仓库根目录打开 PowerShell，选择仓库外的空目录。路径请避开空格，磁盘建议预留 8 GB。首次下载约 1.7 GB。16 GB 内存的机器默认同时编译两个文件，内存充足时可加 `--jobs 4`。

```powershell
$buildRoot = 'D:\Codex\pcb-accel-lab\amgx-rebuild'
python .\scripts\build_amgx_windows.py $buildRoot
if ($LASTEXITCODE -ne 0) { throw 'AMGX build or smoke check failed' }
$env:PCB_THERMAL_AMGX_ROOT = Join-Path $buildRoot 'cuda\bin'
```

单独检查工具链可加 `--configure-only`。同一命令可以在脚本创建的目录中继续编译。脚本只为子进程设置编译环境，不修改系统 PATH、驱动或项目的 Python 依赖。上面的环境变量只在当前 PowerShell 会话和它的子进程中生效。应用是否使用 AMGX 还取决于求解后端选择和运行条件。

## 版本和构建范围

* 源码为 [NVIDIA AMGX v2.5.0](https://github.com/NVIDIA/AMGX/tree/cc1cebdbb32b14d33762d4ddabcb2e23c1669f47)，提交 `cc1cebdbb32b14d33762d4ddabcb2e23c1669f47`。脚本固定源码归档、[CUDA 12.9.1 清单](https://developer.download.nvidia.com/compute/cuda/redist/redistrib_12.9.1.json)、CMake 3.31.6 和 Ninja 1.11.1.4 的 SHA-256，并按清单校验每个 CUDA 组件。
* 使用 MSVC、NVCC 12.9.86、C++17、Release、动态 CUDA Runtime 和随源码提供的 RapidJSON。仅构建 `amgxsh`，关闭 MPI。公开 C 头文件位于 `src\include\amgx_c.h` 和 `src\include\amgx_config.h`。
* 这是定制的实数构建。脚本通过 `real_only.h` 跳过复数模板，并在解压的源码副本中移除 `amg.cu` 和五个循环调度器中的显式复数实例化。对 `readers.cu` 的修改使 Matrix Market 读取器拒绝复数转换。这些修改保留了所有实数模板和单精度辅助计算。需要复数求解或复数矩阵转换的项目应使用完整的上游构建。
* 部署目录为 `cuda\bin`。求解使用 `amgxsh.dll`、`cudart64_12.dll`、`cublas64_12.dll`、`cublasLt64_12.dll`、`cusparse64_12.dll`、`cusolver64_11.dll` 和 `nvJitLink_120_0.dll`。请使用本次构建生成的完整目录，避免在同一进程中混载其他目录的同名 DLL。项目仓库不包含这些二进制文件。源码许可和通知保留在 `src\LICENSES`、`src\NOTICES`，CUDA 组件许可保留在 `cuda\*.LICENSE`。

## 独立自检

构建成功后脚本会自动运行 [C++ 自检](../scripts/amgx_smoke.cpp)，也可再次运行。

```powershell
& "$env:PCB_THERMAL_AMGX_ROOT\amgx_smoke.exe"
if ($LASTEXITCODE -ne 0) { throw 'AMGX smoke check failed' }
```

自检在设备 0 上用 `AMGX_mode_dDDI`（双精度矩阵和向量、32 位索引）解 32×32 网格的五点泊松方程。已知解生成右端项，共 1,024 行、4,992 个非零元。PCG 使用聚合 AMG 的 V 循环作为预条件器。CPU 从下载的解独立重算相对二范数残差和逐项最大绝对误差，要求求解成功、迭代次数大于零、残差小于 `1e-9`、最大误差小于 `1e-7`。该检查只覆盖库加载和小规模求解，真板性能和内存仍须单独验证。

2026-12-29 实测使用 MSVC 19.44、驱动 595.79 和上述显卡。AMGX 报告 9 层均在 GPU 上，PCG 迭代 19 次，状态为 0，相对残差为 `7.12835694606e-11`，最大绝对误差为 `4.5812043048e-10`。本次生成的 DLL 的 SHA-256 为 `9c80095f5b299edca0a5c626dd8ff9b3fa1e439a0555f7bc3125fb602c23a150`。AMGX 会嵌入编译时间，后续构建的文件哈希可能不同。
