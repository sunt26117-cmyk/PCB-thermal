# Windows x64 多核 CPU 实测

用 Windows 10/11 x64 和 64 位 Python 3.12。仓库内先进入 `desktop`，Windows 源码套件在解压根目录运行。首次使用可通过 `run_native.bat` 安装依赖，关闭桌面应用后再测。基准不会安装依赖、编译原生库或联网。

## 快速运行

在仓库根目录一次完成 CPU 分档、GPU 回退检查和可选的 cuDSS 真机验证，见 [Windows 实机联测与结果](windows-hardware.md)。以下命令单独测 CPU。

双击 `benchmark_cpu.bat`。它优先用同目录的 `.venv`，在控制台输出简表，在脚本目录创建 `cpu-benchmark-*.json`。下列命令用 PowerShell 运行，输出路径须为新文件。

```powershell
.\benchmark_cpu.bat --repeats 3 --report grid.json
.\benchmark_cpu.bat --smoke --repeats 2 --report pulse-check.json
```

默认测 400 × 250 的热传导方程，共 100,000 个节点、498,700 个非零元。给定温升场，按矩阵反算热源，每次求解所有节点并与给定温升对比。计时包括建立直接法因子或迭代预条件器、一次求解和释放资源。进程启动、生成矩阵和独立验算不计时。`--smoke` 使用小型电热脉冲，适合先核对流程。

启动前读取进程亲和性、物理核心数和已有的线程限制。依次测预算允许的 1、2、4、8 线程档，跳过的档位写入 `skipped`。每条路线、每一轮使用新的 Python 进程，串行运行，偶数轮反向排序。默认 3 轮，最低 2 轮。建议用稳定电源模式并关闭其他计算任务。已有的 `PCB_THERMAL_CPU_THREADS`、`OMP_NUM_THREADS`、`OMP_THREAD_LIMIT`、`MKL_NUM_THREADS`、`OPENBLAS_NUM_THREADS`、`BLIS_NUM_THREADS` 可进一步限制档位。

## 确认原生库

直接法调用生产求解器。MKL Pardiso 无法使用时记录实际执行的 SuperLU。迭代法在预算允许时可选 AMGCL 的 4 或 8 线程档，其他情况可能执行 PyAMG 或 Jacobi 预条件的 CG。源码套件提供 AMGCL 源码。若已有受信任的本地构建，可按 [AMGCL 说明](../desktop/amgcl/README.md) 设置目录，再运行自检和基准。

```powershell
$env:PCB_THERMAL_AMGCL_ROOT = (Resolve-Path .\amgcl).Path
.\check_hardware.bat --no-pause
.\benchmark_cpu.bat --repeats 5 --report cpu-native.json
```

## 完整 BLDC 脉冲

仓库内从 `desktop` 运行以下命令。每一轮都会从头建立 BLDC 四层板网格并运行 VIN 8 A、5 s 温变铜脉冲，耗时通常远高于默认测试。

```powershell
.\benchmark_cpu.bat --pulse --repeats 3 --report bldc.json
.\benchmark_cpu.bat --pulse --load-focus --repeats 3 --report bldc-focus.json
```

第二行要求工况分区实际启用，用于复现 [637,882 行脉冲](desktop-pulse-v24.md)。原有第一行的输入保持不变。`--load-focus` 仅与 `--pulse` 或 `--board` 合用，归档请求保留原网格选项。脉冲样本保留 `exclusive_wall_s`、`exclusive_cpu_s`、`calls` 和 `refinement`。每档的 `max_peak_rss_bytes` 取各轮进程峰值的最大值。

在平铺源码套件中，用 `--board` 指向仓库 `fixtures/gerber` 下的验收板压缩包。脚本按 `verify_v24_accuracy.BOARD_SHA` 核对哈希，简化展示样例不能通过此检查。也可使用 `--request` 回放阶段归档的 CPU 智能电热单脉冲。以下命令各自独立，先替换本机路径。

```powershell
.\benchmark_cpu.bat --board 'D:\boards\Gerber_无刷驱动_2026-12-25.zip' --report board.json
.\benchmark_cpu.bat --request 'D:\archive\input.json' --report replay.json
```

脉冲复用 `benchmark_bldc_pulse`，关闭界面等待和额外归档。全程计时包含建网、前置稳态、瞬态、结果整理和额外线性残差复算。复算耗时见 `residual_check_s`。每次都与首轮单线程对比输入、叶元拓扑、接受步、输出时间、峰温、铜损、压降及温场。临时数组在测试结束时清理，JSON 保留哈希与最大差等统计。报告可能包含机器型号和原生库错误路径，分享前请检查。

## 解读结果

- 先查 `runtime_environment`。`windows_x64` 只说明使用了 Windows x64 解释器，Wine 中也可为 `true`。脚本检查系统 `ntdll.dll` 的 `wine_get_version` 导出。检测到 Wine 时标为 `wine`，探测失败标为 `unknown`，Linux 等其他平台标为 `portable`。这些环境保留数值与本地耗时，`windows_scaling_measured` 为 `false`。只有主进程及对应子进程都标为 `windows` 时才考虑计算加速比。
- `status=passed` 表示数值及重复测量检查通过，也允许后端回退。检查 `summary[].backend`、`fallback` 及 `samples[].pardiso`、`native`。其中 `amg` 表示 PyAMG 预条件的 CG，`amgcl` 表示原生 AMGCL。脉冲另列 `thermal_calls`、`direct_calls` 和 `runs`，可区分热求解与其他直接分解。
- `median_s`、`min_s`、`max_s` 为每档耗时。`mean_active_cores` 是进程 CPU 秒数除以墙钟秒数，表示平均用核量。简表中的 `Scaling` 仅用于默认网格测试。两档都须使用相同后端且无回退，进程亲和性与求解器 DLL 指纹须可读取且一致。MKL Pardiso 还须确认各次 MKL 线程池上限与测试档位一致。
- MKL Pardiso 用 1 线程中位耗时作分子，AMGCL 用 4 线程中位耗时作分子。无合格配对时显示 `-`，证据缺失或没有匹配基线时可查看 `summary[].scaling_excluded`。脉冲可混合多种后端，只列耗时。`windows_scaling_measured=true` 表示报告中至少有一组合格的线程比值。
- 默认网格最大温升差上限为 1e-7 K。脉冲温场差上限为 1e-4 K，输出与接受步的时间差上限为 1e-9 s，焦耳热投影误差上限为 1e-12 W。热方程的归一化残差 `‖Ax−b‖₂ / (1+‖b‖₂)` 须不超过 1e-10。脉冲对比用于核查跨线程一致性，绝对物理精度仍需独立参考。
- 数值超差、同档实际后端不一致或子进程失败时，检查 JSON 中失败样本的 `error` 与退出码。可运行 `.\.venv\Scripts\python.exe -B verify_cpu_benchmark.py` 核查统计和拒绝逻辑。

## 完整版 EXE 的本机自检

将 `check_multicore.cmd` 和 `BLDC-PCB-Thermal-x64-Multicore.exe` 放在同一文件夹，双击脚本。也支持标准构建名 `BLDC_PCB_Thermal_v1.0.exe`。请先退出其它计算任务，笔记本接上电源。无需安装 Python。结果放在 `%LOCALAPPDATA%\PCB-Thermal\cpu-check` 下的 TXT 与 JSON，均留在本机。可直接运行以下命令，两个输出文件都需用新路径。

```powershell
Start-Process .\BLDC-PCB-Thermal-x64-Multicore.exe -Wait -ArgumentList '--cpu-check --repeats 3 --report cpu.json --summary-file cpu.txt'
```

启动时读取物理核、进程亲和性、当前处理器组中的默认 CPU 集合和 Windows 作业对象的硬配额。保留现有 8 线程上限。超线程同核只计一次，排除分配给别的进程的核心。大小核按 Windows 报告的效率类别显示，不强制绑核。在新任务开始时重查降低的预算。旧版系统缺少 CPU 集合 API 时沿用亲和性和物理核，无法确认可用核心时只用单线程。环境变量可以收紧预算。

直接法若可用线程为 3、5、6、7，还测这个实际上限。AMGCL 保持已经验证的 4/8 线程，其余档位允许通用迭代法。每次网格子测试限时 180 秒。多核自检单独进程依次执行，对每个解独立核对残差和误差。报告中的线程上限、实际后端和平均用核量意义不同。

只有原生 Windows、同后端、无回退且测量可比时才列出建议。任一档极差超过其中位数的 25% 则该后端暂不推荐。在最快中位耗时的 5% 范围内，建议较少的线程。该建议只针对测试网格，不改系统、亲和性或工程设置。实际 BLDC 用例仍需用相同板图、边界、负载和完整时间段单独对照。
