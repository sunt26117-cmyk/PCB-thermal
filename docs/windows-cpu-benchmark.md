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

## 大板脉冲多核自检

在只有两个可用物理核的机器上，选择大板脉冲可以直接检查 2 线程原生 CG。双击完整版旁的 `check_multicore.cmd`，按 **2**。按 **1** 或等 10 秒会运行原有的 10 万节点测试。也可以从 PowerShell 直接选大板。

```powershell
.\check_multicore.cmd --large-pulse
```

无人值守时可直接运行 EXE。使用源码版时运行下面的第二行即可。每条命令都要求使用新文件名。

```powershell
Start-Process .\BLDC-PCB-Thermal-x64-Multicore.exe -Wait -ArgumentList '--cpu-check --large-pulse --repeats 3 --report large.json --summary-file large.txt'
.\benchmark_cpu.bat --large-pulse --repeats 3 --report large-source.json
```

测试在本机生成 869,664 行、6,013,702 个非零元的对称正定七对角热矩阵，无需板图或工程。六个阶段分别给定步长和积分权重，用已知温升增量反算右端项。每步独立用 FP64 复算当前方程的真实残差，归一化残差上限为 1e-10，全部节点最大温差上限为 1e-7 K。计时包括线性求解、建层和释放，排除构建测试输入、启动子进程和独立验算。这项测试只覆盖瞬态线性求解，完整电热脉冲还包括建网、焦耳热、自动选步和越限探测。

1 线程基准使用 SciPy 的 Jacobi 预条件 CG。预算允许时依次验证 2、4、8 线程原生求解，每档默认三轮，查看 `summary[].median_s` 和 `summary[].min_observed_threads`。各档只列耗时，避免将更换算法产生的差异归为线程加速。

只有在原生 Windows x64 上，单线程和所有可用多线程档均通过，且至少验证了 2 线程，报告才会给出 `large_pulse_verified=true`。每个多线程样本的 `native` 应有 1 次短步、5 次 AMGCL 求解、2 次建层、3 次复用和 6 次实际线程采样。`samples[].stages[]` 逐步记录 `dt_s`、`weight`、`phase`、`cg_iterations`、`max_error_K`、`residual_scaled`，多线程另有 `observed_threads`。内存不足、线程降档、原生库缺失或发生回退都会使本项自检失败，可查 `profile`、`samples[].host_budget` 和 `samples[].error`。每个子进程限时 180 秒。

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

### 用完整版复测自己的单次任务

从计算归档中取出 `input.json`。保留同目录的 `manifest.json` 可以核对归档校验值。这里要求智能网格、仅 CPU 的电热耦合脉冲请求。工程库导出的工程文件、Gerber 压缩包要先在界面中生成运行请求。以下示例按本机可用的 1、2、4、8 线程分档，每档三次，输出到工作目录。大板会运行较长时间，报告使用尚不存在的文件名。

```powershell
Start-Process .\BLDC_PCB_Thermal_v1.0.exe -Wait -ArgumentList '--cpu-check --request .\input.json --repeats 3 --report pulse.json --summary-file pulse.txt'
```

核对 JSON 中的 `summary`。同样的智能网格，在单线程下可能选择直接法，多线程下选择原生 CG。两次必须具有相同的输入、拓扑指纹、热节点数、非零元数和场布局，还要通过时间步、温度、压降、功率及守恒检查。只允许网格记录中的求解算法标签不同。当 `solver_changed` 为真，`reference_mesh_solvers` 和 `mesh_solvers` 分别给出基准与本档算法。此时总时长同时受算法选择和线程数影响。

查看 `main_min_observed_threads`、`main_team_samples` 和 `main_unsampled_trials` 判断瞬态主步是否确实进入多核预条件器。只要有试算缺少该采样，最低线程数就留空。单线程直接法没有 OpenMP 预条件器采样。前置稳态、单独的越限探测、用户设置的线程上限以及任务管理器的总体占用都不能证明主步执行了几条线程。

## 解读结果

- 先查 `runtime_environment`。`windows_x64` 只说明使用了 Windows x64 解释器，Wine 中也可为 `true`。脚本检查系统 `ntdll.dll` 的 `wine_get_version` 导出。检测到 Wine 时标为 `wine`，探测失败标为 `unknown`，Linux 等其他平台标为 `portable`。这些环境保留数值与本地耗时，`windows_scaling_measured` 为 `false`。只有主进程及对应子进程都标为 `windows` 时才考虑计算加速比。
- `status=passed` 表示数值及重复测量检查通过。常规网格和完整电热脉冲允许后端回退，大板多核自检要求原生路径通过。检查 `summary[].backend`、`fallback` 及 `samples[].pardiso`、`native`。其中 `amg` 表示 PyAMG 预条件的 CG，`amgcl` 表示原生 AMGCL。完整电热脉冲另列 `thermal_calls`、`direct_calls` 和 `runs`，可区分热求解与其他直接分解。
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

常规网格直接法若可用线程为 3、5、6、7，还测这个实际上限。常规网格 AMGCL 采用 4/8 线程，其余档位允许通用迭代法。每次网格子测试限时 180 秒。多核自检单独进程依次执行，对每个解独立核对残差和误差。报告中的线程上限、实际后端和平均用核量意义不同。

只有原生 Windows、同后端、无回退且测量可比时才列出建议。任一档极差超过其中位数的 25% 则该后端暂不推荐。在最快中位耗时的 5% 范围内，建议较少的线程。该建议只针对测试网格，不改系统、亲和性或工程设置。实际 BLDC 用例仍需用相同板图、边界、负载和完整时间段单独对照。

## 温变铜混合板线程扫描

匹配当前源码的 Windows x64 完整版可以在独立进程内运行同一案例。使用仓库根目录和新的输出目录，PCB2 压缩包保留在本机。

```powershell
py scripts/benchmark_mkl_threads.py --exe "C:\PCB\PCB.exe" --out grid-runs
py scripts/benchmark_mkl_threads.py --exe "C:\PCB\PCB.exe" --board "C:\PCB\PCB2.zip" --out pcb2-runs
```

默认按 CPU 集、进程亲和性、作业限额和已有线程上限筛选 1、2、4、6 线程。第一轮单列，其后轮换顺序至少三轮。整板模式核对文件摘要、实际步序、轮次、两域后端和温升。将瞬态中位耗时距最快值 3% 以内的最少线程数列为建议，不自动改写用户配置。规则网格用例只供筛选。线程上限不能代表每次回代的实际核心占用率。

`pardiso_phases` 中 11 是结构分析，22 是数值分解，33 按自检、物理右端、参考回代及修正拆分。秒数计入 PyPardiso 包装层的索引转换。总耗时直接读墙钟，含有父子调用的计时不能叠加。
