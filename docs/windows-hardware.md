# Windows 桌面源码联测

以下是 K 版之前的诊断记录。后续大板同机配对与 EXE 验收见 [K 版实测与复现](win64k-pulse.md)。

## 复现

在仓库根目录用 Windows x64 版 Python 3.12 执行。先按 [交接清单](HANDOFF.md) 配好桌面虚拟环境。运行目录必须是新路径。脚本串行启动子进程，保留系统和求解器的线程、主存和显存限制。脚本不安装驱动、不编译 DLL、不打包。

```powershell
$py = (Resolve-Path .\desktop\.venv\Scripts\python.exe).Path
$out = Join-Path $env:TEMP ("PCB-hardware-" + [guid]::NewGuid())
& $py -B scripts/verify_windows_hardware.py --out $out --repeats 3 --smoke
if ($LASTEXITCODE) { throw "请检查 $out 下的 summary.json 和各项日志" }
```

默认执行 10 万节点 CPU 测试和两项回退测试。回退测试用模拟的驱动故障、设备不可见、显存不足及错误结果检查求解器，另有小板的 CPU 回退求解。`--smoke` 追加小板 CPU 脉冲分档。运行 [AMGCL](../desktop/amgcl/README.md) 和 [cuDSS](gpu-extended.md) 前，仅把对应的环境变量指向已核验的本地绝对路径。

```powershell
$env:PCB_THERMAL_AMGCL_ROOT = (Resolve-Path .\desktop\amgcl).Path
$env:PCB_THERMAL_CUDA_ROOT = (Resolve-Path 'D:\trusted\cuda12').Path
$out = Join-Path $env:TEMP ("PCB-native-" + [guid]::NewGuid())
& $py -B scripts/verify_windows_hardware.py --out $out --gpu-board --stop-on-gpu-fallback --pulse --repeats 3
if ($LASTEXITCODE) { throw "请检查 $out 下的 summary.json 和各项日志" }
```

将示例 CUDA 路径替换为安装 [GPU 依赖](../desktop/requirements-gpu.txt) 的目录。可独立选用以下参数。

| 参数 | 追加测试 |
|---|---|
| `--gpu` | 109,662 行原生 GPU 与 CPU 对照，检查真实越限和独立探测 |
| `--gpu-board` | 先执行 `--gpu`，通过后再执行 637,882 行重建板的 CPU 与 GPU 对照，两端均关闭 CPU 专用脉冲优化。每个算例各运行一对，BLAS 与 OpenMP 限为 1 线程 |
| `--stop-on-gpu-fallback` | 与任一 GPU 参数合用。主方程 GPU 求解被拒后，完成会话清理，记录 `reason` 和 `stopped_before_cpu_retry=true`，在 CPU 重算该方程前结束本项。正常的独立越限探测、另选的 CPU 基准和桌面应用回退均保留 |
| `--pulse` | 8 A、5 s 的重建板，要求工况分区实际启用。使用 CPU 优化路线，在每个允许的档位重复测量，耗时较长 |
| `--request PATH` | 单独回放归档的智能 CPU 单脉冲请求，使用文件中的负载及分区选项。与 `--smoke`、`--pulse` 互斥。GPU 对照仍使用仓库夹具 |

`summary.json` 汇总所选测试。数值通过的 CPU 回退仍标明实际后端。GPU 主求解发生回退时只记录回退信息并返回非零；已发生的 GPU 调用次数也不能证明后续主步继续使用 GPU。驱动或库缺失引起的启动错误见对应 `.err`。可单独执行 `& $py -B -m unittest scripts.test_windows_hardware` 核对结果分类。

`grid.json` 和 `pulse.json` 保存逐轮数据。脉冲的 `exclusive_wall_s` 按建网、热网络装配、预条件、求解、输出等阶段分解，嵌套阶段互斥。CPU 脉冲中的线性求解包含额外残差复算，耗时另计在 `residual_check_s`。GPU 的 `gpu_seconds` 已包含在总耗时中。原生 GPU 对照的 CPU 和 GPU 两次运行共用一个进程，`process_peak_rss_bytes` 表示截至该次结束的进程高水位。显存变化使用整卡 NVML 采样，可能含桌面和其他程序的变化。

## 10 万节点 CPU 实测

基于 `49ffa34` 的桌面源码，Windows 11 x64、Python 3.12.8、Core Ultra 7 255HX，20 个可用物理核。MKL 2025.3.1，PyAMG 5.4.1，AMGCL 从项目固定的 `99a44ca` 和当前桌面 C++ 源码在仓库外编译，400 行自检通过。此轮每档 3 次，后台有其他计算任务。

| 实际后端 | 线程档 | 中位耗时 s | 平均用核量中位数 | 最大峰值 RSS MiB | 对解析场最大差 K |
|---|---:|---:|---:|---:|---:|
| MKL-Pardiso | 1 | 0.3916 | 1.00 | 174.8 | 3.55e-14 |
| MKL-Pardiso | 2 | 0.3903 | 1.58 | 175.5 | 3.55e-14 |
| MKL-Pardiso | 4 | 0.3358 | 2.63 | 180.9 | 3.55e-14 |
| MKL-Pardiso | 8 | 0.3375 | 4.82 | 190.3 | 3.55e-14 |
| PyAMG-CG | 1 | 0.2617 | 0.90 | 144.0 | 2.97e-10 |
| PyAMG-CG | 2 | 0.2427 | 0.93 | 144.4 | 2.97e-10 |
| AMGCL | 4 | 0.0458 | 3.07 | 133.1 | 1.29e-10 |
| AMGCL | 8 | 0.0524 | 5.37 | 134.6 | 1.29e-10 |

24 次数值检查均通过，最大归一化残差 8.81e-12。1、2 线程迭代路线因线程限制回退到 PyAMG。MKL 的 4 线程相对 1 线程约 1.17 倍。AMGCL 的 8 线程相对 4 线程约 0.87 倍。两种原生后端的 8 线程耗时波动都超过推荐门槛，未给出自动推荐。桌面策略上限为 8 线程，16 线程记录为 `desktop_limit`，仍未验证。

## NVIDIA 实机对照

RTX 5060 Laptop GPU，驱动 595.79，CUDA Runtime 12.9.79、cuBLAS 12.9.1.4、cuDSS 0.7.1.6，库文件与本机安装记录的 SHA-256 一致。卡总显存 8,151 MiB，保留 3,072 MiB，动态增量上限 2,048 MiB。

109,662 行小板通过。CPU 与 GPU 的网格指纹一致，均接受 9 步。主求解 28 次使用 GPU，独立越限探测 16 次使用 CPU，未回退。峰温均为 25.03391251 °C，显示场最大差 1.86e-9 K，压降差 4.26e-13 mV，铜损差 1.70e-15 W。两端均在 4.66624855 ms 首次越过 25.02 °C，位置在第 1 层 (79.8, 59.8) mm。整卡空闲显存最低 5,812 MiB，较开始下降 332 MiB。单次 CPU 与 GPU 路线分别用时 10.55 s 和 8.00 s。

另在子进程启用即停选项复测，正常选卡仍完成上述 28 次主求解和 16 次探测。仅对一个子进程设置 `CUDA_VISIBLE_DEVICES=-1` 以隐藏设备，结果为 `fallback`，原因 `RuntimeError: cudaGetDeviceCount: 100`，验证子进程返回 2。此时 `cpu_calls` 已计入准备回退的方程，`stopped_before_cpu_retry=true` 表示该方程还未在 CPU 上重算。模拟运行中显存不足的测试也通过了会话释放和即停检查。

## 8 A、5 s 重建板

### 独立 GPU 实测

在同一台电脑、同一份重建请求和原有保护参数下，分别记录到一次主存回退和一次完整求解。见[两次 GPU 与分开计时的 CPU 记录](handoff/desktop/windows-gpu-637882.json)。此处为仓库 Gerber 加重建参数。使用 VIN 8 A、5 s、分层温变铜、工况网格，不含六颗器件各 1 W 的附加发热。

| 指标 | 本次完整 GPU 诊断 |
|---|---:|
| 叶元 / 热节点 / 非零元 | 91,126 / 637,882 / 4,451,486 |
| 端到端 / GPU 调用计时 | 198.614 s / 111.459 s |
| 接受子步 / GPU 主求解 / 数值重分解 | 109 / 229 / 228 |
| 主存工作集峰值 / 整卡可用显存最大降幅 | 1,445.6 MiB / 1,314 MiB |
| 峰温 / 越限 | 25.887846659 °C / 无 |
| 最大压降 / 铜损 | 21.643212898 mV / 0.173145703 W |
| 投影绝对误差 / 瞬态平衡残差 | 0 W / 5.80e-15 W |

总耗时包含装配、投影和数据整理。GPU 调用计时包含初始化、主机工作和残差复核。仅脉冲铜导热更新用时约 29.95 s，主步边界 8.06 s，电负载 7.97 s。与[历史重建结果](desktop-pulse-v24.md)按已发布小数位比较，峰温、压降和接受步数一致。先前 Windows CPU 单次用时 410.701 s，未保存配对温度场。不同轮次的后台负载及可用内存会变化，不能将单次差值作为稳定加速比。

另一次独立运行连续完成 84 次 GPU 主求解后触发 `quadtree_host_budget`。当轮采样的最低空闲显存为 4,966 MiB。主存保护与显存保护各自生效。此次原因记录早于详细快照，无法推算当时具体差额。诊断模式在会话释放后停止，生产求解仍会使用 CPU 接管。独立事件探测走 CPU 不影响健康主会话，主步拒绝后当前轮次不重新启动 GPU。

扩展模式原有主存估算包含进程 RSS、512 MiB 和每个非零元及节点 160 字节，预算受动态可用量的 80% 及桌面总上限约束。新增 `host_rejection` 保存拒绝该步时的估算、预算、RSS 与已接受 GPU 调用次数。显存按卡容量和启动时可用量动态计算，本卡保留 3,072 MiB，最大增量 2,048 MiB。未放宽保护。

完整运行中首次主求解前后工作集净增 611.6 MiB，后续各次的最大净增 4.9 MiB。这个差值不包含调用中途申请后释放的峰值，也未区分内存池缓存。需要测量不同设备的临时峰值和提交量之后，才能判断按阶段估算能否可靠减少误回退。

已设置可信 `PCB_THERMAL_CUDA_ROOT` 后，可用以下命令做独立诊断。成功返回 `diagnostic_only`，拒绝时退出码为 2。省去 CPU 参考的结果不会标为配对通过。

```powershell
$env:OMP_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
$env:OPENBLAS_NUM_THREADS = '1'
& $py -B solver/verify_gpu_extended.py --native --board --gpu-only
```

### 早期配对尝试与限制

本轮 `--native --board` **未完成**。CPU 参考解一次用时 410.701 s，进程 CPU 时间 393.063 s。随后在请求 GPU 的主步中，读取本次验证进程的调用栈，观察到步起点为 0.02283105 s、步长为 0.00163079 s，`gpu_requested=True`、`use_gpu=True`。GPU 试解返回 `None`，`PicardStepper.advance → _step → _solve → _cpu_solve` 进入 CPU 迭代。该栈没有 `probe_step`，可与预期的独立 CPU 探测区分。

确认回退后停止了重复求解，停止前进程峰值 RSS 1,543.6 MiB。旧验证流程在整段结束后才输出回退原因，因此缺少本轮的精确原因。没有据此判定是主存或显存不足，也没有 GPU 端到端时长、温差或加速比结论。后续可用上述即停选项保留当时的拒绝原因。

使用 [仓库重建工况](desktop-pulse-v24.md)。原始约 65.6 万节点的 8 A 请求尚未取得，不能用现有 10 A 重建请求代替。大板 CPU 分档多轮中位数尚未测量。硬件对照用于检查相同离散模型的计算一致性，V24 模型精度和 150 °C 载流验收另行判定。
