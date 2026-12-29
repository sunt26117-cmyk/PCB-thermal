# 电热瞬态加速：正式接入与验证

## CPU 越限探测缓存

固定规则、非自适应电热脉冲中，主时间步和越限探测各自保留独立因子缓存。探测先按 `(dt, weight)` 查找已完成分解；使用前确认因子尺度一致、形状一致、稀疏矩阵逐项相等，残差检查与原有迭代/回退逻辑不变。探测槽仍受主存预算约束；探测失败不会替换主步因子，退出时释放。设置 `PCB_THERMAL_DISABLE_PROBE_CACHE=1` 可关闭该优化。

## Windows 多核策略

启动器在导入数值库前检查当前进程可用的物理核心和逻辑处理器。将现有线程上限、亲和性和 8 线程上限取小值。探测不完整时保守使用 1 线程。1–3 个可用线程走常规 CPU 求解，4–7 个可用线程可选 4 线程 AMGCL，8 个及以上可选 8 线程。原生栅格核用 1、2、4、8 档，并继续检查内存。操作系统仍决定具体如何调度线程。

仅在用户启用对应选项且矩阵适用时使用原生核。固定热矩阵的四叉树 GPU 请求可以在设备、驱动、显存、数值及规模检查未通过时尝试多核回退。温变铜回退到常规 CPU。主步成功使用 GPU 时不创建额外的回退层次。超出 AMGCL 的 100,000–700,000 行或 6,000,000 非零元范围时继续采用常规 CPU 方案。实际使用情况见每次求解的 native_amg、acceleration 和界面实际后端。

离线测试可运行 solver/verify_cpu_policy.py、solver/verify_gpu_devices.py、solver/verify_gpu_size_fallback.py 及 desktop/verify_runtime.py。真实设备请使用 desktop/check_hardware.bat。按线程档位对比可用 [多核基准](windows-cpu-benchmark.md)。下方旧版本的性能数据只描述对应测试机。

## NVIDIA cuDSS 可选后端

- 支持 Windows 原生 x64、NVIDIA GPU、CUDA 12.9 运行时、cuDSS 0.7.1 和 cuBLAS 12.9。Windows 源码启动和自检见 [Windows 桌面说明](../desktop/README_WINDOWS_EXE.txt)。
- 固定规则热矩阵和显式启用 GPU 的固定四叉树迭代脉冲均保留 FP64、100,000–500,000 行、至多 6,000,000 非零元的门槛。四叉树事件探测使用独立 CPU 因子。
- 在智能电热单脉冲下单独勾选 [四叉树 GPU 扩展](gpu-extended.md) 可尝试 100,000–700,000 行、最多 6,000,000 非零元，支持固定铜和 L1 分层温变铜。额外边界行、动态换热边界、L2 局部温变铜或超范围矩阵使用 CPU。
- 在 CUDA 可见设备中按安全预算、空闲量、总容量依次比较，同分优先较低逻辑序号。每次只用一张卡。可用 PCB_THERMAL_GPU_DEVICE 指定可见序号。CUDA 与 NVML 通过 PCI 地址匹配，多卡遥测跟随求解卡。PCI 身份不明确、无法查询 MIG 状态、活动 MIG、驱动或显存检查失败会拒绝该设备。显式选卡失败回退 CPU。
- NVML 每 150 ms 采样，并在内存分配、分析、分解和同步时复查。以整 MiB 计算，显存增量预算取 2,048 MiB、容量的 3/8 及空闲量减预留三者最小值。预留为向上取整的容量 GiB 数乘 384 MiB，限制在 1,536–3,072 MiB。预检需至少 1,200 MiB 加 128 MiB 余量。4、6、8 GiB 卡分别至少需空闲 2,864、3,632、4,400 MiB 才可能进入下一步。大卡仍保留 3 GiB。并发程序可改变可用量，运行时可能触发软保护。
- 整卡采样和 CUDA 调用依赖驱动。监控线程阻塞时，桌面关闭最多等待该线程 2 秒。求解进程内的驱动调用如长期无响应，可取消任务回收进程。
- `auto`：有可用 GPU 时尝试 GPU，否则静默回退 CPU；`gpu`：优先 GPU，失败回退 CPU；`cpu`：不使用 GPU。回退原因记录在 `performance.trials[*].acceleration`，并在界面显示。环境变量 `PCB_THERMAL_DISABLE_GPU=1` 可强制仅 CPU。
- 外置运行库需将 `PCB_THERMAL_CUDA_ROOT` 设为可信本地绝对目录。未设置时，冻结版从 `_MEIPASS/nvidia/...` 加载。不会搜索当前目录或不可信 PATH。

## 正式源码实测（2026-12-28）

真实 BLDC 四层板，25 A，5 s 脉冲，12 个设置步，实际 109 个接受子步、218 次瞬态迭代、64 次越限探测，整板精算 0.625 mm（179,200 热节点，22 帧云图）：

| 后端 | 全程耗时 | 瞬态核心求解 | 探测/主槽统计 |
|---|---:|---:|---|
| CPU（越限探测缓存开启） | 73.58 s | 54.34 s | 探测复用 55 次，新分解 9 次 |
| 自动 GPU（cuDSS + 探测缓存） | 47.00 s | 30.42 s | 主槽 10 次分解/208 次复用；探测槽 9 次分解/119 次复用 |

全程耗时约改善 1.57 倍，核心瞬态求解约 1.79 倍；与前一轮实验的 2 倍不能直接相乘，因为本轮 CPU 基线也已接入越限探测缓存。输出对照：最高板温、压降、铜损、首次越限时刻（3.292221 s，第 2 层 (28.4375, 87.1875) mm）、109 个子步、22 帧云图与 2,252,800 个温度数据最大差 `9.54e-7 K`；GPU 主槽最大原始 L1 残差 `4.78e-15 W`、探测槽 `3.89e-15 W`。采样 GPU 空闲显存从 5,469 MiB 降至最低 4,793 MiB，观测增量 676 MiB，未触发显存回退。该结果只覆盖此工况，不代表所有板型或 0.5 mm 整板的加速比。

## 构建可选的 GPU 版 EXE（本轮未执行）

CPU 版仍可直接按原 spec 构建。GPU 版构建前，将上面的 `desktop/requirements-gpu.txt` 安装到可信前缀（或使用已有 `D:\Codex\pcb-gpu-lab-1228\lib`），再设置：

```powershell
$env:PCB_THERMAL_CUDA_ROOT = 'D:\Codex\pcb-gpu-lab-1228\lib'
$env:PCB_THERMAL_BUNDLE_CUDSS = '1'
cd D:\Codex\PCB-Thermal\desktop
& 'D:\Codex\PCB-Thermal\desktop\.venv\Scripts\python.exe' -m PyInstaller `
  --clean --noconfirm --distpath dist-gpu --workpath build-gpu BLDC_PCB_Thermal.spec
```

cuDSS/cuBLAS 运行时会使单文件 EXE 体积明显增加。重复分发前请核对 NVIDIA cuDSS/cuBLAS/CUDA 的许可条款；现有 cuDSS wheel 只带许可引用元数据，未附许可正文。本轮不构建 EXE，由下一位完成构建与界面冒烟验证。
