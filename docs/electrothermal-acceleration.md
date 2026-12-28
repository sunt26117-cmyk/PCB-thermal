# 电热瞬态加速：正式接入与验证

## CPU 越限探测缓存

固定规则、非自适应电热脉冲中，主时间步和越限探测各自保留独立因子缓存。探测先按 `(dt, weight)` 查找已完成分解；使用前确认因子尺度一致、形状一致、稀疏矩阵逐项相等，残差检查与原有迭代/回退逻辑不变。探测槽仍受主存预算约束；探测失败不会替换主步因子，退出时释放。设置 `PCB_THERMAL_DISABLE_PROBE_CACHE=1` 可关闭该优化。

## NVIDIA cuDSS 可选后端

- 仅 Windows 原生 x64、单块 NVIDIA GPU、CUDA 12.9 运行时 + cuDSS 0.7.1 + cublas 12.9。
- 仅用于电热脉冲的固定规则热矩阵，FP64；当前门槛为节点数 100,000–500,000 且非零元不超过 6,000,000。自适应网格、带边界扩展矩阵、动态热边界和规模不在已验证范围内的矩阵使用 CPU。
- 软保护目标：GPU 观测增量不超过约 2 GiB，保留约 3 GiB 空闲显存；初始化前、分配/分析/分解前后及求解同步后检查，NVML 每 150 ms 采样。它是保守的软保护，不是硬件级硬上限。
- `auto`：有可用 GPU 时尝试 GPU，否则静默回退 CPU；`gpu`：优先 GPU，失败回退 CPU；`cpu`：不使用 GPU。回退原因记录在 `performance.trials[*].acceleration`，并在界面显示。环境变量 `PCB_THERMAL_DISABLE_GPU=1` 可强制仅 CPU。
- 需在可信绝对目录设置 `PCB_THERMAL_CUDA_ROOT`；冻结版从 `_MEIPASS/nvidia/...` 加载。不搜索当前目录或不可信 PATH。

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
