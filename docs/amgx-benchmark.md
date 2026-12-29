# Windows 同卡 cuDSS 与 AMGX 重复对照

用桌面 x64 Python，在同一台 Windows 机器上串行测量 [BLDC 8 A、5 s 重建工况](win64k-pulse.md)。准备可信的 [CUDA/cuDSS 12.9 运行库](../desktop/requirements-gpu.txt)和 [AMGX 2.5.0 运行库](amgx-build.md)后，在仓库根目录执行。CUDA 序号按当前 `CUDA_VISIBLE_DEVICES` 的可见设备顺序填写。输出目录须尚未创建。

```powershell
$py = (Resolve-Path .\desktop\.venv\Scripts\python.exe).Path
$out = Join-Path $env:TEMP ('PCB-AMGX-' + [guid]::NewGuid())
& $py -B scripts/verify_windows_amgx.py --out "$out" --device 0 --repeats 3 `
  --cuda-root "$env:PCB_THERMAL_CUDA_ROOT" --amgx-root "$env:PCB_THERMAL_AMGX_ROOT"
if ($LASTEXITCODE -ne 0) { Get-Content "$out/summary.json" }
```

脚本先运行 AMGX 原生 1,024 行 FP64 自检，再分别对 cuDSS 和 AMGX 运行 109,662 节点越限板与 CPU 参考对照。三项自检和后续整板测量必须绑定同一 CUDA 序号和物理 PCI 地址。整板默认各跑三次，每次为独立进程和完整求解，每轮轮换顺序。两个后端均开启热矩阵结构与对称位置复用，cuDSS 另开启迭代修正，AMGX 使用 `resetup`。可加 `--with-rebuild` 逐轮加入 AMGX 重建对照，或用 `--timeout-s` 调整单个进程的超时，默认 1,200 秒。

整板验收要求同一物理输入、源码与网格指纹、637,882 个热节点、4,451,486 个非零元及 109 个接受子步。逐轮比较通电结束原生热网格温度场、显示温度场、越限状态、每步压降和铜损、峰温及功率平衡。整板工况应无越限，小板自检验证越限定位和 CPU 探测。每次主求解须命中所选 GPU 后端并通过原矩阵 FP64 残差复核，三项残差限值均为 `1e-10`。报告记录原有主存预算检查和同卡 NVML 显存保护数据。首个 cuDSS 结果作为跨轮参考，每一轮也直接比较本轮的两种后端。

查看 `summary.json` 中的每轮结果、各路线端到端中位数、峰值 RSS 和提交内存、同卡空闲显存的最大观测降幅及对应预算。求解的 `wall_s` 从板输入处理到结果打包，`process_wall_s` 还包含进程启动和归档写入。NVML 观测涵盖整卡，外部进程和采样间隔会影响读数。比较条件或子进程失败时，脚本以非零退出，保留原始错误、各轮 JSON、NPZ 和日志，完整的中位数只在全部通过后写出。

Linux 上可以运行 `python -B scripts/test_verify_windows_amgx.py`、`python -B solver/verify_amgx_backend.py` 和 `python -B solver/verify_benchmark_pulse_backends.py`，复核报告、缺库、非收敛、预算拒绝和同一步 CPU 回退。Windows 原生速度、显存和重复验收需要在配有相应驱动和显卡的 Windows 主机运行上面的命令。
