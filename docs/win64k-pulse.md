# Windows x64 K 版实测与复现

## 器件与测点

在「器件与测点」点击一行或画布对象，顶部显示对象名称和中心 X、Y、宽、高，单位 mm。按 Enter 或「应用」一次写入四个值，可整体撤销。切换对象会清掉未应用的修改。已绑定焊盘的热源请从焊盘入口调整。P(T) 入口跟随当前热源，各器件的模型互相独立。测点采用双列布局，窄栏自动转为单列，层号可点选。

## 温变矩阵复用

桌面版选择「电热耦合」、脉冲、智能四叉树、L1 分层温变铜。当前优化针对单电网、固定换热、固定时间步的裸板，不能有额外器件功耗、动态边界或外壳。满足条件后才显示「温变矩阵复用（实验）」，默认关闭。

- GPU 选择「优先 NVIDIA GPU」并开启四叉树 GPU 和扩展到 70 万节点，再勾选复用。仍限制 10 万至 70 万行、600 万非零元、原主存和显存保护。显存采样不能捕捉所有瞬时峰值。
- CPU 选择「仅 CPU」，开启多核与初值复用、温变铜多核求解，再勾选复用。只复用装配结构。
- 复用范围限于一次主求解。每次迭代按当前温度更新热导，对称位置缓存只加速核对。更新失败回原装配。相同时间步、权重和激励时，cuDSS 可用上一次分解尝试至多两次误差修正。当前真实矩阵下的 L1 残差须小于 1e-12 W，按对角占优下界估计的单次温度增量误差须小于 1e-9 K。未通过即重分解，设备失败回 CPU。最后统一用原矩阵 FP64 复核残差、平衡和尺度化残差，各小于 1e-10。越限探测保持 CPU。
- 可选 [AMGX 2.5.0](amgx-build.md) 为独立实验，需外部运行库。K 完整版内置 cuDSS。AMGX 的相对收敛请求值不能替代外层真实残差检查。

## 同板对照

[测量记录](handoff/desktop/pulse-reuse-win64.json) 使用相同 BLDC Gerber 的重建输入。100×100 mm、四层各 35 µm、VIN 8 A、5 s、25 °C、换热 12/10/8 W/(m²·K)、无其他器件功耗。91,126 个叶元，637,882 个热节点，4,451,486 个矩阵非零元。测试平台 RTX 5060 Laptop。每个配置为独立进程单次测量，速度受机器负载影响。

| 源码路径 | 端到端时间 | 整卡空闲显存最大观测降幅 |
|---|---:|---:|
| 原 cuDSS | 193.92 s | 1281 MiB |
| 仅复用热矩阵结构 | 160.74 s | 1335 MiB |
| 另加 cuDSS 迭代修正 | 101.39 s | 1099 MiB |
| 再复用对称位置检查 | 96.95 s | 1121 MiB |
| AMGX 更新层级，复用结构和对称位置 | 100.52 s | 678 MiB |

最终 cuDSS 组合接受 109 个子步，229 次主求解中 21 次数值分解、208 次修正成功。与原 cuDSS 比，通电结束全场最大差 1.78e-13 K，压降差 7.86e-12 mV 以内，铜损差 4.97e-14 W 以内。板温峰值 25.88785 °C，最大压降 21.64321 mV，铜损 0.173146 W，热平衡残差 1.01e-14 W。该工况未越限。另用 109,662 节点事件板、101,580 节点双过孔板验证 CPU 越限探测与两种 GPU 后端。4 线程 CPU 两轮 261.64 s 与 202.75 s，编译并发负载影响计时，只用于数值复核。以上结果不证明 V24 整板网格收敛或 150 °C 载流上限。

## 完整版成品检查

本机单文件 EXE 为 935,508,971 字节，SHA-256 为 `4eab612fd8b43e1e087a11ee2004b00c72f74a1a1dc022a217333be5903d9409`。已核验 x64 清单、10 个 NVIDIA 归档条目、75 个 CAD 条目和两个原生多核 DLL。通过本机回环接口启动成品，验证界面资源、预览、MKL 小板、102,400 行 GPU 测试和 BLDC W 到 W_AD 的互感测试。另对成品发送上述复用工况，整次 API 往返 94.43 秒，主求解 229 次均命中 GPU，208 次修正被接受，热平衡残差 1.06e-14 W 以内。API 时间包含结果传输，不含应用启动，和上表源码计时分列。干净系统的安装兼容性仍需单独测试。

前端 182 项测试通过，Edge 检查包括多热源分别编辑、P(T) 切换、多焊盘锁定、测点双列与窄栏单列、画布联动、撤销和工程重载。22 次后端回归与自检通过。完整包复现示例使用环境变量中的受信任依赖路径，输出目录需未使用。

```powershell
& $py -B scripts/package-windows.py full --amgcl-root $env:PCB_THERMAL_AMGCL_ROOT --cuda-root $env:PCB_THERMAL_CUDA_ROOT --cad-root $env:PCB_THERMAL_CAD_ROOT --output "$out/full"
& $py -B scripts/smoke-exe.py "$out/full/BLDC_PCB_Thermal_v1.0.exe" --gpu available --bldc-si
```

## 复现

按 [交接清单](HANDOFF.md) 准备桌面 Python 和受信任的 12.9 运行库。先设好 PCB_THERMAL_CUDA_ROOT。以下命令按顺序执行，生成的 NPZ 与 JSON 必须保存在一起。

```powershell
$py = (Resolve-Path desktop/.venv/Scripts/python.exe).Path
$env:PYTHONUTF8 = '1'
$env:PCB_THERMAL_NATIVE_64BIT = '1'
$env:OPENBLAS_NUM_THREADS = $env:OMP_NUM_THREADS = $env:MKL_NUM_THREADS = '1'
$out = Join-Path $env:TEMP ('PCB-K-' + [guid]::NewGuid())
New-Item -ItemType Directory -Path $out | Out-Null
& $py -B solver/verify_factor_reuse.py
& $py -B solver/verify_pulse_pattern.py
& $py -B solver/verify_accel_parity.py --native --refine --mirror
& $py -B solver/verify_gpu_extended.py --native --stop-on-gpu-fallback --pattern --refine --mirror
& $py -B solver/benchmark_pulse_backends.py --route gpu --report "$out/base.json"
& $py -B solver/benchmark_pulse_backends.py --route gpu --pattern --refine --mirror --report "$out/reuse.json"
& $py -B solver/benchmark_pulse_backends.py --compare "$out/base.json" "$out/reuse.json" --report "$out/pair.json"
```

AMGX 对照需另设 PCB_THERMAL_AMGX_ROOT，使用 `--route amgx --pattern --mirror`。基准工具遇到主求解 GPU 回退会停止计时，防止把 CPU 时间计入 GPU 成绩。应用正常保留 CPU 回退。
