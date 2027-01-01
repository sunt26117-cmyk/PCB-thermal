# 桌面电热求解自动择快

新建工程默认使用自动择快。加载没有策略字段的旧工程时保留手动设置及原有后端选择，便于复现已有计算。可在求解策略中切换为手动设置，按需调整求解器。切换策略后请检查当前工况，必要时重新初算。

在桌面版「电热耦合 → 智能加密」选择「自动择快 · 保持精度」，即可运行单脉冲或稳态。初算检查为可选操作。原来的 GPU 扩展、大板多核、平滑器、初值复用和外壳求解开关集中在手动设置里。工程中的网格、限值、越限定位和时间步精度仍由用户控制。自动择快不会自行启用快速预估或[远端铜边合并](net-coarsen.md)。

初算与正式求解使用同一矩阵选型逻辑，正式求解会重新核对可用内存和实际硬件。在初算中可查看预计调用顺序，在计算后查看实际后端、线程和回退原因。旧配置里明确关闭的多核项和仅 CPU 限制仍然生效。

| 智能网格工况 | 选择依据 |
|---|---|
| 小矩阵或缺少原生加速 | 内存允许时使用直接法，资源或库失败时尝试 CPU 迭代 |
| 固定热矩阵、固定时间步、无外壳的脉冲 | 在普通 cuDSS 的 10 万至 50 万行、最多 600 万非零元范围内，按预计可复用的求解量排序，先试多核 CPU 或 GPU，失败时尝试另一条合格路径 |
| 固定外壳 | 核对附加节点及完整矩阵后，尝试多核 Schur 补 |
| 变系数外壳 | 在现有大板支持范围内尝试分块预条件 PCG |
| 四叉树脉冲前置稳态 | 直接法和 AMG 层次结构均超预算时，单独检查低内存 OpenMP Jacobi PCG。也适用于已选 AMGCL 在创建或复用时遇到内存压力的情况。需要新版原生库。 |
| 温变铜、自动时间步、稳态 | 保留实时热导更新或相应的时步控制，按原有条件选择 CPU 路径 |

候选耗尽后，符合条件的方程回到常规 CPU 迭代。切换发生在失败的线性方程上，保留原始矩阵与右端项。奇异系统、无效工况和用户取消仍会报错或停止。不会自动开启 AMGX、扩大 GPU 准入范围或提高内存预算。远端合并触发的原网格复核是独立机制，会重算完整工况。

前置稳态没有瞬态热容项，单独核对热导矩阵对称性、散热路径及正定性。求解后在原方程上复核残差和热平衡。内存恢复后在下一次线性求解边界重新检查 AMGCL。结果中的 `pre_steady_diagonal_calls` 和 `pre_steady_diagonal_threads` 分别记录通过校验的次数和内核实测线程，主瞬态另计。

## 本机对照

真板 Gerber 重建的 8 A、2 s、金属外壳工况启用远端合并，初算和正式求解都选择了 8 线程 Schur 补。共 790,569 个热节点，其中外壳 3 个。224 次原生求解，接受 97 个子步，峰温 63.080821 °C。单次自动求解 148.67 s，手动固定相同算法 150.17 s。两次原生末态温度数组逐元素相等。时间差含运行波动，不能归因于选择器。[自动运行记录](handoff/desktop/bldc-net-auto.json)及[网格对照](net-coarsen.md)分开记录两项效果。

以下为独立合成板，160 × 120 mm，四层 35 µm 铜、2 A、一个 0.025 W 热源，25.02 °C 作为测试越限阈值。原生多核 CPU 使用 8 线程，GPU 为 RTX 5060 Laptop。表内为每条路线三个独立进程的中位耗时，包含建网、求解、结果整理和必要的越限定位。详见[配对原始数据](handoff/desktop/auto-solver-pairs.json)。

| 热节点 | 加热 / s | 每阶段步数 | CPU / s | GPU / s |
|---:|---:|---:|---:|---:|
| 109,662 | 0.008 | 4 | 4.314 | 5.335 |
| 109,662 | 2 | 12 | 8.724 | 9.339 |
| 322,392 | 2 | 12 | 33.156 | 31.796 |

排序采用本机数据给出的初始经验值。固定步长的每个加热阶段至少 12 步，且非零元数乘以名义加热步数达到 2 亿，才把可用的 cuDSS 放在多核 CPU 前面。该估算只调整先后顺序，忽略冷却、额外输出帧和拒绝步。其他 CPU、GPU 和板型的最快组合可能不同。

[回退测试记录](handoff/desktop/auto-solver-recovery.json)包含同一台电脑的五次正式调用，故障由测试脚本主动注入。小板首先选中多核，模拟多核初始化失败后，显卡接受 28 次求解。两种加速都拒绝时由常规 CPU 完成。32.24 万节点的 2 s 工况首先选中显卡，接受 204 次求解。模拟 GPU 失败后，8 线程 CPU 接受 178 次原生求解。同一网格的各路径峰温、压降和铜损之差均小于 1e-8（分别以 °C、mV、W 计），首次越限时刻、层号和坐标一致，最大热平衡残差为 1.50×10⁻¹³ W。故障回归与其他测试有重叠，耗时不纳入以上串行对照表。

## 复测

在项目根目录运行前端测试与类型检查。

```powershell
npm run test:web
npm run build
python -B -X utf8 solver/verify_auto_solver.py
```

求解器测试需先准备项目使用的 Python 环境。在 Windows 上，以下命令覆盖外壳 GPU 回退及对角预条件路径。将 DLL 路径替换为本机可信的原生库位置。

```powershell
python -B -X utf8 solver/verify_gpu_enclosure_fallback.py
python -B -X utf8 solver/verify_gpu_enclosure_fallback.py --dll 'C:\path\to\amg_cpu.dll'
python -B -X utf8 solver/verify_enclosure_diagonal.py --dll 'C:\path\to\amg_cpu.dll'
```

按[智能网格试验](net-coarsen.md)设置桌面环境变量，并把 `PCB_THERMAL_CUDA_ROOT` 指向已核验的本机 CUDA 运行库根目录。在独立进程中运行以下命令。故障注入项仅拦截指定加速库，后续求解使用实际硬件。

```powershell
& $py -B scripts/compare_bldc_shell_modes.py --route smart --auto-fast --net-coarsen --sample-l4 --native-out auto.npz --out auto.json
& $py -B scripts/check_solver_routes.py --route auto
& $py -B scripts/check_solver_routes.py --route reject-native
& $py -B scripts/check_solver_routes.py --route reject-both
& $py -B scripts/check_solver_routes.py --route auto --cell 0.8 --heat 2
& $py -B scripts/check_solver_routes.py --route reject-gpu --cell 0.8 --heat 2
```

单独比较时将 `--route` 改为 `cpu` 或 `gpu`，保持相同的 `--cell` 和 `--heat`。默认值分别为 1.6 mm 和 0.008 s。
