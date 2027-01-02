# P3 independent-layer thermal prototype (offline; not production dispatch)

## Scope and acceptance status

This branch is a generic experiment for a **bare, constant-property multilayer PCB** with prescribed heat sources, physical round plated barrels and plated slots. Each plane owns a straight P1/Q1 integration mesh. Cross-layer couplings are integrated over physical polygon overlaps. No shared supermesh temperature DOFs are created. This does not implement dynamic contacts, enclosure, radiation, nonlinear electrothermal feedback, signal coupling, package paths, or analytic curved elements. Do not enable it in production until those models and the independent spatial/temporal convergence gates are implemented. Do not merge based on a peak-temperature comparison alone.

- `nonmatching_heat.py`: conservative overlap of adjacent meshes, positive degree-five quadrature, with optional exact analytical coincident-cell blocks and a positive degree-two rule for P1/P1. Coverage and row-conservation audits remain active.
- `nonmatching_barrels.py`: shared physical angular axis, independent rim traces, antipad skip, active/passive barrel storage.
- `nonmatching_slots.py`: common slot perimeter axis, exact liner cross-section, independently matched intervals with positive axial integration and local ring stiffness.
- `nonmatching_repair.py`: exact CAD-lattice collinearity repair. Preserve all real positive-area material cells; split any physical long-edge face at retained middle vertices. No area tolerance deletion.
- `nonmatching_direct.py`: direct physical sheet, overlap, face/side film, power, storage and liner assembly. Optional per-layer protected control-map Galerkin contraction. Strict per-layer reference arc reduction preserves copper area and existing clearance checks; no cross-layer contour fitting.
- `nonmatching_block.py`: block-diagonal preconditioned CG; standard checked local factorization, original full linear-system residual and power balance.

## Independent oracles

Run the existing solver virtualenv (Windows example; adapt environment to your checkout):
```
python -B solver/verify_nonmatching_heat.py
python -B solver/verify_nonmatching_barrels.py
python -B solver/verify_nonmatching_slots.py
python -B solver/verify_nonmatching_repair.py
python -B solver/verify_nonmatching_direct.py
python -B solver/verify_nonmatching_fast_match.py
python -B solver/verify_nonmatching_block.py
```
Test results: constant/affine patch, exact single-gap and multilayer 2/4/6/8/12 cases, heat-capacity conservation, antipads, unequal via/slot mesh traces, exact positive overlap and duplicate-cell rejection passed. The real board output is software simulation, not a measured board temperature.

## Repository BLDC artwork, bare PCB fixed-property 0.25 W, 25 C

| Variant | Temperature controls | NNZ | Build / solve | Peak C | Status |
| --- | ---: | ---: | ---: | ---: | --- |
| Existing shared grid | 192312 | 2341534 | 13.95 s / about 2 s including result handling | 34.34594 | Accepted existing baseline |
| Raw P3 1.2 mm | 269036 | 6638826 | 79.54 s / refused | none | Direct memory and CG refusal |
| P3 certified hole rims | 211972 | 4782978 | 54.38 s / 11.06 s | 34.31122 | Block CG accepted |
| P3 + protected layer controls | 208236 | 4726988 | 53.39 s / 10.76 s | 34.31122 | Accepted |
| P3 adaptive overly coarse | 174753 | 4360803 | 57.42 s / 8.29 s | 32.10989 | REJECTED spatial accuracy |
| P3 adaptive with 15 mm halo | 175269 | 4357331 | 56.87 s / 8.13 s | 31.99465 | REJECTED spatial accuracy |
| P3 strict arcs + controls + exact integration | 173659 | 3801699 | 38.78 s / 8.89 s | 34.31114 | Accepted numerical solve; still slower than production |

The last variant has 256156 triangles versus 541600 shared, and 109662 angles below 5 degrees versus 151048 shared, counted over all four integration layers. Its 159018 common chord-domain samples differ from preceding P3 local-control result by max 0.03920 C, p95 0.000025 C. This is **not** a fine-grid convergence certificate: the earlier P3 versus production chord-domain cross-check had max local difference 1.42 C. No peak comparison establishes full-field spatial accuracy.

Both prior full P3 projection bridge attempts were rejected (memory/conditioning) and are retained only as research tests. The strict P3 result is still slower than the existing optimized shared grid; no dispatch or merge is approved by this test. Repeated-power, time-domain, temperature-dependent, GPU, enclosure, and second real board performance remain unverified.

## Reproduce the accepted strict variant (output path must be new)

```
python -B solver/verify_nonmatching_real.py --pitch 1.2 --compact-rims --controls --strict-arcs --fast-match --block-cg --out BLDC_p3_strict.png
python solver/plot_nonmatching_direct.py BLDC_p3_strict.npz BLDC_p3_strict.png
python -B solver/verify_nonmatching_real.py --pitch 1.2 --compact-rims --block-cg --out BLDC_p3_rims.png
python -B solver/verify_nonmatching_fast_match.py --real BLDC_p3_rims.npz --degree2
python -B solver/verify_nonmatching_profile.py --out BLDC_p3_profile.png
```

The fast matching benchmark expects the **unmodified rim-only** actual board NPZ, not the strict-arc variant (its copper geometries differ); supply a run without `--strict-arcs` to compare exactly matching material coefficients. Baseline and direct configurations use different geometry processing and control bases. Keep the exact physical comparison between direct variants separate from the comparison with current production.

Latest exact matching + degree-two three adjacent-pair benchmark on rim-only board: 46.19 s -> 41.97 s, max absolute matrix entry difference < 7e-17 W/K. This is same-mesh assembly A/B, not an overall cold build speedup.


## Profiling and P3.5

An instrumented repeat of the strict configuration measured assembly 40.61 s, of which adjacent overlap matrices took 30.71 s; mesh generation 6.55 s, copper classification 0.77 s, per-layer control reduction 0.66 s, via assembly 0.66 s. Quadrature and basis evaluation together took 1.62 s (nested in overlap). Round-arc preprocessing took 2.21 s outside assembly. Solve 9.44 s. Sampled process peak RSS 379.4 MiB, not whole-system usage or a guaranteed resource bound.

The exact same model with 2 bounded overlap workers: build 29.75 s, solve 9.38 s. Full temperature vectors bitwise identical vs serial. With a shared 121-node coarse algebraic correction (10 mm mode spacing), the same fine matrix solved in 95 iterations vs 201, 4.91 s vs 9.38 s, maximum reconstructed temperature difference 3.23e-10 K, residual 8.09e-11. Build 30.54 s; total build + solve 35.46 s. Still not a production-speed win; no merge.

```
python -B solver/verify_nonmatching_real.py --pitch 1.2 --compact-rims --controls --strict-arcs --fast-match --block-cg --overlap-workers 2 --coarse-mm 10 --out BLDC_p3_twolevel.png
```

Threading is bounded by actual layer pairs and the desktop memory budget. The two-level operator is solely a preconditioner, not a geometry coarsening. Local factors must be fixed checked direct routes; no iterative fallback as a variable block preconditioner.

## Second real board holdout (local only)

The 4-layer second physical artwork has 480 active round plated holes and 3 plated slots. Six prescribed 0.25 W heat sources, total 1.5 W, ambient 25 C. At nominal 0.8 mm using strict arcs, protected layer controls, exact quadrature, two overlap workers and 10 mm coarse preconditioner: 274215 controls, 5867525 nonzeros, 132 iterations, residual 1.85e-10, heat balance 2.84e-9 W, peak 87.54659 C, build 57.68 s, solve 10.59 s. The historical shared fixed-property comparison peak is 86.32733 C with 334428 controls. New peak difference 1.22 K; independent spatial convergence is still required. No raw Gerber or generated local temperature arrays are in the repository.

Reproduction uses the same generic direct algorithm with `--board <authorized locally available PCB2 Gerber archive>` (the fixture payload helper is board-specific, not the solver).

## P3.7 bounded spatial parallelism and layer mesh scheduling

Same real BLDC L1/L2 operator: 1/2/4/8 spatial threads 9.82/5.52/3.18/2.22 s, 1542063 nonzeros, bitwise matrix parity. Each worker is explicitly bounded to pair_batch candidate overlaps; query and sparse reduction ordering are deterministic. Standalone parallel modes are exclusive (no nested worker pools). Four layer meshes may be concurrently generated with conservative memory admission; actual admitted worker count is reported.

BLDC using 4 mesh workers + 8 spatial workers + coarse correction: 11.75 s assembly + 5.28 s solve = 17.03 s excluding Gerber preprocessing, with exact mesh and temperature equality to the earlier P3 physical model. Second board: 21.27 s assembly + 10.72 s solve = 31.99 s, bitwise mesh and temperature parity to the earlier 68.27 s run. These timings were measured before tightening the bounded candidate producer; that tightened version was revalidated on the 0.6/0.4 mm second-board runs. Do not assume a cold end-to-end speedup over production from the assembly + solve timings alone.

Second board fixed 1.5 W, nominal pitches 0.8/0.6/0.4 mm: controls 274215/302333/378910, peak 87.54659/87.97312/88.32016 C, all numerical residual checks passed. For 0.4 mm, explicitly lock geometry preprocessing to 0.8 mm. The 0.6 mm preprocessing audit was identical to the 0.8 mm one. Peak still changes with spatial resolution; not a final accuracy acceptance. An observed int32 overflow in the parallel mesh budget at fine pitch was caught, the own process stopped, and integer conversion fixed before retry. Correctly admitted 3 mesh workers at 0.4 mm.

Production cache reuse must be extended rather than duplicated: see `mixed_backend.py` Backend.factor(reuse=...), begin_steady_cache/take_steady_cache and `mixed_board.py` revalidation on power-only changes. Cache correctness must include material/geometry/source footprint/terminal/board conditions and time step; no unsafe old-number reuse across changed matrices.

## P3.8 独立层固定系数会话复用

基线为 `befb87f`。仅在离线裸板 P3 入口使用，生产求解分派、GPU 策略和默认选项均未改变。通过 `verify_nonmatching_real.prepare_fixture` 取得与原 P3 一致的已预处理几何。示例在仓库公开四层 BLDC 上连续计算两个后向欧拉时间步。

```python
from adaptive.nonmatching_session import IndependentSession
from verify_nonmatching_real import prepare_fixture

args, data, _, backend, _, _ = prepare_fixture(
    1.2, compact=True, controls=True, arcs=True, fast_match=True,
    spatial_workers=8, mesh_workers=4)
backend.close()
with IndependentSession(coarse_mm=10.) as session:
    first = session.solve(**args, dt=.1, probes=data.get('probes', ()))
    second = session.solve(**args, dt=.1, previous=first, probes=data.get('probes', ()))
    print(second.stats, second.field.max() + data['ambient'])
```

- 每个会话限创建线程使用，最多一个活动装配和一套当前步长的因子。离开上下文即释放。没有磁盘缓存、跨请求全局缓存或隐式温度热启动。生产 `begin_steady_cache/take_steady_cache` 仅转交单个稳态 SuperLU。P3 直接持有同一个 `Backend` 下的各层因子，避免把多层 Pardiso 句柄存入该单因子槽。
- 输入快照包括板材、厚度、各层铜、换热边界、槽孔、过孔、热源与测点几何、网格计划和预处理参数。对数组按类型、形状和内容检查，对几何按 WKB 检查。调用方须完整传递已生成的几何和测点。测点仅用于失效判断。固定均匀计划中，正功率改幅值重新组合稀疏单位功率映射。正负载与零负载间切换触发重建。带分级计划时功率幅值变化也重建。温变模型、封装和外壳不在该接口内。
- 跨层交叠积分作为物理 K 的一部分复用，不重复保存交叠矩阵。步长相同复用 K + diag(C/dt)、层分解与粗层 Cholesky。步长变化时复用几何、K、C 和粗空间 P，重建带热容的矩阵与粗层分解。各层重新走 `Backend.factor(reuse=...)`，仅 CSR 图和数值都相同才能复用数值因子。同图改数值允许 Pardiso 复用符号分析。
- 时间以秒计，温度为相对固定环境的温升。未指定 previous 时从零温升开始。显式传入的先前结果必须具有同一几何与物理快照。改变保护区后拒绝直接沿用旧温度，未实现跨网格保守转移。全局 FP64 真相对残差及功率不平衡绝对值均须不超过 1e-7，瞬态计入 C 加权储热率。每层必须使用经过检查的直接法。拒绝、预算不足或中断均清理活动因子。
- 验证了合成双层一维热阻热容解析解、三个重叠及跨层热源、修改材料/板厚/铜厚/边界/测点/槽孔/过孔、零功率变非零、强制 SuperLU、禁止不合格迭代回退、模拟错误解和异常清理。尚未验证生产 GUI、非线性电热、实物精度和第二块非公开板的会话提速。

### 复现

Windows x64 环境设 `OPENBLAS_NUM_THREADS=1`、`MKL_NUM_THREADS=8`、`OMP_NUM_THREADS=8`、`MKL_DYNAMIC=FALSE`。使用启用 Pardiso 的桌面虚拟环境。原始比较文件可使用上文命令在基线生成，附加 `--mesh-workers 4 --spatial-workers 8` 并去掉 `--overlap-workers 2`。省略 --original 仍进行独立重装配和逐点对照。

```
python -B solver/verify_nonmatching_reuse.py
python -B solver/verify_nonmatching_reuse_real.py --original original.npz
python -B solver/verify_nonmatching_reuse_real.py --multi
```

### Windows 实测记录

单次壁钟时间，包含本次装配和求解，排除首次解析和几何预处理 5.220 s。BLDC 单热源 173659 个控制量，3801699 个非零元，4 个建网线程、8 个空间线程、121 个粗层自由度。各行使用双层预条件 CG，四层局部实际均为 Pardiso。旧 P3 同机首次装配 11.980 s、求解 5.373 s，峰温 34.311142°C。新会话首次场与该旧版 npz 最大差 1.19e-11 K。

| 工况 | 耗时 s | 进程累计峰值 MiB | 重用跨层块 / 数值分解 / 仅符号 | CG 次数 | 真相对残差 | 守恒差 W | 对照最大温差 K |
|---|---:|---:|---:|---:|---:|---:|---:|
| 冷启动 0.25 W | 17.179 | 437.84 | 0/0/0 | 95 | 8.05e-11 | 8.86e-12 | 1.19e-11 |
| 重复 0.25 W | 4.158 | 437.84 | 3/4/0 | 95 | 8.05e-11 | 8.86e-12 | 1.19e-11 |
| 改为 0.5 W | 4.143 | 437.84 | 3/4/0 | 95 | 8.05e-11 | 1.77e-11 | 2.37e-11 |
| 从环境开始，0.1 s，0.25 W | 1.848 | 455.01 | 3/0/4 | 35 | 7.86e-11 | 8.18e-12 | 3.72e-14 |
| 续算 0.1 s，0.5 W | 1.513 | 455.01 | 3/4/0 | 35 | 8.57e-11 | 5.36e-12 | 1.52e-13 |
| 改步长 0.25 s，0.5 W | 2.313 | 465.34 | 3/0/4 | 44 | 9.30e-11 | 4.46e-11 | 4.87e-13 |

对照将物理系统重新装配一次（11.953 s），每次单独构造离散方程并新建四个局部分解及粗层分解。六次对照求解依次耗时 5.386、5.243、5.430、2.909、2.879、3.335 s。全部完成后进程峰值 470.30 MiB。比较控制量与全层重构温升。仅第 2、3、5 行复用粗层分解。单热源的重复稳态耗时比同会话首次下降约 76%，主要节省的是装配时间。

双热源分别置于同一投影的顶面、底面。0.25/0.125 W 首次 17.548 s。切换到 0.125/0.375 W 后 4.096 s，两个功率映射、三个跨层块、四个数值因子和粗层分解全部复用。相同新工况独立重建 17.072 s，逐点最大差 1.92e-11 K，暖算残差 9.16e-11，热量差 1.25e-11 W。双源对照进程峰值 452.53 MiB。

双层解析稳态及后向欧拉与 SuperLU 预条件路径最大差 2.71e-11 K 以内，三热源与稀疏直接解对照最大差 4.02e-11 K 以内。原始一次性入口用两个层对线程复核，实际采用 Pardiso，装配 30.73 s、求解 5.47 s，四层网格和温度均与原八空间线程基准逐项一致。

## 桌面 P3 实验入口

前文的离线限制描述各阶段原型。现在桌面版可导入多层 Gerber，在「器件与测点」设置矩形热源和测点，然后在「工况与求解」选择同时发热、局部聚焦 0、热分析网格「P3 · 独立分层（实验）」。默认求解路径不变。使用固定材料、固定表面换热系数和环境温度。支持裸板、下述集中壳体和固定 Cauer 封装。不能同时启用 STEP 装配、多焊盘封装或降阶。可选的温变功耗、恒流铜损、铜箔热导率和辐射见 [P3 非线性电热](p3-electrothermal.md)。若开启仅铜注热，实际铜覆盖必须超过 1%。

可选稳态、冷却为 0 的恒功率脉冲或多段功耗，瞬态从环境温度起算，按每段步数分为 4 至 60 个后向欧拉步，每步一帧。首个稳态对照帧不参与瞬态积分。桌面端可保留最近一次通过校验的固定热路，按工程和实际输入重新核对。关闭跨次复用后会话在本次结束时释放。采用 CPU 双层预条件共轭梯度和各层直接分解。预算超限或校验失败会停止该次计算。

目标间距同时用于孔壁及铜圆弧几何简化。每层独立建网，重叠积分耦合。公共云图网格仅用于显示，孔内投影到孔壁，云图取点和热点搜索受显示分辨率影响。板温峰值取自求解节点，矩形测点按 13×13 固定物理点中落在板材内的点求均温。结果复核报告包含各层顶点数、实际分解后端、残差和能量误差。

运行 `python solver/verify_independent_board.py --bldc` 比较公开 BLDC 同几何、同坐标的离线参考。运行 `python scripts/smoke-p3-ui.py 新证据目录 [EXE路径]` 检查正常桌面请求链。两组测试采用不同热源位置，不应互相比较峰值。

### 固定线性 MOS 封装

1. 从 Gerber 导入多层板。在「器件与测点」添加热源，指定顶层或底层和功耗，调整矩形使其只覆盖目标铜焊盘。开启「热源仅注入铜焊盘」。框内同层所有有效铜按面积参与，程序无法识别其中哪些铜岛确实焊到器件。请避开无关铜区。
2. 通过热源旁的封装按钮选择 Cauer，逐级输入热阻 K/W 和热容 J/K，保存。典型 MOS 预设用于演示。需要器件结至该焊盘的完整单路径参数，不能把单个 RθJC、RθJB 或结至环境热阻直接充作完整 RC 热路。焊料热阻如已包含，切勿重复计入。Foster 数据须先经过已有转换工具，并自行确认拟合的冷端条件与焊盘一致。此入口不接收原始 Foster、并联多路径或额外散热支路。
3. 添加板面测点并选择 P3。结温 Tj、板面最高温和测点温度分别显示。P3 仅计算绑定器件的结温。稳态和恒功率瞬态的判定采用相应工况内板温峰值与已有结温峰值的较大者。无封装器件没有独立结温。

每路沿用生产 `thermal_ports.extend` 定义。第一个热容在结节点，功率仅注入此处。第 i 个电容类比的热容 Cᵢ 位于热阻 Rᵢ 上游，热阻连接下一级，最后一级接入铜面。内部级是热网络状态，不解释为可测壳温。以铜面交叠面积积分形函数并投影到各层控制点，归一化为权重 wⱼ，末级并联热导为 wⱼ/R末。因而总热导为 1/R末，每条支路按温差双向传热。未绑定的同板热源直接入铜。零功率器件仍有热容和双向热连接。

封装增加一个独立代数块，不增加绘图铜层。后向欧拉方程为 (K+C/Δt)θₙ = q + Cθₙ₋₁/Δt，θ 为相对环境温升，C 包括板和封装。每步复核完整矩阵残差及储热、散热和输入能量。额外的封装小块正常采用 SuperLU，大板可同时采用 Pardiso。任一分解失败触发的后端回退将拒绝该次结果。每次请求重新初始化温升和热源向量。

针对性检查可运行 `python solver/verify_p3_cauer_oracle.py`、`python solver/verify_p3_cauer_board.py --grid`、`python solver/verify_nonmatching_reuse.py`。设置环境变量 `P3_CAUER=1` 后运行上述 Edge 检查可验证四阶预设、结温曲线和工程往返。测试脚本的方波关断仅用于检查积分器，桌面 P3 仍要求冷却为零。

### 固定参数集中壳体与导热垫

「边界与外壳」可选裸板、金属壳或塑料壳。集中模型使用生产热网络的 Air、Shell_in、Shell_out，分别代表腔内空气和内外壁平均温度。板面与侧边固定换热接腔内空气，内壁经壁厚热导连接外壁，外壁经外部换热和基座热导接环境。壳重可指定或用壁材密度和体积计算，内外壁各分一半热容。没有装配定位、局部壁面温度或三维干涉检查。

在同一界面添加散热片，接触矩形限顶面、底面，不能超出板材、跨孔槽或同面相互重叠。最多 24 个散热块、64 个接触区。按各层网格实际覆盖面积积分，默认扣除同面被覆盖部分的对流。取消扣除会保留原换热的并联通路。TIM 面积热阻按 1000 × 厚度(mm) / 导热率(W/mK) + 接触热阻(mm²K/W) 计算。动态块各接触并联接入同一热容 m·cp，块厚热阻与出口热阻在公共出口只串联一次。快速等效模式直接使用含全部串联项的等效 h，不另加块热容或出口。裸板的出口接环境，密闭壳的出口接内壁。手填接触区的 h 已含该路径全部热阻。界面保存的 h 以 0.01 W/(m²K) 为精度，求解前核对材料参数。面向板的接触热流可能反向，不得再次加到系统向环境散热中。

可运行 solver/verify_p3_enclosure_oracle.py 与 solver/verify_p3_enclosure_board.py 检查独立矩阵、守恒及收敛。设置 P3_CAUER=1 和 P3_ENCLOSURE=metal 后运行 scripts/smoke-p3-ui.py 检查桌面操作。

### P3 逐层查看求解网格

仿真完成后在 2D 勾选「求解网格」，使用 L1 至末层按钮切换。各层保存实际求解使用的平面顶点、三角形、四边形和热控制点。弧线使用建网时的折线近似。约束消元后的控制量可能少于顶点数，几何单元边线并非逐个独立温度自由度的边界。板面温度云图仍按公共像素栅格逐层插值。封装、散热块和壳体集中节点不计入铜层网格。

层切换不触发求解，前端只缓存当前层解码数据。仅在请求场输出时提供网格，Base64 总量上限 32 MiB，各层不超过 100 万节点或单元，另受可用内存限制。超出预算、旧工程缺失拓扑或输入已修改时不显示插值栅格替代品。工程保存完整可用拓扑，计算报告只保留各层统计和 SHA256。哈希依次覆盖小端 float64 顶点坐标、uint32 三角形和四边形索引、float64 控制点坐标。

运行 scripts/smoke-p3-mesh.py 新证据目录 [EXE路径] 可检查切层、面积、特征边界、哈希、切帧、保存重开及取消。

### 工况修改后的网格

修改功率、环境温度、固定换热系数或时间后，2D 仍可查看上次求解返回的混合网格、四叉树网格和 P3 分层网格。界面标明「上次实际网格 · 工况已修改，尚未重算」。旧温度场只供回看。下次自适应求解可能随负载改变网格。更改板图、叠层、热源位置、网格间距、细化策略等会使旧网格失效。旧工程缺少网格输入标识时，修改工况后需重新计算。可运行 scripts/smoke-mesh-stale.py 新证据目录 [EXE路径] 验证工况编辑、图形一致性、重开与重算。

### 多段耗散功率 P(t)

先选 P3，再选择「多段功耗」手工编辑每个热源的瓦数，或在同一工况面板点击「导入 TXT/CSV」。暂不开放 P3 自动周期工况。LTspice 等工具请手工导出已经确认方向和单位的器件耗散功率。单独的端电压、电流或包含储能回馈的有符号端口功率无法直接作为发热功率。软件不执行网表，也不自动计算开关损耗。

以下两份文本可同时选择。名称 U1 和 U2 应对应工程热源，列顺序任意。无单位时需手工指定。可改用单文件共同时间列。每个输入文件必须从 0 开始、严格递增、结束时刻相同，各源各出现一次。

```csv
time_s,U1(W)
0,1
1,0
2,0
```

```csv
time_ms,U2(mW)
0,0
500,1000
1000,0
2000,0
```

软件取时间断点的并集，采用分段常数。每段使用左端点功率，最后一行仅标记记录结束。示例中总功率依次为 1 W、2 W、0 W，共 1.5 J。关断或冷却需要显式填 0 W。每源每段为 0–1000 W 的绝对耗散，不乘额定值。输入瞬时耗散时要保留实际脉冲边沿，平滑曲线按左保持近似，需加密输入点检查收敛。若只关注较慢的热响应，可自行提供已验证的周期平均损耗，其结果不包含周期内的温度纹波。P3 不自动做周期平均、外推、删点或排序修复。

记录最长 100000 s，最多 24 个热源，每段 4–60 步，总计最多 600 步，步长至少 1 ps。若双精度末时刻的相邻可表示值间距超过步长的万分之一，拒绝该时序。另受图像帧、内存和 900 秒求解预算约束。缩短记录会改变热历史，不能把分段独立冷启动拼接成连续长记录。高频开关尖峰需要合适的器件热模型、采样率及实测验证。

多段模式使用固定网格，预留每个注热区。求解增量形式的后向欧拉方程 `(K + C/Δt) Δθ = B P - K θ_old`。θ 是相对环境的温升，B 是热源到实际节点的映射。Cauer 功率只注入结节点。每段内保持相同步长，逐步核对累计输入、全部热容储能和流向环境的净热量。内部 TIM 传热不计入系统散热。稳态参考独立使用各热源的全记录时间均值，瞬态初温为环境温度。第 0 个场帧是稳态参考，曲线第 0 点是冷启动。第 i 个瞬态场帧和曲线第 i 点位于同一真实时刻，显示结束于该时刻的时间步内所施加的功率。求解诊断可查看各源功率、输入能量与散热。只按瞬态实际步末温度评估记录峰值，不保证捕获步内极值。

## 桌面端跨次复用

在热求解设置里启用“复用求解缓存”。点击结果中的“上次求解”可查看实际复用、拒绝原因和阶段计时。上次完成时保留的缓存仍可能被驱逐。工程中保存的历史网格只用于展示，切层不会调用求解器。

- 每个原生串行 worker 只保留最近一个工程的一套 P3 或整板混合模型。工程标识由窗口生成，不随存档保存。重新打开、导入、失效请求、取消、切到其他工程或工作进程退出后需要冷算。仅有工程标识不能命中缓存。无标识的 P3 请求沿用每次释放的路径。
- P3 依次核对完整 Gerber 和钻孔内容、几何和网格、热源的有序位置和活动集合、层叠、材料、热边界、封装和接触、直接法策略及其他未排除的输入。固定热路进一步检查几何与算子输入快照。上述任一部分变化时保守地重建整个模型，暂不单独提取旧网格迁移到新材料或边界。无辐射和温变的固定换热模型解相对环境温升，单改环境温度可复用。裸板常功率源从零切为正功率会改变活动集合。多段功率或封装热路已经预留各热源映射，允许功率过零。
- 每次重新生成源向量，以环境温度开始积分。每个时刻的前态只来自该次计算。保留一组稳态分解及最近一个瞬态步长的分解。步长精确相同且实际调用了原数值因子才计入跨次复用。改变步长重建 K+C/Δt，后端可复用相同稀疏结构的符号分析。分解次数按分块计，粗层 Cholesky 计入耗时。零右端无迭代不会记作分块分解命中。
- P3 保留估算上限为 1536 MiB 和当前桌面可用预算四分之一中的较小值，另验进程驻留量和工作空间。保留估算含空间离散、稀疏矩阵和直接因子。第二组分解预计超限时使用单槽，完整模型超限时释放。原混合上限仍为 1280 MiB 和可用预算四分之一中的较小值。跨次不转交 GPU 句柄。
- 整板混合快速档固定纯热允许重新核对功率变化。必须重新检查标称间距、正功率铜迹集合、细节、平衡后的网格计划、远区掩膜和树脂细化。均衡或精细档保留功率和预测器时间尺度。混合模式环境温度变动保守重建。混合命中复用板级离散，按本次输入准备完整热网络。只有实际稳态 SuperLU 矩阵图和数值都相同才可跨次转交分解，瞬态分解限本次任务。
- 总耗时包括额外的校验、后处理和帧生成。P3 网格项含几何预处理与建网，组装项含首次固定热路装配，求解项含迭代和残差核查。混合网格项仅计实际建网，组装项计板级热离散及 Network 构造，求解项含驱动和后处理开销。无法单独计时的后端显示横线。各项无需相加等于总计。

在原生 64 位桌面环境运行 `solver/verify_p3_job_cache.py` 和 `solver/verify_mixed_job_cache.py`。前者加 `--bench` 可测双源合成小板。在仓库根目录用 Python 运行 `scripts/bench-p3-job-cache.py 新目录 EXE路径` 可从封装入口导入仓库四层 BLDC，执行三组相同输入的冷算和复算。每组更新工程标识，保留同一进程和可能已预热的底层解析库。整卡显存为共享采样，P3 计算使用 CPU。

运行 `python solver/verify_p3_power.py` 和 `python solver/verify_p3_power_oracle.py` 检查时序、独立热路、窄脉冲与收敛。运行 `python scripts/smoke-p3-power.py 新证据目录 [EXE路径]` 检查导入、求解、切层、保存重开、修改、取消和重试。
