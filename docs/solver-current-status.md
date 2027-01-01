# 桌面热求解与网格 · 当前状态

载流反推支持[中间试算降阶与双侧全阶复核](ampacity-rom.md)。电热重复求解支持[固定热网络降阶及失效保护](coupled-rom.md)。纯热重复求解新增[线性热降阶与增量缓存](thermal-rom.md)，桌面端默认关闭。旧版 Windows 安装包不含此项。

**先看这页判定当前功能和证据，再按需查[算法与架构](solver-algorithms.md)。** 本页覆盖 64 位桌面端。整板槽壁与独立混合求解基线为 `dc9b66d`。本页也覆盖后续的温变铜热导优化。确认 Windows 版本时请核对对应构建的提交号与 SHA-256。[交接清单](HANDOFF.md) 的历史章节与 [mixed-primary](mixed-primary.md) 中关于整板槽壁、冷态直流及载流反推的限制以本页的状态为准。历史包不能证明包含这些修改。

[模块索引、主图操作与非线性实测](desktop-index.md) · [几何与加密](solver-algorithms.md#grade) · [热与电的离散](solver-algorithms.md#physics) · [重算与回退](solver-algorithms.md#reuse)

## 一分钟查运行路径

| 用户任务 | 触发条件与入口 | 当前状态与验收边界 |
| --- | --- | --- |
| 纯热稳态或脉冲 | 局部热子模型开启智能加密，`submodel.smart_mesh`，由 `submodel.run_submodel_ui` 分派 | 可请求整板三角形与四边形热网，遇不支持的工况可退回原有热子模型。金属化槽壁已通过小板热学验证。 |
| 电热耦合 | `electrical.action=coupled`，`thermal_mode=smart`，非独立细窗，由 `electrical.coupling.run_electrical` 分派 | 整板热网与载流铜面共用物理积分单元。三层板含反焊盘、槽壁、变电流的自动步长验证已通过。 |
| 冷态直流 | `action=dc`，桌面沿用智能加密设置，按给定温度求电位、压降、焦耳热 | 独立混合电网已通过小板与 PCB2 冷态验证。直流不建热网络，查看器只显示电场。 |
| 载流反推 | `action=ampacity` 且 `thermal_mode=smart`，温限、压降限值及固定比例多网由原有搜索器判断 | 小板已覆盖固定比例、缓存失效和误判保护。PCB2 稳态温限和脉冲压降的对照见[第三期实测](ampacity-rom.md)。一次建网，按试算电流重算电热响应。可视场对应最后可用试算点，允许电流单独读取。 |
| 选网、初算与校核 | `pick`、`auditOnly`、`checkOnly` | 不能据此判断正式求解是否使用混合网格。 |

**核对三个字段即可区分整板、局部和回退。**

1. `hybrid_primary=true` 是请求整板主求解的开关。生产入口 `adaptive.mixed_primary.dispatch` 可退回原路径。纯热、电热和反推严格验收用 `adaptive.mixed_primary.run`，冷态直流用 `electrical.mixed_cold.run`，让错误直接暴露。
2. `mixed_mesh.active=true` 代表本次整板实际采用混合网格。看 `thermal_xy_tri`、`thermal_xy_quad` 和电网的 `electric_tri`、`electric_quad` 判断数量。`active=false` 时看 `reason`。字段缺失可能表示没有请求该路径。查看器打开或图上有三角形都不足以判定主求解路径。
3. `auto_hybrid` 用于查看场和附加复核。整板场标记 `scope=board`。整板回退后仍可能出现「另有 1 个局部窗口」，这只表示额外计算了局部复核。关闭场输出时可以没有窗口。

<a id="slot-shell-check"></a>

### 带金属化槽孔时的纯热与电热对照

2027-01-01 在 Windows 桌面 Python 环境按 `f572be0` 的求解器代码复测。下表为**合成小板的路径测试**，不代表 PCB2 实物测温或整板耗时。数字为热网平面三角形数和四边形数。

| 边界 | 纯热智能加密 | 电热智能加密 |
| --- | --- | --- |
| 裸板 | 整板混合，357 三角形、74 四边形 | 整板混合，468 三角形、213 四边形 |
| 简化金属壳 | 退出整板混合，局部原生四叉树因镀槽退出，进入规则细窗流程 | 退出整板混合，采用整板四叉树 |
| 简化塑料壳 | 同金属壳 | 同金属壳 |

**回退顺序**

1. [整板混合主求解](../solver/adaptive/mixed_primary.py)的 `_check` 将非裸板环境转回原求解流程。裸板整板混合热网已处理[槽壁共边](../solver/adaptive/mixed_slots.py)。简化壳体沿用[三个集总节点](../solver/thermal_ports.py) `Air`、`Shell_in`、`Shell_out`，需要把板面热流接入它们，无需给壳体做智能加密。
2. [电热整板四叉树](../solver/adaptive/interfaces.py)能按槽壁覆盖分配热容和垂向热导。[纯热局部四叉树](../solver/adaptive/window_solve.py)的 `prepare` 在窗口含金属化槽孔或使用分布式 ECU 时直接退出。简化金属壳或塑料壳与 STEP 分布式 ECU 是不同模型。
3. [规则细窗投影](../solver/submodel_mesh.py)另评估可减少的自由度。保留量达到参考值的 85% 时不做降阶。这个条件与外壳、镀槽检查相互独立。界面选中智能加密不保证最终网格类型。

**用户提供的 PCB2 运行日志**（本次未重跑该工程）。60 × 80 mm 四层板，Q2、Q6 合计 8 W，3 个金属化槽孔，镀厚 20 µm。固定外扩 15 mm 后，窗口 59 × 80 mm，覆盖 98.3%。本轮启用了外壳热边界，退出整板混合后又因镀槽退出局部四叉树，投影节省不足 15%，最终用 0.5 mm 均匀细窗，求解自由度 108,290 / 108,290。接缝温差 1.751 K，截断热流净差占比 0.9376%，接缝仍需复核。总计 14.36 s，峰值 571 MiB，粗板 MKL 1.83 s，细窗 AMGCL/PCG 2.51 s，122 次采样均为 8 线程，建网及其他共 9.97 s。不能据此推断整板一定更快。

**小板复现条件**。使用 [verify_slot_electrical.fixture()](../solver/verify_slot_electrical.py) 的 10 × 8 mm 双层板，单条镀槽行程 2 mm、刀径 0.8 mm、孔壁 25 µm。两种模式都用快速档、直接法、0.05 s 脉冲和 4 步，在 L1 的 (2, 2) mm 放置 1 × 1 mm、0.05 W 热源。纯热移除电配置，走 `submodel.run_submodel_ui`，固定外扩 10 mm、细格 0.25 mm。电热另加 4 A 跨层电流，走 `engine.run`，允许整板四叉树。两种壳体均为 20 × 18 × 8 mm、壁厚 1 mm，内外换热系数分别为 8 和 15 W/(m²·K)。金属与塑料的导热率分别为 200 和 0.2 W/(m·K)，密度为 2700 和 1200 kg/m³，比热为 900 和 1400 J/(kg·K)。未测试 STEP 外壳。

### 2D 主图在哪里看

桌面端勾选智能加密和整板混合网格主求解。纯热、耦合、冷态和反推在正式网格准备好后向 2D 主图推送实际单元，主图的「求解网格」可隐藏或重开。均衡或精细档会先完成预测分级。短任务可能赶在首次轮询前结束，此时采用这次正式结果里的几何。只有电热耦合可以通过取消「网格生成后自动继续」暂停检查。

冷态直流显示当前层的实际载流网格，反推显示试算共用的热网格。独立电学运行不会读取上一次的温度云图和热判定。额外复核窗口只在「查看混合网格」中展示，避免让人以为局部网格参与了整板主求解。主图点数或单元总数任一超过 100 万时停止绘制并提示，不改变求解网格。

## 已实现及保护条件

- **槽壁**。整板按铣削轨迹与刀径对应真实开口，热学计入轴向、周向导热、热容和侧壁散热，电学按各层的实际共边接触导通。槽壁与圆孔各自编号。独立局部复核窗与金属化槽壁相交仍不支持。轨迹不能一一对应或槽壁解析不全时报告原因。CAD 已确认的断路、短路或同网误选直接报错，禁止换粗网掩盖。
- **小缝与性能**。快速档放宽远离负载的近直线热节点约束，保留物理积分与电连通。实际小缝不能直接填平。平移导致的机器精度重合边仅在几何检查通过时修正。快速档跳过短时预测与反馈重建，均衡、精细至多重建一次。三角短边为目标值。临界温升、窄桥或负载集中的设计应复核更细一档。
- **热边界限制**。整板混合热解限裸板同时加载、稳态或脉冲。密闭箱体、动态散热块、多热路封装、非线性换热同时有导热垫或散热块、指定孔历史等可能退回原网格。纯热 ECU 不能经局部子模型截断外壳热路，应从整板路径启动。
- **提速与诊断**。稳态迭代初值、瞬态同轮增量预测、固定算子及预条件复用分别受保护。自动时间步以误差与事件为准，不能保证减少步数。混合网格看 `mixed_mesh.backend.thermal` 与 `mixed_mesh.backend.electric` 的 `actual`、`fallbacks`、`calls_by_backend`。原四叉树要分开看前置稳态、瞬态主步、越限探测的迭代与线程。初始「准备中」和直解内存估算均不能作为实际后端或实测 RSS。

## 验证台账

下表记录本轮 Linux x64 开发环境已取得的证据。不同测试板、不同步长和有并行争用的耗时不能直接相除。

| 测项 | 证据 | 结论 |
| --- | --- | --- |
| 整板槽壁 | `verify_mixed_slot_thermal.py` 2 项、`verify_mixed_slot_dc.py` 6 项 | 通过。含直槽、转弯、圆孔并联及多槽。三层工况内层留 10 µm 间隙，接触为 [1,0,1]，两段轴向各 4 A，0.013 s 切换点命中。映射误差小于 10⁻¹⁰ W，瞬态收支误差小于 10⁻⁷ W。 |
| CPU 脉冲合成回归 | `verify_large_pulse_cpu.py`，Linux OpenMP 原生库，869,664 行，6,013,702 非零元 | 通过。5 次调用、2 次建立、3 次复用，观测 2 线程。短步对照为 452 与 61 次迭代。这是合成测试，不能推算用户整板墙钟收益。 |
| 电气回归 | `verify_electrical.py` | 10 项通过，含越限时间 V01–V03、自动诊断 D01–D04。 |
| 原混合链路 | `verify_mixed_{board,primary,backend,dc,reuse,optimization,arcs,resin}.py`，`verify_hybrid_heat.py`，`verify_{progress,amgcl_progress,auto_hybrid}.py` | 通过。接入独立直流和反推后复跑了受影响的原有主求解、建网、后端、电网络及槽壁测试。 |
| PCB2 真板 | 四层、3 个金属化槽。纯热快速档稳态与电热均衡档 8 A、6 颗各 1 W、2 s 脉冲，假设工况 | 纯热、冷态和稳态电热已验。修复极短边电位问题后，2 s 脉冲用预构网和指定直接法复测通过。未完成同板冷启动自动后端复跑。5 s 脉冲耗时 258.28 s 的截图是另一工况，无法直接对照。 |
| 自适应与非线性 | `verify_adaptive.py`、`verify_nonlinear_reuse.py` | 通过。V08 热收支相对误差 9.86 × 10⁻¹⁴，V09 最大误差 3.16 × 10⁻¹³ K。非线性复用见[小板对照](desktop-index.md)。 |
| 整板混合热网温变铜导热 | `verify_copper_reduction.py`、`verify_copper_increment.py`、`verify_copper_frozen.py` | 核对积分网和约束网的热容、窄缝与测点，逐层和逐单元热导增量对比完整重装，检查直接法复用、失败重分解和探测步隔离。 |
| 独立冷态与反推 | `verify_mixed_cold.py`、`verify_mixed_ampacity.py` | 小板覆盖温漂、接触、电极、极短边、多网比例、反推保护、非收敛和冲突拒绝。反推试算场仅用于查看。 |
| 2D 主图与缩放 | `desktop/verify_mesh_ipc.py`、`desktop/verify_auto_hybrid_ui.py`、`scripts/smoke-hybrid-zoom.py`、`npm run test:web` | Linux 桌面服务与 Chromium 小板通过。纯热、电热、冷态直流、反推分别显示 470、2,563、1,105、1,577 个单元。前端 298 项通过，含重开工程隔离旧结果。Windows 原生与 EXE 未验证。 |

### PCB2 真板复核口径

- 板面 60 × 80 mm，假定厚 1.6 mm，成品铜厚由上至下 70/35/35/70 µm，孔铜 20 µm。环境 25 °C，上、下、侧面换热系数各 8、5、6 W/(m²·K)。Q2 至 Q7 顶层各 1 W，4.5 × 4 mm，启用铜面注热。电热增加 P2 至 Q2 的 VCC_IN 单路 8 A。这些工况来自 `verify_pcb2_large.payload`，不代表实测负载。
- **纯热稳态快速档**实际步长 0.16 mm，导入 3 个金属化槽共 339 段。原积分 XY 节点 124,329 个，约束 39,205 个，热未知数 340,496 个。显示网格每层三角形 156,343 个、四边形 3,655 个。SuperLU 求解收支误差 1.90 × 10⁻¹⁰ W，峰值 RSS 1,125.3 MiB。真相对残差 2.17 × 10⁻⁹，经逐行舍入检查通过，`roundoff_limited=1`。
- 板温峰值 270.25 °C 属于以上固定功率、固定散热系数的稳态计算值。尚未做网格收敛或实际散热标定。能量守恒不能证明峰温精度。并发测试的耗时不列为性能结论。

- **冷态直流快速档**。正式 `engine.run`，0.16 mm，8 A，铜温 25 °C，CPU 自动选 SuperLU。18,180 个电节点、25,494 个三角形、769 个四边形。压降 19.6471 mV，铜耗 0.157177 W，KCL 最大误差 2.84 × 10⁻¹¹ A，功率误差 4.70 × 10⁻¹³ W。板上 3 个金属化槽中只有 1 个在所选网络内，槽壁本身几乎不载流。强制过槽导通由独立小板验证。
- **极短边**。均衡档板图出现约 10⁻⁸ mm 共边，直接用绝对电位相减曾导致残差失败。保持全部未知数，用[可逆电位差换基](solver-algorithms.md#physics)后，初始网和反馈网在 8 A 下共 30 次电求解均未回退，最大相对残差 1.07 × 10⁻¹¹。
- **原四叉树自动步对照**。关闭整板混合网与额外窗口，比较基线与本地工作树。869,664 热节点，Linux 原生 AMGCL 两线程，2 s 加热，无冷却。两次均为 162 个内部步、324 轮瞬态 Picard、稳态 CG 583 次、瞬态 CG 3,064 次。峰温 52.748752 °C。接受步序列、六个探针、全部 869,664 个末态温度及 22 帧显示场的最大差均为零。该例每步最多两轮，第三轮预测没有触发。并发负载不同，墙钟 499.0 s 和 1,150.7 s 无法做同机加速比较，未证明提速。

- **恒流段为何没有减轮**。这次四叉树测试从 0 至 2 s 使用 8 A 恒流。启动两个半步共用一个输出间隔。0.117647 s 附近还有一个约 6.81 × 10⁻¹⁵ s 的浮点阶段尾步。排除上述三步后，159 个内部步中每步取六测点温度改变量的绝对最大值，最小一项约 0.05877 K。第二轮全场修正最多 0.01321 K。以旧温度为初猜时，首轮温差仍大于 0.02 K，单独跨步复用功率无法让这些步通过温度判据。
- **离线温度预测检查**。以六测点上个输出间隔的温度斜率乘本步时长，外推下一时刻。剔除缺少历史、极短尾步及其后一步，158 个可比间隔的最大绝对偏差为 0.00938 K。该统计只用于判断下一轮优化方向，未验证全节点残差或局部功率误差，也未启用单轮接受。本轮决定保留原有收敛规则和容差，不引入跨步功率判停或单轮接受。

- **电热稳态快速档**。正式 `engine.run`，CPU 自动，0.16 mm，349,016 个热节点，160,025 个三角形和 3,942 个四边形。整板混合求解收敛，3 个金属化槽未触发网格回退。8 A 下铜耗 0.282558 W，最大压降 35.3197 mV，映射误差 1.11 × 10⁻¹⁶ W，KCL 误差 1.04 × 10⁻¹⁰ A。长期稳态峰值 279.50 °C，超过本测试的 175 °C 限值。网格测试通过与热设计达标须分开判断。

### PCB2 温变铜导热复测入口

本地使用 `python solver/verify_mixed_pcb2.py --board <ZIP> --out <JSON> --backend direct --copper-level 1`。用 2 选择逐单元模型，省略该选项时沿用原基准。打开铜热导后报告持续稳态参考和瞬态峰温、测点、热自由度、分解与回代统计。以同一工况下参考温升为分母核对温升偏差。比较时保留自动步设置与 Picard 容差，另报实际步数、单位和后端。参考解不收敛时不能报告该次加速比。

### 混合电热瞬态复用的复核方法

同一工程应使用独立进程，固定线程上限、网格档位、铜热导模型及自动步和 Picard 选项。以下环境变量设为 `0` 可分别关闭优化，缺省时按资格启用。

| 变量 | 作用域 | 核对字段 |
|---|---|---|
| `PCB_THERMAL_INCREMENT_REUSE` | 温变铜混合热网主步第二轮的增量初值 | `backend.thermal.increment_trials` 与 `increment_backsolves` |
| `PCB_THERMAL_ELECTRIC_REUSE` | 混合瞬态耦合的单位电势和参考因子 | `backend.electric.network_reuse` 中每网尝试、物理通过、回退和成本停用。线性验解通过次数包含随后物理重算的尝试 |
| `PCB_THERMAL_STAGE_SYMBOLIC_REUSE` | 温变铜热网自动换步后的同图符号分析 | `backend.thermal.symbolic_reuses`、阶段 11 和阶段 22 |
| `PCB_THERMAL_REFERENCE_REFINE1` | 最近物理右端精化超过一次时，尝试限制混合热网瞬态参考回代的内部精化 | `backend.pardiso_phases` 的 `internal_refinements` 和 `refine1_calls` |

`verify_mixed_pcb2.py` 输出 `steady_s`、`transient_s` 和 `step_sha256`。步序摘要覆盖接受子步的起点、步长、积分权重及负载倍率。核对两域 `calls_by_backend` 和 `fallbacks`，拒绝把后端不同的运行当作纯算法对照。对配置压降上限的工程，事件探测单独持有电网因子，需关注额外内存和探测成本。多线程测试见 [Windows 多核基准](windows-cpu-benchmark.md)。

### PCB2 逐层温变铜热导对照

基线 `fb76418`，两组串行运行于 Linux x64 两核，MKL PARDISO。共用由 PCB2 Gerber 建立的均衡档 0.125 mm、512,268 热节点网格。仿真假设为 VCC_IN 8 A，六颗 MOS 各 1 W，仅向焊盘注热。环境 25 °C，铜热导率在 25 °C 为 398 W/(m·K)，斜率 −0.13 W/(m·K²)。电阻率同步更新。保留 0.01 K 自动步目标、0.02 K 和 0.001 的 Picard 容差、0.5 松弛、50 轮上限。

| 指标 | 基线 | 三项优化 |
|---|---:|---:|
| 持续稳态求解 | 48.72 s | 46.76 s |
| 2 s 瞬态推进 | 692.60 s | 379.43 s |
| 进程峰值 RSS | 1,999 MiB | 1,545 MiB |
| 电侧数值分解 | 727 | 97 |
| 热侧数值分解 | 24 | 24 |
| 热侧同图符号复用 | 4 | 22 |
| 两域结构分析合计 | 84 | 66 |
| 实际内部步 / Picard 轮数 | 153 / 306 | 153 / 306 |

逐步核对 153 次接受的全部热节点。稳态温度场逐点相同，峰值 283.236116 °C，持续通电超过 175 °C 限值。脉冲从环境温度开始，峰值同为 51.4722165 °C，实际步序、积分权重和每步热点节点一致。全程最大节点差 3.20×10⁻⁹ K，六点曲线最大差 1.24×10⁻⁹ K。两组都没有求解器回退。新版的热增量初值有 146 步需一次回代、7 步需两次。电侧 694 次尝试中 630 次验收，余下 64 次恢复原解法。最大热平衡误差 3.37×10⁻¹² W，功率映射误差 1.11×10⁻¹⁶ W。

两组各计时一轮，已排除建网，采集了逐步温度用于误差比较。原版计时期间有少量低优先级小板测试，稳态差异可能来自波动。两次均设 `MALLOC_ARENA_MAX=2`、`MALLOC_TRIM_THRESHOLD_=131072`、`MKL_DISABLE_FAST_MM=1`。未设置上述分配器选项的早期对照因内存保护切换后端，已剔除。此处比较的是数值一致性，工程工况为假设，未标定实体板温。

另取第 140 步起点构造同网格热算子，使用已存增量构造右端，仅测回代。预热后交错各三次，1 线程默认精化 / 限一次的中位数为 306 / 185 ms，2 线程为 213 / 111 ms。此项不能外推整程或 Windows 六核耗时。

#### 最终源码复测

修复 PARDISO 自检入口后，用 `c9194b5` 与相同的 `fb76418` 基线再次对照。保留相同的网格、控制参数、环境和温度采样。虚拟机可见 3 个逻辑处理器，CPU 配额等效 2 核，MKL 限 2 线程。仅计算求解阶段。

| 指标 | 基线 | 首轮优化 | 发布源码复测 | 复测比基线减少 |
|---|---:|---:|---:|---:|
| 稳态 / s | 48.72 | 46.76 | 46.77 | 4.0% |
| 瞬态 / s | 692.60 | 379.43 | 405.84 | 41.4% |
| 含阶段衔接的求解总计 / s | 743.55 | 427.72 | 454.58 | 38.9% |
| 进程峰值 / MiB | 1,999 | 1,545 | 1,543 | 22.8% |

最终复测的 153 个接受步、积分权重、306 轮 Picard、热节点坐标和热点位置全部与基线一致。持续稳态各节点结果相同。2 s 脉冲逐步对比的最大温差为 3.20×10⁻⁹ K，出现在第 149 步。各步空间 P95 温差最高为 7.00×10⁻¹⁰ K，峰值温升相对差最高为 7.28×10⁻¹⁰%。最大电流收支误差 4.00×10⁻¹¹ A，最大热平衡误差 3.05×10⁻¹² W。两域仍为 PARDISO，后端回退为零。两次优化版计时存在波动，不据此推断 Windows 六核耗时。

### PCB2 整板混合电热 2 s 复测（未启用温变铜热导）

初次均衡档整板求解在极短边附近的电线性系统上失败。换基修复后复用同一输入预先生成的反馈网格，重建电路并走严格 `mixed_primary.run` 入口。自动时间步开启，线性后端指定直接法。Linux 实际用 SuperLU，测量不包含首次网格构建。以下数据用于检查求解链路与守恒。

| 项目 | 混合网格均衡档 |
| --- | --- |
| 几何 | 0.125 mm，411,360 热节点，每层 176,795 个三角形和 10,856 个四边形。3 个金属化槽共 339 段，未发生网格或线性求解回退。 |
| 时间推进 | 155 个自动区间，首个区间两个启动半步，共 156 个内部步、312 轮 Picard。最大曲率指标 0.00732 K，目标 0.01 K。瞬态矩阵构建 21 次、复用 291 次。 |
| 瞬态输出 | 峰温 51.87862 °C，铜耗 0.164353 W，最大压降 20.5441 mV。最大映射误差 5.55 × 10⁻¹⁷ W，电功率误差 6.25 × 10⁻¹⁴ W，KCL 误差 3.45 × 10⁻¹¹ A，瞬态热收支误差 1.95 × 10⁻¹² W。 |
| 本次运行开销 | 总计 1,293.47 s，包含加载预构网。求解 1,283.29 s，进程峰值 RSS 2,402.9 MiB。热侧调用 327 次，分解 22 次，复用 305 次，15 次经舍入检查通过。电侧调用及分解各 737 次。 |

与同一假设工况四叉树结果比，峰温低 0.87013 K。末态 Q2–Q7 六个测点的混合网格读数分别低 1.248、0.952、0.809、0.948、1.496、0.943 K。Q6 差值最大。两种网格都未作为网格无关的真值，不能据此判定全场温差小于 1 K。两者均为每步两轮，312 与 324 的差异来自 6 个内部步。网格、后端、并发负载和建网计时范围不同，未证明提速。

### 后续优先级

| 优先级 | 待验证内容 | 完成标准 |
| --- | --- | --- |
| P0 | [外壳、镀槽与近整板窗口](HANDOFF.md#pcb2-shell-tasks) | 保留外壳热路，只加密 PCB。验收纯热与电热的网格类型、槽壁热容、双向换热、温度和耗时。 |
| P0 | PCB2 精度与冷启动 | 重点复核 Q6、Q2 的铜面注热、探针面积权重及局部网格收敛。在整板冷启动与自动后端下核对实测结果。 |
| P1 | 自动步与非线性性能 | 同机、相同工况分别比较首次与复算。记录矩阵、预条件、真实线程、额外探测和接受步分布。现有 PCB2 算例没有第三轮。 |
| P1 | 真板反推 | 固定相同电极、负载、限值与边界，比较不同网格的上下界、允许电流和耗时。不能把小板验证写成 PCB2 已验。 |
| P1 | Windows x64 多核实测 | [版本和构建验证](HANDOFF.md)与[PCB2 线程扫描](windows-cpu-benchmark.md#温变铜混合板线程扫描)分别记录。用客户机器的 1、2、4、6 线程中位数评估，不外推 GitHub 运行机的性能。 |

## 复测与更新

在仓库根目录使用桌面依赖及支持约束三角化的 Shapely。设置环境变量 `PCB_THERMAL_NATIVE_64BIT=1`。下列命令中 `PCB2.zip` 由测试者单独提供，原生库参数换成本机编译路径。

```sh
python -B solver/verify_mixed_slot_thermal.py
python -B solver/verify_mixed_slot_dc.py
python -B solver/verify_mixed_cold.py
python -B solver/verify_mixed_ampacity.py
python -B solver/verify_mixed_primary.py
python -B solver/verify_mixed_backend.py
python -B solver/verify_mixed_increment.py
python -B solver/verify_mixed_electric_reuse.py
python -B solver/verify_pardiso_phases.py
python -B scripts/test_benchmark_mkl_threads.py
# V25 需要可用的原生 MKL PARDISO
python -B solver/verify_stage4_v25.py
python -B solver/verify_nonlinear_reuse.py
python -B solver/verify_large_pulse_cpu.py --dll "$AMGCL_LIBRARY"
python -B solver/verify_adaptive.py
python -B solver/verify_electrical.py
npm run test:web
python -B solver/verify_mixed_pcb2.py --board PCB2.zip --backend direct --out pcb2.json --mesh pcb2.npz
python -B solver/verify_mixed_pcb2.py --board PCB2.zip --check-dc --backend direct --out dc-scan.json
python -B desktop/verify_mesh_ipc.py
python -B desktop/verify_auto_hybrid_ui.py --browser /usr/bin/chromium --out output
python -B scripts/smoke-hybrid-zoom.py --browser /usr/bin/chromium --screenshots output
```

上述脉冲命令从头构网，复测时请单独记录建网时间。改为 `--backend auto` 可另测自动后端选择。

纯热真板复测使用同一 ZIP，在 `solver/` 目录的 Python 中运行。下例走严格整板入口，独立于前端分派。

```python
from pathlib import Path
from adaptive.mixed_primary import run
from verify_pcb2_large import payload

d = payload(Path("PCB2.zip"), route="multicore", heat_s=2., cool_s=0.,
            current_A=8., mos_W=1., steps=12, auto_time_step=True, load_focus=False)
d.pop("electrical")
d.update(runMode="steady", hybrid_primary=True, auto_hybrid=True, hybrid_quality="fast")
r = run(d)
m = r["mixed_mesh"]
assert m["active"] and m["geometry"]["plated_slots"] == 3 and r["balance"] < 1e-7
print(m["thermal_nodes"], m["thermal_xy_tri"], m["thermal_xy_quad"], r["balance"],
      r["auto_hybrid"]["windows"][0]["peak_C"])
```

**每轮维护**。先用 `git status -sb` 与 `git log -1 --oneline` 核对基线。接口、默认值或回退条件改变时同步更新本页和[算法说明](solver-algorithms.md)。实测写清工程、边界、后端、线程、节点数、误差、计时范围及首次或复算。只有复测通过的入口才改为已验收，源码、Windows 构建和下载包分别确认。
