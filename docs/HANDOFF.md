# PCB Thermal 桌面版 · 开发交接清单

[最新工程清单](solver-current-status.md) · [算法与架构](solver-algorithms.md) · [模块索引与验收记录](desktop-index.md)

[PCBA STEP 装配、Gerber 配准与三维验收](pcba-step.md) · 几何参考功能，独立于 ECU 热模型

## 当前交付 · 跨层铜弧与网格显示

- 先看[跨层圆弧实测与复现](shared-contours.md)。整板混合网格在预处理时识别跨层冗余投影，按层独立积分。相邻窄缝、真实交叉和通电网络仍受保护。打开“求解网格”会在密集区域叠加紫红色边框。
- 真板 PCB2 的原图 89 连扇已消除，整板仍有最长 39 连扇。另一块 BLDC 板没有命中此类共弧。此轮重点是局部几何、材料和导通，尚未证实整板求解加速或绝对温度收敛。
- Windows 本机完整目录由 `desktop/build_local_peec.py` 构建，保留整个 `full` 目录。使用包含 `solve_diagonal_steady` 的新编译多核库。GroundTruth 本机包、第三方二进制、用户板图和求解缓存均不进入 Git。用 `scripts/smoke-exe.py` 的 `--shared-contours` 选项复测实际打包入口。

<a id="pcb2-shell-tasks"></a>

## 当前工作树 · STEP 外壳与 PCB 混合网格

导入 STEP 后完成装配、材料和热接触设置，在纯热或电热中选“智能加密”，启用整板混合网格。检查结果的 `mixed_mesh.active` 和 `mixed_mesh.enclosure`。分布式外壳返回 `model=distributed`、壳体步长和节点数，简化金属壳或塑料壳为 `model=lumped`。关闭整板混合时仍可沿用旧路径。内存不足或遇到动态散热块、多热路封装等限制时，查看实际网格与回退原因。

- PCB 使用三角形和四边形，外壳仍是独立分区的双层等效薄壁。板、壳同时求解，STEP 只对共享空气节点做 Schur 消元。未引入三维实体有限元或流体求解。
- 预处理按板面单元、TIM 和旋转后的内壁分区交叠面积建立互易热路。接触面扣除空气换热，温度反转时允许回灌。独立辐射按朝向映射到内壁，不计算完整视角因子。手动局部切窗仍不继承分布式壳体。
- 复测用 `python -B solver/verify_step_projection.py`、`python -B solver/verify_mixed_step.py` 和 `python -B solver/verify_mixed_enclosure.py`。对照夹具采用合成几何，真实工程应独立做网格收敛和实测对照。不同 PCB 的计算成本与误差各异。

## PCB2 智能加密与外壳 · 2027-01-01 历史盘点

**整板混合网格已支持金属化槽孔，取消“从头实现整板槽壁”的待办。** 同一块带镀槽的小板在裸板纯热和电热下都能使用三角形与四边形。加上简化外壳后，两者都退出整板混合求解，但电热仍可走整板四叉树。纯热局部四叉树遇到镀槽会退出。详见[六组对照与真板日志](solver-current-status.md#slot-shell-check)。

| 优先级 | 修订后的任务 | 验收重点 | 难度 |
| --- | --- | --- | --- |
| P0 | 只加密 PCB，整板混合热网接入现有金属壳、塑料壳三节点模型 | 保留内部空气、壳内壁和壳外壁的热容与换热，核对双向热流、瞬态储热和总收支。不能把外壳改成裸板。STEP 分布式外壳另行评估。 | 高 |
| P0 | 让纯热回退也能利用已有的整板四叉树槽壁模型 | 先评估复用整板路径。在 PCB2 核对 3 个槽的开口、镀层热容、跨层热导及 Q2/Q6 温升。局部四叉树仅在仍需截窗时另做适配，保留规则细窗兜底。 | 高 |
| P0 | 近整板窗口比较整板求解成本 | 同一外壳、负载和步长下对比 59 × 80 mm 细窗和 60 × 80 mm 整板。比较耗时、峰值内存、峰温、测点曲线、越限和热平衡后再定策略。 | 中 |
| P1 | 界面显示实际网格和每次回退原因 | 区分基础预览、正式主网格和局部复核，分别显示单元数。已过期的结果不冒充当前求解。 | 低 |
| P1 | 拆分建网及其他耗时 | 分测几何、栅格、装配、投影、场输出及缓存命中。当前 9.97 s 是合计，尚未定位单项瓶颈。 | 中 |

上表保留原始排查记录。整板集中壳、STEP 耦合及回退提示进展见本页开头。下方降阶及真板验收任务继续保留。

## 当前源码 · 三期桌面热降阶

从 `main` 接手。三期代码基于 `bd6915e`，最后一笔求解器提交为 [146cff8](https://github.com/sunt26117-cmyk/PCB-thermal/commit/146cff870c88930703413322eea58a8fddaded83)。**旧版 Windows 完整包 `c9194b5` 不含这三期改动**。新版本已做 Linux 桌面源码验证，Windows 原生验收和完整包交付仍待确认。浏览器单文件版本未更新。

| 已完成 | 入口和源码 | 复用与保护 |
| --- | --- | --- |
| [一期 · 纯热](thermal-rom.md) [30e599c](https://github.com/sunt26117-cmyk/PCB-thermal/commit/30e599ce7c65e28edd7e740af29205d278869dba) | 热分析 → 高级求解与云图采样 → 复用线性热降阶模型。见 `solver/thermal_rom.py`、`thermal_krylov.py`、`thermal_rom_cache.py` | 固定热网络改功率可复用。新增独立注热分布时只训练新增方向及交叉项。变更材料、热容或网格后重新匹配。 |
| [二期 · 电热耦合](coupled-rom.md) [e833770](https://github.com/sunt26117-cmyk/PCB-thermal/commit/e833770ffcb836dc176939b76caf4dec9fac41cd) | 电热耦合 → 复用电热降阶模型（实验）。见 `solver/coupled_rom.py`、`coupled_basis.py` | 保留电阻、分流、焦耳热和功耗查表迭代。热方程按原矩阵校验，残差过大补算全阶，临近限值整程复核。 |
| [三期 · 载流反推](ampacity-rom.md) [146cff8](https://github.com/sunt26117-cmyk/PCB-thermal/commit/146cff870c88930703413322eea58a8fddaded83) | 载流反推 → 复用电热降阶模型（实验）。见 `solver/ampacity_rom.py`、`electrical/ampacity.py`、`electrical/ampacity_proposal.py` | 中间试算可用降阶。每次从环境温度起算。必须全阶确认下界通过、上界超限且区间满足电流容差，才发布允许电流。 |

开关默认关闭。纯热用 `thermal_rom.enabled`，电热与反推共用 `electrical.thermal_rom.enabled`。二、三期支持 CPU 固定热网络的整板规则网格和整板混合网格。铜电阻率可随温度变化，开启温变铜**热导率**、自动自然对流、温变辐射、ECU 或 GPU 时沿用全阶。工程保存选项，模型缓存在本机。电热不复用旧温度或电流分布。查诊断时，普通耦合看 `thermal_rom`，反推看 `electrical.ampacity.thermal_rom` 及逐次 `method`。

### PCB2 实测摘要

真实 Gerber 几何，负载和边界用基准假设。PCB2 板图、工程和缓存未放入仓库。各行与本行同一网格的全阶结果比较。耗时为 Linux 共享主机单次墙钟，详见上表三份报告。首算和复算条件各不相同，不能据此承诺特定电脑的加速比。

| 工况 | 全阶 → 首次降阶 → 复算（秒） | 复算加速 | 主要检查 |
| --- | --- | --- | --- |
| 纯热混合网格，六热源 | 108.02 → 93.69 → 3.73 | 双方均复用网格时另测 16.84× | 双方复用网格时 90.60 → 5.38 秒，最差帧温升误差 0.114% |
| 电热混合网格，8 A、2 s | 471.94 → 514.38 → 224.25 | 2.10× | 新进程从磁盘复算，最差帧误差 0.005224%，自动步数 160 → 158 |
| 规则稳态反推 | 34.23 → 21.63 → 10.64 | 3.22× | 允许电流下界 20.229 → 20.222 A |
| 混合稳态反推 | 184.93 → 235.90 → 139.85 | 1.32× | 下界 21.096 → 21.065 A，首算慢 27.6% |
| 规则脉冲反推，2 s | 649.22 → 308.63 → 165.51 | 3.92× | 下界 11.500 → 11.484 A，试算 8 → 4 次，每次仍为 97 个子步 |

第三期同电流中间试算的峰值温升最大相对误差约 0.000104%，允许电流偏差最高约 0.15%。**1% 是同网格数值对照目标**。两套稳态全阶网格自身的下界相差约 0.87 A，尚需验证网格收敛。150°C 和 30 mV 分别用于温限及脉冲压降测试，不能直接用作 PCB2 实际产品额定值。

### 下一位开发者按此顺序接手

- [ ] **P0 复测混合稳态反推首算。** 先读[分阶段计时](ampacity-rom.md#混合稳态反推首算耗时拆分)。增加的 50.97 秒中约 43.68 秒出现在首次热试算前。CPU 争用、几何准备及缓存差异各占多少仍未分离。独占同一台机器，固定线程和求解后端，分别测试新进程空缓存、同进程复用和重启读磁盘。每组至少三次，报告中位数和范围，先找出耗时阶段再决定改动。
- [ ] **P0 复核真板精度。** 保持端口、热源面积、铜厚、散热及时间步设置一致，至少两档网格复算 Q2、Q6 和六个测点。分别报告网格偏差和降阶偏差。补测混合网格改电流 8 → 6 A、混合网格 2 s 载流反推。当前真板混合反推仅覆盖稳态。器件固定负载的功耗温度表不会自动按电流缩放。
- [ ] **P0 Windows 验收与打包。** 核对实际提交的 Actions 结果，再单独运行三期专项脚本。验证开关、缓存重启、复核失败不展示允许值、工程重开与 CSV。需要交付时从已验证源码手动触发 [Windows 完整版](../.github/workflows/windows-full.yml)，记录提交、产物链接及 SHA-256。EXE 仅放构建产物。
- [ ] **P1 回归及性能。** 将不依赖私有板图的三期专项纳入持续集成。重复脉冲优先分析电网络更新成本，保留实际电阻率、功率守恒、残差保护、时间步控制和全阶上下界复核。

### 复现入口

在仓库根目录、已安装桌面依赖的环境中运行。下面三组数值测试不需要 PCB2。真板测试需自行指定本地 ZIP，输出放在仓库外。完整命令和适用条件见各期报告。

```bash
python -B solver/verify_thermal_krylov.py
python -B solver/verify_thermal_rom_cache.py
python -B solver/verify_thermal_rom.py
python -B solver/verify_thermal_rom_mesh.py
python -B solver/verify_coupled_basis.py
python -B solver/verify_coupled_rom.py
python -B solver/verify_ampacity_proposal.py
python -B solver/verify_ampacity_rom.py
npm run test:web
```

第三期已通过 `compileall`、11 组 Python 回归、前端构建和 306 项 Web 测试。界面烟测检查了实际请求和模拟返回。真板精度和速度取自生产求解器。

---

## 历史交付 · Windows x64 完整版 `c9194b5`

| 查什么 | 入口 |
| --- | --- |
| 对应源码 | [c9194b5](https://github.com/sunt26117-cmyk/PCB-thermal/tree/c9194b5f2911bc8791e1bee5d32f41e7c4b7f920)，含[三个 P0](https://github.com/sunt26117-cmyk/PCB-thermal/commit/b16a84711cbebd42d35391fffab78c3e1c1d6293) 与 [PARDISO 验解入口修复](https://github.com/sunt26117-cmyk/PCB-thermal/commit/c9194b5f2911bc8791e1bee5d32f41e7c4b7f920)。上一版对照为 `fb76418`。此包早于三期降阶代码。 |
| 成品 | [下载 windows-x64-full](https://github.com/sunt26117-cmyk/PCB-thermal/actions/runs/53071569826/artifacts/18374945987) · [GitHub Actions 记录](https://github.com/sunt26117-cmyk/PCB-thermal/actions/runs/53071569826) · [启动与依赖](win64l-start.txt) |
| 成品校验 | `release/BLDC_PCB_Thermal_v1.0.exe`，940,862,577 字节，SHA-256 为 `3383fcf3b5fc6a277952b59a25549f73187cfe3f9c3236500d3aaacd73f91887` |
| 原生验收 | [桌面与求解器](https://github.com/sunt26117-cmyk/PCB-thermal/actions/runs/53071568817) · [多核 CPU](https://github.com/sunt26117-cmyk/PCB-thermal/actions/runs/53071600793) · [通用回归和 V25](https://github.com/sunt26117-cmyk/PCB-thermal/actions/runs/53071568802) |
| 复现和排错 | [工况及误差表](solver-current-status.md#pcb2-逐层温变铜热导对照) · [四个复用开关](solver-current-status.md#混合电热瞬态复用的复核方法) · [算法](solver-algorithms.md#reuse) · [Windows 线程扫描](windows-cpu-benchmark.md#温变铜混合板线程扫描) |

下载 Actions 产物需要登录 GitHub。完整解压后进入 `release`，执行 `Get-FileHash .\BLDC_PCB_Thermal_v1.0.exe -Algorithm SHA256` 并与包内 `SHA256SUMS.txt` 核对。多个构建共用 L6 标题和文件名，另看 `evidence/bundle.json` 中的 `commit`。仓库旧套件 ZIP、浏览器单文件及通用回归的精简包均不作为本次交付。若产物过期，用对应提交及 [windows-full.yml](../.github/workflows/windows-full.yml) 重建，重新构建后的哈希可能改变。

### 已完成及验收范围

- [x] **热网络**。第二轮 Picard 使用本时间步第一轮已验证的热增量作初值。仍更新温变铜热导，按当前矩阵验残差。见 `solver/nonlinear_step.py`、`solver/adaptive/mixed_backend.py`。
- [x] **电网络**。各网络分别缓存单位电流电位和参考分解，最多两轮修正。复核当前电阻率下的电流与功率，失败走原求解路径。越限探测和回滚不能污染主步。见 `solver/electrical/mixed_dc.py`、`coupling.py`。
- [x] **直接法**。换步后只在稀疏结构相同时复用 PARDISO 符号分析。参考右端的精化限制受条件约束并在结束时恢复。自检与正常求解共用 `solve` 入口。V25 向自检注入错误解，要求拒绝因子、释放内存且 SuperLU 重算正确。见 `solver/pcbthermal/fvm.py`、`solver/verify_stage4_v25.py`。
- [x] **PCB2 数值对照**。采用相同的 512,268 节点混合网格、逐层温变铜热导、自动时间步和 Picard 容差。首轮基线与优化版瞬态分别为 692.60 s 和 379.43 s，均为 153 个接受步、306 轮，未计建网。发布源码再次跑完整脉冲，稳态 46.77 s，瞬态 405.84 s，后者较基线缩短 41.4%。153 步全场最大差 3.20×10⁻⁹ K，热点节点一致。Linux 本地 23 组回归和 V25 通过。
- [x] **Windows 完整版**。Windows 通用回归、桌面、多核及完整构建均通过。已核对原生窗口、STEP 导入、工程重开、BLDC 脉冲与大矩阵自检。下载后核对 x64 文件头和 SHA-256。统一换行符后，包内 413 份求解器及前端源文件与构建提交一致。 包含 MKL PARDISO、AMGCL、原生栅格库、cuDSS、STEP 和 ngspice。AMGX 需另配。工作流禁用 GPU，不能据此认定 NVIDIA 实卡速度。

PCB2 的 8 A、六颗 MOS 各 1 W、环境 25 °C 均为验证假设。持续稳态板温 283.236 °C，超过 175 °C 限值。从环境温度启动的 2 s 脉冲峰值为 51.472 °C。两个结果对应不同通电时长。1% 门槛衡量算法相对同网格基线的温升差，无法代替网格收敛、结温模型和实物标定。Windows 多核验收运行机识别到 2 个物理核、4 个逻辑线程。Actions 使用公开 BLDC 和合成算例，PCB2 原图与本地工程未上传。

### Windows 成品实测

包内 `evidence/` 保留工况和验证输出。两个公开 BLDC 算例均为 8 A、加热 2 s、CPU 自动步，走 CG 与两线程 AMGCL。它们与 PCB2 温变铜混合网格直接法的测量路径不同。

| 算例 | 耗时 | 内部步 | 板温峰值 | 最大步收支误差 |
|---|---:|---:|---:|---:|
| `bldc-pulse.json` | 65.17 s | 35 | 25.734 °C | 5.86×10⁻¹⁴ W |
| `bldc-dense.json`，六颗 MOS 各 1 W | 228.36 s | 168 | 53.425 °C | 5.40×10⁻¹² W |

单独的 10 万节点自检中，MKL 直接法 1 / 2 线程中位耗时为 0.5004 / 0.4621 s。普通迭代测试受物理核上限影响回退到 AMG。另一个大脉冲自检确认 AMGCL 确实调动 2 线程，该例耗时 2.62 s，单线程 SciPy Jacobi-CG 为 1.46 s。两项使用的求解器不同，不能承诺多线程在每个场景都加速。

### c9194b5 当时的后续计划（历史）

1. **优先核对精度**。在实际工程检验 Q6、Q2 的铜面注热、层和探针面积权重。保持电极、负载和边界一致，至少两档网格对照热点和六条测温曲线，分开报告网格误差与算法误差。
2. **再量 Windows 性能**。用新的输出目录运行 `py scripts/benchmark_mkl_threads.py --exe <EXE> --board <PCB2.zip> --out pcb2-runs`。比较 1、2、4、6 线程中实际获准的档位，首轮另列，后三轮取中位数。检查 `step_sha256`、两域实际后端、回退次数及温升偏差。分别报告建网、稳态、瞬态、峰值内存。自动后端、低内存和 GPU 另做对照。
3. **真板载流反推**。用实际温限与相同边界测粗细网格的通过和失败电流上下界。不要把 V24 的 150 °C 直接套到 PCB2，临界工况要复算。
4. **AI 助手仍在设计阶段**。见[桌面助手建议](desktop-assistant-plan.md)。先验证读工程、工况差异、另存运行、结果对比，不向模型发送原始板图。此版没有接入模型服务。

---


## 历次源码交接

接手时先核对 `git status -sb` 和 `git log -3 --oneline`，以当时的工作区和当前提交为准。

### 局部混合网格复核 · 基于 `ffe6e51` 的桌面源码

- [使用方法与真板对比](hybrid-patch.md)及[原始数据](handoff/desktop/hybrid-bldc.json)。入口在工况与求解 → 网格尺度与局部聚焦。下方已发行的 Windows 包不含此轮改动。
- `engine.run` 的 `local_hybrid` 复用板图解析与缓存、直接求解及 Picard。电热可选独立步长，边界贴合三角形与内部方格共形连接，电热之间按交叠面积守恒传递。电网络限同层双端，热网络支持多层及圆形金属化孔。稳态可逐层读取整板切边温度，瞬态只支持固定边界、固定步长，尚无整板热流反馈。
- BLDC 局部窗口同为 0.25 mm 时，最大采样温差从 0.565 K 降至 0.229 K，压降偏差从 4.06% 降至 0.34%，中位耗时从 0.213 s 增到 0.587 s。保留独立复核入口。Linux 桌面环境通过四组混合网格验证、原电热与自适应回归、子模型 11 项、信号几何和板上瞬态、TypeScript、前端 269 项及 Chromium 真板操作。Windows 尚未复测。
- 当前已接入[电热负载驱动分级加密与三角短边控制](hybrid-grading.md)，开关默认关。局部两网按实际电流、功率密度、预解温度梯度与距离建网。整板 `load_focus` 仅改热网的多网铜耗排序。请区分两条入口。
- 本轮复测 BLDC 两个局部窗口。U 相 8 A、1 W、0.125 mm 时热节点 30,060→8,448，电节点 5,344→1,112，低于 0.0125 mm 的短边三角形 775→0。32 孔窗口以 0.08 mm 未分级混合网格为对照，分级 0.125 mm 的最大探针差 1.35 K，0.08 mm 降至 0.678 K。密集区要做步长复核。尚无实测硬件温度标定。
- Linux 上完成六组混合脚本、工况分区、温限、铜边、智能热网、电网、桌面 Chromium 真板流程、TypeScript 和前端 270 项验证。未重新打包或验证 Windows。下一步优先做密集区跨步长误差指示、同板多输入工程及 Windows 原生计时。

以下为从 `0a2c8a9` 接续的上一版交接记录。

### 本地 Windows x64 完整版 · 2026-12-31 00:04 构建

- 成品 `BLDC_PCB_Thermal_v1.0.exe` 共 938,979,224 字节。界面仍显示「v1.0 L6 · 完整版」，请用 SHA-256 和「信号完整性」的三个右侧页签识别新包。旧版下载链接指向此前构建。EXE 和构建目录均未纳入源码仓库。
- 此次单文件构建的 SHA-256 为 `6ff0718d5adea952a4b3017c05dded8e12c7829393e03190dce254a1644f27fe`。可用 `Get-FileHash -Algorithm SHA256 .\BLDC_PCB_Thermal_v1.0.exe` 核对。重新打包时签名和时间戳等差异可能改变哈希。
- 读取 PyInstaller 归档，逐字节核对 348 份求解与前端文件。构建工具核验了 x64 清单、NVIDIA 库和 CAD 文件。包内含 MKL Pardiso、AMGCL、多核栅格库、cuDSS、STEP 和 ngspice。AMGX 仍需[可选外部运行库](amgx-large-board.md)。
- 本机用新 EXE 启动本地服务，在 Edge 测试 STEP 导入、分层查看、热求解、临时工程库重启恢复和温度场一致性。另以仓库内 BLDC Gerber 验证 W → W_AD 互感和 W → H_A 干扰。后者用 ngspice，在假设 R3 为 100 Ω、C6 为 1 nF 的工况下得到 0.016139 mV，未滤波 0.192306 mV。
- 在 EXE 的界面另行导入同一版 BLDC，选择 GND、W 和 H_A，设置 27 kHz、0.08 A 和 C6 为 1 nF。验证选网高亮、切页时画布位置不变、波形与结果正常显示。此项测点及滤波连接与上面的 R3 算例不同，不能直接比较峰值。
- 两个独立的合成算例检验加速。109,662 行智能网格使用 AMGCL，瞬态实际观测到 8 线程。102,400 行规则网格在 RTX 5060 Laptop 上调用 cuDSS 18 次，CPU 回退 0 次。首次测试设置 `OPENBLAS_NUM_THREADS=1` 时按线程限制跳过多核，移除该测试变量后通过。大板、变化系数、内存压力下要核对实际后端，不能由这两组小算例推断收益。
- 构建和检查命令见 [Windows 完整版工作流](../.github/workflows/windows-full.yml) 和 [打包脚本](../scripts/package-windows.py)。使用 CPython 3.12 x64，设置 `PCB_THERMAL_NGSPICE_ROOT`，向 `full` 传入新的输出目录及可信的 `--amgcl-root`、`--cuda-root`、`--cad-root`。可用 `python -B scripts/smoke-exe.py <exe> --bldc-si --gpu available` 在兼容的 NVIDIA 机器复查。界面测试用 `python -B scripts/smoke-full-ui.py <exe> --cad-root <cad> --out <空目录>`。

### 已完成

- [x] **电热单路与多路**。逐网编辑名称、电流、端口和回流分配，端口可改宽高并在画布定位。Gerber 列表下方共用元件详情区。脉冲可逐路粘贴或导入[两列阶梯电流表](../public/web/current-table.js)，应用后自动取峰值作为该路电流并保存各段比例。多网络反推需勾选固定比例联合反推。
- [x] **智能加密**。支持[自动择快与同一步回退](desktop-automatic-solver.md)，初算可查候选顺序，正式计算重新检查硬件与内存，结果中查实际后端、线程数和回退原因。另有[远处铜边合并试验](net-coarsen.md)，只合并热网格，保留电网格与焦耳热投影。
- [x] **[当前 PCB 信号完整性](si-current-board-plan.md)**。选网与回流、工况与滤波、结果共用左侧板图。右侧选网联动高亮，橙色为施扰网、蓝色为受扰网、紫色为参考网。切页与展开结果保留图层和视野。单路和多路支持[异频 PWM 与串阻两侧各一只对地电容](si-mixed-pwm.md)，可比较滤波前后的峰值和采样值。

### 默认行为与限制

- **电流表**用起始秒数和绝对安培数，例如两行 `0,1.25` 和 `0.12,4.5` 表示从 0.12 s 起改为 4.5 A。时间从 0 开始，严格递增且早于加热结束，最多 17 段。电流允许 0 至 5000 A，峰值至少为 1e-9 A。
- **选型与内存**。新建工程默认自动择快，缺少策略字段的旧工程保留手动设置。自动模式尊重仅 CPU 限制，不主动降低精度或开启合并。加速失败可用原矩阵和右端项重试。前置稳态因内存不足回退后，同一次 CG 迭代过程不会中途切换。后续合资格的线性求解开始时才复查预算。首次需要连续两次通过才重建 AMGCL，反复回退时依次增加到 4、6、8 次。
- **远处铜边合并默认关闭**。[逐步对照](net-coarsen.md#逐步验收)中，四层 BLDC 的 97 个接受子步、双层 Chibi 的 57 个接受子步均对齐，逐格最大温差分别为 0.304143 K、0.014979 K。[Chibi](net-coarsen.md#chibi-双层板) 的板热节点由 975,450 降至 726,570，假设 4 A 电流和 0.65 W 热源持续 1 s，342 个钻孔均按金属化通孔处理。两板均用假设负载，未做实物测温校准。另两张合成板覆盖跨层导流、长脉冲和冷却。150 °C 临界例中两种网格的越限判断相反，原网格复算已拦截。保留临界复算，不能用这些结果核定载流能力。
- **信号完整性**。保留旧工程独立试算数据，重开后重新核实当前板端口和工况。缺失耦合项时仅计算已知项不能判定总体合格。几何提取与实际阻抗仍需[实测校核](si-measurement.md)。

### 测试与复现

在仓库根目录启用桌面 Python 环境。原生 Pardiso 复用测试需启用原生 64 位模式。运行模拟后端策略测试前检查 CUDA_VISIBLE_DEVICES，强制屏蔽全部显卡会跳过故障注入路径。下表为本轮源码验证。

| 本轮已通过 | 复测入口 |
|---|---|
| 24 组求解与网格回归 | 覆盖电热、多路、过孔历史、临界复算、原生 CPU 复用、外壳及后端回退。主要命令见下文及 [Windows CPU 工作流](../.github/workflows/windows-cpu.yml) |
| 类型检查、268 项 Web 测试 | `npm run build`、`npm run test:web` |
| 板图瞬态、激励与 ngspice | `npm run test:si-board`、`npm run test:si-spice` |
| Edge 七种场景、桌面工程保存与重开 | 按[复现命令](si-current-board-plan.md#复现)配置 Playwright、Edge 与 `PCB_THERMAL_NGSPICE`，运行 `scripts/smoke-si-board.py` 和 `desktop/verify_project_ui.py` |

电热改动可另跑 `python -B solver/verify_single_current_profile.py`、`python -B solver/verify_multinet.py` 和 `python -B desktop/verify_network_editor.py --out (Join-Path $env:TEMP ([guid]::NewGuid().ToString()))`。后端与网格分别见[选型故障注入](desktop-automatic-solver.md#复测)和[网格对照数据](handoff/desktop/net-coarsen-validation.json)。

### 下一步优先级

1. [ ] **验证低内存多核稳态**。现有对角预条件要求严格行对角占优，稳态缺少瞬态热容项，可能不满足。按[网格与内存取舍](mesh-priorities.md)对照常规 CPU，记录峰值内存、实际线程、残差、能量平衡及回退恢复过程。
2. [ ] **复核 V24 载流边界**。用 [Windows R10 工作流](../.github/workflows/windows-v24-margin.yml)复算[两档整板](v24-blocks.md)，另核对 [Q5 规则网格参考解](v24-uniform.md)。在整板收敛和实际负载确认前，150 °C 限流结论保持未定。
3. [ ] **继续验证网格精度**。优先按实际支路负载、铜耗和散热通道做局部加密对照，检查热点、压降、铜损和越限时刻。再对斜向缩颈、孔环、曲边槽试验[局部三角形与四边形混合网格](mesh-priorities.md#混合网格的可行性判据)，同精度比较耗时和内存。整板混合热网格尚未实现或计时。

## L6 Windows x64 完整版交接

从 `891b3aa` 接续，构建对应[源码 e8206e7](https://github.com/sunt26117-cmyk/PCB-thermal/commit/e8206e7fc54596366e32d80d3404d409b2cb83fa)。单文件浏览器和 `thermal.zip` 保持冻结。EXE 仅随 Actions 构建产物交付。下方 L5 章节保留历史记录。

- [下载 L6 完整包](https://github.com/sunt26117-cmyk/PCB-thermal/actions/runs/52748185555/artifacts/18241036615)需登录 GitHub。产物过期后可从[构建记录](https://github.com/sunt26117-cmyk/PCB-thermal/actions/runs/52748185555)查看配置，按上述提交检出源码复现。
- 完整解压后运行 `release/BLDC_PCB_Thermal_v1.0.exe`，核对标题“v1.0 L6 · 完整版”。运行库要求见[启动说明](win64l-start.txt)。
- EXE 大小为 940,118,110 字节。用 PowerShell 执行 `Get-FileHash .\release\BLDC_PCB_Thermal_v1.0.exe -Algorithm SHA256`，结果应为 `c526436055fae9ee9742cce0995a4a6b4abe96f84402527ec7ca55f60e8e50c5`。

### Windows 成品验证

原生 WebView2 窗口、STEP 导入、多核 CPU 求解与内置 ngspice 测试通过。BLDC 自动时间步仿真时长为 2 s，VIN 8 A 算例耗时 63.454 s，六颗 MOS 各 1 W 的密集铜算例耗时约 261.5 s。耗时仅代表该次 Windows 运行机，详见包内 `evidence/`。已打包 cuDSS，AMGX 需外置。尚未在 NVIDIA 实卡上验证。

### 后续工作

优先复算 V24 R10 两档整板并核对 Q5 参考解。上述 2 s 测试未核定 150 °C 限温下的载流能力。

| 模块 | 已有证据 | 仍需处理 |
|---|---|---|
| [V24 与 150 °C 搜索](v24-blocks.md) | R9 的 36 A 只有一个母格超过 1 K。R10 使用原来的三档训练电流再加密一次。两种局部窗口在原超差区域差值低于 0.042 K。R10 整板粗档 35 A 最高板温 148.051 °C | 运行 [Windows V24 frozen R10](../.github/workflows/windows-v24-margin.yml) 复算两档整板。另查 [Q5 的规则参考](v24-uniform.md)。任何一次局部或分块对照都不能自动核定载流 |
| [原生热窗](native-thermal-window.md) | 四邻域铜岛使用独立节点，按真实过孔、焊盘、探针和热容分配。各边热流偏差绝对值之和参与质量评级 | Q3 固定扩边算例的探针差已小于 1 K。对照更细网格，局部极值和接缝仍需复核。多铜岛细分可能增加自由度 |
| [板图瞬态](si-board-transient.md) | 逐回路选择入口与出口参考网，核对单点跨接和实际焊盘，在板图点选板外线束，比较互感与直连的差异。保留原接收端元件与 ngspice | 只建模单条星形跨接。缺少可信网名和脚号时提示补齐。板外线束仅影响磁耦合。实际阻抗和[示波器数据](si-measurement.md)仍需实物标定 |
| [硬件与工况](thermal-input-review.md) | 延用此前多核 CPU 和可选 GPU 机制 | 尚缺 4、8、16 核及 GPU 对比和逐器件电流、开关参数。固定负载功耗查表不能外推至任意电流 |

验收入口包括 `npm run test:submodel-desktop`、`npm run test:si-board -- --bldc`、`npm run test:si-spice -- --bldc`、`python -B solver/verify_si_board_routes.py --spice`。在桌面浏览器测试环境下，用 `python -B scripts/smoke-si-board.py --browser PATH --routes` 核验路由与工程重开。另用 `--metadata` 和 `--advanced` 分别覆盖缺失元数据与有限时窗。桌面源码套件含新版波形比较脚本，V24 研究脚本和固定验证数据随完整 Git 源码交接。

### Linux 源码回归

本轮在 Linux x64 完成前端 239 项、子模型 11 项、电热 10 项、原生窗口、V08–V14、双向映射缓存及短时步回归。板图和 ngspice 均用仓库 BLDC 夹具测试，另跑 Chromium 的网名缺失、跨接与工程重开、有限窗流程。桌面套件已校验 188 个运行文件。Linux 测试中 Windows 原生 PCG 和 Pardiso 专项未执行，运行日志分别标记线程限制和使用 SuperLU。没有进行实物波形或实卡标定。

## L5 集成与交付

基线为 [L4 源码 95a6f5f](https://github.com/sunt26117-cmyk/PCB-thermal/commit/95a6f5f)。[上一版 L4 完整包](https://github.com/sunt26117-cmyk/PCB-thermal/actions/runs/52709531320/artifacts/18222949725)有保留期，需登录 GitHub。以下新功能在 L5 源码中。构建结果请按提交号查看 [Windows 完整版工作流](https://github.com/sunt26117-cmyk/PCB-thermal/actions/workflows/windows-full.yml)。浏览器单文件与历史 EXE 均未替换。

| 工作项 | 使用入口与实现 | 验证重点 |
|---|---|---|
| 1 · 板图激励 | [独立电压和电流](si-stimulus.md)，支持 PWM、正弦、三角、锯齿、直流、固定种子噪声、折线与示波器 CSV | 时间和幅值单位、触发点、草稿恢复、原始点频谱和两种 CSV 导出 |
| 2 · 接收端电路 | [ngspice](si-spice-engine.md) 可接板上 R、C 以及出口至芯片输入的 R、L、C、磁珠、端接、单向 TVS | 沿用 [Gerber 端口与提取](si-board-transient.md)。快速 PWM 保留周期稳态。有限时窗按初始工作点启动，基线与当前工况同次计算 |
| 4 · 大板 CPU | [内存与短步复用](amg-reuse.md)，固定裸板、智能加密、仅 CPU、自动时间步、大板多核 | 当前矩阵与残差逐次重算，预条件器复用。保留回退、重试与事件探测保护 |

**最终 CPU 验收**　PCB2 182 万节点、2 s 标准工况端到端 529.71 s，历史 L3 为 1,274.28 s。L5 在 Linux 同源两线程下 322/322 主步均采到双线程，零预算回退，末态全场温差最大 4.21×10⁻¹¹ K。[实测数据](handoff/desktop/pcb2-l5-2s.json)仅含汇总。电流、负载和热边界仍采用假设工况。[Windows 原生多核验收](https://github.com/sunt26117-cmyk/PCB-thermal/actions/runs/52724875739)和[桌面仿真](https://github.com/sunt26117-cmyk/PCB-thermal/actions/runs/52724875688)均已通过，Windows 使用公开夹具和合成矩阵。

### Windows x64 完整包

[下载 L5 完整 ZIP](https://github.com/sunt26117-cmyk/PCB-thermal/actions/runs/52724875489/artifacts/18231207683) · [构建与验收](https://github.com/sunt26117-cmyk/PCB-thermal/actions/runs/52724875489) · [验收记录](https://github.com/sunt26117-cmyk/PCB-thermal/actions/runs/52724875489/artifacts/18230742438) · [版本与校验值](handoff/desktop/win64l5-exe.json)

源码 `318fc99`。GitHub 下载需登录且有保留期。解压整个 ZIP 后运行 `release/BLDC_PCB_Thermal_v1.0.exe`，核对标题「v1.0 L5 · 完整版」。文件为 940,064,279 字节，EXE SHA-256 为 `10e6cd9bf21fa38d920e3180d2125282267a6007706d816814df348a228f5583`。内置 MKL、AMGCL、STEP、ngspice 和 cuDSS。AMGX 仍需外部运行库。未进行 NVIDIA 实卡性能验证。

Windows Server 2022 的两核运行机使用打包后的 EXE，从公开 BLDC Gerber 导入 100 mm 四层板。VIN 8 A、智能加密、仅 CPU、自动选型与自动时间步、通电 2 s。以下两行的负载和网格均不同，各自独立验收。

| 工况 | 热节点 | 接受步 | 实测双线程主步 | 耗时 | 板峰温 |
|---|---:|---:|---:|---:|---:|
| VIN 通流 | 655,627 | 35 | 70/70 | 64.907 s | 25.7337 °C |
| VIN 通流、六颗 MOS 各 1 W，细化铜边 | 1,095,276 | 168 | 336/336 | 265.0 s | 53.4255 °C |

成品内置 ngspice 对公开板 W → H_A 算得基线 0.192306 mV、滤波后 0.016139 mV。Windows 多核自检、命令行重放、WebView2 原生窗口、STEP 导入及 Edge 操作验证通过。归档件与源码分开保存。

### 接手复测

- 按桌面环境安装依赖。源码启动前指定可信的 `PCB_THERMAL_NGSPICE` 绝对路径。在「选网与回流」核实端口及参考脚，在「工况与滤波」核实激励、仿真时长、步长及滤波器连接。保存的工程不会自动确认工况。
- `npm run test:si-spice -- --bldc` 和 `npm run test:si-board` 分别覆盖有限时窗和周期稳态。公开四层 BLDC 的 W → H_A，R3 为 100 Ω，C6 为 1 nF，20 kHz PWM，50 µs 窗口，最大步长 0.75 ns。Linux ngspice 44.2 与 Wine 运行的 Windows 控制台 41 均为基线 0.192306 mV、滤波后 0.016139 mV。该结果用于电路计算复核。实物信号、回流路径、板外闭合与器件参数仍需实测校准。
- 公开 BLDC 的混合激励示例使用 0–12 V 折线、2 MHz 及 0.08 A 峰值的正弦电流，保留 R3/C6，出口附加 100 nH 串联电感、220 pF 并联电容。工程复开后 2 µs 时窗内最强频点为 2 MHz。最大步长从 0.5 ns 减到 0.25 ns，峰值从 0.014874234 mV 变为 0.014874225 mV。端口和元件设置均为示例假设。
- 原生 Windows 验证入口为 `.github/workflows/windows-full.yml`。先验 Windows ngspice 的 SHA-256 和许可证，再核查归档成员，最后用 `scripts/smoke-exe.py --bldc-si` 经打包后的桌面接口导入真板并复核峰值。本次构建的归档及成品实测均已通过。EXE 和用户私板不纳入源码提交。
- 早期的[局部原生四叉树](native-thermal-window.md)和[板图 PWM 操作](si-board-transient.md)仍适用。下方 L3 及更早的交付信息保留作历史对照。

**接手位置**　GitHub [main](https://github.com/sunt26117-cmyk/PCB-thermal/tree/main)。Windows L 系列基于 K 版交接提交 `44902d1`。请先读[本轮状态](#l-版交接)和[大板复测](win64l-large-board.md)，再按需追溯[Windows K 版](win64k-pulse.md)。

## L 版交接

**历史交付为 Windows x64 L3 完整版。** [源码 fe943a8](https://github.com/sunt26117-cmyk/PCB-thermal/commit/fe943a8d8fb512f34752d37e8bcf30f2a9fb7276) · [下载完整 ZIP](https://github.com/sunt26117-cmyk/PCB-thermal/actions/runs/52632680887/artifacts/18191159732) · [构建与验证](https://github.com/sunt26117-cmyk/PCB-thermal/actions/runs/52632680887) · [成品数据与校验值](handoff/desktop/win64l3-exe.json)。GitHub Actions 下载需要登录且有保留期。解压后运行 `release/BLDC_PCB_Thermal_v1.0.exe`，核对标题 `v1.0 L3 · 完整版`。完整包内置 MKL、AMGCL、STEP 和 cuDSS，AMGX 使用单独的可信运行库。发布物与源码分开保存。

EXE 为 937,073,889 字节，SHA-256 为 `09bfbb9ef7b8a66cfbaab1f44acd5d3aff6fe0ec6cd339f93bf0bfc4ed2017fd`。在 PowerShell 中使用 `Get-FileHash -Algorithm SHA256 .\BLDC_PCB_Thermal_v1.0.exe`。整包与合并分卷的 ZIP 压缩方式不同，请优先核对 EXE。

同一源码已通过[桌面窗口和仿真](https://github.com/sunt26117-cmyk/PCB-thermal/actions/runs/52632680692)、[原生 CPU](https://github.com/sunt26117-cmyk/PCB-thermal/actions/runs/52632763151)和[通用检查](https://github.com/sunt26117-cmyk/PCB-thermal/actions/runs/52632680725)。本地前端 209/209。Windows Server 2022 两物理核用成品 EXE 对公开 BLDC 板通流 8 A、加热 2 s。两个工况均为智能加密、仅 CPU、自动选型和自动时间步。采样分子为观察到双线程的次数，分母为对应求解次数。

| 工况 | 热节点 | 非零元 | 前置稳态 | 瞬态主步 | 接受步 | 用时 | 板峰温 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 仅通流 | 655,627 | 4,565,857 | 11/11 | 70/70 | 35 | 55.81 s | 25.734 °C |
| 六颗 MOS 各加 1 W，铜边细化 | 1,095,276 | 7,587,654 | 13/13 | 336/336 | 168 | 210.61 s | 53.425 °C |

大算例含 4 次短步求解，最大步热平衡差 5.42 × 10⁻¹² W。两行工况不同，不能相除求加速比。成品另通过 WebView2 原生窗口、STEP 实体读取、3D 切层与恢复、工程库重启免重算和回收站还原检查。

**L3 更新**　桌面智能加密增加了[非整数边长比下的热源铜边细化](pcb2-focus.md#l3-热源铜边对照)。沿用实验开关，默认关闭。0.25 mm 基础格与 0.10 mm 铜图配对时，按实际交叠面积识别只覆盖条带或角部的铜，保留 4∶1 对齐时原有的热接触修正。初算和结果记录目标等级、实际小格尺寸与回退原因。参见[启动说明](win64l-start.txt)、[112 万节点性能对照](win64l-large-board.md#112-万热节点的单次冷启动)和[实板对照数据](handoff/desktop/pcb2-source-overlap.json)。

### L3 接手顺序

1. **大板内存与速度。** 先看 [182 万节点回退](win64l-large-board.md#182-万节点的内存回退实测)和[脱敏记录](handoff/desktop/pcb2-upper-budget.json)。2 s 仿真完成。前 4 次主步 AMGCL 后触发主存保护，随后 312 次对角预条件 PCG 均采到双线程。严格性能验收标记为回退。优先检查换步长时的旧层级释放、临时矩阵峰值和自动步长下限，保留现有内存保护。
2. **公开板温差与载流。** [R9](v24-blocks.md)在 0、10、35 A 下达到嵌套网格内部温差要求。继续跟进[固定网格留出工况与两档独立搜索](https://github.com/sunt26117-cmyk/PCB-thermal/actions/runs/52620945876)，分别验 20、36 A 及 150 °C 夹逼区间。此前[独立交叉对照](v24-cross-check.md)的 0.25 mm 公共场仍超 1 K，原规则参考未收敛。保留 `formal_pass=false`，禁止据此给出额定载流。
3. **真实硬件。** 继续在 4、8、16 物理核的 Windows 电脑及有独显的电脑上做同工况、同精度配对复测。当前两物理核成绩仅代表该环境，GPU 仍需实卡验证。不要把无显卡回退检查当成硬件测速。

PCB2 私有工程与逐格回放独立交付，未提交原图、工程或坐标。解压后用“工程 → 打开工程 JSON…”载入 `869664/standard.json`。选择“初算并推荐”后，在“高级设置 · 求解器与时间步”复核仅 CPU 和时间步，再点“运行电热耦合”。`1122462` 供加密对照，`1261848` 用于 L3 热源铜边复核。第三组仅实测标准档。私有板测试假设 8 A、六颗 MOS 各 1 W，不代表实际工况。

### L2 及更早版本记录

**Windows L2 完整版**　[`613b538` 构建](https://github.com/sunt26117-cmyk/PCB-thermal/actions/runs/52624994420) · [完整 ZIP](https://github.com/sunt26117-cmyk/PCB-thermal/actions/runs/52624994420/artifacts/18189326898) · [实测与校验值](handoff/desktop/win64l2-exe.json)。Actions 下载有保留期。解压后运行 `release/BLDC_PCB_Thermal_v1.0.exe`，窗口显示 `v1.0 L2 · 完整版`。937,066,011 字节，EXE SHA-256 为 `b96ec8cef82fd500618f1a0e04b4849c7878a0cb4736dca725d38cb987d526c8`。仅完整 ZIP 和分卷合并 ZIP 的压缩格式有差别，核对时优先使用解压后的 EXE 摘要。

本版通过 [Windows 桌面仿真](https://github.com/sunt26117-cmyk/PCB-thermal/actions/runs/52624995265)、[多核](https://github.com/sunt26117-cmyk/PCB-thermal/actions/runs/52624995301)和[通用检查](https://github.com/sunt26117-cmyk/PCB-thermal/actions/runs/52624995264)。在 Windows Server 2022 的两物理核上，成品自动选 CG 的 655,627 节点公开 BLDC 仅通流试验，前置稳态 11/11、主步 70/70 采到双线程，35 个接受步，2 s 工况用时 68.78 s。该试验没有六颗 MOS 的附加损耗。短线性自检三次中位单线程 2.18 s、双线程 2.72 s，初始化成本会影响短任务。实体窗口、L4 切换、项目重启后免重算恢复、回收站还原及 STEP 读取均已核验。

**L2 更新**　高精度越限探测在主步内存恢复后可重新启用原生多核。分开显示求解回退和缓存受限。工况分区在 3 倍铜图像素边界不再受浮点舍入影响，未分区时会解释是否因边长比、板框或开槽而保留原网格。[七组 PCB2 初算](pcb2-focus.md#从初算判断节点数)包含 112 万行的可复现设置，内存预检与运行时线程采样分开记录。

**L1 更新**　固定金属外壳开启高精度越限定位时，旧版虽有多核主步，额外的中点探测仍在单核求解。L1 给主步和探测分别分配原生分块 PCG，保留前置稳态 Schur 补，在运行详情分开显示实测线程。PCB2 追加外壳、100 mV 阈值的两核单次对照中，161 次主步与 131 次探测线性求解全部实测双线程，耗时从 454.87 s 降到 271.25 s，末态最大差 5.77×10⁻¹¹ K。[结果和复现](win64l-large-board.md#l1-追加对照--固定金属外壳和高精度越限定位) · [数据](handoff/desktop/pcb2-fixed-probes.json)。

**大板 CPU 的结论**　按用户提供的 PCB2 图纸重建通电 2 s、冷却 0 s 工程，电流假设为 8 A，六个器件各 1 W。两核 Linux x64 每档跑三次。旧版单线程中位 662.03 s，新版标准档 225.01 s，快速预估 168.31 s。标准档与旧版 162 个接受步逐项一致，2 s 原生温度最大差 9.08×10⁻¹¹ K。快速预估接受 65 步，末态最大差 0.001548 K。详见[数据](handoff/desktop/pcb2-pulse-l.json)。这些数字反映指定工况下的计算性能，原板实际电流、功耗和热边界须由工程确认。

**源码复核**　原生 Windows x64 的[九次速度对照](https://github.com/sunt26117-cmyk/PCB-thermal/actions/runs/52606090643)使用仓库公开的 100 mm 四层 BLDC，用户的 PCB2 仅本地运行。`fb5cad9` 通过[通用检查](https://github.com/sunt26117-cmyk/PCB-thermal/actions/runs/52611879357)、[Windows 桌面仿真](https://github.com/sunt26117-cmyk/PCB-thermal/actions/runs/52611879327)及[多核验收](https://github.com/sunt26117-cmyk/PCB-thermal/actions/runs/52611879272)。本地求解器检查 97/97，另有 11/11 原生内核检查和 205/205 前端测试。V24 的高分辨率对照单独列出。

### 使用和验证顺序

1. 选择智能加密、电热耦合、仅 CPU、自动时间步，勾选大板多核加速。2 秒通电不需要冷却时把冷却时间填 0。标准档用于复核，快速预估用于筛选。查看运行详情中的主步后端与实测线程数。CG 只表示算法。原生短步、前置稳态和越限探测有独立计数。[选型和实测](win64l-large-board.md) · [本机检查](windows-cpu-benchmark.md)。
2. 旧版上限为 70 万行或 600 万非零元。PCB2 重建输入有 144,944 个 XY 叶格、869,664 行、6,013,702 个非零元，两项都越界。新版可在 65 万至 300 万行、至多 2,400 万非零元范围内按线程和内存预算尝试 2、4、8 线程。使用旧 DLL、用户选择退出、亲和性或环境变量限制、内存不足时仍可能回退。看[工况加密](pcb2-focus.md)核对铜损集中区与原始网格。
3. 3D 视图可用右侧层按钮独显一层、恢复全部，拾取和色标随之改变。工程库保存在本机。更换电脑前请导出工程并备份原始附件，求解器原始输入和工程库 JSON 的用途不同。

### 交接任务进度

| 任务 | 本次范围与结论 |
|---|---|
| P0-A 局部与整板 | [Gerber 局部重采样](v24-source-patch.md)已接入指定工况的整板迭代。六窗最差差值降至 0.90 K 以内。[规则参考](v24-reference-stages.md)原始 0.50/0.25 mm 的 10 A 最大差仍为 8.573616 K。 |
| P0-B 150 °C 反推 | [R9](v24-blocks.md) 搜索区间最坏偏差 0.05625%，36 A 最大差 1.008164 K。[2,800 万行规则参考](v24-uniform.md)仍有局部误差。保留 `formal_pass=false`，载流上限仍待独立验证。 |
| P0-C Windows | [公开板九次验证](handoff/desktop/win64l-cpu-final.json)用原生 Windows x64 两物理核，标准档 2.66×，快速预估 4.63×。4、8、16 物理核的本机性能仍需对应硬件。 |
| P0-C GPU | [可选 AMGX](amgx-large-board.md)已接独立自检、桌面选择、同一步 CPU 回退和[配对基准](amgx-benchmark.md)。完整版内置 cuDSS，AMGX 使用可信外部库。K 版 RTX 5060 记录限于旧版与当时的网格，新版硬件速度和显存仍待实卡确认。 |
| P1 信号与标定 | [金属化槽的回流路径](si-plated-slots.md)、[PWM 波形比对](si-measurement.md)已实现。仍需真实连接器、回流、端接和示波器波形。热仿真须核对成品铜厚、孔铜、叠层、焊盘和实际损耗，详见[工况审查](thermal-input-review.md)。 |

- **交付边界**　浏览器单文件与 `thermal.zip` 保持 K 基线。使用 `npm run check:frozen-browser` 核对冻结物，在干净 checkout 中用 `npm run build:desktop && npm run check:desktop-kit` 核对新的桌面源码包。桌面代码与冻结压缩包不同步时，原 `check:solver-bundle` 仍会严格报差异。需要新版本时从源码构建，避免使用仓库中历史套件。Windows 完整构建为手动触发的 `windows-full.yml`，EXE 不进入 Git。

### K 版历史基线

**本轮范围**　Windows x64 本地完整版已构建，内置 MKL、AMGCL、cuDSS 和 CAD。可选 AMGX 运行库单独构建。EXE、构建缓存和大型场数据留在本机。请勿依赖旧版 `public/BLDC_PCB_Thermal_Windows_EXE_Kit.zip` 还原最新源码。旧版 [Light J 记录](HANDOFF-2026-12-29.md) 仅供追溯。

**本轮结果**　[局部重采样与载流预检](v24-source-patch.md)完成六窗独立对照，真板 150 °C 载流仍受正式参考网格内存预算限制。另见[焊盘位置复核](v24-pad-audit.md)和[本机多核、显存与主存回退记录](windows-hardware.md)。扩展 GPU 完成 637,882 节点重建脉冲同机逐点配对，详见[对照数据](handoff/desktop/pulse-reuse-win64.json)。下文为先前基线。

[单机 GPU 方案评审](gpu-solver-review.md)记录了选型依据。AMGX 已完成单卡 FP64 实验，混合精度与无矩阵求解尚未启用。

## 1. 在本地开始

在 Windows PowerShell 中使用 Git、Python 3.12 x64、Node.js 24 和 Bun。新目录执行以下命令。已有仓库先查看 `git status -sb`，在干净的 main 上执行 `git pull --ff-only origin main`，保留已有本地改动。

```powershell
git clone --branch main --single-branch https://github.com/sunt26117-cmyk/PCB-thermal.git
Set-Location PCB-thermal
git log -4 --oneline
py -3.12 -m venv desktop/.venv
$py = (Resolve-Path .\desktop\.venv\Scripts\python.exe).Path
$env:PYTHONUTF8 = '1'
$env:PCB_THERMAL_NATIVE_64BIT = '1'
& $py -m pip install -r desktop/requirements.txt
bun install --frozen-lockfile
& $py -B desktop/app_desktop.py
```

关闭应用后再执行后续测试。新开终端时需在仓库根目录重新设置 `$py` 和两个环境变量。WebView2 不可用时可给启动命令增加 `--browser`。STEP、NVIDIA 运行库及原生 AMGCL 分别参阅 [CAD 依赖](../desktop/requirements-cad.txt)、[GPU 依赖](../desktop/requirements-gpu.txt) 和 [AMGCL 构建](../desktop/amgcl/README.md)，基础 CPU 回归无需 GPU。

### 先验证开发环境

```powershell
$out = Join-Path $env:TEMP ("PCB-validation-" + [guid]::NewGuid())
New-Item -ItemType Directory -Path $out | Out-Null
& $py -B solver/verify_v24_transfer.py --self-test
& $py -B solver/verify_raster_tree.py
& $py -B solver/verify_v24_accuracy.py --self-test
& $py -B desktop/verify_project_library.py
& $py -B desktop/verify_runtime.py
npm.cmd run lint
$tests = (Get-ChildItem public/web/*.test.ts).FullName
node --import tsx --test --test-isolation=none $tests
```

前三项已在交接时于 Linux 复跑通过，包括 54 组有序四叉树对照和小板双栅格自检。以上小算例不覆盖真实大板精度。输出文件使用新路径，尤其是 V24 的 `--report` 和 `--capture`，避免覆盖结果。以下命令均在同一 PowerShell 会话运行。

## 2. 已完成的功能与验证范围

| 状态 | 内容 | 源码或说明 |
|---|---|---|
| 已实现 | Xpedition 模态 G02/G03、A/R 与 I/J、往返槽、PTH/NPTH、孔径统计、镀铜槽的电导和热容。孔铜厚度仍由工艺单提供 | [钻孔与网格](desktop-excellon-steady.md) · [镀铜槽](plated-slots.md) |
| 已实现 | 共享 XY 四叉树、2:1 平衡、金字塔构树、热源铜边与工况分区、稳态迭代初值复用 | [构树](raster-tree.md) · [稳态实测](desktop-steady-check.md) |
| 已实现 | 固定负载下逐颗元件 P(T) 插值与反馈。查表温度可取焊盘或结温，表外取端点并提示。单张表不能识别不同负载下各管的基准损耗 | [使用说明](device-power-table.md) · [CSV](device-power-example.csv) |
| 已实现 | 本地工程分类、检索、预览、复制、回收站、恢复及 JSON 迁移。大型温度场和完整波形按需重算 | [工程库](project-library.md) · [后端](../desktop/project_library.py) · [界面](../public/web/project-library-ui.js) |
| 已实现，待实测 | 多路异频 PWM、互感和互容、共地与接收端滤波。金属化槽已加入提取，仍需核对端接与实测波形 | [PWM 与滤波](si-mixed-pwm.md) · [回流敏感性](si-loop-sensitivity.md) |

历史版本的三次重要提交为 `44443f2`（钻铣、网格及稳态）、`3e33dae`（工程库和 P(T)）、`ce3a437`（独立 Windows 验证）。工程库默认位于 `%LOCALAPPDATA%\PCB-Thermal\projects.sqlite3`。迁移用户工程可导出 JSON，整库备份须先关闭程序。仓库不包含个人工程库。

[Windows 专项运行 52534485580](https://github.com/sunt26117-cmyk/PCB-thermal/actions/runs/52534485580) 的两个任务均通过。环境为 Windows Server 2022 x64、Python 3.12.10，GPU 禁用。工程库 7/7，工作台 166/166，求解器 11 组通过。无头 Edge 实测桌面服务重启、中文路径、功耗表、PWM 参数及工程恢复。演示板 Q1_UH 焊盘 92.499 °C、查表 0.85624 W。该结果与下文 BLDC 真板工况分开记录。

[旧综合流程](https://github.com/sunt26117-cmyk/PCB-thermal/actions/runs/52534485558) 在 Linux 与 Windows 都因 `public/thermal.zip` 与当前求解器不同步而失败。桌面源码验证看 [windows-desktop.yml](../.github/workflows/windows-desktop.yml)。L 版已将冻结物核验与桌面源码测试分开。用 `npm run check:frozen-browser` 检查浏览器基线。桌面验证必须使用当前源码。

## 3. V24 基准和五份交接数据

实板夹具为 [Gerber_无刷驱动_2026-12-25.zip](../fixtures/gerber/Gerber_无刷驱动_2026-12-25.zip)，100 × 100 mm、四层、307 个金属化孔。SHA-256 为 `cc2ffb404d876df493a10e06c10501db216d11221bfc951b9cc5c7ebd105cb8d`。板材厚 1.6 mm，各层铜厚 35 µm，环境 25 °C，顶、底、侧换热系数 12、10、8 W/(m²·K)。Q1–Q6 位于顶层，各按 4.5 × 4 mm 矩形均匀注入 1 W，VIN 稳态 10 A。**PCB 最高温度限制 150 °C 由用户指定**。厚度、注热面积、功耗和换热系数为对照假设，未用制造数据和实测温度校准。

| 历史数据 | 用途和限制 |
|---|---|
| [六窗逐点数据](handoff/desktop/v24-transfer.json) | 100 µm 电、热铜图的整板解与各自 25 µm 窗口参考对照。铜边加密后热节点 988,771 → 1,101,436，最差逐点温差 23.309 → 9.830 K，最差峰温差 5.480 → 1.043 K。更新后最差窗口为 Q5。固定边界和焦耳热的局部细化可到 0.718 K，未回写整板。 |
| [150 °C 载流搜索](handoff/desktop/ampacity-150C.json) | 100 µm 共用铜图，未开热源铜边及工况分区，15 次试算得到 35.153575–35.162510 A。记录了所有试算端点和计时。 |
| [开启铜边的单点复核](handoff/desktop/ampacity-edge-check.json) | 同一 35.153575 A 下峰温 149.96250 → 149.56220 °C，变化 0.40030 K。加密后的上下限尚需重新搜索。 |
| [仅在铜上注热](handoff/desktop/copper-only.json) | 10 A 时峰温 101.29004 → 95.13735 °C，相差 6.15269 K。工程默认与基准的注热方式可能不同，固定 `copperOnly` 后再比较网格。 |
| [Windows 多核摘要](handoff/desktop/windows-grid-summary.json) | 来自上述 Actions 的 grid.json。10 万节点、2 个物理核，MKL-Pardiso 1T 0.3545 s、2T 0.3240 s，约 1.09 倍。AMG 迭代路径有回退。未验证用户电脑或实体 GPU。 |

上述前四份是既有桌面诊断的归档。正式 [V24 比较脚本](../solver/verify_v24_accuracy.py) 使用 **50 µm 电铜图、25 µm 热铜图**，与 100 µm 共用铜图的工程试算分开比较。[规则网格历史对照](v24-q3.md) 用 0.50 和 0.25 mm 热步长，10 A 下最大温差 8.5736 K、P95 0.3927 K、峰温差 3.1775 K。参考解本身尚有明显网格敏感性。按 [预算预检](v24-mesh-cost.md)，双栅格默认四叉树约 594 万热节点，估算 10.818 GB。请先在本机预检。

## 4. 历史任务清单与验收要求

以下复选框保存 K 之前的验收要求。请按[本轮进度](#l-版交接)判断哪些工作仍需推进。原验收条件保留，工程对照、离线诊断和小板自测都不能替代正式验收。

### P0-A　规则参考收敛、局部细化与整板反馈

- [ ] 先复现 [六窗对照](v24-transfer.md) 和规则参考差异。记录同一位置的温度、原生峰温、P95、热点位置和每层热量。Q3 用于追溯规则网格差异，Q5 是开启热源铜边后的主要误差点。核对六颗 MOS 的真实散热焊盘、网络归属及热源投影，几何与网格试验分开做。
- [ ] 为每颗 MOS 输出实际叶格分布图，标出铜边、FR-4 缝、孔、热源和热流集中区。分档统计 25/50/100 µm 及更粗叶格的覆盖面积。比较前后是否把关键区域细化，检查所有共面层级差 ≤1。
- [ ] 评估从 Gerber 局部重采样到 25 µm，外部保留较粗网格。云端已做读图探针，在每个 6 mm 窗口外扩 0.8 mm，以 4 倍超采样生成四层 304 × 304 栅格。去掉四周各 32 像素后，与 [六窗夹具](../fixtures/gerber/v24-windows.npz) 的原始覆盖字节差异均为 0。只验证了这块板的取样。窗口位置按夹具中的 `Qn_box` 读取，Q6 有特殊偏移。
- [ ] 处理窗口重叠、边界截断、Y 轴方向、跨窗过孔、同一铜岛判定和分辨率交界。严格按四邻域共享边导通，保留 1–2 圈 Halo 和 2:1 平衡，跨缝铜通道为零。校验覆盖面积、热容、面热流守恒、主矩阵 SPD、散热锚点与延迟修正收敛。超预算要记录原因，避免整板最细分辨率浮点辅助阵列。
- [ ] 把细化区域接入整板方程和电热 Picard，重新计算功耗与温度反馈。投影每列归一，功耗 `q = M h`，电温回传 `T = T_amb + Mᵀ θ`。固定窗口温度只能用于诊断。优先保持原工况可复现，并补充明确的启用状态、回退原因及关闭开关时的等价回归。

改动入口为 [构树](../solver/adaptive/quadtree.py)、[拓扑](../solver/pcbthermal/raster_topology.py)、[面热导](../solver/adaptive/interfaces.py)、[投影与热容积分](../solver/adaptive/projection.py)、[装配与预算](../solver/adaptive/coupled.py)、[电热外循环](../solver/electrical/coupling.py)。当前 `verify_v24_transfer.py` 中的 `Parent` 固定为 1000 × 1000、100 µm，窗口固定放大 4 倍。扩展时要根据物理坐标与 pitch 转换并保留旧 NPZ 兼容性。

### P0-B　150 °C 载流反推

- [ ] 用相同的板域、电网络、功率、铜图、换热边界和板温约束分别搜索参考网格及候选四叉树。每次试算都核对收敛、功率平衡和实际热点。保持 0 A 下六颗 MOS 仍合计发热 6 W。
- [ ] 复用 [搜索逻辑](../solver/electrical/ampacity.py) 与 `verify_v24_accuracy.py` 的 `interval`、`current_error`。通过端和超限端必须跨越 150 °C，各区间宽度 ≤0.01 A，按两组区间交叉端点计算最坏相对差 ≤2%。单点复核和未收敛的区间不能代替搜索。
- [ ] 正式门槛还包括最大温差和原生峰温差各 ≤1 K、热容相对差 ≤1e-10、功率投影误差 ≤1e-12 W、稳态热平衡残差 ≤1e-6 W。规则参考稳定且全套报告 `status=pass`、`formal_pass=true` 后再关单。若预算或参考精度不足，保留原因和未验证状态。

### P0-C　Windows 实机适配，可与精度工作并行

- [ ] Windows 10/11 x64 上做 4/8/16 核分档，记录实际后端、使用核数、内存、耗时中位数和相同输入的温差。10 万节点测试与大板端到端测试分列。按 [CPU 基准说明](windows-cpu-benchmark.md) 运行。
- [ ] 对照 [8 A、5 s 脉冲](desktop-pulse-v24.md)。仓库重建案例约 63.8 万行，原约 65.6 万节点慢算例未保存完整输入。取得原请求后用 `--request` 复测。分段记录建网、装配、预条件、求解、结果输出及峰值 RSS。
- [ ] 配有 NVIDIA 的 Windows 机器按 [cuDSS 说明](gpu-extended.md) 做真机对照，比较场、峰温、压降、功耗、越限和显存。无 GPU、驱动缺失、显存不足时另测 CPU 回退。GPU 任务发生回退时仅报告回退结果。
- [ ] K 版已在本机完成成品启动和求解。仍需在干净系统核验 WebView2、STEP、DLL 加载和历史“序数 380”启动问题。

### P1　信号、标定和发布

- [ ] 按 [信号回路复核](si-loop-sensitivity.md) 核对真实回流路径和连接器，采集滤波前后波形，验证 PWM 串扰极性、峰值与采样时刻。补齐金属化槽信号几何支持。
- [ ] 根据 [工况审查](thermal-input-review.md) 核对成品铜厚、孔铜、实际叠层、封装热阻与接触面积。负载变化时如需逐管损耗随支路电流同步更新，需要额外的器件负载数据。
- [ ] 将浏览器包冻结与通用 CI 的一致性检查分开决策，未经确认不重建浏览器或安装套件。

**历史清单的后续进展**　现已实现[局部重采样](v24-source-patch.md)、[六窗可视化](v24-source-quadrants.md)、[独立载流搜索](v24-blocks.md)、[多核复测](windows-cpu-benchmark.md)和[可选 GPU 对照](amgx-benchmark.md)。下面的命令保留用于复现旧工况。当前 Windows 使用说明见[完整版起步指南](win64l-start.txt)。

## 5. 复现命令

先跑预检和两套 100 µm 工程基准。下面的捕获会实际运行两次整板耦合并生成 NPZ。若只需看历史数据，直接阅读第 3 节的 JSON。

```powershell
& $py -B solver/verify_v24_accuracy.py --suite full --preflight --reference-solver cg --limit-C 150 --max-A 100 --report "$out/preflight.json"
& $py -B solver/verify_v24_transfer.py --capture --board "$out/base.npz" --other-board "$out/detail.npz"
& $py -B solver/verify_v24_transfer.py --board "$out/base.npz" --other-board "$out/detail.npz" --report "$out/windows.json"
& $py -B solver/verify_steady_recycle.py --bldc ampacity
& $py -B solver/verify_steady_recycle.py --bldc steady --current-A 35.153574624847764 --source-edge-detail
```

正式比较耗时较长，分别检查报告。预检只检查细网参考的预算和拓扑。仅当资源足够且参考结果具备收敛性时再进行完整比较。

```powershell
& $py -B solver/verify_v24_accuracy.py --suite full --reference-solver cg --rated-only --report "$out/rated.json"
& $py -B solver/verify_v24_accuracy.py --suite full --reference-solver cg --limit-C 150 --max-A 100 --report "$out/full.json"
```

Windows 真机可分开执行以下命令。CPU 测试在桌面目录查找虚拟环境，GPU 两行仅适用于已安装可信 CUDA/cuDSS 运行库和驱动的 NVIDIA 机器。

```powershell
.\desktop\benchmark_cpu.bat --repeats 3 --report "$out/grid.json"
.\desktop\benchmark_cpu.bat --pulse --repeats 3 --report "$out/pulse.json"
& $py -B solver/verify_gpu_extended.py --native
& $py -B solver/verify_gpu_extended.py --native --board
```

复跑 Windows 专项的求解器部分和工程库联调。界面测试额外使用 Playwright 与本机 Edge，并在临时工程目录中启动两次桌面服务。涉及热网格和边界改动时，还应跑最后一组回归。

```powershell
$suites = 'power_table','thermal_inputs','scheduled_power','electrical','excellon','slot_thermal','slot_electrical','raster_tree','steady_recycle','core','submodel'
foreach ($suite in $suites) {
    & $py -B "solver/verify_$suite.py"
    if ($LASTEXITCODE) { throw $suite }
}
& $py -m pip install playwright
& $py -B desktop/verify_project_ui.py --out "$out/ui"
foreach ($suite in 'adaptive','boundaries','enclosure','tree_balance','geometry_4d1') {
    & $py -B "solver/verify_$suite.py"
    if ($LASTEXITCODE) { throw $suite }
}
```

## 6. K 版接手指令与设备记录（历史）

> 从 main 继续。先检查分支、未提交改动和远端版本，保留工作区和 stash。确认当前历史包含 K 版开发提交 `d86e53f`。读完本文件、[实测基线](win64k-pulse.md)、[AMGX 构建说明](amgx-build.md)和[局部重采样](v24-source-patch.md)。先复用已验证的后端，优先补齐桌面 AMGX 接入。向用户分开报告源码测试、成品测试与未验证项。

### 可复用的工作

- K 完整版位于原开发机 `desktop/dist/win64k/full/BLDC_PCB_Thermal_v1.0.exe`。已内置 cuDSS、AMGCL、MKL 和 STEP 支持。左栏共享几何与 P(T) 入口、单行热源和双列测点已完成。前端 182 项、后端 22 次回归通过。
- AMGX 2.5.0 FP64 已在 RTX 5060 Laptop 上实测。入口为 `solver/electrical/transient_backend.py` 和 `solver/electrical/amgx_backend.py`，实验请求使用 `electrical.quadtree_amgx=true` 与 `amgx_reuse="resetup"`。需显式选择扩展四叉树 GPU。不要同时开启 cuDSS 专用的 `cudss_refine_reuse`。前端已能显示实际后端，尚无 AMGX 选择入口，K 版未内置 AMGX DLL。
- 以 [637,882 节点重建输入的配对记录](handoff/desktop/pulse-reuse-win64.json) 为起点。源码单次计时为原 cuDSS 193.92 s、优化 cuDSS 96.95 s、AMGX 100.52 s。K 版 EXE 经本机 API 实测 cuDSS 94.43 s。该输入与原始约 65.6 万节点慢算例有区别，不能外推为其他显卡或大板的通用提速比。

### K 版提出的接续建议（历史）

1. 先在原机器验证 AMGX 自检。仅在已配置的可信目录发现兼容运行库时允许桌面端选择。检查 `desktop/app_desktop.py`、`public/web/electrical-utils.js`、`public/web/solver-choice.js` 和打包脚本。建议先支持独立可选运行库，处理同名 CUDA DLL 冲突，避免旧工程自动切换后端。
2. 同一张卡串行复测，使用相同网格和接受步序。比较多次端到端中位数、显存、主存、全场、越限、压降、铜损与平衡。覆盖缺库、不收敛、预算拒绝和同一步 CPU 回退。保留 FP64 真实残差检查和原保护阈值。超过 70 万节点尚未验收，不直接扩围。
3. V24 六窗相对冻结局部参考的最差逐点误差已从 23.31 K 降至 0.90 K 以内。局部重采样已进入整板迭代。优先解决正式参考网格的内存需求及独立收敛验证，随后再跑 150 °C 正式载流搜索。该工作与 GPU 性能测试分开验收。

### 原开发机的快速自检

以下目录为本机已验证路径，不写入产品默认配置。其他电脑按构建说明准备对应架构的运行库。仓库不含本机 EXE、外部 DLL 或未压缩的场数据。

```powershell
Set-Location D:\Codex\PCB-Thermal
$py = (Resolve-Path desktop/.venv/Scripts/python.exe).Path
$env:PYTHONUTF8 = '1'
$env:PCB_THERMAL_NATIVE_64BIT = '1'
$env:PCB_THERMAL_AMGX_ROOT = 'D:\Codex\pcb-accel-lab\amgx-build\cuda\bin'
$env:PCB_THERMAL_CUDA_ROOT = 'D:\Codex\pcb-gpu-lab-1228\lib'
$env:PCB_THERMAL_AMGCL_ROOT = 'D:\Codex\v24-49ffa34\hw\current-amg'
$env:PCB_THERMAL_CAD_ROOT = 'D:\Codex\pcb-5s-69f74dc\si-product\ecu\vendor'
& $py -B solver/verify_amgx_backend.py --native
if ($LASTEXITCODE) { throw 'AMGX 自检未通过，请核对运行库和设备' }
```
