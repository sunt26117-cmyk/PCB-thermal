# PCB Thermal 桌面版 · 本地开发交接清单

**接手位置**　GitHub [main](https://github.com/sunt26117-cmyk/PCB-thermal/tree/main)。Windows L 版基于 K 版交接提交 `44902d1`。请先读[本轮状态](#l-版交接)和[大板复测](win64l-large-board.md)，再按需追溯[Windows K 版](win64k-pulse.md)。

## L 版交接

- **大板 CPU**　超过 65 万节点的智能电热耦合已经增加 2、4、8 线程的原生 AMGCL 路径，含短步、前置稳态、独立的越限探测缓存和实际线程统计。PCB2 的 869,664 行真板重建工况，K 单线程 2,134.32 s，L 标准 703.07 s，快速 556.21 s。详见[基准、假设和复现命令](win64l-large-board.md)。测量用两核 Linux 配额，ZIP 和完整场仅本地保存。
- **GPU**　[可选 AMGX](amgx-large-board.md) 已接独立子进程自检、桌面选择、同一步 CPU 回退和[配对测试工具](amgx-benchmark.md)。需显式指定可信运行库。K 版 RTX 5060 记录限于旧版本与当时的网格，L 的扩围需要 NVIDIA Windows 硬件重新核验。
- **交互与信号**　2D 与 3D 共用层选择。3D 可独显一层、切回全部，拾取和色标跟随。补了[金属化槽的信号与回流路径](si-plated-slots.md)。PWM 的实测回路端接、连接器和波形标定仍需硬件数据。
- **V24**　先读[同几何规则参考](v24-reference-stages.md)、[整板分块](v24-blocks.md)和[局部复核](v24-block-windows.md)。规则 0.50 与 0.25 mm 的最大差为 8.573616 K，主要来自固定器件的注热响应。**在满足正式参考条件前，35.16 A 仅属历史试算。** 150 °C 限值针对 PCB 最高温度。各网格必须独立搜索、核验热平衡及投影，保持区间宽度与最坏交叉端点门槛。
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
| 已实现，待实测 | 多路异频 PWM、互感和互容、共地与接收端滤波。带金属化槽的信号分析仍有限制 | [PWM 与滤波](si-mixed-pwm.md) · [回流敏感性](si-loop-sensitivity.md) |

最近三次源码提交依次为 `44443f2`（钻铣、网格及稳态）、`3e33dae`（工程库和 P(T)）、`ce3a437`（独立 Windows 验证）。工程库默认位于 `%LOCALAPPDATA%\PCB-Thermal\projects.sqlite3`。迁移用户工程可导出 JSON，整库备份须先关闭程序。仓库不包含个人工程库。

[Windows 专项运行 52534485580](https://github.com/sunt26117-cmyk/PCB-thermal/actions/runs/52534485580) 的两个任务均通过。环境为 Windows Server 2022 x64、Python 3.12.10，GPU 禁用。工程库 7/7，工作台 166/166，求解器 11 组通过。无头 Edge 实测桌面服务重启、中文路径、功耗表、PWM 参数及工程恢复。演示板 Q1_UH 焊盘 92.499 °C、查表 0.85624 W。该结果与下文 BLDC 真板工况分开记录。

[旧综合流程](https://github.com/sunt26117-cmyk/PCB-thermal/actions/runs/52534485558) 在 Linux 与 Windows 都因 `public/thermal.zip` 与当前求解器不同步而失败。桌面源码验证看 [windows-desktop.yml](../.github/workflows/windows-desktop.yml)。只改文档不会触发此专项。保留浏览器冻结决策，后续单独处理打包策略。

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

下列清单保留原始验收要求，勾选状态早于 K 版。请先对照第 6 节的实测结果，仅推进尚未覆盖的部分。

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

**停工点**　已存在 `source_edge_detail` 和 `load_focus`。新想法 `source_patch_detail`、六窗网格可视化脚本、独立载流区间脚本和 Windows CPU/GPU 一键联测脚本都还没有实现。现有脚本如下。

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

### 建议接续开发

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
