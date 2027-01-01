# 桌面工程索引与验收记录

[当前状态清单](solver-current-status.md) · [网格、数学与求解架构](solver-algorithms.md) · [当前交付与开发交接](HANDOFF.md)

Windows 完整版基线为 `c9194b5`，下表另含之后的源码改动。遇到具体问题先查所在行，确认当前工程的请求和实际求解结果，再阅读相应函数。旧版本包、评估计划和某次测试通过记录都有各自的适用范围。

## 按问题定位

| 工作项 | 最短代码路径 | 判断依据与复核 |
| --- | --- | --- |
| 导入 Gerber、钻孔、板框、槽 | `solver/intake.py` → `engine.board` → 热、电、信号分别消费板图 | [钻孔与槽](plated-slots.md)，`verify_excellon.py`。钻孔记录、金属化孔、槽壁、网格边段是不同计数。 |
| 载流反推降阶 | `solver/ampacity_rom.py`、`electrical/ampacity_proposal.py`、`verify_pcb2_ampacity_rom.py` | [第三期使用说明与 PCB2 对照](ampacity-rom.md) |
| 电热耦合降阶 | `solver/coupled_rom.py`、`coupled_basis.py`、`verify_pcb2_coupled_rom.py` | [第二期使用说明与 PCB2 对照](coupled-rom.md) |
| 线性热降阶与重复仿真 | `solver/thermal_rom.py`、`thermal_krylov.py`、`thermal_rom_cache.py` | [第一期使用说明与 PCB2 对照](thermal-rom.md) |
| 热源注入、查表、结温 | `public/web/app.js` → `solver/source_pads.py`、`physics_nonlinear.py`、`thermal_ports.py` | [功耗表](device-power-table.md)，`verify_power_table.py`。核对表格温度是焊盘还是结温，`copperOnly` 控制注热面积。 |
| 自动整板与局部细窗 | `public/web/hybrid-patch.js` → `solver/engine.py` → `submodel.py` 或 `electrical/coupling.py` → `adaptive/mixed_primary.py` | [四种入口清单](solver-current-status.md)。用 `mixed_mesh.active`、`reason`、`auto_hybrid.scope` 识别实际路径。 |
| 网格过密、断网或异常压降 | `adaptive/mixed_board.py`、`current_sections.py`、`flow_audit.py`、`electrical/mixed_dc.py` | [网格分配](solver-algorithms.md#grade)，[电位差与槽壁](solver-algorithms.md#physics)。检查实际步长、极短边、各层连通、电流守恒及电功耗。 |
| 时间推进、反推与越限 | `nonlinear_step.py`、`adaptive_time.py`、`electrical/events.py`、`ampacity.py`、`adaptive/mixed_ampacity.py` | [时间积分](solver-algorithms.md#modes)。以接受的内部步和电流切换时刻为准。反推读 `ampacity.status` 和 `allowable_A`，预览试算电流不等于安全上限。 |
| 计算慢、线程与显存 | `progress.py`、`adaptive/mixed_backend.py`、`adaptive/native_amg.py`、`public/web/solver-choice.js` | [实际求解与复用](solver-algorithms.md#reuse)，[硬件](windows-hardware.md)。看分阶段数据、实际后端和线程采样，单次 CG 记录不可当作全程累计。 |
| 板上串扰与滤波 | `public/web/si-board-*.js` → `solver/signal_integrity/__init__.py` → `board_routes.py`、`board_transient.py`、`spice.py` | [板图端口](si-board-transient.md) · [自定义激励](si-stimulus.md) · [ngspice](si-spice-engine.md)。与热仿真独立，先核对参考回路和端接。 |
| STEP、壳体与板层 | `desktop/app_desktop.py` → `solver/ecu_step.py`、`ecu_thermal.py`；显示在 `public/web/ecu-model.js`、`viewer3d.js` | `verify_ecu_step.py`、`desktop/verify_layer_ui.py`。模型显示、坐标变换和参与求解的热边界须分别检查。 |
| 本地工程与结果 | `public/web/state.js`、`project-library*.js` → `desktop/project_library.py` | [工程库操作](project-library.md)，`desktop/verify_project_library.py`。确认结果属于当前工程版本，独立电学网格预览只在本次运行保留。 |
| 桌面发布 | `desktop/BLDC_PCB_Thermal.spec`、`.github/workflows/windows-desktop.yml`、`windows-full.yml` | 按源码提交号核对原生 Windows 验证和产物清单。本轮使用 [Windows x64 完整构建](https://github.com/sunt26117-cmyk/PCB-thermal/actions/runs/53071569826)，发布状态及 SHA-256 见[开发交接](HANDOFF.md)。仓库旧 ZIP 保持原样。 |

## 非线性为什么变慢

最新整板混合电热对照见 [PCB2 温变铜热导复测](solver-current-status.md#pcb2-逐层温变铜热导对照)。先看 `mixed_mesh.active`、两域后端及回退，再查每步迭代轮数、热增量回代、电网参考分解和 PARDISO 各阶段的计数。下方保留早期微型测试，不能直接套用到 51 万节点整板。

界面 `chkNonlinear` 的事件处理器会切到实际负载直算。若未配置铜导热温漂、辐射、自动自然对流或器件功耗模型，还会自动勾选 `copperK`。有器件表时应先核对各子项。电热任务的焦耳热迭代由电网络独立触发，关闭铜**热导率**温漂不会同时关闭铜**电阻率**温漂。

复测命令为 `python -B solver/verify_nonlinear_reuse.py`。以下为离线两层直槽板，10 × 8 mm，4 A，35 mW 热源，30 ms，950 个热节点，快速档与 SuperLU。固定相同的 8 个内部步用于排除步长干扰。本测试没有评价自动时间步的速度。

| 额外反馈 | 前置稳态 / 瞬态 Picard 轮数 | 瞬态热矩阵构建 / 复用 | 全程热分解 / 复用 |
| --- | ---: | ---: | ---: |
| 焦耳热，或仅打开总开关并手动清空子项 | 12 / 18 | 3 / 15 | 4 / 26 |
| 器件功耗逐点查表 | 13 / 18 | 3 / 15 | 4 / 27 |
| 铜导热率逐层随温度变化 | 12 / 18 | 18 / 0 | 5 / 25 |
| 自动自然对流 | 11 / 18 | 18 / 0 | 14 / 15 |
| 独立辐射 | 11 / 18 | 18 / 0 | 29 / 0 |

功耗查表主要改变右端热源，温变导热率改变左端系数。表中温变铜导热工况原先分解 30 次。现在仍按当前温度更新矩阵，尝试借用旧分解做回代和残差修正。失败时按当前矩阵重新分解。诊断中的「冻结分解复用」属于总复用次数，「残差修正」是追加回代次数。分解次数之比不能直接当作耗时加速比。大板迭代法另看预条件层次建立与复用次数。

## 显示与验收

- 桌面端 `progress.publish_mesh` 通过任务号和网格版本传到 `desktop/app_desktop.py`，再由 `public/web/thermal-mesh.js` 和 `canvas2d.js` 在 2D 主图绘制。主动回退时清除已失效的预览。重新打开本地工程后，独立电学摘要不借用旧热窗口。附加复核窗与整板主网格分开显示。
- 主图大网格通过 16 × 16 分区按视口筛选绘制内容。PCB2 纯热网格共 159,998 个单元。在测试视口中，1、4、8、16、32 倍下需提交的单元数分别为 159,998、13,930、6,956、2,047、1,593。抽查没有漏画可见单元。该数据描述绘制量，不能直接换算帧率或求解加速。

- 自动混合网格窗口提供滚轮锚点缩放、拖动平移、加减按钮、双击或按 0 复位。支持键盘加减键、方向键和 Home。范围为 100% 至 12,800%。换层、换场保持视口，换窗口重新适配，色标按当前层完整场固定。
- `scripts/smoke-hybrid-zoom.py` 通过真实小板求解结果测量画布像素。运行示例为 `python scripts/smoke-hybrid-zoom.py --browser /usr/bin/chromium --screenshots output`。此测试需要 Playwright 和 Chromium，不增加求解依赖。
- 本轮 Chromium 156 实测冷态直流与电热两种视图。338% 显示时，槽宽从 160 增到 542 像素。滚轮锚点偏差 0.46 像素。拖动、切层、切换视图、复位和色标检查通过。另用 PCB2 四层纯热场查看整板及槽壁细节。
- [桌面网格验收台账](solver-current-status.md)记录数值结果、使用的实际工况、未完成验证和复现命令。板图数据与用户工程不要写入通用测试夹具。
