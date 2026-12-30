# 智能热网格远处铜边合并试验

阶段一已在两块真实布图上完成[逐步验收](#逐步验收)。四层 BLDC 和双层 Chibi 的最大逐格温差分别为 0.304143 K 和 0.014979 K。两组负载均为试验设定，结果用于比较网格，尚无实物测温校准。

同一块 BLDC Gerber、同一组 8 A / 2 s 脉冲参数，启用远端铜边合并后，单次计算从 201.73 s 缩短至 150.17 s（1.343 倍，节省 25.56%）。四个铜层在 2 s 时逐格比较的最大温差为 0.304143 K。算例按 Gerber 重建，层叠、接触与金属外壳采用假设参数，缺少原始工程及硬件测温校准。

## 开关与保护

在桌面「电热耦合 → 智能加密 → 网格检查与实验细化」勾选「合并远处铜边网格（实验）」。在 CPU 智能耦合请求中设置 `electrical.adaptive_mesh.net_coarsen=true`，默认关闭。要求导入完整 Gerber、矩形板、共用铜图拓扑，普通与额外细化上限均设为 2，实际额外细化可为 1 或 2。支持脉冲和稳态。手动过孔加密、局部窗口、load_focus、balanced_focus、source_patch_detail 等冲突设置会阻止合并。

每次只合并一代四个同级叶格，并保持 2:1 邻接平衡。完整候选区域须避开板边、端口、热源、测点、过孔及热接触。此次载流区和高铜耗区的保护距离分别为 4.8 mm、6.4 mm。栅格和矢量铜图检查排除可能跨铜岛、跨网络或局部几何复杂的母格。合并保留电网格及焦耳热投影，并校验铜面积、面间铜宽及并联垂向热导。BLDC 共核实 78 个网络，合并 14,117 组。97 个接受子步的最大温差指标为 0.2331 K。指标达到 1 K、缺少观测、接近设计限值或合并求解未收敛时，按原网格复算。

## BLDC 计算量与精度

| 单次测量 | 原智能网格 | 合并 |
|---|---:|---:|
| XY 叶格 | 174,112 | 131,761 |
| 板热节点 | 1,044,672 | 790,566（−24.32%） |
| 电节点 | 1,571 | 1,571 |
| 热网格准备 / s | 2.84 | 7.23 |
| 瞬态前阶段（含稳态）/ s | 44.10 | 39.13 |
| 瞬态与结果整理 / s | 152.60 | 101.74 |
| 总耗时 / s | 201.73 | 150.17 |
| 稳态迭代 / 接受子步 | 18 / 97 | 18 / 97 |

时间取自各一次 engine.run，均含同一辅助脚本额外捕获原生温度场及掩膜的开销；入口解压在计时前完成。瞬态前阶段包含稳态以外的准备工作。合并准备本身耗时 4.35 s，主要节省发生在瞬态与结果整理。

| 结果 | 原智能网格 | 合并 |
|---|---:|---:|
| 瞬态原生板峰温 / °C | 63.080690 | 63.080821 |
| L4 trace（LV）/ °C | 51.907863 | 51.908057 |
| L4 strip（GND）/ °C | 34.936784 | 34.936823 |
| L4 upper（LW）/ °C | 29.150021 | 29.150003 |
| 最大压降 / mV | 230.76294 | 230.76306 |
| 端点回路电阻 / mΩ | 28.845368 | 28.845383 |
| 端点铜损 / W | 1.8461035 | 1.8461045 |
| 最大热平衡残差 / W | 1.37×10⁻¹³ | 9.39×10⁻¹⁴ |

三个测点均取 2 s 时的 0.1 mm 方形区域均温。两次计算均收敛且未越限，端点焦耳热投影误差分别为 2.22×10⁻¹⁶ W 和 0 W。

| 2 s 原生场绝对温差 / K | L1 | L2 | L3 | L4 |
|---|---:|---:|---:|---:|
| 最大值 | 0.304143 | 0.038288 | 0.059063 | 0.280743 |
| P99 | 0.015237 | 0.005379 | 0.006398 | 0.008126 |

每层按共同整数网格把 174,112 个原叶格映射至对应候选叶格，四层均有零格超过 1 K。上表给出端点温差，下方另列每个接受子步的双解实测。合并面温度变化指标仅用于触发复算，无法给出格内连续温度的误差上界。

旧版保护区试验的最大指标为 2.2434 K，触发原网格复算。首轮开销 152.44 s，含复算共 349.88 s，最终恢复 1,044,672 个板热节点。三个原始报告分别为[基准](handoff/desktop/bldc-net-original.json)、[合并](handoff/desktop/bldc-net-merged.json)及[旧版复算](handoff/desktop/bldc-net-recheck.json)。

## 逐步验收

**建议继续默认关闭。** 规则矩形板做方案筛选时可以手动开启。接近温度或压降限值时应保留原网格复算。即使同一套求解器两种网格高度一致，材料、边界、功耗和原网格本身仍可能有误差。没有实物测温校准。

| 工况 | 板热节点，原网格 → 合并 | 对齐的接受子步 | 最大逐格温差 K | 最大板峰温差 K | 最大测点差 K | 热点最大位移 mm |
|---|---:|---:|---:|---:|---:|---:|
| BLDC 真实四层 Gerber，重建 8 A、2 s | 1,044,672 → 790,566 | 97/97 | 0.304143 | 0.000131 | 0.000195 | 0 |
| Chibi 开源双层 Gerber，4 A、0.65 W、1 s | 975,450 → 726,570 | 57/57 | 0.014979 | 7.93×10⁻⁹ | 2.95×10⁻⁸ | 0 |
| 四层合成 Gerber，双过孔跨层 8 A、偏置热源 0.65 W、8 s | 38,700 → 34,506 | 121/121 | 0.448401 | 0.000353 | 0.001462 | 0 |
| 双层合成 Gerber，6 A、0.15 W、加热 20 s 冷却 20 s | 28,860 → 25,110 | 90/90 | 0.169418 | 0.000109 | 0.003116 | 0.20 |

[数值摘要及各份原始报告的 SHA-256](handoff/desktop/net-coarsen-validation.json)覆盖上述试验及限值复算。所有工况均以关闭合并的同参数智能网格为基准。每个已接受时间步结束时，从求解器采集原生双精度温升。按整数网格核对完整覆盖、唯一归属、一对一或四对一映射，拒绝漏步、时间或载荷错位。温差是各铜层全部热格的绝对差，包括位于铜箔之外的格点。只比较离散时刻，排除试探步和显示插值。压降、铜损在对应温度场下重新计算。验收要求逐格、峰温、测点的绝对差均 ≤1 K，压降与铜损相对差 ≤1%，零参考按绝对差，瞬态热平衡残差 ≤10⁻⁶ W。另验收焦耳热投影、电功率和电流守恒。

- BLDC 共比较 67,555,456 组温度。最大差在 2 s 的 L1，所有子步热点均保持同层同位置。最大压降差 0.00012244 mV，最大铜损差 9.80×10⁻⁷ W，最大瞬态热平衡残差 1.37×10⁻¹³ W。两次都观测到 8 线程。此次逐步留存数据和复算电路共耗时 237.17 s 与 161.49 s，含额外审计开销且有其他任务并行。性能对比沿用前文单独计时的结果。
- 四层合成板的两个过孔分别承载约 4.318 A 和 3.682 A。合并区域各层最大温升在 1.68 至 2.47 K 之间。双层板最大逐格差出现在冷却期 28.7445 s，若仅按实际铜箔掩膜比较，最大差为 0.042035 K。热点无换层，最大位置差发生在加热初期。
- 另外检查了两份本地真实板图。六层异形板含 4 个金属化槽孔，按几何条件排除。四层板含 3 个金属化槽孔，1.0、1.25、1.6 mm 三档生产初算均保留原网格。这两例只验证适用范围，未计入合并精度。未上传私有板图或端口。

### Chibi 双层板

[原始 Gerber 与钻孔文件](https://github.com/jaseg/7segstuff/tree/f0370010535f28ce2bc96880d8453341cbefa54c/hw/chibi/chibi_2024/gerbers)给出 100 mm × 78 mm 的双层布图。按[同一版本的 KiCad 工程](https://github.com/jaseg/7segstuff/blob/f0370010535f28ce2bc96880d8453341cbefa54c/hw/chibi/chibi_2024/out.kicad_pcb)核对，两个 L1 端口位于 `/VDD_PRE_FUSE` 走线。旧版 Gerber 的矢量检查没有读到网名（`verified_nets=0`），合并筛选仍按铜岛和局部几何排除了 4,114 组候选。Excellon 未标注镀孔属性，模型把 342 个钻孔全部按孔壁铜厚 25 µm 的金属化通孔处理，其中 8 个连到所选网络。实际镀孔属性待板厂资料确认。

假设板厚 1.6 mm，两层铜各 35 µm，环境 25 °C。两端口接触区均为 0.48 mm 见方，中心板内坐标为 (83.55, 7.25) mm 和 (98.85, 40.15) mm。施加 4 A 电流和入口处 1.2 mm 见方的 0.65 W 热源，持续 1 s，无冷却段。两个测点分别取端口中心 0.6 mm 方形区域均温。该负载只用于网格对照，无法据此确定实板额定电流。

| Chibi 单次运行 | 原智能网格 | 合并 |
|---|---:|---:|
| XY 叶格 | 195,090 | 145,314 |
| 板热节点 | 975,450 | 726,570 |
| 电节点 | 13,324 | 13,324 |
| 板峰温 / °C | 59.684000 | 59.684000 |
| 最大压降 / mV | 46.822680 | 46.822680 |
| 端点铜损 / W | 0.187291 | 0.187291 |
| 含逐步记录及电路复算的耗时 / s | 98.01 | 73.45 |

合并 16,592 组后板热节点减少 25.51%。两次均观测到 8 线程，各运行一次，含审计开销的耗时减少 25.06%。两次均无越限，表中电热结果按六位小数显示。57 个接受子步共比较 22,240,260 组温度，最大差出现在 1 s 的 L2，位置为 (80.75, 17.75) mm。热点始终同层同位置。合并区域的最高温升只有 0.0753 K，因此这块板主要验证远离热源的低温升区域。

### 150 °C 与压降越限

以下为两层测试夹具的构造工况，环境 25 °C，使用 0.15 W 固定热源。测试电流仅用于使数值跨过判定边界，不能作为器件额定值。

| 稳态电流 A | 原网格峰温 °C | 合并候选 °C | 实际返回 |
|---:|---:|---:|---|
| 10.4000 | 147.640657 | 147.636919 | 接受合并，未超限 |
| 10.4970 | 149.507293 | 149.503478 | 复算，未超限 |
| 10.5224 | 150.008048 | 149.998143 | 复算，纠正为超限 |
| 10.5480 | 150.509243 | 150.505382 | 复算，超限 |

13 A 加热 30 s 后冷却 1 s，峰温 156.934 °C，末态板峰温已降至 107.341 °C。最终结果保留 L1 首次超温事件，时刻 22.921621 s。同一时间离散下合并候选相差约 37 µs，复算后与独立原网格一致。另把原网格输入步数从 4 提到 8，首次越限推迟 41.34 ms，峰温降低 0.039 K。事件定位的根区间不包含时间离散误差。

20 s 加热与 20 s 冷却另设 13.2 mV 限值，合并候选首个越限时刻比原网格晚约 9.89 µs，触发复算。正式返回时刻 18.645354 s，全部 90 个接受子步的原生温度场与独立原网格一致。验收分别记录合并尝试和最终复算。

## 复现

从仓库根目录在 Windows PowerShell 执行。将 DLL 目录替换为同时包含可信 amg_cpu.dll 和 raster_cpu.dll 的本机路径。两个求解命令各自启动独立进程，当前脚本通过 --native-out 捕获原生端点场。

~~~powershell
$env:PCB_THERMAL_AMGCL_ROOT = 'D:\trusted\native'
$env:PCB_THERMAL_NATIVE_64BIT = '1'
$env:OMP_NUM_THREADS = '8'
$env:OPENBLAS_NUM_THREADS = '8'
$env:MKL_NUM_THREADS = '8'
$py = 'desktop/.venv/Scripts/python.exe'
& $py -B -X utf8 scripts/compare_bldc_shell_modes.py --route smart --sample-l4 --out orig8.json --native-out orig8-native.npz
& $py -B -X utf8 scripts/compare_bldc_shell_modes.py --route smart --sample-l4 --net-coarsen --out guard8.json --native-out guard8-native.npz
& $py -B -X utf8 scripts/compare_mesh_accuracy.py orig8.json guard8.json --native orig8-native.npz guard8-native.npz --require-speedup
~~~

全时间轴复测沿用以上环境，在两个不同的新目录下串行采集。双精度原始场需约 1 GiB 磁盘空间，建议在仓库外指定目录。原始场文件按步写入，比较时一次只读一对。第二次运行前更换目录。下列命令也包含小板、越限与验收脚本的反例测试。

~~~powershell
$audit = Join-Path $env:TEMP ('pcb-mesh-' + [guid]::NewGuid().ToString('N'))
New-Item -ItemType Directory -Path $audit | Out-Null
& $py -B -X utf8 scripts/compare_bldc_shell_modes.py --route smart --sample-l4 --trace-dir "$audit/base" --out "$audit/base.json"
& $py -B -X utf8 scripts/compare_bldc_shell_modes.py --route smart --sample-l4 --net-coarsen --trace-dir "$audit/merged" --out "$audit/merged.json"
& $py -B -X utf8 scripts/mesh_history.py "$audit/base" "$audit/merged" --out "$audit/history.json"
& $py -B -X utf8 scripts/compare_mesh_accuracy.py "$audit/base.json" "$audit/merged.json"
& $py -B -X utf8 scripts/verify_mesh_history.py
& $py -B -X utf8 scripts/verify_net_board_family.py --out "$audit/pth"
& $py -B -X utf8 scripts/verify_net_long_pulse.py --output "$audit/long.json"
& $py -B -X utf8 scripts/verify_net_long_pulse.py --drop-limit-mv 13.2 --output "$audit/drop.json"
& $py -B -X utf8 solver/verify_net_limit_guard.py --time-check --out "$audit/limit.json"
~~~

### 复现 Chibi 对照

沿用前述 Python、DLL 和线程设置。将上方链接中同一版本的 `chibi_2024-F.Cu.gbr`、`chibi_2024-B.Cu.gbr`、`chibi_2024-Edge.Cuts.gbr` 和 `chibi_2024.drl` 原样保存到同一目录。脚本按文件字节核对 SHA-256，换行符变化也会导致校验失败。将 `$artwork` 改为该目录，两个求解进程依次运行。

~~~powershell
$artwork = 'D:\chibi_2024\gerbers'
$chibi = Join-Path $env:TEMP ('chibi-mesh-' + [guid]::NewGuid().ToString('N'))
& $py -B -X utf8 scripts/compare_chibi_pulse.py --artwork $artwork --trace-dir "$chibi/full-base"
& $py -B -X utf8 scripts/compare_chibi_pulse.py --artwork $artwork --trace-dir "$chibi/full-merged" --net-coarsen
& $py -B -X utf8 scripts/mesh_history.py "$chibi/full-base" "$chibi/full-merged" --out "$chibi/full-report.json"
~~~

两份 `run.json` 记录各次运行，`full-report.json` 记录逐步比较。[汇总文件](handoff/desktop/net-coarsen-validation.json)中的 `chibi_4A_1s` 保留总体指标、误差最大子步和两次运行摘要，`raw_sha256` 保留这三份原始报告的指纹。
