# V24 规则参考网格的分阶段验证

**结论**　Linux x64 复跑 [BLDC 夹具](HANDOFF.md#3-v24-基准和五份交接数据) 的 10 A 双栅格工况，四层最大温差 8.573616 K，原生峰温差 3.177509 K，均超过 1 K。规则参考尚未收敛。150 °C 正式载流搜索未启动，历史试算电流不能用作定额。此处的四层 BLDC 与 PCB2_6 的 2 s 脉冲性能测试分开验收。

## 同几何复测

使用 [载流验证脚本](../solver/verify_v24_ampacity.py) 的正式工况。板厚 1.6 mm，铜厚各 35 µm，307 个镀孔，环境 25 °C，顶、底、侧换热系数依次为 12、10、8 W/(m²·K)。顶层 Q1–Q6 均在原 4.5 × 4 mm 矩形上注入 1 W，保留 `copperOnly=false`。全板直流铜图 50 µm，热铜图 25 µm。VIN 的 47 个铜岛和 21 个选中过孔通过配准。两档直流网络、热铜图、拓扑和物理工况一致。每档独立冷启动、13 次 Picard 迭代、15 次焦耳功率投影检查，试算温限均为 150 °C。

| 规则热步长 | 热矩阵行数 | 峰温 °C | 顶层热点 mm | 铜耗 W | 热平衡差 W | 子进程峰值 RSS GB |
|---|---:|---:|---|---:|---:|---:|
| 0.50 mm | 280,000 | 96.010198 | Q4，21.75、51.75 | 0.32214006 | 7.72e-9 | 1.286 |
| 0.25 mm | 1,120,000 | 99.187707 | Q6，8.875、79.375 | 0.32235325 | 7.75e-9 | 2.242 |

细网 2 × 2 控制体按面积平均后与粗网对照。四层共 160,000 个样本，P95 为 0.392744 K，测点最大差 1.306716 K。两网热容相对差 6.50e-12，最大功率投影误差 1.11e-16 W，CG 线性方程真残差二范数最大 2.77e-12 W。各层功率详见报告中的 `rated_cases.<grid>.decomposition.layers`，前四项为铜层，后三项为介质。每层分列器件输入、焦耳热和环境散热。

## 最大温差的来源

最大差出现在 Q3 顶层控制体中心 (44.75, 50.25) mm。粗网温度为 76.030759 °C，细网同面积均温为 84.604374 °C。下表按粗网减细网计算，两个分量取同一位置。

| 温升来源 | Q3 最大差处有符号温差 K | 该分量全板最大绝对差 K | 同面积输入功率最大绝对差 W |
|---|---:|---:|---:|
| 固定 MOS 注热响应 | −8.541645 | 8.541645 | 8.67e-18 |
| 耦合解中的焦耳热响应 | −0.031971 | 0.372267 | 2.53e-4 |

完成全部电热迭代后，沿用已逐步检查恒定的 FP64 热矩阵和 AMG 预条件器。以同一组实际器件投影列构造右端，额外求解一次 `K θ_MOS = q_MOS`。由总温升减去器件响应得到焦耳热响应，并用最后接受温度下的实际焦耳热投影复核残差。两档器件响应的真残差二范数均小于 1.41e-12 W，焦耳热响应最大逐项残差低于 5.64e-11 W。分解仅用于诊断，完整耦合解用于验收。比较温度时取平均，比较功率时求和。

同面积器件输入差接近浮点舍入量，最差位置的差异主要来自固定器件注热下的传热离散。仍需结合 [Q3 细化试验](v24-q3.md) 检查斜铜边、缝隙和半格热阻。该分解不能单独确定某一处面热导的误差，也无法证明 0.25 mm 是真值。

## 预算与恢复

预检时，细规则网格连同电路估算约 4.00 GB，实际细网组装的动态估算约 4.31 GB。智能网格在扩边和平衡前最少 614,365 叶、4,300,555 热节点，估算约 7.58 GB，当次可用预算 4.60 GB。以上 GB 均为十进制。内存检查随进程驻留量及系统可用内存变化。一次细网运行因当时预算只有 4.30 GB 被拒绝，未写入细网结果。保留已完成粗网，独立重跑细网后成功复用两档结果。

完整流程将预检和两次规则网格求解分到三个串行子进程，避免上一阶段的铜图或 AMG 层级常驻。智能网格预算不足会单独记录，允许完成两档规则网格诊断。正式搜索仍须通过参考稳定性、智能网格资源保护和原有整套验收条件。每次试算仍检查热点、越限、背景功耗、守恒和残差。仅诊断返回 `diagnostic_only`，单档 `reference_stable=null`，双档结果查看 `reference_stable` 及 `rated.reference_sensitivity`。正式流程预算不足或参考不稳定返回 `unverified` 和退出码 2。

按[交接清单](HANDOFF.md)准备桌面 Python 与 PyAMG。在仓库根目录运行以下 PowerShell 命令，每份报告使用新路径。

```powershell
$out = Join-Path $env:TEMP ('V24-' + [guid]::NewGuid())
New-Item -ItemType Directory -Path $out | Out-Null
$stage = Join-Path $out 'stages'
& $py -B solver/verify_v24_ampacity.py --self-test --candidate patch
& $py -B solver/verify_v24_ampacity.py --formal --rated-only --grid coarse --checkpoints $stage --report "$out/coarse.json"
& $py -B solver/verify_v24_ampacity.py --formal --rated-only --grid fine --checkpoints $stage --report "$out/fine.json"
& $py -B solver/verify_v24_ampacity.py --formal --rated-only --checkpoints $stage --report "$out/rated.json"
& $py -B solver/verify_v24_ampacity.py --formal --checkpoints $stage --report "$out/full.json"
```

可直接运行双档命令，程序会依次补算缺失的档位。`--formal --preflight` 只检查预算与拓扑。`--rated-only` 跳过智能网格预检，每档仍执行自身完整内存保护。检查点包括 FP64 原生场、分量和试算记录，只有通过审计的完整档位才写入。复用会核对夹具、求解器源码、输入、数值库版本、验收门槛、内容摘要、场形状和试算结果。来源、参数或文件不匹配时拒用，可换新目录重新计算。检查点只覆盖 10 A 规则网格，不复用历史载流区间或智能网格结果。

本次实板测量基于 `44902d1` 上的开发快照，求解器摘要为 `6226ed5071f1caa77c147ab6faf3ab170e630f69e2e5e58052ea33b4353c7b42`。Linux x64，2 核、8 GiB，单线程 BLAS，NumPy 2.3.5、SciPy 1.17.0、PyAMG 5.4.1。测量后将预检进一步隔离到独立进程，并补充了缓存校验与回归。任何源码变动都会使原检查点失效。

## 单网格 150 °C 工程估计

需要独立了解某个网格的载流区间时，可用 `--engineering-grid` 单独运行。搜索沿用生产流程，逐个电流从 25 °C 冷启动，先求 0 A 下六个器件各 1 W 的背景温度，再求 10 A。搜索上限 100 A，最多 32 次。必须找到相距不超过 0.01 A 的通过点和超限点，后者须有稳态板温超限位置和温度。每次试算都要通过原生热点、电路功率、焦耳热投影、六路器件功率、热平衡和残差检查。每次接受试算后更新 JSON。中断或失败时，已写入的部分试算只供排查。

| 参数 | 直流铜图 | 热铜图 | 热离散 |
|---|---:|---|---|
| `coarse` | 50 µm | 25 µm | 0.50 mm 规则整板 |
| `fine` | 50 µm | 25 µm | 0.25 mm 规则整板 |
| `edge` | 100 µm | 100 µm | 智能网格，热源附近铜边加密 |
| `patch` | 100 µm | 100 µm，局部 25 µm | 智能网格，局部热铜图细化 |

以下命令沿用前面的 `$out`，按需求选择一条。每份完整报告在 `cases.<参数>.ampacity` 记录电流和温度上下界，`trials` 保存试算明细。

```powershell
& $py -B solver/verify_v24_ampacity.py --engineering-grid fine --report "$out/grid-fine.json"
& $py -B solver/verify_v24_ampacity.py --engineering-grid edge --report "$out/grid-edge.json"
& $py -B solver/verify_v24_ampacity.py --engineering-grid patch --report "$out/grid-patch.json"
```

四种单网格模式均已在小板上检查，输出固定保留 `formal_pass=false`、`ampacity_verified=false` 和 `reference_stable=null`。完整搜索的 `diagnostic_only` 表示这一档内部找到了有效区间。100 µm 电网络和 50 µm 电网络的几何及损耗离散不同。单档区间无法证明网格收敛，也不能替代正式双栅格验收。
