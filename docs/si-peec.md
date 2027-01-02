# 多频 PEEC 回流

板上瞬态中的 **多频 PEEC 回流** 默认关闭。先按原流程核实叠层、去程和回程的四个端口、板外闭合、PWM 电流方向及接收条件。建议先选“预览回流与转移阻抗”，逐层查看电流分布、截面分流和跨接支路，再决定是否选“用转移阻抗计算瞬态”。只有返回 `peec.applied=true` 才表示波形已替换。

## 使用本机集成版

含 `LOCAL-ONLY-GPL.txt` 的本机完整包已包含 GroundTruth 求解模块。在 `full` 目录双击 `BLDC_PCB_Thermal_v1.0.exe` 即可，无需安装 Python、KiCad 插件或手工设置环境变量。复制时保留整个目录和 `_internal`。多频 PEEC 在 CPU 上运行，热仿真的 CPU/GPU 选项独立生效。若界面提示降级，请检查提示的原因，不能把原算法波形当成 PEEC 计算结果。

该构建只供本机使用，依赖按固定版本核验，随附上游许可证。原发布流程保持不变。对外分发前须单独评估组合软件的授权和源码提供要求。

开发者在仓库根目录使用 Windows x64、Python 3.12 和完整版构建环境。下列变量分别指向固定版 GroundTruth 检出目录、原生 DLL 目录及已准备的 CUDA、CAD 和 ngspice 依赖根目录，输出目录应为新路径。可先追加 `--check` 校验输入。

```powershell
& .\desktop\.venv\Scripts\python.exe -B desktop/build_local_peec.py `
    --groundtruth-root $gt --amgcl-root $amgcl --cuda-root $cuda `
    --cad-root $cad --ngspice-root $ngspice --output $output
```

## 在源码桌面版启用

[GroundTruth 固定版本](https://github.com/afkiwers/GroundTruth/tree/fb4bde8491c0e6fb5c9f9db91bd5616cd4143323) 的项目元数据声明为 GPL-3.0-only。此仓库不含该项目源码，默认桌面安装和冻结发布包均不附带该依赖。以下操作使用独立的源码目录，不改动桌面环境的包列表。先按仓库 README 配好 Python 3.12 桌面环境，从本项目根目录在 PowerShell 执行。

```powershell
$gt = Join-Path $env:LOCALAPPDATA 'PCB-Thermal-Optional\GroundTruth-fb4bde8'
git clone https://github.com/afkiwers/GroundTruth.git $gt
git -C $gt checkout --detach fb4bde8491c0e6fb5c9f9db91bd5616cd4143323
git -C $gt rev-parse HEAD
$env:PYTHONPATH = Join-Path $gt 'src'
$py = '.\desktop\.venv\Scripts\python.exe'
& $py -B solver/verify_si_peec.py --required --bldc
& $py desktop/app_desktop.py
```

如已有相同版本的外部检出目录，只需把 `$gt` 指向它，再从设置 `PYTHONPATH` 的步骤开始。上述设置只影响当前终端及其子进程。桌面环境已有所用数值库，适配器仅加载 GroundTruth 的 Python 求解模块，不调用 KiCad、外部服务或独立 GUI。启动前核实外部目录来源。适配器检查求解器及相关模块的固定内容摘要，防止同名开发版本误用。未安装时可单跑 `python -B solver/verify_si_peec.py` 验证默认路径和降级行为。冻结版没有配置此 Python 模块的搜索目录，使用多频计算请从源码启动。

## 板图及支路

- `action=board_transient` 接受可选 `peec` 字段。省略即关闭。原提取、负载校验和缺项确认仍然生效。若确认仅用已知项且 PEEC 替换成功，原互感缺项只记录在 `peec.legacy_omitted` 中，缺少互容仍标记为部分结果。外部传入的阻抗矩阵、手填互感和共地参数仍被拒绝。
- 所有去程信号、已选参考网和附加跨接网络都来自本次 Gerber 的已核实连通铜岛。只有明确的端部连接、线束折点和接收串阻跨接用指定高度的板外导线。去程和回程的板内分布都由 GroundTruth 的 `PlaneStack` 与 `RouteExcitation` 联立计算，无自动猜测的信号中心线。
- 铜厚、介质间距、孔壁厚度和铜温沿用板图设置。每层以独立网名栅格化，每格按 5 × 5 子网格识别铜及边界。仅将已核实的圆镀孔接到实际接触层，按相邻接触层间距建孔壁阻抗，接触端和孔沿各用单个网格节点近似。两焊盘并到同一节点、孔沿没有可用节点、去程或回程断开、选中网含镀槽时会降级。有关网格遗漏窄铜颈或同网小缝隙的风险，应更换网格间距复核。
- 两端参考网不同，原有 `reference_link` 仍须明确指定。它作为电阻支路进入 PEEC，不能重复添加。最多再加 16 条支路，每条跨接两个不同的已核实非信号网，端点须为指定的同侧外层焊盘，且能经支路连到已选参考网。支路只表示用户声明的装配假设，不从位号推断元件。直流电阻必须大于零。电容大于零时采用串联 ESR、ESL、C，直流开路，直流结果不列这一支路。未建模跨接引线的几何互感。
- 常规预览和替换不计未选铜、平面间分布电容和额外外部器件。保留原全板互容计算，避免重复加入电场项。该模型适合准静态筛查，未验证分布传播、窄带谐振或高频辐射。

下例用于 `verify_si_board_routes.linked()` 的小板，原电阻跨接之外另加一条去耦支路。其他板需更换网络和焊盘。

```json
{
  "peec": {
    "mode": "preview",
    "mesh_mm": 0.25,
    "branches": [
      {
        "net": "R",
        "pad": "JR_2",
        "other_net": "E",
        "other_pad": "JE_2",
        "resistance_mOhm": 15,
        "inductance_nH": 1,
        "capacitance_nF": 1000
      }
    ]
  }
}
```

## 双闭合回路 Z 与加载共差模

在「板图瞬态」选一条施扰路径和一条受扰路径。两者在本预览中都可独立激励。选择「多频 PEEC 回流 → 双回路 Z 与加载共差模」，指定 P/N 顺序、频率和端接，再确认方向并运行。原瞬态须能独立完成。缺项确认仍适用，双回路预览不补写瞬态矩阵、波形或达标结论。

- 两条去程分别从入口到出口，共用同一参考网的同一对参考脚，回流从出口参考脚返回入口参考脚。参考网名由用户指定。六个端子须在同一外层，去程在参考入口至出口方向的投影须为正。保留板内镀孔及明确的参考网跨接。暂不接受线束、受扰端串阻、板上绑定电容或外接梯形网络。闭合线在焊盘位置和网格节点两处检查交叉、重叠。若同侧两线通往公共参考脚的直连段共线重叠，请另选符合实际连接的端口。
- 频率按 MHz 递增输入 1 至 8 个数，例如 `0,115,175`。上限 500 MHz，每个频率按两列计入已有全系统预算。这里直接求解输入频率，与有限记录的频格无关。
- 每线源串阻独立输入 0 至 1e6 Ω。接收端 P 对参考、N 对参考、P–N 跨线三项分别输入 0.0001 至 1e9 Ω 或「开路」。所有端接均须明确填写。端接供此次频域计算使用，不沿用原瞬态的输入电容、接收电阻或激励幅度。重新加载工程后须再次确认。
- 默认双回路为磁耦合及导体损耗主导的集中回路近似，仅有明确的集中支路电容。可另选相邻层分布电容预览。两种方式均不含传播延时、完整电场或连接器模型，不能作为四物理端口 S 参数、完整 CAN 传输线或实板合规判据。高频结果应检查网格及闭合假设敏感性。

### 矩阵、单位和校验

每个频率在同一个 GroundTruth 铜层与支路系统上分别向 P、N 回路施加 1 A，另一回路端口电流为零。两列都保留另一条信号铜及公共回程。直流不接入串联电容支路。对第 j 列解出铜网电流和节点电位后，按正压降计算第 k 行：

`Z[k,j] = Jkᵀ Vj + jω (ψkᵀ Ij + L闭合[k,j]) + δkj R闭合[j]`

对角项沿用固定版 GroundTruth 的 `RouteExcitation.solve` / `Z_loop` 定义，使用同一组激励和更紧的线性求解容差 1e−9。闭合线沿用板图设定高度、0.4 mm 等效宽度及 35 µm 厚度。水平段计电阻，共用参考引脚的两段竖线按同一导体计自感，不附加竖线电阻。互阻抗按测试回路正压降独立计算，原瞬态接收开路感应电压的负号不适用。

令 `Zs = diag(RsP, RsN)`，三个负载的电导为 gp、gn、gd，开路为 0。`Y = [[gp+gd,−gd],[−gd,gn+gd]]`。联立求解 `[I + (Z+Zs)Y] Hse = I`，源开路电压 E 对应的负载电压为 `Hse E`，回路电流为 `Y Hse E`。

采用功率共轭约定。Vd = Vp−Vn，Vc = (Vp+Vn)/2，Id = (Ip−In)/2，Ic = Ip+In。令 `A = [[1,−1],[0.5,0.5]]`，则 `Zm = A Z Aᵀ`，`Hmixed = A Hse A⁻¹`。行是输出、列是激励。Hdc 为共→差，Hcd 为差→共。界面给出 V/V 幅相，展开每个频点可读复矩阵。接口 `peec.matrices[]` 中的复数为 [实部, 虚部]，Z 单位 Ω。结果不参与原 PEEC 波形替换。

节点 KCL 须小于 1e−7 A。互易差不超过 1e−9 Ω 加最大阻抗幅值的 1e−7。损耗矩阵 `D=(Z+Zᴴ)/2` 的最小特征值不得低于 −(1e−10 Ω + 1e−6 × max|Dij|)。加载矩阵条件数须小于 1e10，逐列检查 1 V 激励的 KCL 和 KVL。任一频点失败则整组降级，不平均双向互阻抗，不裁剪特征值。数值检查无法证明带外无源性或网格收敛。

使用 `python -B solver/verify_si_peec_pair.py` 和 `python -B scripts/smoke-si-board.py --paired` 复核。合成 X2 铜条测试包含对称和不对称布局、P/N 互换、断铜及网格缺口。ngspice 对照将每个频点的 Z 单独实现为公共电阻、两线电阻和互感耦合电感，逐列核对加载和模态变换，不构成对 PEEC 几何提取的独立实测标定。

## 从 LTspice TXT 预览有限时窗回流

1. 在施扰源选「自定义 · 独立电压与电流」，V 和 I 分别选择任意折线。可两次导入同一个瞬态 TXT。例如表头为 `time<Tab>V(out)<Tab>I(L1)` 时，两路时间都选 s 和第 1 列，V 选第 2 列，A 选第 3 列。确认电流正方向与施扰去程一致。使用同一触发原点，只有各记录起始时刻相同才可分别将首点归零。
2. 设仿真时长 T，所有导入通道须覆盖 0 至 T。允许负时间预触发，按真实折点裁剪，边界线性插值。若记录不足，ngspice 仍按原规则保持端值，PEEC 预览降级。多源、多通道共享时窗，各用自己的折点。正弦、噪声、自定义 PWM 及混合源复用写入 ngspice 的生成规则。
3. 展开「多频 PEEC 回流」，选择预览，运行后按源、实际频点、参考铜层查看。此路径始终保留原 ngspice 波形和缺项标记。保存的替换请求会明确降级。没有电流的频点不生成回流，电压或电压边沿不能代替电流。

对源端折线直接积分，矩形窗复系数为 `c[n] = ∫ x(t) exp(−j2πnt/T) dt / T`，积分从 0 到 T。结果使用 `exp(+jωt)` 和余弦相位，直流保留带符号平均值，正频用 `2c[n]` 表示复峰值（V 或 A）。每段使用中点和线性斜率的解析积分，小参数采用级数。没有补零，也不复用接收端显示的幅值谱。矩形窗周期延拓会使截断、触发偏移和非闭合端点影响相位及高频成分。

频率为 n/T，分辨率为 1/T。对 TXT、正弦离散点及噪声，分别以最大原始间隔的 8 倍作为最短分析周期，跨时窗边界的 TXT 段按原间隔计。该限制无法排除采集前混叠，稀疏导出可能只剩直流。精确定义的梯形、三角和锯齿折点按模型积分。每通道最多扫描 4096 个正频格，最高 500 MHz，含直流的频格数乘线段数不超过 800 万。超预算时显示实际扫描上限。相对该通道最大绝对值不超过 1e−11 的交流分量按数值底噪处理。

按 |I|、|ωI|、|V|、|ωV| 四组在有电流的频格中轮流选取并去重，每源含非零 DC 最多 8 点。频格序号不代表 PWM 次数。电压带宽不足时明确标为超出范围。不同源单独显示，未作相干叠加。图层、跨接和转移阻抗仍是单位响应。实际截面净流为逐层及跨截面支路的复单位净流乘同频复电流，合计应等于该源相量。层幅值占比包含环流，不能用于这个守恒检查。实际面电流幅值上限读数按本层单位图最大值乘电流幅值。仅展示所选谱线，不重建瞬态，也不证明带外或实板精度。

验证可运行 `python -B solver/verify_si_peec_record.py --live` 和 `python -B scripts/smoke-si-board.py --record`。两者使用合成波形，需本机固定版 GroundTruth 和 ngspice，后者另需 Playwright 与 Edge。

## 解析 PWM 频点、符号及结果

1. 每个源分别对梯形换流电流的两段斜率积分，保留上升、下降、占空比、相位和延迟。取直流、基频、四个对数频段内幅值最大的谱线、约 `0.35/t_edge` 周围 `|dI/dt|` 最大的谱线以及带宽上限，去重后最多 8 点。上限取不低于 `1.5/t_edge` 的首个谐波，至少三次，`t_edge` 为较快电流边沿的时间。
2. `peec.drives[].frequencies[]` 中 `frequency_Hz` 是求解频率，`current_peak_A` 是单边输入峰值，直流为平均电流的绝对值，`current_phase_deg` 含符号。云图和支路都是 **1 A 单位激励响应**。要看单个谐波的面电流幅值，将 `layers[].sheet_A_m` 乘该次输入峰值。数组以 `y*nx+x` 排列，位置为板图局部毫米坐标，原点取 `box_mm` 左下角，步长 `mesh_mm`。未选参考铜的位置置零。
3. `share_pct` 是各层参考铜条带电流幅值之和占全部参考层的比例，包含环流。核对分流请使用 `cut`。沿回程两端投影差较大的坐标轴，在中间网格边界计算各层有符号净流 `cut_real_A + j cut_imag_A`，回程方向为正。所有层加上穿过此截面的集中支路电流应为 1 A。两端投影相同则没有这样的截面。节点和截面误差均须小于 0.0001 A。
4. 频域约定为 `exp(jωt)`。施扰去程从起点到终点，回流从终点参考脚到起点参考脚。对受扰回路施加同向的虚拟测试电流，开路接收扰动取有向回路压降的负值。转移阻抗为 `−[JvᵀV + jω(ψvᵀI + M外部)]`，覆盖参考电位差、开路信号铜感应以及两条外部闭合的磁通项。直流读数为受扰起点参考减终点参考。此处符号按接收端电压取向解释，不能直接用原有向互感矩阵的正负代替。
5. `mode=replace` 在正频率上按对数频率插值 `Re Z` 与 `Im Z/f`，不外推。各源复频谱只乘一次转移阻抗和原接收 RC 传函。按联合周期逆变换，最高保留谐波每周期至少 16 点。沿用原解析算法逐段求互容响应，合并边沿附近的采样点。结果中 `peec_mV + capacitive_mV = total_mV`，旧的 `common_mV` 和 `inductive_mV` 同时归零。存在接收滤波器时，对照波形也按同一 PEEC 模型重建。原矩阵保留作对照，不能用于重新叠加。带限波形的峰值取样本极值，超限时间按相邻点线性插值，无法保证检出窄脉冲。
6. 只有原板图分析本身成功时，才尝试可选后端。若版本不符、缺包、请求替换 ngspice 瞬态、输入无效、求解异常、残差过大或超出预算，返回 `status=fallback`、`applied=false` 和原因，原波形不变，附加支路未计入。不缓存多频矩阵或云图。网格预算为全层合计 16 万格点、8.5 万铜节点、所有频点合计 120 万格点，另检查桌面内存。频带上限为 500 MHz 和第 20 万谐波，联合周期逆变换最多 131072 点，接收端和源较多会进一步限制总样本数。

## 可复核的算例

`solver/verify_si_peec.py --required` 比较小板的启用前后波形，检查方向翻转、双层孔壁电流、跨网电阻和去耦电容分流、混频源、两节点 RC、异常降级及频谱积分。加 `--bldc` 使用仓库四层无刷驱动 Gerber 和测试工况，W 从 P7_1 到 Q6_4，参考 P4_2 与 R2_1，观测 H_A 从 P1_1 到 R3_1，参考 C11_1 与 C6_1。20 kHz，电流边沿 19 ns 和 27 ns，PEEC 网格 0.6 mm，得到 62721 个铜节点和 279 段孔壁。

| 频率 | L1 截面实部 A | L2 | L3 | L4 | 转移阻抗 mΩ |
| --- | ---: | ---: | ---: | ---: | ---: |
| 直流 | 0.03493 | 0.77447 | 0 | 0.19060 | 0.003869 |
| 20 kHz | 0.04909 | 0.76664 | 0 | 0.18427 | 0.004763 + j0.001188 |
| 78.96 MHz | 0.07858 | 0.85742 | 0 | 0.06401 | 0.001085 + j0.326314 |

这是本次试算的单位电流响应。叠层、激励和闭合路径按测试脚本设定，未用实测波形标定。8 个频点中最大节点残差和截面误差均小于 0.34 µA。0.6 mm 栅格将 GND 的 13 处、W 的 8 处铜区与主铜区分开。它们没有端口或过孔，作为浮置铜区保留，结果的 `mesh_fragments` 记录了这些网格问题。若端口、过孔或跨接焊盘与其主铜区断开，直接降级。守恒通过只说明离散方程满足电流平衡，无法据此判断网格收敛、绝对精度或实板是否达标。

### 铜连通几何复核（PEEC 预览 / 替换）

当请求的均匀网格在真实孔沿、焊盘或铜域连通检查中失败时，依次尝试同间距 7×7 子采样，再尝试 0.75 倍间距的 5×5、7×7 子采样。每一步保留独立孔沿/端口、不同铜网不短接、主铜区连通及网格/帧/内存预算。非网格分辨率错误直接拒绝，双回路混合模式仍使用明确指定的固定网格。实际 `mesh_mm`、`requested_mesh_mm`、`geometry_subsamples`、`mesh_retries` 随报告提供；预览时仅显示已求解的频点，失败仍按原降级逻辑处理。此机制不是热混合网格，也不保证空间收敛；不同可用网格的复阻抗和分层截面电流仍需对照。

### 相邻层分布电容与回流（实验性，独立频域预览）

在「信号耦合」中核实叠层、相对介电常数、端点方向和板外闭合后，进入「工况与滤波」的多频 PEEC 面板。可选「分布电容与回流 · 仅预览」，也可在「双回路 Z 与加载共差模」勾选「计入相邻层分布电容」。填写 1–8 个递增频点（界面为 MHz，请求为 Hz），其中至少一个在 1 kHz–500 MHz，另可含直流。频率独立于 PWM 或导入的波形。零、20、140 MHz 仅为起始示例。只接受单一施扰、单一受扰及同一明确参考网的裸路径。双回路另须满足原 P/N 公共参考脚与端接约束。已有线束、板上绑定器件、梯形网络、参考跨接或多源工况不能用于本预览。

单源使用 `peec={mode:"distributed",mesh_mm:0.6,hz:[0,20000000,140000000],confirmed:true}`，双回路在原 `mode:"pair"` 配置中增加 `distributed:true`。沿用已核对的 `er` 和各相邻铜面间的 `gaps` 净介质厚度。旧版默认关闭。预览始终 `applied=false`，原开关波形和对照的集中 Cm、接收 RC 均留在原算法中。频域模型不再加入它们。双回路仅使用单独指定的电阻端接。缺少后端、无有效交叠、闭合不明、超预算、数值或守恒检查失败均报告原因，保留原波形。新模式不支持替换瞬态。

**几何和方程**

- 仅限选中网络在物理相邻铜层之间的垂直电场。按网名和对应节点的格盒裁剪两层扣孔后的真实铜面，再取两者交集。若缺失节点、同格同网铜片无法唯一归属，跳过相应面积。逐层、逐网对报告总交叠、映射面积和 ΣC。ΣC 包括同网的局部支路，不能用作端口等效电容。两层局部填充率均大于零仍可能完全不重合。
- 每块映射面积产生正电容 C = ε₀ εr A / d，A 用 m²，d 用 m。统一实数 εr，tanδ=0。不估算边缘场、共面电容、非相邻层漏场、孔壁电容、介质损耗及未选铜的屏蔽。无交叠只表示该近似缺少可计算项。浮置中间层可由两侧电容串联耦合，局部遮挡以外的跨层路径也未计入。窄线、稀疏或错位铜、间隙与横向尺寸同量级时，遗漏项可能占主导。
- 以 B 表示电容支路的有向入射矩阵，上层为 +1，下层为 −1。电荷矩阵 Bᵀ diag(C) B 对称、半正定且行和为零。在固定版 GroundTruth 建立参考电势与数值分解前，将电容插入条带与孔支路之间。保留原求解器电阻、趋肤及部分电感算子，使用 exp(jωt)，联立 Icap=jω diag(C) B V 和 AᵀI=J。直流使用无电容的原铜栈。每个交流连通分量只消去一个电势常数，所有浮铜都保留净电流检查，不另接地。
- 以 1 A 直流或 1 A 峰值复相量沿去程和回程各施加等幅端点电流。回路输入 Z 是正压降除以电流，含板外闭合部分。受扰开路 Zt 是负被动压降除以施扰电流。去程和回程电势差仅为同一导体内的有向端点差，未含外部闭合线的串联压降和感应项。导电截面、跨截面支路与从回流起点半板参考铜流向其他网络的电容电流三者按复数相加为 1 A。垂直电容支路本身没有横穿几何截面。局部电流幅值之和包含环流。
- 双回路对同一拓扑分别求两列正压降 Z。差模、共模依次为 Vd=Vp−Vn、Vc=(Vp+Vn)/2、Id=(Ip−In)/2、Ic=Ip+In。令 T=[[1,−1],[0.5,0.5]]，则 Zm=T Z Tᵀ、Hm=T H T⁻¹，保持功率共轭。检查互易性、损耗矩阵的最小特征值、加载 KCL/KVL、导体电荷与有功平衡。H 表示闭合回路集中端接下的 V/V，未定义行波参考面，不计算 S 参数。
- 强制的闭合电流不等同于独立近端激励和任意远端负载。模型不含完整分布传播或全波求解。即使 KCL 很小也要核对网格收敛。孔沿单点接触若偏离对称轴，可能在对称板上引入虚假模态转换。应核对实际落点和不同网格的稳定性。

开发环境安装已有固定版可选后端后，运行 `python solver/verify_si_distributed.py`、`python solver/verify_si_distributed_oracle.py` 和 `python scripts/smoke-si-board.py --distributed`。桌面验收用 `python scripts/smoke-si-cap-desktop.py <新证据目录> [EXE路径]`。


### CAD-anchored closure for the distributed-capacitance preview

For directly closed loops with non-via pads on a single outer foil,
the distributed-capacitance preview fixes the overhead closure wire at
the actual CAD pad coordinates rather than moving it whenever the PEEC
mesh pitch or origin changes. Each abstract copper cell node connects
to the CAD axis via a short, bounded inclined external access lead;
above that local transition the lead is vertical to the specified
closure height. The lead is an explicit subcell approximation, not
an extracted microscopic pad/access impedance. Nothing is added as
a planar copper wire inside the already solved board.

The injection nodes, loop orientation, copper connectivity, signed-current
cuts and guard limits are unchanged. Geometry is used consistently in
field excitation, transfer flux and direct external mutual terms.
The closure_geometry metadata identifies each loop as cad_anchor_approx or
legacy_snapped. Unsupported via-port, multilayer endpoint, bridge and
harness geometries retain the original closure. The original preview,
replacement and paired closed-loop modes retain their prior geometry
contract (including same preview/replacement results). This change alone
does not imply contact/access or high-frequency physical accuracy.

Run python solver/verify_si_cad_closure.py to independently check fixed overhead
coordinates across pitch/origin, closed transition geometry, and no
horizontal lead on the solved copper plane.
