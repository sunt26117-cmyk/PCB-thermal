# 桌面热仿真与电热仿真的工况输入审查

审查对象是 `35c8e07` 加本轮槽壁和工况修订前的桌面工作区。下列行号对应审查快照。**建议先校准器件损耗、成品铜厚、散热路径，再用独立测温验证网格。** 以下为受控小算例的参数敏感性，不能外推为真实 BLDC 板的误差或额定电流。

## 本轮已处理

- 桌面端的铜密度和比热已传入规则与四叉树热容计算。导入报告提示铜厚按默认值假设，孔壁厚度仍须核对制造工艺。
- MOS 的倍率表逐器件独立加载。保留 0 °C 参考值，拒绝残缺表格、重复温度和非正倍率。超出表格范围、参考倍率偏离 1 超过 1%、未配置封装却选择结温反馈时提供提示。瞬态提示只来自已接受时间步。
- 自动自然对流可选水平或竖直方向，辐射开关与手填综合换热系数分开。全局温限始终可编辑，电热面板显示当前实际温限。
- 以 [BLDC 整板工况](desktop-steady-check.md) 复核相同功耗、不同热接触范围。VIN 10 A 和六颗各 1 W 的 MOS，仅将矩形均布改为框内铜面注热，板温峰值从 101.29 降至 95.14 °C，热点位置也改变了。热源校验会显示未覆铜区域。应按封装实际接触面积选择注热方式，不能按哪个结果更低来选。
- 修正 CSV 空字段错位。参数表每行指定 α（1/K）或 β（W/K）之一，空参考温度默认 25 °C。实测拟合允许按器件指定统一的 Pad 或 Junction。无效数值、未知器件、暂不支持的壳温节点有明确提示。示例中 125 °C 时 Q2 为 0.30 W，之前误读系数会算成 0.22 W。

  ```csv
  Ref,P0_W,Tref_C,Alpha_per_K,Beta,TempNode
  Q2,0.2,25,,0.001,Pad
  ```

- 分流器助手保留小于 1 mW 的输入精度，已启用的 α 或 β 模型会提示同步基准功耗。10 A、1 mΩ 在参考温度下为 0.10 W，以前显式 P0 为 0.20 W 时求解仍会使用旧值。对已拟合的实测表或 MOS 分项模型禁止直接覆盖。多阶段功耗仍以阶段配置为准。
- 仍需按工况指定器件基准功耗。未自动绑定 MOS 与 VIN 电流，仍需通过后端输入逐器件结温限值。已有“热源仅注入铜焊盘”选项与多焊盘配置，使用前须确认实际接触范围，注意避免把完整封装外形当成实际发热区。

## 以下为修订前的审查记录

### 优先顺序

| 顺序 | 工况与源码证据 | 建议与验收 |
|---|---|---|
| 1 | **器件损耗随负载变化**。分流器助手只回填一次瓦数（`public/web/app.js` 5830–5856）。`solver/electrical/coupling.py` 443–475 更改试算电流，`solver/physics_nonlinear.py` 97–153 和 `solver/nonlinear_step.py` 370–387 处理 P(T) 与时序，未把 MOS 导通或分流器损耗绑定到指定支路。零电流仍有固定器件功耗。 | 保留独立背景负载，另提供按支路绑定的额定损耗。MOS 用实际器件周期 RMS 电流，导通损耗按电流比平方和 Rds(on) 温漂修正，开关损耗按实测表或独立输入。分流器按自身 RMS 与温漂计算。不能直接把 VIN 电流当成每颗 MOS 电流，已含占空比的 RMS 不再乘占空比。测试零、半、额定、多路异步及载流反推，核对总输入和每路能量。 |
| 2 | **成品叠层和热容**。`public/web/app.js` 5017、5069 导入后设置外铜 70 µm、内铜 35 µm。厚度和孔壁镀层可编辑，需板厂核实。铜密度框在 `public/index.html` 419，`app.js` 5411 可写入项目，1043–1050 组装请求时漏传。铜比热也未传。`solver/engine.py` 221–235 只读取铜热导和基材物性。 | 导入时明确提示推定值，支持使用制造叠层和实测孔铜。核对冷态四线电阻，再用不同功率的热态压降复查。让密度、比热进入两条网格路径，固定 K 时改变比热应改变脉冲曲线与热容、保持稳态。 |
| 3 | **对流、辐射和热接触**。`public/web/app.js` 1869–1873、5441–5458 默认综合 h 并锁住辐射。启用自动自然对流后，`solver/physics_nonlinear.py` 193–223 用纯对流替代输入 h，综合模式不会额外计算辐射。后端支持竖直方向，桌面项目默认水平且缺少选择。 | 自动模式明确显示实际对流与辐射状态，允许独立选择方向和辐射。已有综合实测 h 时避免重复辐射。带壳工程先核对 TIM 压缩厚度、接触热阻和有效接触范围，分别记录板、内壳、外壳和环境温度。用第二档负载验证换热参数。 |
| 4 | **器件温漂表与反馈测点**。`public/web/app.js` 4975–4979 在下一器件没有倍率表时保留前一个表，5806 将 0 °C 参考温度替换为 25 °C。`solver/physics_nonlinear.py` 114–122 中，所选结温节点缺失时使用焊盘加权温度。 | 每次切换按器件独立加载或清空表，防止误复用。检查温度严格递增、倍率为正及基准归一化。未建封装时标明实际反馈点。已有 Cauer 或多热路参数时用瞬态实测曲线复核。同轮切换两器件、保存重开、0 °C 输入与有无封装均需测试。 |
| 5 | **板温与器件结温分别判定**。`solver/electrical/coupling.py` 26–34、97–117 和 `solver/electrical/events.py` 89–117 已支持逐器件 `tj_limits_C`。桌面 `public/web/electrical-utils.js` 508–605 未传该项，温升限制也会约束默认结温。全局温限藏在非线性面板内。 | 载流评估始终显示生效的板温限与温升限。有封装的器件可录独立 Tj 限，报告限制器件、峰温与裕量。无封装时不得宣称结温通过。验证稳态与脉冲首越限时间、限制项及反推区间。 |

## 小板仿真对照

采用仓库 `verify_electrical.fixture()` 的 20 × 10 mm 双层板、1.6 mm 板厚、35 µm 铜、2 mm 顶层铜带、25 °C 环境。热格 1 mm，电像素 0.1 mm，电单元 0.2 mm。顶、底、侧 h 分别为 12、10、8 W/(m²·K)。Q1 为 2 × 2 mm、0.20 W，假设单级 Cauer 为 20 K/W、0.05 J/K。电热基准 5 A，铜电阻温度系数 0.00393/K。每行只改变所述条件。

| 对照 | 峰值结温或反推区间 |
|---|---:|
| 5 A 固定器件功耗 → 导通 0.14 W × [1 + 0.004 × (Tj − 25)] 加开关 0.06 W | 139.59 → 170.41 °C |
| 2.5 A 固定 0.20 W → 额定 5 A 纯电阻损耗按半流重算到 0.05 W | 103.08 → 51.08 °C |
| 顶铜 70 / 35 / 25 µm | 109.18 / 139.59 / 166.45 °C |
| 自动水平自然对流 → 同时启用 ε = 0.9 的辐射 | 125.52 → 104.65 °C |
| 独立纯热满铜板，无电流，自动水平自然对流 → 同时启用 ε = 0.9 的辐射 | 69.30 → 58.31 °C |
| 板限 150 °C，默认 Tj 限 150 °C → Q1 独立 Tj 限 125 °C | [5.4428, 5.4510] → [4.2383, 4.2480] A |

半流项由两次独立输入生成，体现损耗假设的影响。两组反推均固定器件功耗，区间左端通过、右端超过 Q1 结温限。改变限值改变判定，温度场计算精度不因此提升。

## 复现

在仓库根目录、已有桌面 Python 依赖环境运行。

```bash
PYTHONPATH=solver OPENBLAS_NUM_THREADS=1 python3 -B - <<'PY'
import engine
from verify_electrical import fixture
def trial(I=5, P=.2, cu=35, pure=False, tj=None, search=False, **nl):
    d,e=fixture()
    if pure:
        del d['electrical']
    e.update(current_A=I, alpha_per_K=.00393, action='ampacity' if search else 'coupled',
             search=dict(max_A=8,tolerance_A=.01))
    if tj is not None:
        e['tj_limits_C']={'Q1': tj}
    d.update(cu=[cu,35], sources=[['Q1',1,10,5,2,2,P]], packages={'Q1': [[20,.05]]},
             nonlinear=dict(enabled=True,tLimitC=150.,tolT=1e-6,tolP=1e-8,maxIter=100,relax=.8,**nl))
    r=engine.run(d)
    if search:
        a=r['electrical']['ampacity']
        print(a['lower_A'],a['upper_A'],a['first_exceeded']['kind'])
    else:
        assert r['nonlinear_log']['converged']
        print(r['nonlinear_log']['peak_C'] if pure else r['electrical']['peak_C'])
trial()
trial(powerModels={'Q1':dict(kind='mos_split',pCond=.14,pSw=.06,alpha=.004,tempNode='Junction')})
for w in (.2,.05):
    trial(I=2.5,P=w)
for t in (70,25):
    trial(cu=t)
for pure in (False,True):
    for rad in (False,True):
        trial(pure=pure,autoNaturalConv=True,convectionInputMode='conv_only',
              radiation=dict(enabled=rad,emissivity=.9))
for tj in (None,125):
    trial(search=True,tj=tj)
PY
```
