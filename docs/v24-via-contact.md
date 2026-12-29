# V24 孔壁接触核对

**生产智能网格和生产规则网格都会登记热源。** 对公开 BLDC 板原始六个 4.5 × 4 mm 顶层热源、每个 1 W、50 µm 电铜图和 25 µm 热铜图，[独立均匀参考](../solver/verify_v24_uniform.py)与生产采用同一孔口判据。[历史整板分块参考](v24-blocks.md)省略了接触判定中的热源几何。`heater_rim_changes = 1` 指 307 个孔 × 4 层中有一个孔层的接触比例改变。两种分块工况都只通过热源端口注入一次 6 W。

## 登记顺序和可比范围

- [`engine.board`](../solver/engine.py#L187) 返回的 `Problem` 尚未登记热源。[`engine.prepare`](../solver/engine.py#L576-L625) 在板和网格检查后逐行校验 `sources` 和 `probes`，仅对 `sources` 调用 `p.add_heater(int(layer), 1, rect=…, name=name)`。随后 `mark_envelopes(p,d)` 标记多焊盘包络，添加静态散热接触，再将同一个 `p` 交给 `adaptive.coupled.prepare` 或 `fvm.Network`。智能回退整板时递归新建并重新登记。本例无 `sourcePads`。
- [规则](../solver/pcbthermal/fvm.py)和[智能](../solver/adaptive/interfaces.py#L112-L142)都经 [`viawell.build`](../solver/pcbthermal/viawell.py#L566-L662)。导入铜图每层取 48 条半步错开的径向线。每条从孔缘向外采至至少 0.5 mm、至少三个像素，沿线采样覆盖率均 ≥ 0.5 才算有铜。另将**孔缘点**落入该层有效热源多边形的方向并入，排除多焊盘包络。热源无需覆盖整条射线。[`CopperLaw.update`](../solver/adaptive/materials.py) 更新面内铜热导，未重定孔口接触。
- [历史分块](../solver/verify_v24_blocks.py#L504)的 `board_and_circuit` 直接调用 `engine.board`，未经过上述登记。`prepare_level` 先 `assemble` 建孔壁，后由 `fixed_inputs` 和 `ports` 分配热源功率。均匀参考 `physical_audit` 则在组装前测量裸孔、按生产方式登记、再测量。`block_rim_sha256` 指登记前，`via_rim_sha256` 指登记后。
- 接触判据一致仍需分别核对空间离散。均匀参考和分块按 25 µm 格计算孔覆盖权重，再转移至控制体，层对贡献为 `G uuᵀ`，其中 `u` 为两层带相反符号的权重向量。规则网格按其实际步长取孔覆盖。智能网格按 `mesh.pitch` 取覆盖，再以各叶元权重并联层间支路。以下数字只适用于 **25 µm 孔覆盖格**。

## 唯一改变的孔

按公开板导入顺序为第 27 孔（零基 26），中心 (31.20002, 33.20002) mm，孔径 0.3048 mm。Q1 中心在 (32.20001688, 31.60001808) mm，孔心距矩形最近边约 0.400 mm，大于半径 0.1524 mm。L1 至 L4 的通过方向数由 (36, 0, 48, 0) 变成 (48, 0, 48, 0)。L1 由 0.75 变成 1，其余三层不变。

| 量 | 历史分块 | 登记热源 |
|---|---:|---:|
| L1 面铜至孔壁热导 W/K | 18,532.3027162 | 24,709.7369549 |
| 各层间孔筒热导 W/K | 0.01734789 | 0.01734789 |
| 消元后唯一层对热导 G₁₃ W/K | 0.00867393542303882 | 0.00867393643798507 |

该孔有 140 个覆盖像素，`ln(r_eff/r_t)` 约 3.564 × 10⁻⁶，高于 10⁻⁶ 的等温截断值。L1 接触热导有限，随接触比例增至 4/3。L2、L4 不接面铜，G₁₃ 为两端接触和中间两段孔筒四个串联热阻之和的倒数，主要受孔筒限制。实测 ΔG₁₃ = 1.01494625 × 10⁻⁹ W/K，相对变化 1.17011 × 10⁻⁷。该孔与 VIN 端子在同一顶层铜岛。[`reduce_well`](../solver/electrical/barrel.py) 的孔壁温度响应矩阵 H 和面温权重 P 最大逐项变化分别为 1.349 × 10⁻⁵ K/W 和 1.17011 × 10⁻⁷，电热反馈和孔耗投影也须重算。

全板用 `verify_v24_accuracy.fingerprint` 对按原次序的双精度数组取摘要，供核对。

| 数组 | SHA-256 |
|---|---|
| 孔心及孔径 | `2c4d155fbd06eab1bfc42cfb913bfd91bee135aed42bf34a543acef58bde7148` |
| 登记前各层接触比例 | `dc1d198fd6c4ed0fe6f32fc37224f2dd4fcd71c19fe9f160deeafa173404bb65` |
| 登记后各层接触比例 | `b5a54efe246f8f0ddcd8f6a04cdc2ba9923ef17026618d43a55c8a0eb1591789` |

## 窗口复核和整板重算边界

[归档窗口](../fixtures/gerber/v24-windows.npz)由 [`check_source`](../solver/verify_v24_windows.py#L31-L57) 以公开 Gerber 重建孔和热铜图，以原 10 A、0.25 mm 规则整板温升场截取边界。`Q1_rim` 是温度边界轨迹。接触复核只使用 `Q1_raw`、`Q1_box` 和 `Q1_vias`。Q1 的 6 × 6 mm 窗口左下角为 (29, 28.5) mm，目标为第二孔。仓库根目录运行以下 Python 片段即可校验窗口指纹并重现两孔变化，无需解温度场。

```python
import sys
import numpy as np
sys.path.insert(0, 'solver')
from pcbthermal import viawell
from verify_v24_windows import FIXTURE, payload, verify_inputs, window_problem

with np.load(FIXTURE, allow_pickle=False) as data:
    verify_inputs(data)
    p = window_problem(data, payload('full', 'fine', 150.), 'Q1')
masks = viawell.rim_masks(p)
heaters = p.heaters
for active in ([], heaters):
    p.heaters = active
    zones = viawell._zone_index(p, 4, masks)
    print([viawell.rim_copper_shares(p, v, 4, zones, masks) for v in p.vias])
```

另对 [Linux 第四轮 10 A](handoff/desktop/v24-blocks-round4.json) 两档已校验的整板温升场，按实际控制体与孔覆盖像素交叠加权。粗、细两档 L1 与 L3 加权温差为 9.458841 和 9.413772 K。**固定旧场**下 `ΔG₁₃ × ΔT₁₃` 分别为 9.600 和 9.554 nW，表示两层间等量反向的传热修正。该估算不能给出非线性整板峰温、第五轮误差或 150 °C 载流上限的变化。

历史 R1–R5 仍记录各自相同接触定义下的收敛。与生产或均匀参考比较时应冻结第五轮几何，以登记后的接触从冷态重建两档孔壁、电热映射和反馈，分别复核 10 A 及载流搜索，单独保存新证据。两档生产规则网格均已登记热源，Q3 窗口也无孔，此差异无法解释其 8.573616 K 温差。原验收门槛和历史结果均保持不变。
