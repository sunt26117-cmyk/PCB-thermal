# V24 独立工况　六颗 MOS 的 4 号焊盘各注入 1 W

此工况检验一个散热路径假设。每颗 MOS 的全部 1 W 都从顶层 4 号大焊盘均匀进入 PCB，1、3 号脚不直接注热。铜箔和锡膏图可确定矩形位置及尺寸，不能确定实际焊接覆盖率、空洞、分流比例、界面热阻或芯片结温。150 °C 限值针对四层 PCB 铜层的原生最高温度。

历史工况仍采用 4.5 × 4 mm 的器件中心矩形。[原工况的 10 A 规则参考](v24-reference-stages.md)最大差值为 8.573616 K。改变热源位置和面积会改变热边值问题。本工况的结果不能消除原差值，报告始终保留 `formal_pass=false` 和 `ampacity_verified=false`。

## 几何与条件

[脚本](../solver/verify_v24_real_pads.py)每次从[实板夹具](../fixtures/gerber/Gerber_无刷驱动_2026-12-25.zip)提取未舍入的焊盘，复用[图纸核查](v24-pad-audit.md)的 ZIP 摘要、飞针文件引脚、GTL 和 GTP 唯一闪绘匹配、铜面连通性与网络检查。六个 4 号焊盘的铜箔与锡膏开口均为相同的 7.18053 × 10.56640 mm 矩形，面积约 75.87235 mm²。下表坐标以板框左下角为原点，Y 轴向上。

| 器件 | 4 号脚网络 | 中心 X (mm) | 中心 Y (mm) |
|---|---|---:|---:|
| Q1 | VIN | 37.48588 | 31.60002 |
| Q2 | U | 16.68587 | 31.20002 |
| Q3 | VIN | 48.79525 | 49.38984 |
| Q4 | V | 28.59523 | 51.72345 |
| Q5 | VIN | 33.22281 | 87.05708 |
| Q6 | W | 15.82280 | 79.79068 |

VIN 电流仍从原有两端口注入和流出。U、V、W 焊盘上的 1 W 是固定器件损耗，不会新增电流端口。沿用 100 × 100 mm 板域、1.6 mm 板厚、四层 35 µm 铜、307 个金属化孔、50 µm 直流铜图、25 µm 热铜图、25 °C 环境和原有探针。探针仍在器件中心。保留 `copperOnly=false`，按焊盘与单元的真实相交面积分配功率。两档额定场另用矩形解析相交面积逐格复算注热，再检查细格功率求和与粗格一致，误差上限均为 10⁻¹² W。

## 复跑

在仓库根目录使用装有桌面依赖的 64 位 Python。每次求解指定全新目录，已有目录会被拒绝。前两条脚本命令分别核对图纸与输入、运行小型生成板。最后一条启动整板计算。仅核对 10 A 时给最后一条加 `--rated-only`。

```powershell
$py = '.\desktop\.venv\Scripts\python.exe'
$env:PCB_THERMAL_NATIVE_64BIT = '1'
$env:PCB_THERMAL_DISABLE_GPU = '1'
$env:OMP_NUM_THREADS = $env:OPENBLAS_NUM_THREADS = $env:MKL_NUM_THREADS = '1'
& $py -B solver/verify_v24_real_pads.py --dry-run
& $py -B solver/verify_v24_real_pads.py --self-test
& $py -B solver/verify_v24_real_pads.py --output pad-model
```

## 如何判断结果

1. 查看 `comparison.json` 的 `rated`。两档整板规则网格各自求 10 A 冷启动电热解。0.25 mm 细格按 2 × 2 等面积平均到 0.50 mm 粗格，比较四层共 160,000 点。最大差值和两档原生峰温差均须 ≤1 K，热容相对差须 ≤10⁻¹⁰。`attribution` 给出固定器件与焦耳热对最差点的有符号贡献。任一项超限即停止。
2. 额定对照通过后，两档各自从 0、10 A 开始独立搜索。0 A 仍保留六路 1 W。每个试算沿用[现有审计](../solver/verify_v24_ampacity.py)，核对原生热点、热平衡、残差、焦耳热投影和温度超限事件。搜索中的 10 A 场与独立额定场还须通过 `repeat_10A` 核验。每个区间宽度须 ≤0.01 A，且下端峰温 ≤150 °C、上端峰温 >150 °C。查看 `reference_sensitivity`，除原温度与热容门槛，两个区间的最坏交叉端点相对差还须 ≤2%。
3. 仅在两个规则参考都稳定后，运行同一热源的生产智能网格和独立搜索。要求实际使用 `aggregate_steady`、保护锚定并拒绝回退。`smart_vs_fine` 在 0.25 mm 公共网格比较四层场，峰温取各自原生解。区间误差统一取 `max(abs(test.lower/ref.upper - 1), abs(test.upper/ref.lower - 1))`。三组对照全部通过才置 `pad_model_pass=true`，仅适用于本假设。

`diagnostic_only` 表示仅做额定对照或有门槛未满足，请查看 `reason`。预算拒绝、求解失败或数据不一致会标为 `unverified` 并返回非零退出码。各阶段独立进程写入 JSON 试算记录。额定 `.npz` 包含四层原生温升、器件温升响应、器件功率与焦耳热，搜索 `.npy` 保存各档 10 A 对照场。小板自测使用 40 °C 限值与每路 2 mW，并注入 5 K 偏差验证早停，不能据此推断实板电流。
