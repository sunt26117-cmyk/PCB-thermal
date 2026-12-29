# V24 智能网格与双档嵌套参考的独立对照

`scripts/compare-v24-nested.py` 只读归档。它对照公开 100 × 100 mm BLDC 板上同一组 VIN 端子和六个 1 W 热源，比较 10 A 稳态温升及各自独立搜索所得的 150 °C 电流区间。完整运行要求 [嵌套参考](v24-blocks.md) 的 R5 或 R6 已稳定，且粗档和细档均完成电流搜索。其他焊盘、负载或工程栅格不能混用。

原有的 0.50 与 0.25 mm 均匀参考收敛要求仍然适用。本对照始终输出 `formal_pass=false` 和 `ampacity_verified=false`。

## 本次独立对照

[智能网格归档](https://github.com/sunt26117-cmyk/PCB-thermal/actions/runs/52581032856)与[冷启动双档归档](https://github.com/sunt26117-cmyk/PCB-thermal/actions/runs/52588177689)已按下述步骤复核。[本地对照结果](handoff/desktop/v24-cross-verdict.json)为 `diagnostic_only`，程序按约定返回 1。表中场差和峰值差来自 10 A，电流差来自独立的 150 °C 夹逼。

| 两个解 | 0.25 mm 最大差 K | 0.50 mm 最大差 K | 原生峰温差 K | 电流区间最坏相对差 |
|---|---:|---:|---:|---:|
| 嵌套粗档与细档 | 3.372166 | 0.794357 | 0.054762 | 0.30349% |
| 智能与嵌套粗档 | 2.979721 | 0.981436 | 0.010956 | 0.44837% |
| 智能与嵌套细档 | 1.040620 | 0.414375 | 0.065719 | 0.16184% |

0.50 mm 面积平均会压低局部差值。0.25 mm 上嵌套两档之间的差值本身已超过 1 K，无法把智能与细档的差值全部归于智能网格。与[登记孔缘后 R9 的嵌套试验](v24-blocks.md)分开解读，不把两次结果拼成一次验收。

## 需要的归档

|来源|解压目录|必要文件|
|---|---|---|
|matched 运行 `52581032856`|`v24-matched`|`smart.json`、`fine.json`、`comparison.json`|
|同一 matched 运行|`v24-matched-fields`|`smart.npy`、`fine.npy`|
|同一次 COLD 运行|`cold-public-checkpoints`|`r4`、`added` 下的两份 manifest 和全部原始 NPZ|
|同一次 COLD 运行|`cold-json-prepare`|准备报告、两档前缀、分块报告和 `sha-prepare.json`|
|同一次 COLD 运行|`cold-json-search-coarse`、`cold-json-search-fine`|各自的搜索报告和 SHA 清单|

COLD 复用 `52581037998` 的 R4 检查点。公开 NPZ 在 GitHub 保留三天。下载时保留每个 artifact 的单独目录。运行编号用于记录预期来源，本地文件无法证明 GitHub 来源。下载方应核实仓库、工作流和运行提交。程序检查固定源码、输入、各文件摘要和跨报告一致性，报告标记 `github_origin_verified=false`。

## 使用

在当前仓库根目录运行。另取固定提交的干净副本供验证脚本导入，使用 Python 3.12 x64 及该副本的桌面依赖。可先单独运行最后一行小型自检，无需任何下载产物。

```powershell
$pin = '2692d46f693acec899604283724f75b424f4861c'
$source = Join-Path $env:TEMP ('v24-' + [guid]::NewGuid())
git worktree add --detach $source $pin
$env:PYTHONUTF8 = '1'
$env:OPENBLAS_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '1'
python -B scripts/compare-v24-nested.py --source $source --self-test
```

设置 `V24_COLD_RUN_ID` 为实际 COLD 编号，`V24_ARTIFACTS` 为新的解压目录。以下示例按运行分两次下载。

```powershell
$cold = $env:V24_COLD_RUN_ID
$root = $env:V24_ARTIFACTS
gh run download 52581032856 --dir $root --name v24-matched --name v24-matched-fields
gh run download $cold --dir $root --name cold-public-checkpoints --name cold-json-prepare --name cold-json-search-coarse --name cold-json-search-fine
python -B scripts/compare-v24-nested.py --source $source --artifacts $root --cold-run-id $cold --report cross-check.json
```

目录分散时，可将 `--artifacts` 替换成 `--matched <JSON目录> --fields <NPY目录> --cold <各cold-*目录的父目录>`。报告写入新文件。退出码 0 表示所有独立对照指标在阈值内，1 表示至少一项超出，2 表示归档、物理条件、审计或必要的参考收敛证据不完整，不能给出定量结论。

## 核查口径

- 程序按固定提交复原原始请求。允许搜索和额定计算的操作名不同。核对板件、材料、端子、源、温限、0.05 mm 电网络、0.025 mm 铜图、拓扑摘要、47 个匹配铜岛和 21 个选中孔。固定求解源码已检查 307 个镀通孔和孔位顺序，分块报告再次核对总数。热容相对差限值为 10⁻¹⁰。
- 重放每轮加密选择，核对检查点内外摘要与 Windows 生产依赖版本，另记本地读取环境。重建最终粗档控制体边界，检查每个粗格恰有四个细格。R5 或 R6 的原生四子格均温、0.50 mm 同面积场和峰温差均须满足 1 K 限制。前缀及搜索归档必须绑定同一 10 A 原生温度和焦耳热摘要。逐点重放由 COLD 执行，本程序检查其四层记录，无法还原未保存的每个重放样本。
- matched 的 `fine.npy` 是原均匀 0.25 mm 的独立 10 A 结果，与 R4 的均匀细档逐点交叉检查。`smart.npy` 是原生温升按面积投影后的四层 400 × 400 结果。原始求解已验证常数保持及双向面积。每层采用从下向上的物理 y 坐标，原点位于板左下角。
- 把两个分块场按整数矩形交叠面积分别投影到 0.25 mm，每层同时检查源面积、目标覆盖和温升面积积分。大于目标格的粗控制体按常值分摊，不能由此恢复其内部梯度。每四个 0.25 mm 格取均值得到 0.50 mm 场，并核对原分块母格积分。
- 三组比较依次为粗档减细档、智能减粗档、智能减细档。两个公共尺度分别报告最大差、P95、超过 1 K 的点数、带符号最差差值、位置及对应温升。原生峰和热点单列，智能侧来自求解时对原生状态的直接检查。归档没有智能逐叶边界、逐叶温度或逐叶焦耳热，无法做逐叶误差分析。
- 每次试算核对六项固定功率、铜耗和电流乘压降、功率投影误差 10⁻¹² W、平衡和残差 10⁻⁶ W。铜耗可随温度反馈产生真实差异，报告列出相对差。区间端点必须实际夹住 150 °C，宽度不超过 0.01 A。最坏相对差取左侧下界除右侧上界、左侧上界除右侧下界两种比值与 1 的最大绝对差，限值 2%。10 A 的场差不能推用于 35 A 或极限电流的场差。
