# 当前 PCB 信号完整性

桌面源码将原来的四个入口合并到同一张板图。导入当前 PCB 后打开「信号完整性」。右侧选网时左图自动高亮，橙色为施扰信号，蓝色为受扰信号，紫色为参考网。图例同时列出名字。切换右侧页签、展开结果或收到计算结果时保留左图的铜层与视野。点图例、定位按钮或结果矩阵的定位单元才主动调整视野。轮廓超出显示预算时会提示，仅显示可用焊盘，求解仍使用原铜图。

## 操作

1. **选网与回流**。在「回路端口」搜索、点选施扰网和受扰网。核对每条回路的入口、出口和两个参考脚。点击「＋施扰」「＋受扰」扩展多路。间距与共地、多网筛查、共地矩阵共用板图。可将筛查网络或已核对的闭合回路带入端口，计算时根据端口重新提取互容、带符号互感和共地转移电阻。共地压降的注流、测压端另存。
2. **工况与滤波**。设置各源的 PWM、电压和电流变化量、相位以及边沿。多路可用不同频率。额定直流电流无法直接代替开关沿电流变化量。接收端填写阻抗、输入电容、采样时刻与容限。串阻两侧可各绑定一颗实物或虚拟对地电容。示波器 CSV、自定义激励和接收端外接电路使用 ngspice。
3. **结果**。确认实际回路及工况后运行。比较同一测点的基线、滤波后峰值、采样值和超限情况，选择受扰端及分源贡献联动左图。缺失耦合项时，允许显式计算已知项，但保留缺项标识，不能据此判定总体合格。

没有板图时先导入。缺少可靠网名和脚号的 PCB 需补齐资料。原独立「耦合瞬态」「多路瞬态」试算数据在旧工程中保留，不作为当前板结果。重开工程后重新核实端口及工况。更换板图时，旧请求返回的结果不能覆盖新板。

## 回归与边界

- 使用仓库四层 BLDC Gerber，在 [20 kHz 假设工况](si-board-transient.md#四层无刷驱动板回归) 下验证 W → H_A。P5_1 未滤波绝对峰值 0.192238 mV，R3 为 100 Ω、C6 为 1 nF 时为 0.0161354 mV。导出相同提取参数的网表经 ngspice 复算为 0.192304 和 0.016139 mV。此对照检验电路计算，几何提取与实板测量仍需独立标定。
- 同板 PWMUH → H_A 的互容未可靠分辨，界面明确保留缺项。合成板覆盖 2×2、异频、C7–R7–C8 双电容、参考网跨接、引线、CSV 及缺少 ngspice 后恢复。
- Edge 测试检查选网高亮、切页时缩放与平移不变、结果展开与定位、输入及滚动位置、控件未失焦时保存、换板和异步返回。桌面集成使用临时工程库，覆盖 Ctrl+S、重开、撤销和工程交换。

## 复现

在仓库根目录启用桌面 Python 环境，并确认可导入 Playwright、已安装 Edge，环境变量 PCB_THERMAL_NGSPICE 指向可信的 ngspice 可执行文件。使用独立的输出目录。

~~~powershell
npm run build
npm run test:web
npm run test:si-board
npm run test:si-spice
$out = Join-Path $env:TEMP ("si-board-" + [guid]::NewGuid())
foreach ($mode in 'default','bldc','bldc-pwm','metadata','routes','advanced','save-controls') {
    $flags = @()
    if ($mode -ne 'default') { $flags += "--$mode" }
    $dir = Join-Path $out $mode
    python -B -X utf8 scripts/smoke-si-board.py @flags --screenshots $dir --spice-dir $dir --ngspice $env:PCB_THERMAL_NGSPICE
    if ($LASTEXITCODE -ne 0) { throw "Edge failure $mode" }
}
python -B -X utf8 desktop/verify_project_ui.py --out (Join-Path $out 'project')
~~~

[操作与模型限制](si-board-transient.md) · [异频与滤波](si-mixed-pwm.md) · [外接电路](si-spice-engine.md) · [测量校核](si-measurement.md)
