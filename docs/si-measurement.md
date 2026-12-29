# PWM 串扰波形的离线核对

脚本只依赖 Python 3 标准库。先在仓库根目录执行 `python -B scripts/compare-si-waveforms.py --self-test`。自测使用合成 CSV，只检查工具行为，尚无示波器实测结论。

## 采集与导出

1. 按[回路复核](si-loop-sensitivity.md)核实连接器、回流路径和电流方向。记录 PWM 工况、探头带宽与接地方式。测量受扰端相对接收参考地的电压，探头正端接受扰端。选择正常信号稳定的采样窗，预先确定无扰动电压。正常信号本身也在变化时，需先用独立参考取得扰动波形。
2. 在「信号耦合」完成单路计算，或在多路结果中点选一个受扰端，再点「导出波形 CSV」。同时保存分析 JSON，核实受扰端名称、参考方向、相位和采样时刻。脚本使用 `time_ns` 和合计 `total_mV`。多路的各源贡献不能分别取峰后相加。
3. 示波器 CSV 用 UTF-8、逗号分隔，首行为唯一列名，随后为按时间严格递增的数值行。以同一触发事件确定仿真零时刻，异频源须核对联合周期内的相位。脚本不搜索时间偏移、不翻转极性。

## 示例

```sh
python -B scripts/compare-si-waveforms.py --sim SI-waveform.csv --scope scope.csv --time-column Time --time-unit us --time-zero 1 --channel CH2 --voltage-unit V --voltage-zero 1.65 --window-ns 0 120 --sample-ns 50 --max-gap-ns 2
```

示例将示波器的 1 µs 对应仿真 0 ns，将 CH2 的 1.65 V 对应零扰动，核对 0–120 ns 窗口及 50 ns 的采样值。时间单位支持 `s/ms/us/ns`，电压单位支持 `V/mV/uV`，零点按所选原单位填写。最大采样间隔 2 ns 仅为示例，应根据需要辨认的最短尖峰预先指定。

若导出含 `baseline_mV`，脚本还计算仿真滤波前后变化。实测有匹配的未滤波对照时，追加 `--baseline-channel CH1 --baseline-zero 1.65`。该列须与主列共用时间轴和电压单位。[未滤波基线](si-mixed-pwm.md)对应移除串阻及两侧外加电容后的同一接收端。已装滤波器时串阻前端的电压不能替代该对照。缺少实测对照时脚本仅比较主通道。

## 读数

- 标准输出为 JSON。窗口内各自取绝对值最大的实际数据点，并列取最早者。`peak_mV` 保留符号，`peak_abs_mV` 为幅值。`peak_at_edge` 为真时请检查是否截断尖峰。多次开关时宜分窗核对同一边沿。
- `scope_minus_simulation` 按示波器减仿真计算，`peak_ns` 正值表示实测峰出现较晚。`sample_mV` 是指定时刻的电压差。落在两点之间时线性插值，`sample_bracket_ns` 给出所用时间点，`nearest_sample_offset_ns` 为最近记录时刻减指定时刻。
- `filter` 中的变化为装滤波器后减去未滤波值，峰值降幅以未滤波幅值为分母，分母为零时返回 `null`。
- 两份数据都须覆盖整个窗口，窗内各至少 3 点。示波器与窗口相交的采样间隔还须满足用户指定的上限。条件不满足则说明原因并以非零状态退出。仿真导出为非均匀时间序列，含模型极值与指定采样点，建议沿用分析 JSON 的 `sample_ns`。

结果始终为 `diagnostic_only`。采样间距无法证明探头带宽充足，窗口内的离散峰也不保证捕捉到真实尖峰。极性或幅值不符时须复查物理接线和模型假设。
