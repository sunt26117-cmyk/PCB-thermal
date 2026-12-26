# BLDC PCB Thermal

面向 BLDC 三相桥与分流电阻的 PCB 瞬态热分析工具。支持导入 Gerber ZIP、手动框选发热焊盘与漏极边缘测点、外壳集中参数模型、Cauer 封装热网络和分段功耗。计算在本机完成。

## 运行

- 单文件版从 [Releases](../../releases) 下载 PCB_Thermal_v0.6.1.html，用桌面 Chrome 或 Edge 打开。
- Windows x64 便携版解压后运行根目录 start.bat。
- 源码版建议 Python 3.12，在项目目录执行以下命令，首次需联网安装依赖。

```sh
cd Thermal
python -m pip install -r requirements.txt
python app.py
```

用 sample/BLDC.zip 练习。选择逐个激励，六 MOS 和一个分流电阻可得到 49 条响应曲线。矩阵的行对应测点，列对应热源。详见[使用指南](Thermal/使用指南.md)。

## 开发和验证

在仓库根目录安装 JavaScript 依赖（`npm install`），并为 Python 安装 NumPy、SciPy。使用以下命令执行回归。

- `npm test` 依次运行 Web 与 Python 测试。任一阶段失败时返回非零退出码。
- `npm run test:web` 检查 Express 服务和前端数值工具。
- `python -B solver/verify_submodel.py` 输出逐项结果。添加 `--json` 可获取完整指标与各项阈值。

子模型能量审计只覆盖内部未知量。输入功率减去环境散热、截断面热流、共享节点热流及储热率得到差额，正向热流指流出内部区域。稳态 Picard 同时检查温度、功耗和能量差额（输入功率的 0.1%，绝对下限 1e-8 W）。非线性瞬态采用逐步 Picard 迭代。每段起始用两个后向欧拉半步，随后在隐式中点更新功耗、铜导热系数与换热系数。局部模型按局部温度及整板特征长度计算自然对流和辐射。迭代超限时内部时间步最多连续二分 3 层，保留原输出时刻与功率切换点。仍未收敛时停止并报告时刻、温度及迭代差额。温度超过设定值时标记超限，超过设定值 50 °C 时触发热失控风险保护。报告中的横向 Q_cut 曲线仅统计横向面导热，能量审计还计入跨界的其他连接。

本项目对 [PCB Thermal Lab](https://github.com/silvapmm/pcb-thermal-lab) 2.9.0 的有限体积法模块进行集成，保留[上游 MIT 许可](Thermal/LICENSE)。运行库遵循各自的分发许可。

数值回归不代表实测精度。需复核铜厚、介质、过孔、接触和边界条件。槽孔和盲埋孔等结构有建模限制。不要将板面测点温度直接当作芯片结温。示例为合成板，不含实际产品设计。
