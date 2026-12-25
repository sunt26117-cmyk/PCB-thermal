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

在 Thermal 目录运行 python verify.py、python verify_v3.py、python verify_v4.py、python verify_v5.py 和 python test_import.py。项目根目录执行 python build.py html 或 python build.py win 可在线获取固定版本依赖并构建离线版。请在干净的源码目录构建，避免混入私人设计文件。

本项目对 [PCB Thermal Lab](https://github.com/silvapmm/pcb-thermal-lab) 2.9.0 的有限体积法模块进行集成，保留[上游 MIT 许可](Thermal/LICENSE)。运行库遵循各自的分发许可。

数值回归不代表实测精度。需复核铜厚、介质、过孔、接触和边界条件。槽孔和盲埋孔等结构有建模限制。不要将板面测点温度直接当作芯片结温。示例为合成板，不含实际产品设计。
