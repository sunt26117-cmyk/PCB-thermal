# PCB Thermal 0.6.1 · Windows x64 便携版

完整解压后运行上级目录 start.bat。详见 使用指南.md。Windows 启动未实机验证。

## 操作和精度
请阅读 使用指南.md。可从 sample/BLDC.zip 开始。用 python verify_v5.py 检查局部降阶和过孔诊断，用 python verify_v4.py 检查壳体与封装端口数值计算。数值回归不能替代实测，网格与时间步需分别检查收敛。Gerber 导入后复核孔、层序及焊盘，槽孔及非金属化孔未建模。

## 来源

pcbthermal/ 按 MIT 许可节选自 Pedro Silva (PMS Labs) 的 PCB Thermal Lab 2.9.0，保留 LICENSE。https://github.com/silvapmm/pcb-thermal-lab
本工具使用独立入口、网页、热矩阵投影与瞬态推进代码，不包含上游完整桌面程序。
