# 四叉树 cuDSS 扩展试验

在此基础上增加了可选的温变矩阵复用。开启条件、当前算子残差复核、失败回退及时间对照见 [K 版实测与复现](win64k-pulse.md)。

此次扩展供 Windows x64 桌面端手动验证。它允许在同一张 NVIDIA 显卡上求解更大的四叉树热矩阵，并按层平均温度更新铜导热率。默认开关关闭。新增的 [Windows 实机联测与结果](windows-hardware.md) 单列真机数据和限制，下文保留 CPU 模拟记录。

## 如何启用

选择智能热网格、CG 迭代、电热耦合单脉冲和优先 NVIDIA GPU。勾选四叉树 GPU，再勾选「扩展到 70 万节点，支持分层温变铜（实验）」。项目中的对应配置如下。

```json
{
  "runMode": "pulse",
  "electrical": {
    "enabled": true,
    "action": "coupled",
    "thermal_mode": "smart",
    "transient_backend": "gpu",
    "quadtree_gpu": true,
    "quadtree_gpu_extended": true,
    "adaptive_mesh": { "solver": "cg" }
  },
  "nonlinear": {
    "enabled": true,
    "copperK": { "enabled": true, "level": 1 }
  }
}
```

这段配置只列求解设置。板材、电流、端口、铜导热参数和其他工程输入仍取自原项目。使用固定铜导热率时可以关闭 `copperK.enabled`。选择自动、仅 CPU 或只勾选旧四叉树 GPU 均不会启用扩展。使用原生 Windows x64、CUDA 12.9 和 cuDSS 0.7.1，安装和选卡参见 [桌面电热加速](electrothermal-acceleration.md)。

## 准入和回退

| 条件 | 原四叉树 GPU | 扩展试验 |
|---|---|---|
| 实际热矩阵行数 | 100,000 至 500,000 | 100,000 至 700,000 |
| 非零元 | 1 至 6,000,000 | 1 至 6,000,000 |
| 铜导热率 | 固定 | 固定或 L1 分层均温 |
| 越限探测 | CPU 独立求解 | CPU 独立求解 |
| 每次主求解的主存预检 | 512 MiB + 160 × (nnz + n) 字节 | 另加当前进程常驻内存 |

按装配后的行数和非零元判断。动态热边界、额外边界行、局部 L2 铜温、非迭代四叉树、带观测器的子模型及载流反推不进入该试验。扩展不会更改规则网格的 GPU 准入范围。指定工况分区时仍须通过相同的铜图、保护区和网格拓扑检查。

预检沿用现有的显存动态预留、单卡绑定、同步检查和 NVML 采样。首次数值分解前还需通过 cuDSS 符号分析返回的显存需求检查。行数满足条件不能保证分解所需显存足够。主存或显存不足、驱动或运行库故障、矩阵结构变化及结果不合格都会关闭当前会话，使用当前方程在 CPU 重算，后续主步保持 CPU。温变铜回退使用正常的当前矩阵 CG 路径，固定矩阵的可选 CPU 多核回退仍由原设置控制。

## 温变铜更新与校验

前置稳态每次 Picard 迭代使用当前的 `K(T)`。瞬态用本轮隐式阶段温度重新计算铜面热导、悬挂面修正和焦耳热，以 `C/dt + weight × K(T)` 求解温升增量。即使步长不变，也重新组装温变铜矩阵。越限探测在 CPU 上保留独立因子，不写入主步 GPU 槽。

第一次上传前规范化 CSR 并保存私有快照和上三角位置。再次求解时逐项核对完整的行指针和列索引。数值改变时重新检查对称性和正对角，按相同位置上传新值并执行 cuDSS 数值重分解。只有数值逐项不变时才复用已有数值因子。输入与输出均要求有限 FP64，cuDSS 索引用 int32。完整矩阵的原始 L1 残差、残差求和的绝对值和 `‖r‖₂ / (1 + ‖b‖₂)` 均须小于 `1e-10`。原有 Picard 收敛、热平衡、过温和事件检查保持不变。

查看 `electrical.performance.trials[*].acceleration`。其中 `experimental_extended` 表示选择了试验路径，`actual` 和 `gpu_calls` 描述实际执行，`fallback` 记录回退。发生 CPU 探测时可见 `mixed`。主槽的 `factors` 包含首次分解与 `refactors` 次数，`reuse` 单独记录数值因子复用。`main.max_balance_W` 为线性方程残差之和的最大绝对值，整板瞬态平衡另见 `transient_balance_W`。

## 验证和局限

在仓库根目录执行 `python3 -B solver/verify_gpu_extended.py`。默认模式在 CPU 上用 SciPy 和 PyAMG 模拟数值阶段，检查实际上三角数值、残差、回退和探测隔离。模拟统计中的 GPU 调用数用于确认代码路径，不代表硬件执行或性能。

* 109,662 行、8 ms 的 L1 温变铜电热脉冲与常规 CPU 求解对照。逐次独立重建瞬态方程，记录到 14 次步长与权重相同而矩阵数值改变的情况。主槽调用 28 次，首次分解 1 次，重分解 26 次，复用 1 次，CPU 探测线性求解 16 次。峰温差 0 K，输出场最大差约 5.42×10⁻²⁰ K。最大线性 L1 残差 9.38×10⁻¹⁴ W，瞬态热平衡误差 2.22×10⁻¹⁵ W。
* 637,882 行合成算例覆盖原地修改数值、相同数值复用和稀疏模式变化。700,000 行覆盖上限和运行中显存不足。另向主求解注入错误解，核对同一步及下一步均由 CPU 完成。
* 可选 `--snapshot DIR` 读取已有 BLDC 快照。目录中需有 SciPy 稀疏矩阵 `K.npz` 以及带热容 `C` 和功率向量 `b` 的 `arrays.npz`。在 637,882 行、4,451,486 非零元的固定温度快照上，用 0.5 和 1 ms 两个步长检查数值重分解，对独立 Jacobi-CG 的温升增量最大差分别为 1.16×10⁻¹⁵ 和 2.72×10⁻¹⁵ K。这项回放只改变质量项，未覆盖真板全程温度反馈。

安装可信运行库后，在 Windows x64 的 PowerShell 中运行以下命令。真机模式会分别运行 CPU 与 GPU 两次求解，检查网格、热场、峰温、功耗、压降、事件、显存和回退记录。主求解回退会导致验收失败。带 `--board` 的测试使用 [重建的 8 A、5 s 真板输入](desktop-pulse-v24.md)，打开工况分区，双方均关闭 CPU 专用的温变铜加速，以对齐装配路径。

```powershell
$env:PCB_THERMAL_NATIVE_64BIT = '1'
python -B solver/verify_gpu_extended.py --native
python -B solver/verify_gpu_extended.py --native --board
```
