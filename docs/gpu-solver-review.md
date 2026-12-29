# 单机电热脉冲加速方案评审

本页保留选型时的判断。后续已完成单卡 AMGX 和 cuDSS 迭代修正，见 [K 版实测与复现](win64k-pulse.md)。

## 判断依据

使用仓库 [8 A、5 s 重建板](desktop-pulse-v24.md)，Windows、RTX 5060 Laptop、分层温变铜、FP64。见[本机日志](handoff/desktop/windows-gpu-637882.json)。同样的保护条件下，一次运行在第 84 次 GPU 主求解之后因主存预算回退，另一次 229 次主求解全部成功。完整求解 198.6 s，其中 GPU 接口调用合计 111.5 s，瞬态更新铜导热约 30.0 s。前一个计时包括主机处理和残差复核，不能解释为纯显卡核心计算时间。

- 本机 637,882 行，4,451,486 个非零元。完整 FP64、INT32 CSR 约 53.38 MiB，上三角约 31.55 MiB，一个 FP64 向量 4.87 MiB。cuDSS 分析阶段曾估算设备峰值约 874 MiB。完整运行中观察到的整卡空闲显存最大降幅 1,314 MiB，还受别的进程影响。
- [V24 的 5,942,251 行](v24-mesh-cost.md)属于另一套稳态精度工况。假定每行 7 个非零元，按 `12 × nnz + 4 × (n + 1)` 字节计算，完整 CSR 约 498.69 MiB，上三角约 294.68 MiB，6 个向量合计 272.01 MiB。尚未计入 AMG 层次、因子、工作区、主机电网和热图。10.818 GB 是历史主存预估值。
- Windows 和驱动负责资源分配。应用要检查下次申请的峰值，系统报告的可用量可能在别的程序申请时变化。参见 [CUDA 显存查询](https://docs.nvidia.com/cuda/cuda-runtime-api/cuda_runtime_api/group__CUDART__MEMORY.html) 与 [Windows 显存预算](https://learn.microsoft.com/en-us/windows/win32/api/dxgi1_4/ns-dxgi1_4-dxgi_query_video_memory_info)。

## 推荐顺序

1. **先减少固定拓扑上的重复装配与快照。** [热导更新](../solver/adaptive/materials.py)的 `_laplacian` 每轮重建增量邻接、转置和对角项。[时间离散](../solver/nonlinear_step.py)和 [cuDSS 入口](../solver/electrical/cudss_backend.py)在适用路径分别复制 CSR。建议装配时记录热边到 CSR 的位置，对同一对热节点的多条通路求和，预留对角元，后续从基准热导按当前温度和时间步更新数据。已接受的快照必须独立于可写工作区，拒步、越限探测或拓扑变化时作废。不得复用旧的温变矩阵数值。cuDSS 已上传上三角并复用符号分析，完整运行仍需 228 次数值重分解。
2. **用 AMGX 做同网格 FP64 对照。** [NVIDIA AMGX](https://github.com/NVIDIA/AMGX) 提供单卡构建、AMG 与 Krylov 求解器，可参考[官方 PCG 示例](https://github.com/NVIDIA/AMGX/blob/main/src/configs/PCG_AGGREGATION_JACOBI.json)和 [C API](https://github.com/NVIDIA/AMGX/blob/main/include/amgx_c.h)中的 `AMGX_matrix_replace_coefficients`、`AMGX_solver_resetup`。同一稀疏图只传一次索引。首次建层、更新数值、刷新预条件、线性迭代、回传分别计时。先按固定对称正定预条件测试 PCG，若预条件在同一次线性求解中变化，另测合适的灵活 Krylov 方法。[PCG 条件](https://petsc.org/release/manualpages/KSP/KSPCG/)同时约束矩阵和预条件。尚未在本机编译、实测 AMGX。
3. **有测量依据后再试混合精度和无矩阵算子。** 优先只将预条件降为 FP32，外层状态、热导计算、真实残差与守恒仍用 FP64。无矩阵算子可利用共享 XY 面，层数从网格读取，保留实际过孔、接触、环境和边界扩展。瞬态算子为 `diag(C / dt) + weight * K(T)`，延迟修正仍在右端。显存收益需包含预条件器本身。
4. **暂缓自研几何多重网格、区域分解和混合内存。** 后两类多层/分区算法需先证明跨缝拓扑和通量一致性。已安装的 [cuDSS 0.7.1](https://docs.nvidia.com/cuda/cudss/0.7.1/types.html) 支持将部分因子放在主机，需在分析前启用。仅在显存吃紧且主存充足时考虑。当前整板重采样已让局部参与全局迭代，无需靠分区才能反馈。

## 采用条件

先验证 109,662 行含越限的对照，再验证 637,882 行重建工况。对照同一网格、激励和接受步序，同步检查峰温、全场、首次越限、铜损、压降和热平衡。保留原有 [FP64 复核与回退门槛](../solver/verify_gpu_extended.py)，记录主存、提交量与显存峰值。相同设备串行多次比较端到端中位数，含首次初始化和失败重试。新后端先保持关闭。物理输入和网格精度需另行验收。
