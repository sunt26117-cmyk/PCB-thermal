# 电热瞬态内存保护与多核工作区验收

基线为 `main 7ea7be6` 加本地修改。验收平台为 Windows x64。构建目录为 `D:\Codex\PCB-Thermal-Builds\p0-memory`，日志与 release 目录同级。此次为本机完整版，保留 PCBA STEP 相关改动。

## 预算反例

在 `verify_growth_budget.py` 中注入进程驻留 1022 MiB、系统可用 1280 MiB、进程上限 8192 MiB。使用 100001 行 CSC 星形传热网络和给定解析温度向量。该算例的中心节点有 100000 条连接，保留多重网格填充风险检查。

- 原来把进程总需求和剩余内存的 80% 比较，仅剩 2 MiB 可新增。真实旧代码报出“附加边界节点的多重网格与对角 CG 均超出内存预算”。详见 `growth-before.log`。
- 修正后可新增 1024 MiB，对角 CG 预计新增约 16.0 MiB，通过了解向量及真实残差断言。多重网格仍被拒绝。详见 `growth_budget.log`。
- 新增量同时受剩余内存的 80% 和进程剩余额度约束。保留系统提交限制、32 位上限和静态全峰值估算。未知可用内存时不给驻留额度。恰好到界和超出 1 字节均有断言。
- 必要分配受阻时，按检查点最多清理一次可重建的内存缓存并重新实测。清理条目数不抵扣预算。保留正在使用的求解对象、用户结果和磁盘数据。仍不足就执行受保护的后备路径或报错。

## 生产路径验证

| 检查 | 实测 |
| --- | --- |
| 原生稳态 CSC 和 CSR 各 100000 行 | 4 线程，最大温差 0 K |
| 单个或三个附加边界节点，CPU、GPU 请求后回到 CPU、自动，共六例 | 与基准曲线最大差 1.71e-15 K 以内，最大能量差 6.10e-14 W 以内，时刻与首次越限一致，铜损、投影功率、压降、峰温通过原断言 |
| 包内求解代码与原生 DLL，三个附加节点 | 前置稳态 11 次，瞬态 24 次，工作区创建 2 次、复用 33 次、释放 2 次，结束占用 0 字节 |
| 温变铜的预算收紧与恢复 | AMGCL → 多核 Jacobi 三次 → AMGCL |
| EXE 启动及接口 | MKL Pardiso 小板通过，RTX 5060 Laptop GPU 实际调用 18 次，核对 22 个求解文件和原生 DLL 与构建输入一致 |

六例小板由 `engine.run` 求解，测试中下调原生入口规模门槛，并模拟 AMG 预算不足以保证覆盖低内存分支。生产门槛及容差保持原值。工作区只复用五个 FP64 向量的存储，每次均重新读取和校验矩阵。旧 DLL 仍可用原接口。GPU 冒烟使用独立支持的工况。

原 582.76 秒失败任务缺少失败瞬间的成对内存读数和完整输入。日志中的 1022 MiB 峰值不能代表失败瞬间驻留量。以上反例的预算差值不等于释放的物理内存。本轮没有复跑该任务，未测整板提速，也未处理旧结果与失败时间线混显。

## 复现

在工程根目录用 PowerShell 执行。17 组定向回归全部通过，分别记录在下列脚本名去掉 verify_ 后的同名 log 文件。large_pulse_cpu 只跑默认回归，不加大型原生压力测试参数。

```powershell
$py = '.\desktop\.venv\Scripts\python.exe'
$dir = 'D:\Codex\PCB-Thermal-Builds\p0-memory'
$env:PCB_THERMAL_NATIVE_64BIT = '1'
$env:PYTHONUTF8 = '1'
$dll = "$dir\native\amg_cpu.dll"
& $py -B solver/verify_growth_budget.py
& $py -B solver/verify_pressure_caches.py
& $py -B solver/verify_diagonal_workspace.py --dll $dll --old-dll "D:\Codex\PCB-Thermal-Builds\arc-p0\native\amg_cpu.dll"
& $py -B solver/verify_enclosure_diagonal.py --dll $dll
& $py -B solver/verify_pre_steady_diagonal.py --dll $dll
& $py -B solver/verify_auto_solver.py
& $py -B solver/verify_bordered_amg.py --dll $dll
& $py -B solver/verify_memory_recovery.py --dll $dll
& $py -B solver/verify_mixed_backend.py
& $py -B solver/verify_aggregation.py
& $py -B solver/verify_amgcl_progress.py
& $py -B solver/verify_diagonal_amg.py --dll $dll
& $py -B solver/verify_steady_diagonal_kernel.py --dll $dll
& $py -B solver/verify_pulse_pattern.py
& $py -B solver/verify_load_focus.py
& $py -B solver/verify_large_pulse_cpu.py
& $py -B solver/verify_strict_time.py
& $py -B scripts/smoke-exe.py "$dir\release\full\BLDC_PCB_Thermal_v1.0.exe" --gpu available
```
