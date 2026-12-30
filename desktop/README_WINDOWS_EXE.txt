BLDC PCB Thermal CAE 1.0.0 · Windows x64

1. 环境
建议 Windows 10/11 x64、Python 3.12 x64。安装 Python 时选择加入 PATH。
双击 run_native.bat 从源码启动。双击 build_exe.bat 会在隔离的 .venv
安装依赖并打包到 dist\BLDC_PCB_Thermal_v1.0.exe。

2. 离线安装
已有 EXE 可在本机离线运行。WebView2 不可用时，可以使用系统浏览器：
BLDC_PCB_Thermal_v1.0.exe --browser

如需在无网机器上从源码构建，请在 Windows x64、相同 Python 版本的联网机器运行：
python -m pip download -r requirements.txt zstandard==0.23.0 -d wheelhouse
Invoke-WebRequest https://conda.anaconda.org/conda-forge/win-64/ngspice-exe-41-h295a5eb_0.conda -OutFile .\wheelhouse\ngspice-exe-41-h295a5eb_0.conda

复制 wheelhouse 到套件，在 PowerShell 中设置环境并运行打包：
$env:PIP_NO_INDEX = '1'
$env:PIP_FIND_LINKS = (Resolve-Path .\wheelhouse).Path
.\build_exe.bat

Windows x64 默认安装 Intel MKL Pardiso。启动时按进程亲和性、物理核心数和线程设置取小值，最多 8 线程。
PCB_THERMAL_CPU_THREADS 可进一步限制线程。设置 PCB_THERMAL_DISABLE_PARDISO=1 可强制使用 SuperLU。
热矩阵首次直接分解从 15,000 个未知量起尝试 Pardiso。小矩阵、非对称矩阵或加速校验失败时使用 SuperLU。

板图瞬态的自定义激励、频谱和外接电路需要 ngspice 控制台及 Visual C++ x64 运行库。
build_exe.bat 校验安装包、程序和许可证的 SHA-256 后再打包。wheelhouse 优先于在线下载。
源码直接启动可先设置 PCB_THERMAL_NGSPICE 为可信 ngspice_con.exe 的绝对路径，
也可在构建后使用 run_native.bat 自动读取 .venv\ngspice。普通 PWM 解析模式无需 ngspice。
该脚本生成桌面基础包。含原生 AMGCL、STEP、cuDSS 的完整包另按仓库 windows-full.yml 构建。

3. 运行状态
主进程和求解进程内存显示在顶部状态栏。停止计算会回收活动求解进程。
原生服务监听 127.0.0.1，Gerber 和仿真数据在本机处理。

4. 多核与 GPU 自检

请先运行一次 run_native.bat 安装桌面依赖，关闭程序后双击 check_hardware.bat。
它在本机计算一个 100,000 节点的已知解，输出 hardware-*.json。检查 checks 下各项的
status 和 executed。skipped 表示未执行该项，整体 passed 允许可选后端缺失。
每台电脑分别运行。日志可能包含本机 DLL 目录，分享前请检查路径。
双击 benchmark_cpu.bat 按可用线程运行 10 万节点的多核基准，结果写入 cpu-benchmark-*.json。
对比时请检查实际后端、线程预算和回退记录。完整板脉冲的参数见 docs/windows-cpu-benchmark.md。

10 万节点基准使用常规 CPU 或 4、8 线程 AMGCL。65 万行起的智能电热大板还支持双核。
大板多核按物理核心、进程亲和性、作业和线程限制选择 2、4 或 8 线程，须通过内存检查。
结果显示实际采样线程数。缺少 VCOMP140.DLL 时，请从微软安装 Visual C++ x64 可再发行组件。
https://aka.ms/vs/17/release/vc_redist.x64.exe
将 check_multicore.cmd 与 BLDC_PCB_Thermal_v1.0.exe 放在同一目录，可直接运行成品 CPU 自检。
原生栅格计算按预算选择 1、2、4 或 8 线程。应用同时遵守 OMP、MKL 和 OpenBLAS 的线程上限。
本源码包不带编译好的原生库。需要 AMGCL 时，参考 amgcl/README.md 构建两个 DLL，
并在启动前于 PowerShell 指定自己信任的本地目录。可用以下命令验证后启动。

$env:PCB_THERMAL_AMGCL_ROOT = (Resolve-Path .\amgcl).Path
.\check_hardware.bat
.\run_native.bat

GPU 可选。需 Windows x64、支持 CUDA 的 NVIDIA 驱动及 System32 中的 NVML。
完整版随附 cuDSS。AMGX 2.5.0 为可选外置运行库，须在启动前设置 PCB_THERMAL_AMGX_ROOT。
详见 docs/amgx-build.md。只有独立进程的自检通过后，界面才能选用 AMGX。
无 NVIDIA 卡、仅有 Intel/AMD 显卡、缺少 CUDA 运行库或显存不足时使用 CPU。
在需要 GPU 的机器上，可用已有 .venv 和独立目录安装指定版本，再从同一 PowerShell 启动。

.\.venv\Scripts\python.exe -m pip install --only-binary=:all: --no-deps --target .\cuda-libs -r requirements-gpu.txt
$env:PCB_THERMAL_CUDA_ROOT = (Resolve-Path .\cuda-libs).Path
.\check_hardware.bat
.\run_native.bat

多张 NVIDIA 显卡会自动选一张。PCB_THERMAL_GPU_DEVICE 可指定 CUDA 可见序号，从 0 开始。
如已设置 CUDA_VISIBLE_DEVICES，以过滤重排后的 CUDA 序号为准。显式指定失败会回退 CPU。
常规 GPU 路径支持固定热矩阵电热脉冲，10 万至 50 万行、最多 600 万非零元。
四叉树需手动选择优先 NVIDIA GPU 并启用四叉树 GPU。固定热矩阵可选多核 CPU 回退。
在智能电热单脉冲下额外勾选扩展，可试算至 70 万行及分层温变铜。温变铜失败时回退常规 CPU。
仅限固定换热边界，显存、主存和残差检查仍生效。真机测试步骤见 docs/gpu-extended.md。
信号互感的回路闭合高度复核与实板数值见 docs/si-loop-sensitivity.md。
源码套件未包含真实验收板和前端单元测试。--native --board、--bldc 及前端回归请在完整仓库运行。
驱动无响应时可停止计算，设置 PCB_THERMAL_DISABLE_GPU=1 后重新启动程序。

5. 许可
LICENSE 为项目许可证，solver\LICENSE 为上游 PCB Thermal Lab 授权文本，
vendor\three\LICENSE 为 Three.js MIT 许可。其他组件遵循各自安装包的许可证。

6. STEP 装配
在 3D 视图右侧点 STEP ＋ 导入装配。移动页可选整组或单件，按板轴拖动或输入毫米偏移。
旋转页对整组按 X、Y、Z 顺序旋转，固定原装配中心。绕 X 或 Y 翻面会交换上下盖角色，
PCB 上的导热垫不会跟随外壳翻面。手动改角度后请检查上盖和底壳的指定及板壳间距。
对孔页黄色圆圈代表 PCB，蓝色十字代表 STEP。先调方向再对孔，自动建议需要至少两对孔，
最大匹配误差为 0.2 mm。请核对孔位后选择“按建议移动”，只调整 XY，不改变 Z 和旋转角。
手选一对只保证该对孔同心。旧版保存的 STEP 缺少孔信息时请重新导入。
姿态随工程保存。倾斜件可以只作 3D 显示，启用热耦合时等效盖板须与 PCB 平行且覆盖板框。
净空按等效平板计算。请另行核实实际碰撞、安装可行性和热接触位置。

7. 信号耦合
在“多路瞬态”中可叠加不同频率 PWM 的互容、互感和共地压降影响。可对比 RC 与 C–R–C π 型滤波，
试算受扰线串阻和两侧对参考地电容，检查干扰峰值、采样点误差和正常信号建立时间。
板上已有器件可按网络及引脚绑定。分析不会改写布线或元件。周期限制与模型范围见 docs/si-mixed-pwm.md。

8. 本地工程库
同一 Windows 账户的桌面程序共享 %LOCALAPPDATA%\PCB-Thermal\projects.sqlite3。
移动或更新 EXE 后仍可打开原有工程。更换电脑时可导出单个工程 JSON，或在退出所有桌面实例后
备份整个 PCB-Thermal 目录。工程库保存在本机，包含工程所用的板图和仿真数据，请妥善保管。
删除分类会将其工程移至未分类。删除工程后可从回收站恢复，彻底删除后需从外部备份恢复。
若其他窗口已保存同一工程，先另存副本保留当前修改，再刷新列表核对版本。
