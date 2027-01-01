# BLDC PCB Thermal CAE 1.0.0

PCB 瞬态和稳态热分析工作台。支持 Gerber 与 Excellon 导入、热源与测点编辑、TIM 与散热器接触、Cauer 封装热网络、非线性功耗和局部细网格。仿真在当前设备上运行。

> **从这里接手**　[最新工程清单](docs/solver-current-status.md) · [求解算法与架构](docs/solver-algorithms.md) · [模块索引与验收记录](docs/desktop-index.md) · [Windows 完整版与开发交接](docs/HANDOFF.md)。旧套件和浏览器包与当前桌面源码版本不同。

## 运行

| 方式 | 启动 | 依赖 |
|---|---|---|
| Web 源码 | 根目录执行 `npm install` 和 `npm run dev`，打开终端给出的地址 | Node.js 24，默认在线加载 Pyodide |
| Windows 源码 | 根目录安装 `desktop/requirements.txt`，执行 `python desktop/app_desktop.py` | Windows x64，建议 Python 3.12 |
| Windows EXE 套件 | 解压 `public/BLDC_PCB_Thermal_Windows_EXE_Kit.zip`，双击 `run_native.bat` 或 `build_exe.bat` | 初次安装依赖需要下载包或配置本地 wheel 目录 |
| 单文件 HTML | 用 Chrome 或 Edge 打开 `public/BLDC_PCB_Thermal_v1.0.html` | 自带界面、示例和求解器，默认在线加载 Pyodide |

Windows EXE 支持离线求解。若电脑没有可用的 WebView2，可加 `--browser` 使用系统浏览器打开本机界面。运行器仅监听 `127.0.0.1`。示例文件为 [BLDC.zip](public/sample/BLDC.zip)。

电热脉冲默认可用 CPU 越限探测缓存；可选 NVIDIA cuDSS GPU 后端和 GPU 版 EXE 构建步骤见 [electrothermal-acceleration.md](docs/electrothermal-acceleration.md)。默认 CPU 构建不包含体积较大的 NVIDIA 运行时。

## Gerber 和结果

- 导入检查列出铜层文件、板框、钻孔识别和预览提示。MOS 和分流电阻分类基于位号与标签，建立热源前需核对器件位置及实际功耗。
- 工程 JSON 保存输入，兼容 0.6.1。编辑后会在当前浏览器的 IndexedDB 写入一份恢复副本。恢复副本与网址及浏览器配置绑定，长期保存请使用「保存工程」。
- 曲线 CSV 导出当前选中工况，温度单位是 °C，可以用 Excel 打开。计算报告 JSON 保存输入参数、温升序列与诊断，打印报告支持浏览器的「保存为 PDF」。
- 原生界面显示主进程及求解进程的工作集、求解进程峰值。计算阶段实时显示已用时，同参数重算用上次耗时估计剩余时间，Picard 轮次在求解结束后读取。
- 局部窗口的热边界由全板粗解提供。能量收支记录环境散热、跨界导热、共享节点热流和储热。数值一致性通过仍需要实板数据校准。

## 源码目录

| 目录 | 内容 |
|---|---|
| `solver/` | Python 求解器和数值回归 |
| `public/web/` | Workbench 前端、2D/3D 温度视图和导出 |
| `desktop/` | 本地服务、Windows 打包和启动脚本 |
| `scripts/` | 发布构建、Pyodide 离线准备和 EXE 启动检查 |
| `.github/workflows/` | Linux 测试和 Windows x64 构建 |

## 构建和复验

```powershell
npm run lint
npm test
npm run test:core
npm run test:stage4:v24
npm run test:desktop
npm run build:release
npm run check:solver-bundle
```

`build:solver` 从 `solver/` 重新生成 `public/thermal.zip`。`build:html` 会先同步求解器，再用声明的 esbuild 依赖生成单文件 HTML。`build:desktop` 生成安装与打包套件。发布产物放在 `public/`。Windows 构建后可用 `python scripts/smoke-exe.py 路径\BLDC_PCB_Thermal_v1.0.exe` 检查启动、预览、求解和内存状态。

V24 使用仓库内四层无刷驱动板。激活原生 Python 环境后，执行 `npm run test:stage4:v24 -- --full` 追加细网格和真板电热对照。预算不足或超时返回 2，不计通过。详见[工况与限制](docs/adaptive-4b.md#v24)。

原生数值测试需要 NumPy、SciPy、Shapely 2、psutil、threadpoolctl。Windows 依赖清单还安装 PyPardiso/MKL 和 PyAMG；未安装 PyAMG 的环境仍可运行 Jacobi-CG，但大板会慢得多。

### Web 离线部署

先在可联网环境准备固定版本的 Pyodide、NumPy、SciPy 和 OpenBLAS，再把运行时目录与项目移到脱机环境。项目的 Node 依赖需提前安装好。

```powershell
python scripts/sync-pyodide.py D:\Runtime\pyodide-0.27.7
$env:PCB_THERMAL_PYODIDE_DIR = 'D:\Runtime\pyodide-0.27.7'
npm run dev
```

打开 `http://localhost:3000/?runtime=local` 使用 Web 工作台，或者打开 `http://localhost:3000/BLDC_PCB_Thermal_v1.0.html?runtime=local` 使用单文件构建。单文件 HTML 用本地 HTTP 服务访问时使用同源运行时。

## 许可证

项目许可证见 [LICENSE](LICENSE)。有限体积模块来自 [PCB Thermal Lab](https://github.com/silvapmm/pcb-thermal-lab) 2.9.0，保留 [上游许可](solver/LICENSE)。Three.js 使用 MIT 许可，桌面套件内附 `vendor/three/LICENSE`。Pyodide 离线运行时保留其许可证和分发轮子的许可文件。NumPy、SciPy、PyInstaller、pywebview 和可选 Intel MKL 按各自许可分发。
