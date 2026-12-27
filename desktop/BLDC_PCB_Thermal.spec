# -*- mode: python ; coding: utf-8 -*-
"""PyInstaller spec for BLDC_PCB_Thermal_v1.0.exe (Native 64-bit Offline Windows Build)."""

import os
from pathlib import Path

LAUNCHER = Path(SPECPATH).resolve()
ROOT = LAUNCHER if (LAUNCHER / "solver").is_dir() else LAUNCHER.parent

# Bundle solver/, public/ (excluding redundant standalone HTML & browser thermal.zip), and offline Three.js
datas = [
    (str(ROOT / "solver"), "solver"),
    (str(ROOT / "public" / "index.html"), "public"),
    (str(ROOT / "public" / "bridge.js"), "public"),
    (str(ROOT / "public" / "web"), "public/web"),
    (str(ROOT / "public" / "sample"), "public/sample"),
    (str(ROOT / "LICENSE"), "licenses"),
]

three_build = ROOT / "vendor" / "three" / "build"
three_addons = ROOT / "vendor" / "three" / "addons"
if not three_build.is_dir():
    three_build = ROOT / "node_modules" / "three" / "build"
if not three_addons.is_dir():
    three_addons = ROOT / "node_modules" / "three" / "examples" / "jsm"

three_license = three_build.parent / 'LICENSE'
if three_license.is_file():
    datas.append((str(three_license), 'licenses/three'))
if three_build.is_dir():
    datas.append((str(three_build), "vendor/three/build"))
if three_addons.is_dir():
    datas.append((str(three_addons), "vendor/three/addons"))

hiddenimports = [
    "numpy",
    "scipy.sparse",
    "scipy.sparse.linalg",
    "scipy.sparse.csgraph",
    "scipy.spatial",
    "scipy.ndimage",
    "shapely",
    "psutil",
    "threadpoolctl",
    "pyamg",
    "scipy.interpolate",
    "scipy.special._ufuncs_cxx",
    "webview",
    "clr",
]

# MKL dynamically selects kernels that PyInstaller's static analysis misses.
from importlib.metadata import distribution

hiddenimports.append("pypardiso")
binaries = []
for package in ("pyamg", "pypardiso", "mkl", "onemkl-license", "intel-openmp", "tbb", "tcmlib", "intel-cmplr-lib-ur", "umf"):
    for entry in distribution(package).files or ():
        if entry.suffix.lower() == ".dll":
            binaries.append((str(entry.locate().resolve()), "."))
        elif ("license" in entry.name.lower() or "licensing" in entry.parts) and entry.locate().is_file():
            datas.append((str(entry.locate().resolve()), "licenses/" + package))
if not any(Path(path).name.lower().startswith("mkl_rt") for path, _ in binaries):
    raise RuntimeError("Intel MKL runtime missing from build environment")

a = Analysis(
    [str(LAUNCHER / "app_desktop.py")],
    pathex=[str(LAUNCHER), str(ROOT / "solver")],
    binaries=binaries,
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=["tkinter", "matplotlib", "PIL", "pytest", "IPython"],
    noarchive=False,
)

pyz = PYZ(a.pure, a.zipped_data)

exe = EXE(
    pyz,
    a.scripts,
    a.binaries,
    a.zipfiles,
    a.datas,
    [],
    name="BLDC_PCB_Thermal_v1.0",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    console=False,
    disable_windowed_traceback=False,
)
