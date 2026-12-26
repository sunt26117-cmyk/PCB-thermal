# -*- mode: python ; coding: utf-8 -*-
"""PyInstaller spec for BLDC_PCB_Thermal_v1.0.exe (Native 64-bit Offline Windows Build)."""

import os
from pathlib import Path

ROOT = Path(SPECPATH).resolve()

# Bundle solver/, public/ (excluding redundant standalone HTML & browser thermal.zip), and offline Three.js
datas = [
    (str(ROOT / "solver"), "solver"),
    (str(ROOT / "public" / "index.html"), "public"),
    (str(ROOT / "public" / "bridge.js"), "public"),
    (str(ROOT / "public" / "web"), "public/web"),
    (str(ROOT / "public" / "sample"), "public/sample"),
]

three_build = ROOT / "vendor" / "three" / "build"
three_addons = ROOT / "vendor" / "three" / "addons"
if not three_build.is_dir():
    three_build = ROOT / "node_modules" / "three" / "build"
if not three_addons.is_dir():
    three_addons = ROOT / "node_modules" / "three" / "examples" / "jsm"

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
    "scipy.interpolate",
    "scipy.special._ufuncs_cxx",
    "webview",
    "clr",
]

# Include Intel MKL Pardiso automatically if installed in the build venv
try:
    import pypardiso  # noqa: F401
    hiddenimports.append("pypardiso")
except Exception:
    pass

a = Analysis(
    [str(ROOT / "app_desktop.py")],
    pathex=[str(ROOT), str(ROOT / "solver")],
    binaries=[],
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
