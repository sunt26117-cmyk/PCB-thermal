# -*- mode: python ; coding: utf-8 -*-
"""PyInstaller spec for BLDC_PCB_Thermal_v1.0.exe (Native 64-bit Offline Windows Build)."""

import filecmp
import os
import runpy
import sys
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

# An isolated console executable. Never add ngspice or its dependencies
# to the Python process DLL search path.
spice_dir = os.environ.get("PCB_THERMAL_NGSPICE_ROOT")
if spice_dir:
    verified = runpy.run_path(str(LAUNCHER / 'fetch_ngspice.py'))['checked_files']
    for source, destination in verified(spice_dir):
        datas.append((str(source), destination))

# Optional CAD runtime. Preserve the wheel's hashed DLLs and sibling layout
# without making the thermal solver import or link OCCT at startup.
cad_value = os.environ.get('PCB_THERMAL_CAD_ROOT')
if cad_value:
    cad = Path(cad_value).resolve(strict=True)
    if not (cad / 'OCP' / '__init__.py').is_file() or not list((cad / 'OCP').glob('OCP.*.pyd')):
        raise ValueError('Expected the pinned Windows cadquery-ocp-novtk wheel')
    for sub in ('OCP', 'cadquery_ocp_novtk.libs'):
        datas.append((str(cad / sub), 'cad/' + sub))
    for info in cad.glob('cadquery_ocp*.dist-info'):
        datas.append((str(info), 'cad/' + info.name))
    datas.append((str(LAUNCHER / 'CAD-NOTICES.md'), 'licenses'))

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
    "scipy.fft",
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

# Only build_local_peec.py supplies this spec argument. A checkout on
# PYTHONPATH or an inherited environment variable cannot opt a release in.
local_peec = sys.argv[1:2] == ['--local-peec']
if local_peec:
    files = runpy.run_path(str(LAUNCHER / 'build_local_peec.py'))['groundtruth_files']
    for name, source in files(Path(sys.argv[2])).items():
        datas.append((str(source), str(Path(name).parent)))
    hiddenimports.extend(['scipy.integrate', 'scipy.linalg.blas', 'numpy.polynomial.legendre'])

# MKL dynamically selects kernels that PyInstaller's static analysis misses.
from importlib.metadata import distribution
from PyInstaller.utils.hooks import copy_metadata

hiddenimports.append("pypardiso")
hiddenimports.extend(["electrical.transient_backend", "electrical.cudss_backend", "electrical.amgx_backend"])
# pyamg.__init__ calls importlib.metadata.version("pyamg"). Without the
# dist-info directory the frozen EXE raises PackageNotFoundError and silently
# falls back from AMG to Jacobi.
datas.extend(copy_metadata("pyamg"))
binaries = []
for package in ("pyamg", "pypardiso", "mkl", "onemkl-license", "intel-openmp", "tbb", "tcmlib", "intel-cmplr-lib-ur", "umf"):
    for entry in distribution(package).files or ():
        if entry.suffix.lower() == ".dll":
            binaries.append((str(entry.locate().resolve()), "."))
        elif ("license" in entry.name.lower() or "licensing" in entry.parts) and entry.locate().is_file():
            datas.append((str(entry.locate().resolve()), "licenses/" + package))
if not any(Path(path).name.lower().startswith("mkl_rt") for path, _ in binaries):
    raise RuntimeError("Intel MKL runtime missing from build environment")

# Optional NVIDIA cuDSS runtime. Default CPU builds stay unchanged; enable with
# PCB_THERMAL_BUNDLE_CUDSS=1 and PCB_THERMAL_CUDA_ROOT pointing to a trusted
# pip --target directory (e.g. the pinned requirements-gpu.txt installs).
bundle_cudss = os.environ.get("PCB_THERMAL_BUNDLE_CUDSS") == "1"
if bundle_cudss:
    cuda_value = os.environ.get("PCB_THERMAL_CUDA_ROOT")
    if not cuda_value or not Path(cuda_value).is_absolute():
        raise RuntimeError("PCB_THERMAL_CUDA_ROOT must be an absolute trusted directory")
    cuda_root = Path(cuda_value).resolve()
    gpu_libs = {
        "nvidia/cuda_runtime/bin/cudart64_12.dll": "nvidia/cuda_runtime/bin",
        "nvidia/cublas/bin/cublasLt64_12.dll": "nvidia/cublas/bin",
        "nvidia/cublas/bin/cublas64_12.dll": "nvidia/cublas/bin",
        "nvidia/cu12/bin/cudss64_0.dll": "nvidia/cu12/bin",
        "nvidia/cu12/bin/cudss_mtlayer_vcomp140.dll": "nvidia/cu12/bin",
    }
    for relative, destination in gpu_libs.items():
        source = cuda_root / relative
        if not source.is_file():
            raise RuntimeError("cuDSS runtime file missing: " + str(relative))
        binaries.append((str(source), destination))
    # Keep package notices alongside the bundled runtime; confirm NVIDIA
    # redistribution terms separately before distributing this build.
    for info in cuda_root.glob("nvidia_*.dist-info"):
        package_license = "licenses/" + info.name
        for item in info.glob("METADATA"):
            datas.append((str(item), package_license))
        for item in info.glob("licenses/*"):
            if item.is_file():
                datas.append((str(item), package_license))

bundle_amgcl = os.environ.get("PCB_THERMAL_BUNDLE_AMGCL") == "1"
if bundle_amgcl:
    amg_root = Path(os.environ.get("PCB_THERMAL_AMGCL_ROOT", ""))
    if not amg_root.is_absolute():
        raise RuntimeError("PCB_THERMAL_AMGCL_ROOT must be an absolute trusted directory")
    amg_root = amg_root.resolve()
    amg_dll = (amg_root / "amg_cpu.dll").resolve()
    if amg_dll.parent != amg_root or not amg_dll.is_file():
        raise RuntimeError("Expected amg_cpu.dll inside " + str(amg_root))
    binaries.append((str(amg_dll), "amgcl"))
    raster_dll = (amg_root / "raster_cpu.dll").resolve()
    if raster_dll.is_file() and raster_dll.parent == amg_root:
        binaries.append((str(raster_dll), "amgcl"))
    for notice in ("LICENSE.md", "NOTICES.txt"):
        datas.append((str(LAUNCHER / "amgcl" / notice), "licenses/amgcl"))

a = Analysis(
    [str(LAUNCHER / "app_desktop.py")],
    pathex=[str(LAUNCHER), str(ROOT / "solver")],
    binaries=binaries,
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    # Load only the checked source files on disk, never a second copy in PYZ.
    excludes=["tkinter", "matplotlib", "PIL", "pytest", "IPython", "groundtruth"],
    noarchive=False,
)

# Local test runs can leave stale interpreter caches in the data tree.
a.datas = [item for item in a.datas if '__pycache__' not in Path(item[0]).parts]

# Only the Python adapter belongs in this build. AMGX ships separately.
if any(Path(item[0]).name.lower() == "amgxsh.dll" for item in a.binaries + a.datas):
    raise RuntimeError("External AMGX runtime must not be bundled")

if bundle_cudss:
    # Analysis also collects cuBLASLt as a dependency of cuBLAS. The backend
    # loads the explicit NVIDIA path before loading cuBLAS itself.
    cublaslt_name = "cublaslt64_12.dll"
    cublaslt_path = "nvidia/cublas/bin/" + cublaslt_name
    by_destination = {Path(dest).as_posix().lower(): (src, kind) for dest, src, kind in a.binaries}
    if cublaslt_name in by_destination:
        duplicate, duplicate_kind = by_destination[cublaslt_name]
        retained, retained_kind = by_destination[cublaslt_path]
        if (duplicate_kind != "BINARY" or retained_kind != "BINARY"
                or not (Path(duplicate).samefile(retained) or filecmp.cmp(duplicate, retained, shallow=False))):
            raise RuntimeError("Conflicting root and NVIDIA copies of " + cublaslt_name)
        a.binaries = [item for item in a.binaries if Path(item[0]).as_posix().lower() != cublaslt_name]

if bundle_amgcl:
    # Require the system-installed Microsoft OpenMP runtime on target PCs.
    a.binaries = [item for item in a.binaries if Path(item[0]).name.lower() != "vcomp140.dll"]

pyz = PYZ(a.pure, a.zipped_data)
resources = (a.binaries, a.zipfiles, a.datas)

exe = EXE(
    pyz,
    a.scripts,
    *(() if local_peec else resources),
    [],
    exclude_binaries=local_peec,
    name="BLDC_PCB_Thermal_v1.0",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    console=False,
    disable_windowed_traceback=False,
)

if local_peec:
    COLLECT(exe, *resources, name="full", strip=False, upx=False)
