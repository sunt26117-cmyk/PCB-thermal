#!/usr/bin/env node
/**
 * Build the Windows x64 EXE source kit under public/.
 * Run build:html separately to bundle the browser solver.
 */

import { runPython } from './build-python.mjs';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);
const ROOT = path.resolve(__dirname, '..');

const pyScript = `
import os, zipfile
from pathlib import Path

root = Path(os.environ['APP_ROOT']).resolve()

solver_dir = root / 'solver'
kit_public = root / 'public' / 'BLDC_PCB_Thermal_Windows_EXE_Kit.zip'
prefix = 'BLDC_PCB_Thermal_Windows_EXE_Kit/'

def add_tree(zf, src_dir, dst_prefix, exclude_names=(), exclude_suffixes=()):
    for p in sorted(src_dir.rglob('*')):
        if not p.is_file():
            continue
        if '__pycache__' in p.parts or '.venv' in p.parts or 'dist' in p.parts or 'build' in p.parts:
            continue
        if p.suffix.lower() in {'.exe', '.dll', '.pyd', '.so', '.pyc', '.pyo'}:
            continue
        if p.name in exclude_names or any(p.name.endswith(s) for s in exclude_suffixes):
            continue
        rel = p.relative_to(src_dir).as_posix()
        zf.write(p, prefix + dst_prefix + rel)

with zipfile.ZipFile(kit_public, 'w', compression=zipfile.ZIP_DEFLATED, compresslevel=9) as zf:
    # Desktop launcher, spec, bat scripts, README
    desktop_dir = root / 'desktop'
    # Reports can contain machine identifiers and local paths. Ship only sources.
    for name in ('BLDC_PCB_Thermal.spec', 'CAD-NOTICES.md', 'README_WINDOWS_EXE.txt',
                 'app_desktop.py', 'fetch_ngspice.py', 'amgx_runtime.py', 'runtime_status.py', 'project_library.py', 'build_exe.bat', 'run_native.bat',
                 'requirements.txt', 'requirements-cad.txt', 'requirements-gpu.txt',
                 'check_multicore.cmd', 'benchmark_cpu.bat', 'benchmark_cpu.py', 'verify_cpu_benchmark.py',
                 'check_hardware.bat', 'verify_hardware.py', 'verify_manifest.py',
                 'verify_mesh_ipc.py', 'verify_runtime.py', 'verify_desktop_amgx.py',
                 'verify_acceleration_ui.py', 'verify_layer_ui.py', 'verify_project_library.py'):
        zf.write(desktop_dir / name, prefix + name)
    for name in ('windows-cpu-benchmark.md', 'gpu-extended.md', 'amgx-build.md', 'si-loop-sensitivity.md', 'si-board-transient.md',
                 'si-stimulus.md', 'si-spice-engine.md', 'si-measurement.md', 'amg-reuse.md',
                 'native-thermal-window.md',
                 'electrothermal-acceleration.md', 'desktop-pulse-v24.md', 'win64l-large-board.md',
                 'amgx-large-board.md', 'amgx-benchmark.md', 'si-plated-slots.md',
                 'v24-q3.md', 'v24-source-edges.md', 'v24-mesh-cost.md', 'mesh-performance.md', 'si-mixed-pwm.md'):
        zf.write(root / 'docs' / name, prefix + 'docs/' + name)
    for name in ('package-windows.py', 'verify_windows_amgx.py', 'test_verify_windows_amgx.py',
                 'compare-si-waveforms.py'):
        zf.write(root / 'scripts' / name, prefix + 'scripts/' + name)
    # Explicit source allowlist. Never ship locally compiled DLLs or the build checkout.
    for name in ('LICENSE.md', 'NOTICES.txt', 'README.md', 'build.cmd', 'amg_cpu.h',
                 'amg_cpu.cpp', 'raster_cpu.cpp', 'smoke.py'):
        zf.write(desktop_dir / 'amgcl' / name, prefix + 'amgcl/' + name)

    zf.write(root / 'LICENSE', prefix + 'LICENSE')
    zf.write(root / 'node_modules/three/LICENSE', prefix + 'vendor/three/LICENSE')

    # Full Python solver
    add_tree(zf, solver_dir, 'solver/')

    # Frontend UI (no redundant single-file HTML / browser WASM zips / test files)
    zf.write(root / 'public' / 'index.html', prefix + 'public/index.html')
    zf.write(root / 'public' / 'bridge.js', prefix + 'public/bridge.js')
    add_tree(
        zf,
        root / 'public' / 'web',
        'public/web/',
        exclude_suffixes=('.test.ts', '.test.js'),
    )
    sample_zip = root / 'public' / 'sample' / 'BLDC.zip'
    if sample_zip.is_file():
        zf.write(sample_zip, prefix + 'public/sample/BLDC.zip')

    # Local offline Three.js runtime (4 minimal ESM files used by viewer3d.js)
    three_files = [
        (root / 'node_modules' / 'three' / 'build' / 'three.module.js', 'vendor/three/build/three.module.js'),
        (root / 'node_modules' / 'three' / 'build' / 'three.core.js', 'vendor/three/build/three.core.js'),
        (root / 'node_modules' / 'three' / 'examples' / 'jsm' / 'controls' / 'OrbitControls.js', 'vendor/three/addons/controls/OrbitControls.js'),
        (root / 'node_modules' / 'three' / 'examples' / 'jsm' / 'environments' / 'RoomEnvironment.js', 'vendor/three/addons/environments/RoomEnvironment.js'),
    ]
    for src, dst in three_files:
        zf.write(src, prefix + dst)

print(f'Built Windows EXE Kit ({kit_public.stat().st_size / 1024:.1f} KB):')
print(f'  - {kit_public}')
`;

runPython(['-c', pyScript], {
  cwd: ROOT,
  env: { ...process.env, APP_ROOT: ROOT },
  stdio: 'inherit',
});
