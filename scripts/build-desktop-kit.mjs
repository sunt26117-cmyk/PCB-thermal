#!/usr/bin/env node
/**
 * Build:
 *   1. /public/thermal.zip — updated Python FVM + Submodeling solver bundle for browser Pyodide
 *   2. /public/BLDC_PCB_Thermal_Windows_EXE_Kit.zip & /BLDC_PCB_Thermal_Windows_EXE_Kit.zip —
 *      complete offline Windows 64-bit native desktop & PyInstaller EXE build kit
 */

import { execFileSync } from 'node:child_process';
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

# 1. Repack public/thermal.zip from solver/
thermal_zip = root / 'public' / 'thermal.zip'
solver_dir = root / 'solver'
with zipfile.ZipFile(thermal_zip, 'w', compression=zipfile.ZIP_DEFLATED, compresslevel=9) as zf:
    for p in sorted(solver_dir.rglob('*')):
        if not p.is_file():
            continue
        if '__pycache__' in p.parts or p.suffix in ('.pyc', '.pyo'):
            continue
        rel = p.relative_to(solver_dir).as_posix()
        zf.write(p, rel)

# 2. Build Windows Native 64-bit Desktop & EXE Kit ZIP
kit_public = root / 'public' / 'BLDC_PCB_Thermal_Windows_EXE_Kit.zip'
kit_root = root / 'BLDC_PCB_Thermal_Windows_EXE_Kit.zip'
prefix = 'BLDC_PCB_Thermal_Windows_EXE_Kit/'

def add_tree(zf, src_dir, dst_prefix, exclude_names=(), exclude_suffixes=()):
    for p in sorted(src_dir.rglob('*')):
        if not p.is_file():
            continue
        if '__pycache__' in p.parts or '.venv' in p.parts or 'dist' in p.parts or 'build' in p.parts:
            continue
        if p.name in exclude_names or any(p.name.endswith(s) for s in exclude_suffixes):
            continue
        rel = p.relative_to(src_dir).as_posix()
        zf.write(p, prefix + dst_prefix + rel)

with zipfile.ZipFile(kit_public, 'w', compression=zipfile.ZIP_DEFLATED, compresslevel=9) as zf:
    # Desktop launcher, spec, bat scripts, README
    desktop_dir = root / 'desktop'
    for p in sorted(desktop_dir.iterdir()):
        if p.is_file():
            zf.write(p, prefix + p.name)

    # Full Python solver
    add_tree(zf, solver_dir, 'solver/', exclude_suffixes=('.pyc', '.pyo'))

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
        if src.is_file():
            zf.write(src, prefix + dst)

kit_root.write_bytes(kit_public.read_bytes())
print(f'Repacked thermal.zip ({thermal_zip.stat().st_size:,} bytes)')
print(f'Built Windows EXE Kit ({kit_public.stat().st_size / 1024:.1f} KB):')
print(f'  - {kit_root}')
print(f'  - {kit_public}')
`;

execFileSync('python3', ['-c', pyScript], {
  cwd: ROOT,
  env: { ...process.env, APP_ROOT: ROOT },
  stdio: 'inherit',
});
