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
    zf.write(root / 'scripts' / 'package-windows.py', prefix + 'scripts/package-windows.py')
    for notice in ('LICENSE.md', 'NOTICES.txt'):
        zf.write(desktop_dir / 'amgcl' / notice, prefix + 'amgcl/' + notice)

    zf.write(root / 'LICENSE', prefix + 'LICENSE')
    zf.write(root / 'node_modules/three/LICENSE', prefix + 'vendor/three/LICENSE')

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
        zf.write(src, prefix + dst)

print(f'Built Windows EXE Kit ({kit_public.stat().st_size / 1024:.1f} KB):')
print(f'  - {kit_public}')
`;

runPython(['-c', pyScript], {
  cwd: ROOT,
  env: { ...process.env, APP_ROOT: ROOT },
  stdio: 'inherit',
});
