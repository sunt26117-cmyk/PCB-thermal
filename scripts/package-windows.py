"""Build the two Windows single-file variants and the optional local GPU add-on."""

import argparse
import csv
import hashlib
import os
import shutil
from pathlib import Path
import subprocess
import sys
import sysconfig
from zipfile import ZIP_DEFLATED, ZipFile
import zlib


ROOT = Path(__file__).resolve().parents[1]
LAUNCHER = ROOT / 'desktop' if (ROOT / 'desktop' / 'BLDC_PCB_Thermal.spec').is_file() else ROOT
EXE = 'BLDC_PCB_Thermal_v1.0.exe'
GPU_DLLS = (
    'nvidia/cuda_runtime/bin/cudart64_12.dll',
    'nvidia/cublas/bin/cublasLt64_12.dll',
    'nvidia/cublas/bin/cublas64_12.dll',
    'nvidia/cu12/bin/cudss64_0.dll',
    'nvidia/cu12/bin/cudss_mtlayer_vcomp140.dll',
)
GPU_NOTICES = {
    'nvidia_cublas_cu12-12.9.1.4.dist-info': ('METADATA', 'licenses/License.txt'),
    'nvidia_cuda_runtime_cu12-12.9.79.dist-info': ('METADATA', 'licenses/License.txt'),
    'nvidia_cudss_cu12-0.7.1.6.dist-info': ('METADATA',),
}
AMGCL_NOTICES = ('LICENSE.md', 'NOTICES.txt')
CAD_VERSION = '7.9.3.1.1'
CAD_WHEEL = f'cadquery_ocp_novtk-{CAD_VERSION}.dist-info'
CAD_PROXY = f'cadquery_ocp_proxy-{CAD_VERSION}.dist-info'
CAD_LIBS = 'cadquery_ocp_novtk.libs/'
CAD_EXTENSION = 'OCP/OCP.cp312-win_amd64.pyd'
CAD_NOTICE = 'licenses/CAD-NOTICES.md'
ADDON_ROOT = 'pcb-thermal-gpu'
HASH_CHUNK = 1 << 20


def gpu_files(cuda_root):
    files = {name: cuda_root / name for name in GPU_DLLS}
    for package, notices in GPU_NOTICES.items():
        for notice in notices:
            files[f'licenses/{package}/{Path(notice).name}'] = cuda_root / package / notice
    for path in files.values():
        if not path.is_file():
            raise FileNotFoundError(path)
    return files


def cad_files(cad_root):
    record = cad_root / CAD_WHEEL / 'RECORD'
    with record.open(encoding='utf-8', newline='') as stream:
        recorded = {row[0] for row in csv.reader(stream)}
    dlls = {path for path in recorded if path.startswith(CAD_LIBS) and path.lower().endswith('.dll')}
    if CAD_EXTENSION not in recorded or not dlls:
        raise RuntimeError('Expected the pinned CPython 3.12 x64 CAD wheel and its DLLs')
    paths = dlls | {CAD_EXTENSION, 'OCP/__init__.py', f'{CAD_WHEEL}/METADATA', f'{CAD_PROXY}/METADATA'}
    files = {f'cad/{name}': cad_root / name for name in sorted(paths)}
    files[CAD_NOTICE] = LAUNCHER / 'CAD-NOTICES.md'
    for path in files.values():
        if not path.is_file():
            raise FileNotFoundError(path)
    return files


def archive_sha256(exe, archive, entry):
    """Hash one PyInstaller 6 CArchive member without materializing a large CUDA DLL."""
    # CArchiveReader.extract() reads the entire compressed and expanded payload.
    # Reuse its PKG base offset and TOC, bounding both input and output per call.
    offset, remaining, expected, compressed, _ = archive.toc[entry]
    start = getattr(archive, '_start_offset', None)
    if not isinstance(start, int) or start < 0 or compressed not in (0, 1):
        raise RuntimeError(f'Unsupported CArchive layout for {entry}')
    decoder = zlib.decompressobj() if compressed else None
    digest = hashlib.sha256()
    size = 0
    with exe.open('rb') as stream:
        stream.seek(start + offset)
        while remaining or (decoder and decoder.unconsumed_tail):
            if decoder and decoder.unconsumed_tail:
                data = decoder.unconsumed_tail
            else:
                data = stream.read(min(remaining, HASH_CHUNK))
                if not data:
                    raise RuntimeError(f'Truncated archive entry: {entry}')
                remaining -= len(data)
            if decoder:
                try:
                    data = decoder.decompress(data, HASH_CHUNK)
                except zlib.error as error:
                    raise RuntimeError(f'Corrupt compressed archive entry: {entry}') from error
                if decoder.unused_data or (decoder.eof and remaining):
                    raise RuntimeError(f'Trailing data in compressed archive entry: {entry}')
            size += len(data)
            if size > expected:
                raise RuntimeError(f'Expanded archive entry exceeds declared size: {entry}')
            digest.update(data)
    if size != expected or (decoder and not decoder.eof):
        raise RuntimeError(f'Incomplete archive entry: {entry}')
    return digest.hexdigest()


def verify_exe(exe, amgcl_root, nvidia, cad=None):
    from PyInstaller.archive.readers import CArchiveReader

    subprocess.run([sys.executable, str(LAUNCHER / 'verify_manifest.py'), str(exe)], check=True)
    archive = CArchiveReader(str(exe))
    entries = {name.replace('\\', '/'): name for name in archive.toc}
    cuda_names = {Path(name).name.lower() for name in GPU_DLLS}
    archived_nvidia = {name for name in entries if name.lower().startswith(('nvidia/', 'licenses/nvidia_'))
                       or Path(name).name.lower() in cuda_names}
    if archived_nvidia != set(nvidia):
        missing = set(nvidia) - archived_nvidia
        unexpected = archived_nvidia - set(nvidia)
        raise RuntimeError(f'NVIDIA archive contents differ. Missing {missing}. Unexpected {unexpected}.')

    expected_cad = cad or {}
    archived_cad = {name for name in entries if name == CAD_NOTICE or name in expected_cad
                    or (name.startswith('cad/') and (not cad or name.lower().endswith(('.pyd', '.dll'))))}
    if archived_cad != set(expected_cad):
        missing = sorted(set(expected_cad) - archived_cad)
        unexpected = sorted(archived_cad - set(expected_cad))
        raise RuntimeError(f'CAD archive contents differ. Missing {missing}. Unexpected {unexpected}.')

    if os.environ.get('PCB_THERMAL_NGSPICE_ROOT'):
        import runpy
        verified = runpy.run_path(str(LAUNCHER / 'fetch_ngspice.py'))['checked_files']
        for source, destination in verified(os.environ['PCB_THERMAL_NGSPICE_ROOT']):
            if archive.extract(entries[destination + '/' + source.name]) != source.read_bytes():
                raise RuntimeError(f'Unexpected ngspice archive content: {source.name}')

    amgcl = {'amgcl/amg_cpu.dll': amgcl_root / 'amg_cpu.dll'}
    if (amgcl_root / 'raster_cpu.dll').is_file():
        amgcl['amgcl/raster_cpu.dll'] = amgcl_root / 'raster_cpu.dll'
    for notice in AMGCL_NOTICES:
        amgcl[f'licenses/amgcl/{notice}'] = LAUNCHER / 'amgcl' / notice
    for name, path in {**amgcl, **nvidia, **expected_cad}.items():
        entry = entries[name]
        archived_size = archive.toc[entry][2]
        if archived_size != path.stat().st_size:
            raise RuntimeError(f'Archive entry size differs from source for {name}')
        if name in GPU_DLLS:
            digest = archive_sha256(exe, archive, entry)
            with path.open('rb') as source:
                if digest != hashlib.file_digest(source, 'sha256').hexdigest():
                    raise RuntimeError(f'Archive SHA-256 differs from source for {name}')
            print(f'Verified NVIDIA SHA-256 {digest}  {name}', flush=True)
        elif archive.extract(entry) != path.read_bytes():
            raise RuntimeError(f'Archive entry differs from source for {name}')
    print(f'{exe} | {exe.stat().st_size:,} bytes | {len(archived_nvidia)} NVIDIA entries | '
          f'{len(archived_cad)} verified CAD entries', flush=True)


def build(variant, output, amgcl_root, cuda_root, cad_root=None):
    if cad_root and (sys.version_info[:2] != (3, 12) or sysconfig.get_platform() != 'win-amd64'):
        raise RuntimeError('CAD-enabled EXEs require CPython 3.12 on Windows x64')
    output.mkdir(parents=True, exist_ok=True)
    exe = output / EXE
    if exe.exists():
        raise FileExistsError(exe)
    nvidia = gpu_files(cuda_root) if variant == 'full' else {}
    cad = cad_files(cad_root) if cad_root else None
    work = output.with_name(output.name + '-build')
    env = dict(os.environ, PCB_THERMAL_BUNDLE_AMGCL='1', PCB_THERMAL_AMGCL_ROOT=str(amgcl_root),
               PCB_THERMAL_BUNDLE_CUDSS='1' if nvidia else '0', PYINSTALLER_CONFIG_DIR=str(work / 'cache'))
    env.pop('PCB_THERMAL_CUDA_ROOT', None)
    # AMGX is an optional external installation on the target machine.
    env.pop('PCB_THERMAL_AMGX_ROOT', None)
    env.pop('PCB_THERMAL_CAD_ROOT', None)
    if cad_root:
        env['PCB_THERMAL_CAD_ROOT'] = str(cad_root)
    if nvidia:
        env['PCB_THERMAL_CUDA_ROOT'] = str(cuda_root)
    subprocess.run([sys.executable, '-m', 'PyInstaller', '--clean', '--distpath', str(output),
                    '--workpath', str(work), 'BLDC_PCB_Thermal.spec'],
                   cwd=LAUNCHER, env=env, check=True)
    verify_exe(exe, amgcl_root, nvidia, cad)
    shutil.copyfile(LAUNCHER / "check_multicore.cmd", output / "check_multicore.cmd")


def gpu_addon(output, cuda_root):
    files = gpu_files(cuda_root)
    launcher = ['@echo off', 'setlocal DisableDelayedExpansion',
                f'set "PCB_THERMAL_CUDA_ROOT=%~dp0{ADDON_ROOT}"',
                f'if not exist "%~dp0{EXE}" goto missing']
    for name in GPU_DLLS:
        windows_path = name.replace('/', '\\')
        launcher.append(f'if not exist "%PCB_THERMAL_CUDA_ROOT%\\{windows_path}" goto missing')
    launcher += [f'start "" "%~dp0{EXE}"', 'exit /b', ':missing',
                 'echo Extract the full GPU ZIP next to the lightweight EXE first.', 'pause', 'exit /b 1']
    notice = (f'Extract this archive next to the trusted lightweight {EXE}.\n'
              'Double-click Start-BLDC-with-GPU.cmd to launch with the bundled runtime.\n'
              'The launcher sets PCB_THERMAL_CUDA_ROOT only for this launch.\n'
              'Use the EXE directly for CPU operation. A compatible NVIDIA driver is required for GPU use.\n\n'
              'NVIDIA cuDSS 0.7.1 agreement and third-party notices:\n'
              'https://docs.nvidia.com/cuda/cudss/0.7.1/license.html\n'
              'The wheel metadata and the two CUDA wheel licenses are included in pcb-thermal-gpu/licenses.\n')
    output.parent.mkdir(parents=True, exist_ok=True)
    with ZipFile(output, 'x', compression=ZIP_DEFLATED, compresslevel=6) as archive:
        archive.writestr('Start-BLDC-with-GPU.cmd', '\r\n'.join(launcher) + '\r\n')
        archive.writestr('PCB-Thermal-GPU-README.txt', notice)
        for name, path in files.items():
            archive.write(path, f'{ADDON_ROOT}/{name}')
    with ZipFile(output) as archive:
        if broken := archive.testzip():
            raise RuntimeError(f'GPU ZIP integrity check failed for {broken}')
    print(f'{output} | {output.stat().st_size:,} bytes', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('variant', choices=('full', 'light', 'gpu-addon'))
    parser.add_argument('--output', type=Path, required=True, help='EXE directory or GPU add-on ZIP path')
    parser.add_argument('--amgcl-root', type=Path, help='Trusted directory containing amg_cpu.dll')
    parser.add_argument('--cuda-root', type=Path, help='Trusted CUDA wheel installation directory')
    parser.add_argument('--cad-root', type=Path, help='Trusted cadquery-ocp-novtk wheel installation directory')
    args = parser.parse_args()
    if args.variant != 'gpu-addon' and args.amgcl_root is None:
        parser.error('--amgcl-root is required for EXE builds')
    if args.variant != 'light' and args.cuda_root is None:
        parser.error('--cuda-root is required for GPU builds')
    output = args.output.resolve()
    cuda_root = args.cuda_root.resolve(strict=True) if args.cuda_root else None
    if args.variant == 'gpu-addon':
        gpu_addon(output, cuda_root)
    else:
        build(args.variant, output, args.amgcl_root.resolve(strict=True), cuda_root,
              args.cad_root.resolve(strict=True) if args.cad_root else None)


if __name__ == '__main__':
    main()
