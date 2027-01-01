"""Build a private Windows full directory with an explicitly supplied GroundTruth checkout."""
import argparse
import hashlib
import os
from pathlib import Path
import runpy
import shutil
import subprocess
import sys
import sysconfig


HERE = Path(__file__).resolve().parent
REVISION = 'fb4bde8491c0e6fb5c9f9db91bd5616cd4143323'
# All included sources and the upstream license, normalized for Git on Windows.
PIN = 'c5e9229d76cf8d0c6f4f8d8951c31f40d1695ce16d4372264c40979094ee7d2c'
NOTICE = f"""本机自用完整版 · 含 GroundTruth PEEC（GPL-3.0-only）· 请勿对外发布

双击 BLDC_PCB_Thermal_v1.0.exe 启动。移动时请保留整个 full 目录，包括 _internal。
板上瞬态的多频 PEEC 默认关闭。启用后请核对求解状态及降级原因。
PEEC 使用本机 CPU。原有热仿真可用 cuDSS，AMGX 仍须外置。

GroundTruth (groundtruth-pcb) — original authors and contributors retain copyright.
Andre Iwers & Claude (as credited in tools/make_pcm_package.py)
https://github.com/afkiwers/GroundTruth/tree/{REVISION}
Unmodified Python source subset in _internal/groundtruth
GNU General Public License v3.0 only, see _internal/licenses/GroundTruth/LICENSE
"""


def groundtruth_files(checkout):
    """Keep readable .py files for peec_model.backend() and the Windows memory gate."""
    modules = ('__init__.py', 'core/__init__.py', 'core/sysmem.py', 'solver/__init__.py',
               'solver/peec.py', 'solver/kernel.py', 'solver/gpu.py', 'solver/sparse.py',
               'solver/stats.py', 'solver/_mac.py')
    files = {f'groundtruth/{name}': checkout / 'src/groundtruth' / name for name in modules}
    files['licenses/GroundTruth/LICENSE'] = checkout / 'LICENSE'
    digest = hashlib.sha256()
    for name, source in files.items():
        data = source.read_bytes().replace(b'\r\n', b'\n')
        digest.update(name.encode() + b'\0' + data + b'\0')
    if digest.hexdigest() != PIN:
        raise ValueError(f'Expected unmodified GroundTruth files from {REVISION}')
    return files


def sha256(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('groundtruth', 'amgcl', 'cuda', 'cad', 'ngspice'):
        parser.add_argument(f'--{name}-root', type=lambda p: Path(p).resolve(strict=True), required=True)
    parser.add_argument('--output', required=True, type=Path, help='Parent for new full/ and build/ directories')
    parser.add_argument('--check', action='store_true', help='Validate build inputs only')
    args = parser.parse_args()
    if sys.version_info[:2] != (3, 12) or sysconfig.get_platform() != 'win-amd64':
        parser.error('Use Python 3.12 x64 on Windows')
    package = runpy.run_path(str(HERE.parent / 'scripts/package-windows.py'))
    expected = groundtruth_files(args.groundtruth_root)
    expected.update(package['gpu_files'](args.cuda_root))
    expected.update(package['cad_files'](args.cad_root))
    spice = runpy.run_path(str(HERE / 'fetch_ngspice.py'))['checked_files']
    for source, directory in spice(args.ngspice_root):
        expected[f'{directory}/{source.name}'] = source
    for name in ('amg_cpu.dll', 'raster_cpu.dll'):
        expected[f'amgcl/{name}'] = args.amgcl_root / name
    for name in package['AMGCL_NOTICES']:
        expected[f'licenses/amgcl/{name}'] = HERE / 'amgcl' / name
    for source in expected.values():
        if not source.is_file():
            raise FileNotFoundError(source)
    print(f'Checked full build inputs including GroundTruth {REVISION}', flush=True)
    if args.check:
        return

    output = args.output.resolve()
    full = output / 'full'
    if full.exists():
        raise FileExistsError(full)
    work = output / 'build'
    work.mkdir(parents=True, exist_ok=False)
    temp = work / 'temp'
    temp.mkdir()
    env = dict(os.environ, PYINSTALLER_CONFIG_DIR=str(work / 'cache'), TEMP=str(temp), TMP=str(temp),
               PCB_THERMAL_BUNDLE_AMGCL='1', PCB_THERMAL_BUNDLE_CUDSS='1', PYTHONDONTWRITEBYTECODE='1')
    for name in ('PYTHONPATH', 'PCB_THERMAL_AMGX_ROOT'):
        env.pop(name, None)
    for name in ('amgcl', 'cuda', 'cad', 'ngspice'):
        env[f'PCB_THERMAL_{name.upper()}_ROOT'] = str(getattr(args, f'{name}_root'))
    subprocess.run([sys.executable, '-m', 'PyInstaller', '--distpath', str(output),
                    '--workpath', str(work), 'BLDC_PCB_Thermal.spec', '--',
                    '--local-peec', str(args.groundtruth_root)], cwd=HERE, env=env, check=True)
    internal = full / '_internal'
    runpy.run_path(str(HERE / 'verify_manifest.py'))['verify_manifest'](full / package['EXE'])
    for name, source in expected.items():
        if sha256(internal / name) != sha256(source):
            raise ValueError(f'Bundle content mismatch for {name}')
    if not any(internal.glob('mkl_rt*.dll')) or any(internal.rglob('amgxsh.dll')):
        raise ValueError('Expected bundled MKL and external AMGX')
    shutil.copyfile(HERE / 'check_multicore.cmd', full / 'check_multicore.cmd')
    (full / 'LOCAL-ONLY-GPL.txt').write_text(NOTICE, encoding='utf-8-sig')
    files = sorted(path for path in full.rglob('*') if path.is_file())
    with (full / 'SHA256SUMS.txt').open('x', encoding='utf-8') as report:
        for path in files:
            report.write(f'{sha256(path)}  {path.relative_to(full).as_posix()}\n')
    print(f'Verified {len(expected)} dependency files and x64 manifest in {full}')


if __name__ == '__main__':
    main()
