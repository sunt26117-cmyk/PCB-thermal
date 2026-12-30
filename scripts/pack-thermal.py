"""Create or check the solver archive using only runtime source files."""
import argparse
from hashlib import sha256
import os
from pathlib import Path
import zipfile


def check_frozen(root):
    """Pin the two browser artifacts as shipped in 44902d1. Never rewrite them."""
    public = root / 'public'
    html = (public / 'BLDC_PCB_Thermal_v1.0.html').read_bytes().replace(b'\r\n', b'\n')
    archive = public / 'thermal.zip'
    if sha256(html).hexdigest() != 'f200e6006a8641b0e7a480bbfdcd48e5599c11128063e2b94b86f262bf629b36':
        raise SystemExit('Frozen standalone HTML changed. Review the browser release separately.')
    if sha256(archive.read_bytes()).hexdigest() != 'b79ec597d3faebfdf9801323f35e722ed03b79c6a858542de3176b10c6db64d6':
        raise SystemExit('Frozen thermal.zip changed. Review the browser release separately.')
    with zipfile.ZipFile(archive) as bundle:
        if bundle.testzip() or len(set(bundle.namelist())) != 108:
            raise SystemExit('Invalid frozen browser archive')
    print('Verified frozen HTML and thermal.zip from 44902d1')


def check_kit(root):
    """Compare a fresh desktop source kit against the actual desktop runtime."""
    name = 'BLDC_PCB_Thermal_Windows_EXE_Kit'
    paths = {'solver/' + key: file for key, file in runtime_files(root / 'solver')}
    for key in ('app_desktop.py', 'fetch_ngspice.py', 'amgx_runtime.py', 'runtime_status.py', 'project_library.py',
                'BLDC_PCB_Thermal.spec', 'amgcl/amg_cpu.cpp', 'amgcl/amg_cpu.h', 'amgcl/raster_cpu.cpp'):
        paths[key] = root / 'desktop' / key
    for key in ('public/index.html', 'public/bridge.js'):
        paths[key] = root / key
    for file in (root / 'public' / 'web').rglob('*'):
        if file.is_file() and not file.name.endswith(('.test.ts', '.test.js')):
            paths[file.relative_to(root).as_posix()] = file
    with zipfile.ZipFile(root / 'public' / (name + '.zip')) as kit:
        archive_paths = set(kit.namelist())
        if len(archive_paths) != len(kit.infolist()) or kit.testzip():
            raise SystemExit('Duplicate paths or corrupt desktop source kit')
        for key, file in paths.items():
            member = f'{name}/{key}'
            if member not in archive_paths or kit.read(member) != file.read_bytes():
                raise SystemExit(f'Desktop kit is missing or out of date: {key}')
    print(f'Verified {len(paths)} desktop runtime sources and assets')


def runtime_files(solver):
    for file in sorted(solver.rglob('*')):
        if not file.is_file() or '__pycache__' in file.parts or file.suffix in ('.pyc', '.pyo'):
            continue
        if file.name.startswith('verify_'):
            continue
        yield file.relative_to(solver).as_posix(), file


def main():
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--check', action='store_true')
    mode.add_argument('--check-frozen', action='store_true')
    mode.add_argument('--check-kit', action='store_true')
    args = parser.parse_args()
    root = Path(__file__).resolve().parent.parent
    if args.check_frozen:
        return check_frozen(root)
    if args.check_kit:
        return check_kit(root)
    archive = root / 'public' / 'thermal.zip'
    sources = dict(runtime_files(root / 'solver'))
    if args.check:
        with zipfile.ZipFile(archive) as bundle:
            if set(bundle.namelist()) != set(sources) or any(
                    bundle.read(name) != file.read_bytes().replace(b'\r\n', b'\n')
                    for name, file in sources.items()):
                parser.exit(1, 'thermal.zip is out of date. Run npm run build:solver.\n')
        print(f'Verified {len(sources)} solver files')
        return
    temp = archive.with_suffix('.zip.tmp')
    try:
        with zipfile.ZipFile(temp, 'w', compression=zipfile.ZIP_DEFLATED, compresslevel=9) as bundle:
            for name, file in sources.items():
                entry = zipfile.ZipInfo(name)
                entry.external_attr = 0o644 << 16
                bundle.writestr(entry, file.read_bytes().replace(b'\r\n', b'\n'),
                                compress_type=zipfile.ZIP_DEFLATED, compresslevel=9)
        os.replace(temp, archive)
    finally:
        temp.unlink(missing_ok=True)
    print(f'Built {archive.name} with {len(sources)} solver files')


if __name__ == '__main__':
    main()
