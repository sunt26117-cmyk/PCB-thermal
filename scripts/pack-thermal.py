"""Create or check the solver archive using only runtime source files."""
import argparse
import os
from pathlib import Path
import zipfile


def runtime_files(solver):
    for file in sorted(solver.rglob('*')):
        if not file.is_file() or '__pycache__' in file.parts or file.suffix in ('.pyc', '.pyo'):
            continue
        if file.name.startswith('verify_'):
            continue
        yield file.relative_to(solver).as_posix(), file


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--check', action='store_true')
    args = parser.parse_args()
    root = Path(__file__).resolve().parent.parent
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
