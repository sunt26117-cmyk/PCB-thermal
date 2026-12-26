"""Prepare a local Pyodide runtime for the Web and standalone builds."""
import argparse
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.request import urlopen

VERSION = '0.27.7'
BASE = f'https://cdn.jsdelivr.net/pyodide/v{VERSION}/full/'


def read_remote(name):
    if Path(name).name != name or not name:
        raise ValueError(f'Unexpected runtime filename {name!r}')
    url = f'https://raw.githubusercontent.com/pyodide/pyodide/{VERSION}/LICENSE' if name == 'LICENSE' else BASE + name
    with urlopen(url, timeout=60) as response:
        return response.read()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('directory', type=Path)
    args = parser.parse_args()
    target = args.directory.resolve()
    target.mkdir(parents=True, exist_ok=True)
    raw = read_remote('pyodide-lock.json')
    lock = json.loads(raw)
    if lock['info']['version'] != VERSION:
        raise ValueError('Unexpected Pyodide lockfile version')
    files = {name: None for name in ['pyodide.js', 'pyodide.asm.js', 'pyodide.asm.wasm',
                                      'python_stdlib.zip', 'LICENSE']}
    stack = ['numpy', 'scipy']
    while stack:
        info = lock['packages'][stack.pop()]
        filename = info['file_name']
        if filename in files:
            continue
        files[filename] = info['sha256']
        stack.extend(info['depends'])

    def fetch(item):
        name, expected = item
        path = target / name
        if expected and path.is_file() and hashlib.sha256(path.read_bytes()).hexdigest() == expected:
            return
        data = read_remote(name)
        if expected and hashlib.sha256(data).hexdigest() != expected:
            raise ValueError(f'Wheel checksum mismatch: {name}')
        temp = path.with_suffix(path.suffix + '.tmp')
        temp.write_bytes(data)
        temp.replace(path)

    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(fetch, files.items()))
    (target / 'pyodide-lock.json').write_bytes(raw)
    print(f'Prepared Pyodide {VERSION}: {target}')


if __name__ == '__main__':
    main()
