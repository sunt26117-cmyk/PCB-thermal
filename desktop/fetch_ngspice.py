"""Build-time only. Retrieve and verify two files from the pinned Windows console build."""
import argparse
import hashlib
import io
from pathlib import Path
import tarfile
from urllib.request import urlopen
from zipfile import ZipFile

URL = 'https://conda.anaconda.org/conda-forge/win-64/ngspice-exe-41-h295a5eb_0.conda'
SHA256 = 'ca2c615fe7a397d37fa7f54e02f80074e77a547e98d0b5421b6cb0aafbed135a'
FILES = {
    'Library/bin/ngspice_con.exe': '41a6bda700d9160089f2a39a14f94408172f7748215b68b81d39ea1bc26e300c',
    'info/licenses/COPYING': 'df9e98a686fad462feeff23d780d733bce3d615e351938ac86ef8119d707da20',
}


def verify(name, data):
    if hashlib.sha256(data).hexdigest() != FILES[name]:
        raise ValueError('ngspice member digest mismatch: ' + name)


def checked_files(directory):
    for name in FILES:
        item = Path(directory) / Path(name).name
        verify(name, item.read_bytes())
        yield item, 'ngspice' if item.suffix == '.exe' else 'licenses/ngspice'


def extract(archive, directory):
    from zstandard import ZstdDecompressor
    if hashlib.sha256(archive).hexdigest() != SHA256:
        raise ValueError('ngspice package digest mismatch')
    members = {}
    with ZipFile(io.BytesIO(archive)) as bundle:
        for name in bundle.namelist():
            if not name.endswith('.tar.zst'):
                continue
            with bundle.open(name) as compressed, ZstdDecompressor().stream_reader(compressed) as raw:
                with tarfile.open(fileobj=raw, mode='r|') as tar:
                    for entry in tar:
                        if entry.name in FILES and entry.isfile():
                            data = tar.extractfile(entry).read()
                            verify(entry.name, data)
                            members[entry.name] = data
    if members.keys() != FILES.keys():
        raise ValueError('Missing ngspice runtime or license')
    directory.mkdir(parents=True, exist_ok=True)
    for name, data in members.items():
        (directory / Path(name).name).write_bytes(data)
    print('Verified Windows ngspice console and COPYING', SHA256)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('destination', type=Path)
    parser.add_argument('--archive', type=Path, help='Pre-downloaded conda package for an offline build')
    args = parser.parse_args()
    if args.archive:
        payload = args.archive.read_bytes()
    else:
        with urlopen(URL, timeout=90) as stream:
            payload = stream.read(32 * 1024 ** 2)
    extract(payload, args.destination)
