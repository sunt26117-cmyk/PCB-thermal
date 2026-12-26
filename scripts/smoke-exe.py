"""Launch a Windows build and make a real native request on loopback."""
import argparse
import gzip
import json
from pathlib import Path
import socket
import struct
import subprocess
import time
import urllib.request

# 768 board unknowns exercise the Pardiso path in the native build.
PAYLOAD = dict(width=12., height=8., cu=[35, 35], thick=1.6, cell=.5,
               top=12., bottom=10., side=8., ambient=25., plate=25.,
               kz=.3, kxy=.35, rho=1850., cp=1100., kcu=398., gaps=[], vias=[],
               sources=[['Q1', 1, 6., 4., 3., 3., 1.]], probes=[['P1', 1, 6., 4., 1., 1.]],
               pads=[], heatsinkBlocks=[], packages={}, files=[], mode='load',
               runMode='steady', heat=1., cool=0., steps=4)


def run(exe):
    with socket.socket() as listener:
        listener.bind(('127.0.0.1', 0))
        port = listener.getsockname()[1]
    proc = subprocess.Popen([str(exe), '--headless', '--port', str(port)])
    base = f'http://127.0.0.1:{port}'
    try:
        deadline = time.monotonic() + 85
        while True:
            try:
                with urllib.request.urlopen(base + '/api/native-info', timeout=8) as response:
                    info = json.load(response)
                break
            except (OSError, TimeoutError) as exc:
                if proc.poll() is not None or time.monotonic() > deadline:
                    raise RuntimeError('Windows EXE did not start the native solver') from exc
                time.sleep(.5)
        assert info['native'] and 'Intel MKL Pardiso' in info['backend'], info['backend']
        headers = {'X-Desktop-Token': info['token'], 'X-Requested-With': 'BLDC-Thermal-Desktop',
                   'Content-Type': 'application/json'}
        for action in ('preview', 'run'):
            req = urllib.request.Request(base + '/api/solve/' + action, json.dumps(PAYLOAD).encode(), headers)
            with urllib.request.urlopen(req, timeout=30) as response:
                frame = response.read()
                if response.headers.get('Content-Encoding') == 'gzip':
                    frame = gzip.decompress(frame)
            length, = struct.unpack_from('<I', frame)
            result = json.loads(frame[4:4 + length])
            assert result['w'] == 12. and result['layers'] == 2
            if action == 'run':
                assert result['steady'][0][0] > 0 and len(frame) > 4 + length
        req = urllib.request.Request(base + '/api/runtime-status', headers=headers)
        with urllib.request.urlopen(req, timeout=15) as response:
            status = json.load(response)
        assert status['solver']['current'] > 0 and status['launcher']['current'] > 0
        print(f'Windows EXE started and solved on {info["backend"]}. Process memory is available.')
    finally:
        if proc.poll() is None:
            subprocess.run(['taskkill', '/PID', str(proc.pid), '/T', '/F'],
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=False)
        proc.wait(timeout=15)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('exe', type=Path)
    run(parser.parse_args().exe.resolve(strict=True))
