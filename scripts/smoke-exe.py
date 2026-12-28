"""Launch a Windows build and make a real native request on loopback."""
import argparse
import gzip
import json
import os
from pathlib import Path
import socket
import struct
import subprocess
import time
import urllib.error
import urllib.request

# 768 board unknowns exercise the Pardiso path in the native build.
PAYLOAD = dict(width=12., height=8., cu=[35, 35], thick=1.6, cell=.5,
               top=12., bottom=10., side=8., ambient=25., plate=25.,
               kz=.3, kxy=.35, rho=1850., cp=1100., kcu=398., gaps=[], vias=[],
               sources=[['Q1', 1, 6., 4., 3., 3., 1.]], probes=[['P1', 1, 6., 4., 1., 1.]],
               pads=[], heatsinkBlocks=[], packages={}, files=[], mode='load',
               runMode='steady', heat=1., cool=0., steps=4)


def gpu_payload():
    # 102,400 regular-grid unknowns exercise the supported cuDSS size range.
    return dict(PAYLOAD, width=40., height=40., cell=.25, cu=[35] * 4,
                runMode='pulse', heat=.008, fields=False, sources=[],
                electrical=dict(enabled=True, action='coupled', current_A=2., pixel_mm=.2,
                                cell_mm=.25, maps=False, thermal_mode='board',
                                transient_backend='gpu', rise_limit_K=15.,
                                rects=[dict(layer=1, x_mm=20., y_mm=16., w_mm=40., h_mm=2.)],
                                ports=[dict(layer=1, x_mm=x, y_mm=16., w_mm=.2, h_mm=2.)
                                       for x in (.1, 39.9)]))


def solve(base, headers, action, payload, timeout):
    req = urllib.request.Request(base + '/api/solve/' + action, json.dumps(payload).encode(), headers)
    try:
        reply = urllib.request.urlopen(req, timeout=timeout)
    except urllib.error.HTTPError as exc:
        with exc:
            detail = exc.read(4096).decode('utf-8', errors='replace')
        raise RuntimeError(f'{action} returned HTTP {exc.code} {detail}') from exc
    with reply as response:
        frame = response.read()
        if response.headers.get('Content-Encoding') == 'gzip':
            frame = gzip.decompress(frame)
    length, = struct.unpack_from('<I', frame)
    return json.loads(frame[4:4 + length]), len(frame) > 4 + length


def run(exe, gpu_test=None, cuda_root=None):
    with socket.socket() as listener:
        listener.bind(('127.0.0.1', 0))
        port = listener.getsockname()[1]
    env = os.environ.copy()
    if gpu_test:
        env.pop('PCB_THERMAL_DISABLE_GPU', None)
        env.pop('PCB_THERMAL_CUDA_ROOT', None)
    if cuda_root is not None:
        env['PCB_THERMAL_CUDA_ROOT'] = str(cuda_root)
    proc = subprocess.Popen([str(exe), '--headless', '--port', str(port)], env=env)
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
            result, has_fields = solve(base, headers, action, PAYLOAD, 30)
            assert result['w'] == 12. and result['layers'] == 2
            if action == 'run':
                assert result['steady'][0][0] > 0 and has_fields
        req = urllib.request.Request(base + '/api/runtime-status', headers=headers)
        with urllib.request.urlopen(req, timeout=15) as response:
            status = json.load(response)
        assert status['solver']['current'] > 0 and status['launcher']['current'] > 0
        print(f'Windows EXE started and solved on {info["backend"]}. Process memory is available.')
        if gpu_test:
            result, _ = solve(base, headers, 'run', gpu_payload(), 180)
            electrical = result['electrical']
            acceleration = result['nonlinear_log']['transient']['acceleration']
            assert electrical['resolved'] and 'cleanup_error' not in acceleration, acceleration
            if gpu_test == 'available':
                assert acceleration['gpu_calls'] > 0 and acceleration['actual'] in ('gpu', 'mixed'), acceleration
                assert 'fallback' not in acceleration, acceleration
            else:
                assert acceleration['actual'] == 'cpu' and acceleration['gpu_calls'] == 0, acceleration
                assert 'cuDSS runtime not installed' in acceleration.get('fallback', ''), acceleration
            print(json.dumps(acceleration, ensure_ascii=False, sort_keys=True))
    finally:
        if proc.poll() is None:
            subprocess.run(['taskkill', '/PID', str(proc.pid), '/T', '/F'],
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=False)
        proc.wait(timeout=15)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('exe', type=Path)
    parser.add_argument('--gpu', choices=('available', 'missing'))
    parser.add_argument('--cuda-root', type=Path, help='External runtime to use with --gpu available')
    args = parser.parse_args()
    if args.cuda_root is not None and args.gpu != 'available':
        parser.error('--cuda-root requires --gpu available')
    root = args.cuda_root.resolve(strict=True) if args.cuda_root is not None else None
    run(args.exe.resolve(strict=True), args.gpu, root)
