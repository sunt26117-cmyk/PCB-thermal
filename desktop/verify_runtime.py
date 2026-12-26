"""Exercise the real loopback protocol and spawned solver on Windows or Linux."""
import gzip
import json
import struct
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from urllib.error import HTTPError

from app_desktop import start_server


def run():
    from verify_submodel import _base_payload
    server, port, runtime = start_server()
    base = f'http://127.0.0.1:{port}/api/'
    try:
        with urllib.request.urlopen(base + 'native-info', timeout=30) as res:
            token = json.load(res)['token']
        req = urllib.request.Request(base + 'runtime-status', headers={'X-Desktop-Token': token})
        with urllib.request.urlopen(req, timeout=15) as res:
            metrics = json.load(res)
        assert metrics['solver_pid'] == runtime.worker.pid
        if metrics['solver'] is not None:
            assert metrics['solver']['peak'] >= metrics['solver']['current'] > 0
        try:
            urllib.request.urlopen(base + 'runtime-status', timeout=15)
            raise AssertionError('status endpoint accepted request without session token')
        except HTTPError as exc:
            assert exc.code == 403

        def post(action, job, payload):
            headers = {'X-Desktop-Token': token, 'X-Requested-With': 'BLDC-Thermal-Desktop',
                       'X-Solver-Job': job, 'Accept-Encoding': 'gzip'}
            req = urllib.request.Request(base + 'solve/' + action, json.dumps(payload).encode(), headers)
            with urllib.request.urlopen(req, timeout=45) as res:
                data = res.read()
                if action == 'cancel':
                    return json.loads(data)['cancelled']
                assert res.headers.get('Content-Encoding') == 'gzip'
                decoded = gzip.decompress(data)
                length, = struct.unpack_from('<I', decoded)
                result = json.loads(decoded[4:4 + length])
                meta = result['fields_meta']
                assert len(decoded) == 4 + length + 4 * meta['moments'] * meta['layers'] * meta['nx'] * meta['ny']
                return dict(frame=len(decoded), gzip=len(data))

        d = _base_payload(cell=1., cu=[35, 35], steps=8)
        d.update(sources=[['Q', 1, 50, 40, 6, 6, 3]], probes=[['P', 1, 50, 40, 1, 1]])
        pid = runtime.worker.pid
        with ThreadPoolExecutor(1) as pool:
            future = pool.submit(post, 'run', 'long', d)
            deadline = time.monotonic() + 5
            while runtime.active != 'long' and time.monotonic() < deadline:
                time.sleep(.002)
            assert not post('cancel', 'stale', {})
            assert post('cancel', 'long', {})
            try:
                future.result()
                raise AssertionError('cancel ignored')
            except HTTPError as exc:
                assert 'cancelled' in json.load(exc)['error']
        result = post('run', 'recovered', d)
        assert runtime.worker.pid != pid
        pid = runtime.worker.pid
        try:
            post('run', 'invalid', dict(d, cell=-1))
            raise AssertionError('invalid mesh accepted')
        except HTTPError as exc:
            assert exc.code == 400
        assert post('run', 'again', d) and runtime.worker.pid == pid
    finally:
        server.shutdown()
    assert runtime.worker is None
    print(json.dumps(dict(cancelled=True, recovered=True, shutdown=True, **result)))


if __name__ == '__main__':
    run()
