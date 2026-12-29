"""Exercise the real loopback protocol and spawned solver on Windows or Linux."""
import gzip
import json
import os
import struct
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from urllib.error import HTTPError

from app_desktop import start_server, translate_fallback_reason
from runtime_status import RuntimeTelemetrySampler


def _verify_telemetry_degradation():
    class _BrokenNvml:
        def __init__(self):
            self.closed = False

        def sample(self):
            return dict(available=False, scope='whole_gpu', reason='NVML 不可用测试')

        def close(self):
            self.closed = True

    nvml = _BrokenNvml()
    sampler = RuntimeTelemetrySampler(interval_s=0.1, nvml_reader=nvml)
    try:
        _, _, idle_tel = sampler.snapshot(None, False)
        assert idle_tel['sampling'] is False
        assert idle_tel['cpu']['cores_used'] is None
        assert idle_tel['gpu']['scope'] == 'whole_gpu'
        sampler.set_busy(True, os.getpid())
        time.sleep(0.18)
        _, _, tel1 = sampler.snapshot(os.getpid(), True)
        assert tel1['gpu']['available'] is False
        assert tel1['gpu']['scope'] == 'whole_gpu'
        assert tel1['cpu']['configured_threads'] >= 1
        # Wait for second sample to get CPU delta
        time.sleep(0.25)
        _, _, tel2 = sampler.snapshot(os.getpid(), True)
        assert tel2['cpu']['cores_used'] is not None or tel2['sampling'] is True
        sampler.set_busy(False, None)
    finally:
        sampler.close()
    assert nvml.closed
    assert not sampler._thread.is_alive()
    assert '四叉树' in translate_fallback_reason('adaptive_or_variable_matrix')
    assert 'cuDSS' in translate_fallback_reason('RuntimeError: cuDSS runtime not installed')
    assert '显存' in translate_fallback_reason('NoRoom: insufficient VRAM headroom')


def _verify_stalled_driver_shutdown():
    from threading import Event, Timer

    class Stalled:
        def __init__(self):
            self.entered, self.release, self.closed = Event(), Event(), Event()

        def sample(self):
            self.entered.set()
            self.release.wait(8)
            return dict(available=False, scope='whole_gpu')

        def close(self):
            self.release.wait(8)
            self.closed.set()

    nv = Stalled()
    sampler = RuntimeTelemetrySampler(nvml_reader=nv)
    sampler.set_busy(True, os.getpid())
    assert nv.entered.wait(3)
    watchdog = Timer(5, nv.release.set)
    watchdog.start()
    try:
        start = time.monotonic()
        sampler.close()
        elapsed = time.monotonic() - start
        assert elapsed < 4 and not nv.closed.is_set(), elapsed
    finally:
        nv.release.set()
        watchdog.cancel()
    assert nv.closed.wait(2)
    print(f'Telemetry shutdown returned in {elapsed:.3f}s with simulated stalled driver')


def _verify_worker_hardware():
    import ctypes
    from types import SimpleNamespace
    from unittest.mock import Mock, patch

    import app_desktop as app
    import progress
    import runtime_status as status

    bus = '0000:42:00.0'
    events = []
    with progress.progress_scope(events.append, min_interval_s=0.0), progress.task_scope('et_transient'):
        progress.enter_phase('transient')
        progress.emit_now(gpu_pci_bus_id=bus, gpu_device_name='Card B', gpu_solver='amgx', actual_backend='gpu')
        progress.emit_now(adaptive_solver='cg+amgcl', native_threads=4, actual_backend='mixed')
    active = app._new_active_progress('test', 'run', 'CPU')
    for event in events:
        assert len(json.dumps(event, ensure_ascii=False).encode()) < 1024
        app._apply_progress_payload(active, event, time.monotonic())
    for output in (app._serialize_active_progress(active, time.monotonic()),
                   app._finalize_progress(active, 'done', None, None)):
        assert output['gpu_pci_bus_id'] == bus and output['gpu_device_name'] == 'Card B'
        assert output['gpu_solver'] == 'amgx'
        assert output['native_threads'] == 4

    nv = Mock()
    nv.nvmlInit_v2.return_value = 0

    def count(ptr):
        ptr._obj.value = 2
        return 0

    def selected(pci, ptr):
        assert pci == bus.encode('ascii')
        ptr._obj.value = 123
        return 0

    def read(handle, ptr):
        assert handle.value == 123
        ptr._obj.total = 4 << 30
        ptr._obj.free = 3 << 30
        ptr._obj.used = 1 << 30
        return 0

    nv.nvmlDeviceGetCount_v2.side_effect = count
    nv.nvmlDeviceGetHandleByPciBusId_v2.side_effect = selected
    nv.nvmlDeviceGetMemoryInfo.side_effect = read
    nv.nvmlDeviceGetName.return_value = 1
    reader = status._NvmlReader()
    with (patch.object(status, 'sys', SimpleNamespace(platform='win32')),
          patch.object(os.path, 'isfile', return_value=True),
          patch.object(ctypes, 'WinDLL', create=True, return_value=nv)):
        assert not reader.sample()['available']
        sample = reader.sample(bus)
        assert sample['available'] and sample['pci_bus_id'] == bus and sample['mem_used_mb'] == 1024
        assert not reader.sample()['available']
        nv.nvmlDeviceGetHandleByIndex_v2.assert_not_called()
        nv.nvmlDeviceGetHandleByPciBusId_v2.assert_called_once()
        reader.close()
        assert nv.nvmlShutdown.call_count == nv.nvmlInit_v2.call_count


def run():
    from verify_submodel import _base_payload
    _verify_worker_hardware()
    _verify_stalled_driver_shutdown()
    _verify_telemetry_degradation()
    server, port, runtime = start_server()
    base = f'http://127.0.0.1:{port}/api/'
    try:
        with urllib.request.urlopen(base + 'native-info', timeout=30) as res:
            info = json.load(res)
            token = info['token']
            cpu = info['capabilities']['cpu']
            assert cpu['native_threads'] in (0, 4, 8)
            assert cpu['native_threads'] <= cpu['threads'] <= cpu['available']
            assert cpu['threads'] == int(os.environ['OMP_NUM_THREADS'])

        def get_status(job_id=''):
            qs = f'?job={job_id}' if job_id else ''
            req = urllib.request.Request(base + 'runtime-status' + qs, headers={'X-Desktop-Token': token})
            with urllib.request.urlopen(req, timeout=15) as res:
                return json.load(res)

        metrics = get_status()
        assert metrics['solver_pid'] == runtime.worker.pid
        assert 'telemetry' in metrics and 'cpu' in metrics['telemetry'] and 'gpu' in metrics['telemetry']
        assert metrics['telemetry']['gpu']['scope'] == 'whole_gpu'
        assert metrics['active_job_id'] is None
        assert metrics['progress'] is None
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
            saw_progress = False
            while runtime.active != 'long' and time.monotonic() < deadline:
                time.sleep(.002)
            for _ in range(15):
                snap = get_status('long')
                if snap.get('progress') and snap['progress'].get('job_id') == 'long':
                    assert snap['progress']['stale_s'] >= 0
                    saw_progress = True
                    break
                time.sleep(.005)
            assert not post('cancel', 'stale', {})
            assert post('cancel', 'long', {})
            try:
                future.result()
                raise AssertionError('cancel ignored')
            except HTTPError as exc:
                assert 'cancelled' in json.load(exc)['error']
        after_cancel = get_status('long')
        assert after_cancel['active_job_id'] is None
        assert after_cancel['progress'] is None
        assert after_cancel['last_run'] is not None
        assert after_cancel['last_run']['job_id'] == 'long'
        assert after_cancel['last_run']['status'] == 'cancelled'
        assert after_cancel['last_run']['peak_solver_bytes'] and after_cancel['last_run']['peak_solver_bytes'] > 0

        result = post('run', 'recovered', d)
        assert runtime.worker.pid != pid
        after_rec = get_status('recovered')
        assert after_rec['active_job_id'] is None
        assert after_rec['progress'] is None
        assert after_rec['last_run']['job_id'] == 'recovered'
        assert after_rec['last_run']['status'] == 'done'
        assert after_rec['last_run']['phases']
        pid = runtime.worker.pid
        try:
            post('run', 'invalid', dict(d, cell=-1))
            raise AssertionError('invalid mesh accepted')
        except HTTPError as exc:
            assert exc.code == 400
        after_err = get_status('invalid')
        assert after_err['last_run']['job_id'] == 'invalid'
        assert after_err['last_run']['status'] == 'error'
        assert after_err['last_run']['error']
        assert post('run', 'again', d) and runtime.worker.pid == pid
        after_again = get_status('again')
        assert after_again['last_run']['job_id'] == 'again'
        assert after_again['last_run']['status'] == 'done'
        assert after_again['progress'] is None
    finally:
        server.shutdown()
    assert runtime.worker is None
    assert not runtime._sampler._thread.is_alive()
    print(json.dumps(dict(cancelled=True, recovered=True, shutdown=True, saw_progress=saw_progress, **result)))


if __name__ == '__main__':
    run()
