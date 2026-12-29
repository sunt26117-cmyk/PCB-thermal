"""Portable fallback tests; --board additionally requires native Windows + cuDSS."""
import argparse
import gc
import os
from unittest.mock import Mock, patch

import numpy as np
import scipy.sparse as sp
import engine
from electrical import transient_backend as policy
from electrical.cudss_backend import MIB, Monitor, NoRoom, Session, Slot


def policy_tests():
    from electrical.cudss_backend import libraries
    with patch.dict(os.environ, PCB_THERMAL_CUDA_ROOT='Z:/definitely-missing-cudss-runtime'):
        try:
            libraries()
        except RuntimeError as exc:
            assert 'not installed' in str(exc)
        else:
            raise AssertionError('missing runtime accepted')
    monitor = Monitor.__new__(Monitor)
    monitor.base = monitor.low = 6000*MIB
    monitor.worker = monitor.failure = None
    monitor.sample = lambda: 4750*MIB
    try:
        monitor.guard(800*MIB)
    except NoRoom:
        pass
    else:
        raise AssertionError('combined budget not enforced')
    monitor.failure = 'NVML failed'
    try:
        monitor.guard()
    except RuntimeError as exc:
        assert 'NVML' in str(exc)
    else:
        raise AssertionError('ignored monitor failure')
    main, probe = Mock(), Mock()
    probe.solve.side_effect = NoRoom('probe budget')
    session = Session.__new__(Session)
    session.slots = {False: main, True: probe}
    session.stats = dict(main={}, probe={})
    session.skip_probe = False
    session.monitor = Mock()
    assert session.solve(None, None, True) is None and session.skip_probe
    assert session.slots == {False: main} and not main.close.called and probe.close.called
    # A corrupt result must never be returned even when cuDSS reports success.
    slot = Slot(Mock())
    slot.prev = sp.eye(4, format='csc')
    slot.pb = slot.px = None
    slot.check = slot.phase = slot.copy = Mock()
    with patch('electrical.cudss_backend.call'), patch('electrical.cudss_backend.np.empty_like', return_value=np.zeros(4)):
        try:
            slot.solve(slot.prev, np.ones(4), dict(reuse=0))
        except RuntimeError as exc:
            assert 'residual' in str(exc)
        else:
            raise AssertionError('bad result accepted')
    broken = Mock()
    broken.solve.side_effect = RuntimeError('residual rejected')
    broken.close.side_effect = RuntimeError('release failed')
    with patch.object(policy.sys, 'platform', 'win32'), patch.dict(os.environ, PCB_THERMAL_NATIVE_64BIT='1', PCB_THERMAL_DISABLE_GPU='0'), patch.object(policy, '_session', return_value=broken), patch.object(policy.memory, 'check_desktop_budget', return_value=(True, {})):
        backend = policy.TransientBackend(dict(electrical=dict(transient_backend='auto')), True)
        for _ in range(2):
            assert backend.try_gpu(sp.eye(100000), None, 0, False) is None
        assert broken.solve.call_count == 1 and backend.stats['actual'] == 'cpu'
        assert 'residual' in backend.stats['fallback'] and 'cleanup_error' in backend.stats
    from verify_adaptive import coupled_payload
    d, cfg = coupled_payload(False, 'pulse', cell=.5)
    cfg['transient_backend'] = 'gpu'
    result = engine.run(d)
    stats = result['nonlinear_log']['transient']['acceleration']
    assert stats['actual'] == 'cpu' and stats['fallback'] and result['electrical']['resolved']
    print('backend guard, residual, cleanup and CPU fallback passed', flush=True)


def board(mode):
    import verify_gerber
    from verify_stage4_v24 import BOARD, ports
    d = verify_gerber.fixture(BOARD.read_bytes(), .1)[0]
    d.update(width=100., height=100., layers=4, cell=1.25, runMode='pulse', heat=5., cool=0.,
             steps=12, mode='load', fields=True, snapshotStep=.25, snapshotMaxFrames=60,
             electrical=dict(enabled=True, action='coupled', current_A=25., pixel_mm=.1,
                             cell_mm=1., ports=ports('VIN'), maps=True, alpha_per_K=.00393,
                             rise_limit_K=15., event_locator='engineering', thermal_mode='full_fine',
                             fine_cell_mm=.625, transient_backend=mode))
    r = engine.run(d)
    e = r['electrical']
    trial = e['performance']['trials'][0]
    stats = trial['acceleration']
    print(mode, e['performance'], e['peak_C'], e['first_exceeded']['time_s'], flush=True)
    assert e['resolved'] and trial['event_probes'] > 0 and r['transient_balance_W'] < 1e-6
    assert 'cleanup_error' not in stats
    if mode == 'cpu':
        assert stats['cpu_probe_hits'] > 0 and stats['gpu_calls'] == 0
    else:
        from verify_gpu_devices import verify_vram_stats
        assert stats['actual'] == 'gpu' and stats['probe']['reuse'] > 0 and stats['main']['reuse'] > 0
        verify_vram_stats(stats)
    return r, np.frombuffer(engine.LAST_FIELD_BYTES, dtype='<f4').copy()


def compare():
    cpu, fields = board('cpu')
    gc.collect()
    gpu, other = board('auto')
    for key in ('verdict', 'stop_reason', 'fields_meta'):
        assert cpu[key] == gpu[key]
    for key in ('steps', 'subdivisions', 'iterations'):
        assert cpu['nonlinear_log']['transient'][key] == gpu['nonlinear_log']['transient'][key]
    a, b = cpu['electrical'], gpu['electrical']
    for key in ('constraint', 'layer', 'x_mm', 'y_mm', 'method'):
        assert a['first_exceeded'][key] == b['first_exceeded'][key]
    for key in ('peak_C', 'max_drop_mV', 'copper_W', 'history'):
        np.testing.assert_allclose(a[key], b[key], atol=1e-7, rtol=0)
    np.testing.assert_allclose(cpu['t'], gpu['t'], atol=1e-10, rtol=0)
    assert abs(a['first_exceeded']['time_s']-b['first_exceeded']['time_s']) < 1e-7
    np.testing.assert_allclose(fields, other, atol=1e-5, rtol=0)
    print('max field difference K', np.max(abs(fields-other)))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--board', action='store_true')
    args = parser.parse_args()
    policy_tests()
    if args.board:
        compare()
