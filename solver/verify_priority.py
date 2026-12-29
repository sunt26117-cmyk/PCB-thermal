"""CPU-only quadtree pulse regression. Run with -B; --baseline skips new features."""
import argparse
import json
import os
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import engine
import progress
from adaptive.boundaries import FrozenFactor
from electrical import transient_backend as backend
from pcbthermal import fvm
from verify_adaptive import coupled_payload
from verify_adaptive_memory import payload


def small(steps, auto=None):
    data, e = coupled_payload(True, 'pulse')
    data.update(fields=False, steps=steps)
    e.update(rise_limit_K=.5, transient_backend='cpu')
    if auto is not None:
        e['auto_time_step'] = auto
    r = engine.run(data)
    log = r['nonlinear_log']['transient']
    e = r['electrical']
    event = e['first_exceeded']
    assert e['resolved'] and event['constraint'] == 'temperature'
    assert 0 < event['time_s'] < data['heat'] and event['kind'] == 'board'
    assert abs(e['projected_W'] - e['copper_W']) < 1e-10
    assert max(abs(r['transient_balance_W']), abs(log['max_balance_W'])) < 1e-6
    t = np.asarray(r['t'])
    i = np.argmin(abs(t - data['heat']))
    assert np.all(np.diff(t) > 0) and abs(t[i] - .5) < 1e-12 and abs(t[-1] - .7) < 1e-12
    stats = log.get('auto_time_step')
    if auto:
        # The log also counts the two startup half-steps; the controller
        # advances once per accepted outer interval.
        assert stats['steps'] == len(t) - 1
        assert 0 < stats['max_indicator_K'] < .1
        for key in ('floor_hits', 'over_target'):
            assert 0 <= stats[key] <= stats['steps']
        for times in (t[:i+1], t[i:]):
            dt = np.diff(times)
            assert len(dt) >= 3 and dt[1] <= dt[0] + 1e-12, dt[:3]
    else:
        assert not stats
    return dict(steps=log['steps'], peak=e['peak_C'], board=r['transient_board_peak_C'],
                hot=r['z'][i][0][0], cold=r['z'][-1][0][0], event=event['time_s'],
                drop=e['max_drop_mV'], balance=log['max_balance_W'], auto=stats)


def time_check(baseline):
    ref = small(16)
    print('fixed', json.dumps(ref), flush=True)
    if baseline:
        return
    assert small(16, False) == ref
    test = small(16, True)
    print('automatic', json.dumps(test), flush=True)
    assert test['steps'] < ref['steps']
    for key in ('peak', 'board', 'hot', 'cold'):
        assert abs(test[key] - ref[key]) < .03, key
    assert abs(test['event'] - ref['event']) <= .01
    assert abs(test['drop'] - ref['drop']) < .005


def replay(**options):
    options = dict(options)
    failure_phase = options.pop('failure_phase', 'transient')
    data = payload(SimpleNamespace(board=False, cg=True, cell=1.6))
    data['electrical'].update(options)
    prepare = engine.prepare
    route = backend.TransientBackend.try_gpu
    sessions, calls, closed, probes = [], [], [], []
    phase = net = None

    def capture(*args, **kw):
        nonlocal net
        ctx = prepare(*args, **kw)
        if 'net' in ctx:
            net = ctx['net']
        return ctx

    def emit(event):
        nonlocal phase
        phase = event.get('phase_id', phase)

    def check_probe(self, matrix, rhs, border, probe):
        # Exercise probe routing while the shared session is still live.
        if phase == 'transient' and self.enabled and not probes:
            probes.append(route(self, matrix, rhs, border, True))
        return route(self, matrix, rhs, border, probe)

    class Session:
        def __init__(self, stats):
            sessions.append(stats)

        def solve(self, matrix, rhs, probe):
            calls.append((phase, probe, matrix.shape[0]))
            if phase == failure_phase and sum(p == phase for p, _, _ in calls) >= 2:
                raise RuntimeError('simulated device failure')
            factor = fvm.lu_factor(matrix)
            try:
                return factor.solve(rhs)
            finally:
                close = getattr(factor, 'close', None)
                if close is not None:
                    close()

        def close(self):
            closed.append(len(calls))

    # Only simulate the platform gate of the backend with the test session.
    # This never loads CUDA and leaves the actual host memory guard intact.
    with patch.object(backend, 'sys', SimpleNamespace(platform='win32')), \
            patch.object(engine, 'prepare', capture), patch.object(backend, '_session', Session), \
            patch.object(backend.TransientBackend, 'try_gpu', check_probe), progress.progress_scope(emit):
        r = engine.run(data)
    print(options, 'calls', calls, 'close', closed, flush=True)
    assert r['electrical']['resolved'] and abs(r['transient_balance_W']) < 1e-5
    if options.get('quadtree_gpu') and options.get('transient_backend') == 'gpu':
        assert len(sessions) == 1
        assert closed == [len(calls)] and len(calls) >= 2
        assert all(not probe and n == 109662 for _, probe, n in calls)
        if failure_phase == 'transient':
            assert probes == [None]
            assert [p for p, _, _ in calls] == ['pre_steady']*(len(calls)-2) + ['transient']*2
        else:
            assert failure_phase == 'pre_steady' and probes == []
            assert all(p == 'pre_steady' for p, _, _ in calls)
        stats = sessions[0]
        assert 'simulated device failure' in stats['fallback'] and stats['gpu_calls'] == len(calls)-1
        assert stats['cpu_calls'] > 1
    else:
        assert not sessions and not calls
    return [r['electrical']['peak_C'], r['electrical']['max_drop_mV'], r['transient_board_peak_C']]


def gpu_check():
    with patch.dict(os.environ, PCB_THERMAL_NATIVE_64BIT='1', PCB_THERMAL_DISABLE_GPU='0'), fvm.mkl_threads(8):
        ref = replay()
        for options in (dict(transient_backend='gpu', quadtree_gpu=False),
                        dict(transient_backend='auto', quadtree_gpu=True),
                        dict(transient_backend='gpu', quadtree_gpu=True)):
            np.testing.assert_allclose(replay(**options), ref, atol=1e-5, rtol=1e-6)
        np.testing.assert_allclose(replay(transient_backend='gpu', quadtree_gpu=True,
                                         failure_phase='pre_steady'), ref, atol=1e-5, rtol=1e-6)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--baseline', action='store_true')
    parser.add_argument('--small', action='store_true')
    args = parser.parse_args()
    with patch.object(backend, '_session') as factory:
        time_check(args.baseline)
        factory.assert_not_called()
    if not args.baseline and not args.small:
        gpu_check()
