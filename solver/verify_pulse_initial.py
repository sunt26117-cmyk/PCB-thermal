"""Small smart pulse regression using real CG/AMG and one injected failure."""
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from scipy.sparse import eye

import engine
from adaptive.boundaries import FrozenFactor
from adaptive.coupled import CGNotConverged
from nonlinear_step import PicardStepper
from pcbthermal import fvm
from verify_adaptive import coupled_payload


def check_seed_lifecycle():
    net = SimpleNamespace(mesh=True, iterative=True, correction_rhs=lambda state, _: np.zeros_like(state),
                          boundary=SimpleNamespace(variable=False, law=None))
    data = dict(ambient=25., runMode='pulse', nonlinear=dict(maxIter=2),
                electrical=dict(thermal_mode='smart', fast_pulse_cpu=True))
    capacity = ground = np.ones(1)
    source = np.array([4.])
    assembly = eye(1), capacity, source, ground, 0, source, None, None, None, np.full(1, 25.)
    calls = []
    force_split = False

    def solve(matrix, rhs, border, key, signature, initial):
        calls.append((key[0], initial))
        stepper.factor = SimpleNamespace(short_step=False, preconditioner=object())
        increment = rhs / matrix.diagonal()
        if force_split and len(calls) == 2:
            # Miss the second full-step Picard iterate to trigger subdivision.
            increment += 1.
        return increment

    with PicardStepper(net, None, data, None, {}, joule=object(), allow_warm_start=True) as stepper:
        with patch.object(stepper, '_assemble', return_value=assembly), patch.object(stepper, '_cpu_solve', solve):
            initial = np.zeros(1)
            first, _, _ = stepper.advance(initial, 0., 1., 1.)
            seed = stepper._warm
            np.testing.assert_allclose(seed[3], first - initial)
            saved_increment = seed[3].copy()
            for start, dt, scale in [(1., np.nextafter(1., 2.), 1.), (1., 1., 0.), (2., 1., 1.)]:
                assert stepper._take_seed(start, dt, scale, .5, True) is None
                stepper._warm = seed

            calls.clear()
            stepper.probe_step(first, 1., 1., 1.)
            assert stepper._warm is seed
            np.testing.assert_array_equal(seed[3], saved_increment)
            np.testing.assert_array_equal(calls[0][1], initial)

            calls.clear()
            second, _, _ = stepper.advance(first, 1., 1., 1.)
            np.testing.assert_array_equal(calls[0][1], saved_increment)
            np.testing.assert_allclose(calls[1][1], second - first)

            calls.clear()
            force_split = True
            stepper.advance(second, 2., 1., 1.)
            assert stepper.log['subdivisions'] == 1 and stepper._warm is None
            assert [dt for dt, _ in calls] == [1., 1., .5, .5, .5, .5]
            for child_start in (2, 4):
                np.testing.assert_array_equal(calls[child_start][1], initial)


def run(flag=None, limit=.5, *, fail=False, auto=False, use_amg=True):
    d, cfg = coupled_payload(True, 'pulse')
    d.update(fields=False, steps=8)
    # Break the four-way tie for the hottest cell on this symmetric board.
    d['sources'][0][2:4] = [10.13, 5.07]
    cfg.update(thermal_mode='smart', transient_backend='cpu', event_locator='high',
               rise_limit_K=limit, auto_time_step=auto, tj_limits_C={'Q': 175.})
    cfg['adaptive_mesh']['solver'] = 'cg'
    if flag is not None:
        cfg['fast_pulse_cpu'] = flag
    cg, probe = FrozenFactor._cg_once, PicardStepper.probe_step
    cpu = PicardStepper._cpu_solve
    probes = 0
    failed = retried = False

    def check_probe(self, *args, **kw):
        nonlocal probes
        saved = self._warm, self._stage, self.factor, self.log
        probes += 1
        out = probe(self, *args, **kw)
        assert self._warm is saved[0] and self._stage is saved[1]
        assert self.factor is saved[2] and self.log is saved[3]
        return out

    def small_amg(self, matrix, rhs, initial, *, trial):
        # Exercise the production hierarchy below its normal 100k-node threshold.
        if use_amg and not trial and not self.cg_info:
            self._setup_amg(matrix)
            assert self.preconditioner is not None, self.cg_info
        return cg(self, matrix, rhs, initial, trial=trial)

    def reject_seed(factor, matrix, rhs, signature, initial=None):
        nonlocal failed
        assert initial is not None and np.any(initial)
        failed = True
        factor.cg_iterations += 3
        raise CGNotConverged('injected failure after three warm CG iterations')

    def check_cpu(self, matrix, rhs, border, key, signature, initial):
        nonlocal retried
        if self._probing:
            assert not self.log.get('warm_starts')
        elif fail and not failed and self.log.get('warm_starts'):
            # Fail inside the factor so the normal iteration accounting runs.
            before = self.log['cg_iterations']
            with patch.object(FrozenFactor, 'solve', reject_seed):
                try:
                    return cpu(self, matrix, rhs, border, key, signature, initial)
                finally:
                    assert self.log['cg_iterations'] == before + 3
        elif failed and not retried:
            assert initial is None or not np.any(initial)
            retried = True
        return cpu(self, matrix, rhs, border, key, signature, initial)

    with patch.object(FrozenFactor, '_cg_once', small_amg), patch.object(PicardStepper, 'probe_step', check_probe), \
            patch.object(PicardStepper, '_cpu_solve', check_cpu):
        r = engine.run(d)
    e, log = r['electrical'], r['nonlinear_log']['transient']
    assert e['resolved'] and log['max_balance_W'] < 1e-6 and log['cg_max_residual_W'] < 1e-8
    assert abs(e['copper_W']-e['projected_W']) < 1e-10
    assert e['substeps_accepted'] == log['steps']
    hits = log.get('warm_starts', 0)
    assert bool(hits) == (flag is True and use_amg)
    if hits:
        assert 0 < log['amg_setup_s'] <= log['cpu_linear_s']
    assert failed == retried == fail and log.get('warm_retries', 0) == int(fail)
    event = e['first_exceeded']
    assert bool(event) == e['exceeded'] == (limit == .5)
    if event:
        assert probes and event['constraint'] == 'temperature' and event['kind'] == 'board'
        assert 0 < event['time_s'] < d['heat']
    print(flag, limit, auto, 'warm', hits, 'retry', retried, 'cg', log['cg_iterations'],
          'probes', probes, 'event', event and event['time_s'], 'peak', e['peak_C'],
          'balance', log['max_balance_W'], flush=True)
    return (np.array([e['peak_C'], e['max_drop_mV'], e['copper_W'], event['time_s'] if event else 0]),
            np.array(r['t']), np.array(r['z']), [event[k] for k in ('layer', 'x_mm', 'y_mm')] if event else [])


if __name__ == '__main__':
    with fvm.mkl_threads(1):
        check_seed_lifecycle()
        for limit, auto in ((.5, False), (15., False), (.5, True), (15., True)):
            base = run(limit=limit, auto=auto)
            for test in [run(True, limit, auto=auto), run(True, limit, fail=True, auto=auto)]:
                np.testing.assert_array_equal(base[1], test[1])
                for a, b in zip(base, test):
                    np.testing.assert_allclose(a, b, rtol=0, atol=1e-8)
        run('true')
        run(True, auto=True, use_amg=False)
        run(True, use_amg=False)
