"""Opt-in Schur history tests. Use python -B solver/verify_krylov_history.py."""
import json
from contextlib import closing
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import splu

import engine
from adaptive import bordered_amg as schur
from adaptive.krylov_history import KrylovHistory


class ExactKernel:
    """Use an independent factorization to inspect seeds on a small system."""
    def __init__(self, matrix, stats):
        self.lu = splu(matrix.tocsc())
        self.seeds = []
        self.calls = 0

    def solve(self, matrix, rhs, initial):
        self.seeds.append(initial)
        x = self.lu.solve(rhs)
        return x, 1, np.linalg.norm(rhs-matrix @ x)

    def solve_with_image(self, matrix, rhs, initial):
        self.calls += 1
        x, it, res = self.solve(matrix, rhs, initial)
        return x, it, res, matrix @ x

    def close(self):
        pass


def selected(mode='plastic', variable=False, **options):
    cfg = dict(thermal_mode='smart', transient_backend='cpu', fast_pulse_cpu=True,
               bordered_amg_cpu=True, cpu_chebyshev=True, krylov_history=True)
    cfg.update(options)
    data = dict(runMode='pulse', electrical=cfg, environment=dict(mode=mode),
                ecu=dict(enabled=mode == 'ecu'))
    net = SimpleNamespace(mesh=True, iterative=True, K=SimpleNamespace(shape=(655630, 655630)),
                          boundary=SimpleNamespace(variable=variable, law=None))
    with patch.object(engine, '_solve_prepared', side_effect=lambda *a: a[-1]), \
            patch('electrical.transient_backend.TransientBackend'):
        stats = engine.solve_prepared(data, dict(net=net, joule=object()))
    return (stats or {}).get('krylov_history', False)


def gates():
    assert selected() and selected('metal')
    for params in (dict(mode='ecu'), dict(mode='bare'), dict(variable=True),
                   dict(transient_backend='gpu', quadtree_gpu=True),
                   dict(transient_backend='auto'), dict(thermal_mode='region')):
        assert not selected(**params)
    for value in [False, None, 1, 'true']:
        for key in ['krylov_history', 'cpu_chebyshev', 'bordered_amg_cpu', 'fast_pulse_cpu']:
            assert not selected(**{key: value})


def exercise():
    n = 64
    matrix = sp.diags([-1., 3., -1.], [-1, 0, 1], shape=(n+3, n+3), format='csr')
    ref = splu(matrix.tocsc())
    rhs = np.linspace(0., 1., n+3)
    saved = rhs.copy()
    seed = np.zeros_like(rhs)
    def make(**flags):
        stats = dict(chebyshev=True, krylov_history=True)
        stats.update(flags)
        return schur.FixedBorderedAMG(matrix, stats, 3)

    def run(f, i, **meta):
        m = dict(stage='steady', iteration=i, dt=None, weight=None, scale=None, start=None)
        m.update(meta)
        q = rhs*(1.+.01*i)
        x, it, res = f.solve(matrix, q, seed, history_step=m)
        np.testing.assert_allclose(x, ref.solve(q), atol=1.e-13, rtol=0.)
        assert res < 1.e-12 and it == 1
        assert np.array_equal(rhs, saved) and not seed.any()
        return x

    with patch.object(schur, 'FixedAMG', ExactKernel):
        with closing(make(krylov_history=False)) as f:
            run(f, 1)
            assert f.history is None and not f.inner.calls
        with closing(make(chebyshev_fallback='old DLL')) as f:
            assert f.history is None
        def budget(name, size):
            return name != 'krylov_history', {}
        with patch.object(schur.memory, 'check_desktop_budget', side_effect=budget), closing(make()) as f:
            assert f.stats['krylov_disabled'] == 'budget' and f.history is None
            run(f, 1)
        with closing(make()) as f:
            assert f.inner.calls == 0 and f.history.anchor is None
            for i in range(1, 11):
                run(f, i)
            assert f.stats['k_steady_used'] == 9 and f.stats['k_max_bytes'] <= 10*n*8
            assert f.inner.calls == 10
            f.solve(matrix, rhs, seed)
            assert f.history.anchor is None
            run(f, 1, stage='transient', weight=.5, dt=1., start=0., scale=1., reset=True)
            run(f, 2, stage='transient', weight=.5, dt=1., start=0., scale=1.)
            assert 'second' in f.history.history
            run(f, 1, stage='transient', weight=.5, dt=1., start=1., scale=1., reset=True)
            assert not f.history.history
            json.dumps(f.stats, allow_nan=False)
        assert f.inner is None and f.history is None
        for phase in ['before', 'after', 'interior', 'recovery']:
            with closing(make()) as f:
                run(f, 1)
                if phase in ('before','after'):
                    target = patch.object(KrylovHistory, phase, side_effect=RuntimeError('injected'))
                elif phase == 'interior':
                    target = patch.object(f.inner, 'solve_with_image', side_effect=RuntimeError('injected'))
                else:
                    recover = f._recover
                    def reject_prediction(*args):
                        if f.history is not None:
                            raise ValueError('injected full residual failure')
                        return recover(*args)
                    target = patch.object(f, '_recover', side_effect=reject_prediction)
                with target:
                    run(f, 2)
                assert f.history is None and f.stats['schur_calls'] == 2
                assert f.stats.get('krylov_retries', 0) == int(phase in ('interior','recovery'))
                if phase != 'after':
                    assert not f.inner.seeds[-1].any()
                run(f, 3)
        with closing(make()) as f:
            run(f, 1)
            with patch.object(f, '_recover', side_effect=ValueError('persistent')) as fail:
                try:
                    run(f, 2)
                except ValueError as exc:
                    assert str(exc) == 'persistent'
                else:
                    raise AssertionError('persistent failure must reach normal CPU fallback')
                assert fail.call_count == 2 and f.stats['schur_calls'] == 1


if __name__ == '__main__':
    gates()
    exercise()
    print('PASS Krylov gates, Schur columns, history limits, rollback, budget, release and failure recovery')
