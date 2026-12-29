"""Large-board steady AMGCL routing, fallback and optional native smoke test."""
import argparse
from contextlib import closing
import ctypes
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import patch

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import spsolve

import engine
from adaptive import native_amg
from adaptive.boundaries import FrozenFactor
from pcbthermal import memory
from verify_electrical import fixture


def routing():
    cfg = dict(thermal_mode='smart', large_board_cpu=True)
    d = dict(runMode='steady', electrical=cfg)
    net = NS(mesh=True, iterative=True, boundary=NS(variable=False, law=None),
             K=NS(shape=(650000, 650000), nnz=4550000))
    ctx = dict(net=net, joule=object())
    select = engine._large_steady_cpu_stats
    with patch.object(engine, 'sys', NS(platform='win32')), \
            patch('pcbthermal.cpu_policy.cpu_profile', return_value=dict(native_threads=4)):
        for backend in (None, 'cpu', 'auto', 'gpu'):
            if backend:
                cfg.update(transient_backend=backend, quadtree_gpu=backend == 'gpu')
            stats = select(d, ctx, None)
            assert stats['steady'] and stats['large_board'] and stats['threads'] == 4
        assert select(d, ctx, object()) is None and select(d, dict(ctx, joule=None), None) is None
        for options in (dict(action='ampacity'), dict(thermal_mode='region'), dict(large_board_cpu=1),
                        dict(large_board_cpu='true'), dict(large_board_cpu=False)):
            assert select(dict(d, electrical=dict(cfg, **options)), ctx, None) is None
        assert select(dict(d, electrical=dict(thermal_mode='smart')), ctx, None) is None
        assert select(dict(d, runMode='pulse'), ctx, None) is None
        net.K.shape = (649999, 649999)
        assert select(d, ctx, None) is None
        net.K.shape = (700001, 700001)
        net.iterative = False
        assert select(d, ctx, None) is None
        net.iterative = True
        for boundary in (NS(variable=True, law=None), NS(variable=False, law=object())):
            net.boundary = boundary
            assert select(d, ctx, None)['fallback'] == 'steady_variable_operator'


def end_to_end():
    """Small real coupled solve with only the size floor lowered for this test."""
    def run(large):
        data, cfg = fixture()
        data.update(runMode='steady', height=20., probes=[['P', 1, 10., 5., 1., 1.]])
        data['nonlinear'].update(enabled=True, tolT=1e-6, tolP=1e-8, relax=.8)
        cfg.update(action='coupled', thermal_mode='smart', adaptive_mesh=dict(solver='cg', max_level=1),
                   transient_backend='auto', large_board_cpu=large, current_A=1., alpha_per_K=.00393)
        return engine.run(data)

    class Exact:
        setup_s = 0.
        closed = 0

        def __init__(self, matrix, stats):
            assert stats['large_board'] and stats['steady']
            stats['setups'] += 1

        def solve(self, matrix, rhs, initial):
            x = spsolve(matrix, rhs.ravel()).reshape(rhs.shape)
            return x, 1, float(np.linalg.norm(rhs-matrix @ x))

        def close(self):
            Exact.closed += 1

    with patch.object(engine, 'sys', NS(platform='win32')), \
            patch('pcbthermal.cpu_policy.cpu_profile', return_value=dict(native_threads=4)), \
            patch.object(native_amg, 'LARGE_MIN_ROWS', 1):
        base = run(False)
        assert 'native_amg' not in base['electrical']
        with patch.object(native_amg, 'FixedAMG', Exact):
            active = run(True)
        assert Exact.closed == 1
        stats = active['electrical']['native_amg']
        assert stats['method'] == 'amgcl' and stats['threads'] == 4
        assert 'actual_threads' not in stats  # mock solver never sampled OpenMP
        assert stats['setups'] == 1 and stats['calls'] > 1 and 'fallback' not in stats
        with patch.object(native_amg, 'FixedAMG', side_effect=OSError('missing DLL')):
            fallback = run(True)
        stats = fallback['electrical']['native_amg']
        assert stats['method'] != 'amgcl' and 'actual_threads' not in stats
        assert 'missing DLL' in stats['fallback'] and not stats['calls']
        for test in (active, fallback):
            result = test['electrical']
            assert result['native_amg'] == result['performance']['trials'][0]['native_amg']
            assert result['resolved'] and test['balance'] <= 1e-6
            for key in ('peak_C', 'max_drop_mV', 'copper_W'):
                np.testing.assert_allclose(result[key], base['electrical'][key], rtol=1e-8, atol=1e-9)


def history():
    """Exercise the real native wrapper, simulating a faulty second DLL call."""
    n = 256
    matrix = sparse.eye(n, format='csc')
    rhs = np.linspace(0., 2., n)[:, None]
    initial = np.zeros_like(rhs)
    seen = []

    def native_solve(handle, b, x):
        buffer = np.ctypeslib.as_array(ctypes.cast(x, ctypes.POINTER(ctypes.c_double)), shape=(n,))
        seen.append(buffer.copy())
        if len(seen) == 1:
            ctypes.memmove(x, b, rhs.nbytes)
        else:
            buffer.fill(-100.)
        return 1

    lib = NS(create=lambda *args: 1, solve=native_solve, destroy=lambda h: None)
    stats = dict(threads=1, calls=0, setups=0, large_board=True, steady=True)
    with closing(FrozenFactor(NS(iterative=True), 0)) as factor, \
            patch.object(native_amg, 'LARGE_MIN_ROWS', 1), patch.object(native_amg, '_load_library', return_value=lib):
        factor.native_stats = stats
        factor.begin_fixed_steady()
        np.testing.assert_array_equal(factor.solve(matrix, rhs, None, initial), rhs)
        seed = factor._history.anchor[0].copy()
        original = factor._cg_once

        def retry(a, b, x, *, trial):
            assert x is initial and not x.any() and factor._history is None
            return original(a, b, x, trial=trial)

        with patch.object(factor, '_cg_once', retry):
            answer = factor.solve(matrix, rhs*1.01, None, initial)
        np.testing.assert_allclose(answer, rhs*1.01, atol=1e-12)
        np.testing.assert_array_equal(seen[1], seed)
        assert stats['calls'] == 1 and 'solution rejected' in stats['fallback']
        assert factor.native is None and not initial.any()


def native(path, threads):
    """Above the legacy 700k ceiling, using the original host memory guards."""
    lib = native_amg._bind(ctypes.CDLL(str(path.resolve(strict=True)), winmode=0x1100))
    n = 700001
    matrix = sparse.diags([-1., 3., -1.], [-1, 0, 1], shape=(n, n), format='csc')
    assert not native_amg.supported_size(matrix) and native_amg.supported_size(matrix, large=True)
    target = 1.+np.sin(np.arange(n)*.02)
    initial = np.zeros(n)
    stats = dict(threads=threads, calls=0, setups=0, large_board=True, steady=True, chebyshev=True)
    error = 0.
    with patch.object(native_amg, '_load_library', return_value=lib), \
            closing(FrozenFactor(NS(iterative=True), 0)) as factor:
        factor.native_stats = stats
        factor.begin_fixed_steady()
        active_solves = 0
        for i in range(4):
            x = target*(1.+i*.01)
            rhs = matrix @ x
            before_iterations = factor.cg_iterations
            computed = factor.solve(matrix, rhs[:, None], None, initial[:, None]).ravel()
            active_solves += int(factor.cg_iterations > before_iterations)
            if factor.cg_iterations == before_iterations:
                assert 'actual_threads' not in stats
            else:
                assert stats['actual_threads'] == threads
            error = max(error, float(abs(computed-x).max()))
            assert np.linalg.norm(rhs-matrix @ computed) <= 1e-10*(1+np.linalg.norm(rhs))
        assert not initial.any() and error < 1e-8
        assert stats['calls'] == 4 and stats['setups'] == 1 and 'fallback' not in stats
        assert active_solves > 0 and stats['team_samples'] == stats['amg_samples'] == active_solves, stats
        assert stats.get('zero_iterations', 0) == 4 - active_solves, stats
        assert stats['min_observed_threads'] == threads and stats['team_source'] == 'preconditioner', stats
        assert factor.cg_info['method'] == 'amgcl' and factor.cg_info['k_steady_used'] > 0
        print('Native steady', n, stats, 'max error', error, 'true residual', factor.cg_residual,
              'history uses', factor.cg_info['k_steady_used'], 'peak RSS', memory.peak_rss_bytes())


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dll', type=Path)
    parser.add_argument('--threads', type=int, choices=(1, 2, 4, 8), default=1)
    args = parser.parse_args()
    routing()
    end_to_end()
    history()
    if args.dll:
        native(args.dll, args.threads)
    print('Large steady CPU routing, projection and same-step fallback passed')
