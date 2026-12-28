"""CPU-only routing regression. No CUDA runtime or native AMG DLL needed."""
import os
from types import SimpleNamespace as NS
from unittest.mock import patch

import numpy as np
import scipy.sparse as sp

import engine
from adaptive import native_amg
from adaptive.boundaries import FrozenFactor
from electrical import transient_backend as backend
from nonlinear_step import PicardStepper
from pcbthermal import memory


def check(layers, leaves, expected, **options):
    # Keep real 2-D storage and a sparse matrix with one row per thermal DOF.
    # The identity lets us stub numerical kernels while exercising admission,
    # GPU rejection, the transient CPU handoff and the native CPU size guard.
    capacity = np.ones((layers, leaves))
    n = capacity.size
    net = NS(mesh=True, iterative=True, C=capacity, K=sp.eye(n, format='csr'),
             boundary=NS(variable=False, law=None))
    cfg = dict(action='coupled', thermal_mode='smart', transient_backend='gpu',
               quadtree_gpu=True, fast_pulse_cpu=True)
    cfg.update(options)
    d = dict(electrical=cfg, nonlinear={}, runMode='pulse', ambient=25.)
    route = []

    def gpu(matrix, rhs, probe):
        route.append('gpu')
        return rhs

    def cpu(factor, matrix, rhs, initial, *, trial):
        route.append('cpu')
        return rhs

    def native(matrix, stats):
        route.append('chebyshev' if stats.get('chebyshev') else 'jacobi')
        return NS(setup_s=0., solve=lambda a, rhs, x: (rhs, 1, 0.), close=lambda: None)

    def transient(data, ctx, observer, tree, auto_time, native_stats):
        with PicardStepper(net, None, data, None, {}, joule=ctx['joule'], tree_backend=tree) as stepper:
            if native_stats is not None:
                assert native_stats['gpu_size_fallback'] is True
                stepper.log['native_amg'] = native_stats
            rhs = capacity.ravel()
            x = stepper._solve(net.K, rhs, 0, (.01, .5), None, None)
            assert np.array_equal(x, rhs)
            return tree.stats

    with patch.object(engine, '_solve_prepared', transient), \
            patch.object(backend, '_session', lambda stats: NS(solve=gpu, close=lambda: None)), \
            patch.object(native_amg, 'FixedAMG', native), patch.object(FrozenFactor, '_cg_once', cpu):
        info = engine.solve_prepared(d, dict(net=net, joule=object()))
    assert route == [expected], (n, options, route, expected)
    assert info['gpu_calls'] == int(expected == 'gpu')
    if expected != 'gpu':
        assert info['actual'] == 'cpu' and info['fallback'] == 'outside_validated_size_range'
    print(capacity.shape, n, options, route[0])


if __name__ == '__main__':
    with patch.dict(os.environ, PCB_THERMAL_NATIVE_64BIT='1', PCB_THERMAL_DISABLE_GPU='0'), \
            patch.object(backend, 'sys', NS(platform='win32')), \
            patch.object(memory, 'check_desktop_budget', lambda *args: (True, {})):
        check(4, 125000, 'gpu', cpu_chebyshev=True)
        check(3, 166667, 'jacobi')
        check(7, 93661, 'chebyshev', cpu_chebyshev=True)
        check(7, 93661, 'cpu', fast_pulse_cpu=False, cpu_chebyshev=True)
        check(7, 93661, 'jacobi', cpu_chebyshev='true')
        check(4, 175000, 'chebyshev', cpu_chebyshev=True)
        check(3, 233334, 'cpu', cpu_chebyshev=True)
    print('GPU size routing OK, peak RSS bytes', memory.peak_rss_bytes())
