"""Windows checks for low-memory pre-pulse solves. Pass --dll amg_cpu.dll."""
import argparse
import ctypes
from contextlib import closing
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from scipy import sparse

import engine
from adaptive import bordered_amg, native_amg
from adaptive.boundaries import FrozenFactor
from pcbthermal import fvm, memory
from verify_border_block import enclosure_pulse


def pressure(*denied):
    original = memory.check_desktop_budget

    def guard(stage, required):
        ok, info = original(stage, required)
        return (False, dict(info, budget_bytes=0)) if stage in denied else (ok, info)

    return patch.object(memory, 'check_desktop_budget', side_effect=guard)


def pulse(border, backend):
    data, cfg = enclosure_pulse(border)
    baseline = deepcopy(data)
    cfg.update(large_board_cpu=True, transient_backend=backend, bordered_amg_cpu=True,
               fast_pulse_cpu=True, quadtree_gpu=backend == 'gpu', quadtree_gpu_extended=backend == 'gpu')
    denied = ['amg_setup', 'amg_recovery']
    if backend == 'auto':
        cfg.update(solver_policy='auto_fast', transient_backend='cpu')
        cfg['adaptive_mesh']['solver'] = 'auto'
        denied += ['pre_direct_factor', 'amg_auto']
    # The small production fixture uses the same test-only size overrides
    # as verify_gpu_enclosure_fallback. Do not override actual memory limits.
    def supported(a, actual, *, large=False):
        return actual == border and large and native_amg.supported_size(a, large=True)

    with patch.object(native_amg, 'LARGE_MIN_ROWS', 1), \
            patch.object(bordered_amg, 'supported_size', supported), \
            pressure(*denied), \
            patch.object(native_amg, 'solve_diagonal', wraps=native_amg.solve_diagonal) as calls:
        result = engine.run(data)
    log = result['nonlinear_log']['transient']
    if backend == 'auto':
        plan = result['adaptive_mesh']['auto_plan']
        assert plan['routes'] == ['diagonal_omp', 'cpu_cg'], plan
    stats = log['native_amg']
    if backend == 'gpu':
        assert log['acceleration']['fallback'] == 'bordered_matrix'
    steady = [c for c in calls.call_args_list if c.kwargs.get('steady')]
    assert steady and len(steady) == stats['pre_steady_diagonal_calls'], stats
    assert steady[0].args[0].format == 'csc'
    assert stats['pre_steady_diagonal_samples'] > 0
    assert stats['pre_steady_diagonal_threads'] == stats['threads'] >= 2
    assert stats['steady_calls'] == 0 and stats['steady_team_samples'] == stats['pre_steady_diagonal_samples']
    assert stats.get('diagonal_calls', 0) == len(calls.call_args_list)-len(steady)
    if native_amg._has_diagonal_workspace(native_amg._load_library()):
        builds = stats['diagonal_workspace_builds']
        reuses = stats['diagonal_workspace_reuses']
        assert 0 < builds == stats['diagonal_workspace_releases'], stats
        assert stats['diagonal_workspace_bytes'] == 0, stats
        assert reuses > 0 and builds + reuses == len(calls.call_args_list), stats
        print('PASS workspace builds', builds, 'reuses', reuses, 'releases', builds,
              'steady calls', len(steady), 'transient calls', stats['diagonal_calls'])
    assert log['max_balance_W'] < 1.e-6
    reference = engine.run(baseline)
    np.testing.assert_allclose(result['z'], reference['z'], rtol=0., atol=1.e-7)
    np.testing.assert_array_equal(result['t'], reference['t'])
    assert result['electrical']['first_exceeded'] == reference['electrical']['first_exceeded']
    for key in ('copper_W', 'projected_W', 'max_drop_mV', 'peak_C'):
        np.testing.assert_allclose(result['electrical'][key], reference['electrical'][key], rtol=0., atol=1.e-7)
    print('PASS engine', backend, 'border', border, 'threads', stats['pre_steady_diagonal_threads'],
          'calls', len(steady), 'max curve delta K', np.max(abs(np.asarray(result['z'])-reference['z'])),
          'max balance W', log['max_balance_W'])


def dispatch():
    # Actual production size, no threshold mocks. Every pair has one weak
    # row and one anchor. The two-node reference is known exactly.
    n = 100000
    a = sparse.kron(sparse.eye(n//2), [[1., -1.], [-1., 2.]], format='csr')
    ref = np.tile([2., 1.], n//2)
    b = a @ ref
    for form in ('csc', 'csr'):
        matrix = a.asformat(form)
        stats = dict(threads=4, calls=0, setups=0)
        with closing(FrozenFactor(SimpleNamespace(iterative=True), 0)) as f:
            f.native_stats = stats
            f.pre_steady = True
            with pressure('amg_setup', 'amg_recovery'):
                x = f.solve(matrix, b[:, None], None, np.zeros((n, 1)))
            assert f.cg_info['method'] == 'diagonal_omp', (stats, f.cg_info)
            assert stats['pre_steady_diagonal_threads'] == 4
            np.testing.assert_allclose(x[:, 0], ref, rtol=0., atol=1.e-10)
            print('PASS', form, n, 'rows, threads', stats['pre_steady_diagonal_threads'],
                  'max K error', np.max(abs(x[:, 0]-ref)))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--dll', type=Path, required=True)
    lib = native_amg._bind(ctypes.CDLL(str(parser.parse_args().dll.resolve(strict=True)), winmode=0x1100))
    with fvm.mkl_threads(1), patch.object(native_amg, '_load_library', return_value=lib):
        dispatch()
        for border in (1, 3):
            for backend in ('cpu', 'gpu', 'auto'):
                pulse(border, backend)
