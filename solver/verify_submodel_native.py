"""Regression checks for the local thermal PCG session and direct retries."""
import os
from unittest.mock import patch

import numpy as np
import scipy.sparse as sp

from pcbthermal import cpu_policy, fvm
from submodel_cpu import create_session


def _guards():
    a = sp.eye(10, format='csc') * 2.
    b = np.arange(10.)
    for mode, reason in [('direct', 'direct'), ('auto', 'below_threshold')]:
        stats = {}
        with create_session(mode, stats) as factor:
            np.testing.assert_allclose(factor(a, fvm.lu_factor).solve(b), b/2)
        assert stats['native']['skipped'] == reason
    stats = {}
    with patch.dict(os.environ, PCB_THERMAL_NATIVE_64BIT='1'), \
            patch.object(cpu_policy, 'cpu_profile', return_value=dict(threads=1)), \
            create_session('amgcl', stats) as factor:
        np.testing.assert_allclose(factor(a, fvm.lu_factor).solve(b), b/2)
    assert stats['native']['fallback'] == 'cpu_thread_limit'


def _fallback(native):
    # The real FixedAMG verifier must detect a bogus success from the DLL,
    # including a zero-sum residual that would pass an energy-only check.
    class BadLibrary:
        released = 0

        def create(self, *args):
            return 1

        def solve(self, *args):
            return 1  # Leaves x untouched.

        def destroy(self, handle):
            self.released += 1

    a = 2. * sp.eye(8, format='csc')
    b = np.arange(8.) - 3.5
    bad = BadLibrary()
    team = dict(threads=2, raster_threads=2)
    for reason, loader in [('native_library', dict(side_effect=OSError('missing'))),
                           ('solution_rejected', dict(return_value=bad))]:
        stats = {}
        with patch.dict(os.environ, PCB_THERMAL_NATIVE_64BIT='1'), \
                patch.object(cpu_policy, 'cpu_profile', return_value=team), \
                patch.object(native, 'cpu_profile', return_value=team), \
                patch.object(native, '_load_library', **loader) as load, \
                patch.object(fvm, 'lu_factor', wraps=fvm.lu_factor) as direct, \
                create_session('amgcl', stats) as factor:
            stage = factor(a, direct)
            np.testing.assert_allclose(stage.solve(b), b/2)
            np.testing.assert_allclose(stage.solve(b*3), b*1.5)
            assert direct.call_count == 1
            np.testing.assert_allclose(factor(a*2, direct).solve(b), b/4)
            assert direct.call_count == 2 and load.call_count == 1
        info = stats['native']
        assert info['fallback'] == reason and info['fallbacks'] == 1, info
        assert not info['calls'] and not info['warm_starts']
    assert bad.released == 1


def _native_pulse():
    # A mass term changes at each time stage. A known nonuniform solution
    # exposes stale numeric factors as well as stale preconditioner products.
    n = 100_000
    a = sp.diags([-1., 3., -1.], [-1, 0, 1], shape=(n, n), format='csc')
    x = np.linspace(.01, .02, n)
    stats = {}

    def unexpected_direct(_):
        raise AssertionError(stats)

    with create_session('auto', stats) as factor:
        for stage, mass in enumerate((0., 4., 2.)):
            current = a + mass * sp.eye(n, format='csc')
            solver = factor(current, unexpected_direct)
            for i in range(1 if stage == 0 else 2):
                expected = x*(1+stage+.01*i)
                rhs = current @ expected
                result = solver.solve(rhs)
                np.testing.assert_allclose(result, expected, rtol=0., atol=1e-9)
                assert np.linalg.norm(rhs-current @ result) < 1e-9
    info = stats['native']
    assert info['calls'] == 5 and info['setups'] == 3 and info['warm_starts'] == 3, info
    assert info['iterations'] > 0 and not info['fallbacks']
    assert info['max_residual_W'] < 1e-9
    assert 1 <= info['min_observed_threads'] <= info['threads']
    print('PASS native PCG', info)


def _thermal_window(smart=False):
    from submodel import run_submodel
    from verify_submodel import _base_payload

    def solve(mode):
        data = _base_payload(cell=2.5, heat=2., steps=4)
        data['submodel'] = dict(cpu_solver=mode, smart_mesh=smart)
        data['sources'] = [['A', 1, 46, 40, 5, 4, 1.], ['B', 1, 54, 40, 5, 4, 1.]]
        data['probes'] = [['top', 1, 46, 40, 3, 2], ['bottom', 4, 54, 40, 3, 2]]
        return run_submodel(data, margin_mm=10., fine_cell_mm=.5, bidirectional_power=False)

    ref = solve('direct')['_local_res']
    result = solve('amgcl')
    info = result['perf']['phases']['local']['native']
    actual = result['_local_res']
    for key in ('t', 'steady_full', 'end_full', 'probes_t'):
        np.testing.assert_allclose(actual[key], ref[key], atol=1e-8, rtol=0)
    np.testing.assert_allclose([v['local_W'] for v in actual['cut_history']],
                               [v['local_W'] for v in ref['cut_history']], atol=1e-9, rtol=0)
    assert result['max_transient_balance_W'] < 1e-8
    assert result['steady_energy_balance_W'] < 1e-8
    assert not info['fallbacks'], info
    if smart:
        assert result['perf']['mesh']['mode'] == 'native'
        assert info['calls'] > len(actual['t']) + 1 and info['actual_threads'] >= 2, info
    else:
        assert info['calls'] == len(actual['t']) + 1, info
    print('PASS', result['perf']['mesh']['mode'], 'linear window vs direct', info)


def main():
    _guards()
    print('PASS local direct and CPU admission checks')
    try:
        from adaptive import native_amg
    except ImportError as exc:
        print('SKIP native checks', exc)
        return
    _fallback(native_amg)
    print('PASS missing DLL, false convergence, direct retry and cleanup')
    if not cpu_policy.large_board_threads(cpu_policy.cpu_profile()):
        print('SKIP live PCG (CPU thread limit)')
        return
    try:
        native_amg.native_library_path('amg_cpu.dll')
    except OSError:
        print('SKIP live PCG (desktop library unavailable)')
        return
    _native_pulse()
    _thermal_window()
    if os.environ.get('PCB_THERMAL_NATIVE_64BIT') == '1':
        _thermal_window(smart=True)


if __name__ == '__main__':
    main()
