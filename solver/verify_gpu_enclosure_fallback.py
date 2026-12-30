"""Exercise GPU rejection on a small fixed enclosure without CUDA or AMG DLLs."""
import argparse
import ctypes
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

import engine
from adaptive import bordered_amg, native_amg
from electrical import transient_backend
from pcbthermal import fvm
from verify_border_block import enclosure_pulse
from verify_bordered_amg import SampledInner


def check_limits():
    """Use dimensions alone to exercise the production guards without allocating a board."""
    data, cfg = enclosure_pulse(3)
    cfg.update(transient_backend='gpu', quadtree_gpu=True, quadtree_gpu_extended=True,
               large_board_cpu=True)
    rows = 1_044_672 + 3

    def route(border=3, n=rows, nnz=7_000_000, **flags):
        tree = transient_backend.TransientBackend(data, True, quadtree=True)
        assert tree.enabled
        tree.cpu_fallback = dict(large_board=True, schur_border=border)
        tree.cpu_fallback.update(flags)
        matrix = SimpleNamespace(shape=(n, n), nnz=nnz)
        stats = tree.prepare_enclosure_cpu(matrix, border)
        assert tree.enclosure_cpu == (stats is not None)
        assert tree.enabled == (border == 0) and tree.session is None
        return stats

    assert route()['gpu_fallback'] == 'bordered_matrix'
    assert route(border=0, n=680_000, nnz=4_000_000) is None
    assert route(border=2) is None
    assert route(n=native_amg.LARGE_MAX_ROWS + 1) is None
    assert route(nnz=native_amg.LARGE_MAX_NNZ + 1) is None
    assert route(variable_copper=True) is None
    assert route(changing_boundary=True) is None
    assert route(fallback='cpu_thread_limit') is None
    assert route(large_board=False) is None


def check(border=3, *, library=None, expect_schur=False, admit_size=True, mismatch=False, disabled=False, **options):
    data, cfg = enclosure_pulse(border)
    if library is not None:
        cfg.update(event_locator='high', drop_limit_mV=1000.)
    baseline = deepcopy(data)
    cfg.update(transient_backend='gpu', quadtree_gpu=True, quadtree_gpu_extended=True,
               large_board_cpu=True)
    cfg.update(options)
    # Lower only the two CPU row thresholds. In the rejection case keep the
    # real minimum for the assembled enclosure despite admitting the bare PCB.
    original = bordered_amg.supported_size

    def supported(matrix, actual, *, large=False):
        if not admit_size:
            return original(matrix, actual, large=large)
        return actual == border and large and native_amg.supported_size(matrix, large=True)

    kernel = SampledInner if library is None else native_amg.FixedAMG
    dll = object() if library is None else library
    expected = 1 if mismatch else border
    assert bordered_amg.enclosure_border(data) == border
    with patch.dict('os.environ', PCB_THERMAL_DISABLE_GPU='1' if disabled else '0'), \
            patch.object(native_amg, '_load_library', return_value=dll), \
            patch.object(native_amg, 'LARGE_MIN_ROWS', 1), \
            patch.object(bordered_amg, 'enclosure_border', return_value=expected), \
            patch.object(bordered_amg, 'supported_size', supported), \
            patch.object(bordered_amg, 'FixedAMG', wraps=kernel) as inner, \
            patch.object(transient_backend, '_session', side_effect=AssertionError) as session:
        result = engine.run(data)
        if library is not None:
            # Desktop automatic CPU mode frees the redundant board matrix
            # before creating the time stepper. Its size decision must survive.
            compact = deepcopy(baseline)
            compact['electrical'].update(large_board_cpu=True, fast_pulse_cpu=True,
                                         bordered_amg_cpu=True, cpu_chebyshev=True)
            cpu = engine.run(compact)
            team = cpu['nonlinear_log']['transient']['native_amg']
            assert team['steady_schur_border'] == team['block_border'] == border
            assert team['block_calls'] > 0 and team['main_min_observed_threads'] == 2
            np.testing.assert_allclose(cpu['z'], result['z'], rtol=0., atol=1.e-7)
            assert cpu['electrical']['first_exceeded'] == result['electrical']['first_exceeded']
    session.assert_not_called()
    log = result['nonlinear_log']['transient']
    acc = log['acceleration']
    assert acc['experimental_extended'] and acc['requested'] == 'gpu'
    assert acc['actual'] == 'cpu' and acc['gpu_calls'] == 0 and acc['cpu_calls'] > 0, acc
    assert acc['fallback'] == ('disabled_by_environment' if disabled else 'bordered_matrix'), acc
    assert log['auto_time_step']['steps'] > 0 and log['max_balance_W'] < 1.e-6
    stats = log.get('native_amg', {})
    if not expect_schur:
        inner.assert_not_called()
        assert not stats.get('schur_calls') and not stats.get('block_calls'), stats
        return
    assert stats.get('large_board'), (acc, stats)
    assert stats['gpu_fallback'] == acc['fallback'] and 'fallback' not in stats, stats
    if library is None:
        assert stats['schur_border'] == border
        assert 0 < stats['steady_calls'] < stats['calls'] == stats['schur_calls'], stats
    else:
        assert stats['steady_schur_border'] == stats['block_border'] == border
        assert stats['steady_calls'] == stats['schur_calls'] > 0
        assert stats['block_calls'] == stats['calls'] - stats['steady_calls'] > 0
        assert acc['cpu_probe_native_calls'] > 0 and acc['cpu_probe_min_threads'] == 2, acc
        assert not acc.get('cpu_probe_fallback'), acc
        print('Native border', border, 'steady', stats['steady_calls'], 'blocks', stats['block_calls'],
              'probes', acc['cpu_probe_native_calls'])
    assert stats['steady_min_observed_threads'] == stats['main_min_observed_threads'] == 2
    assert inner.called

    # Independent CG reference without the large-board shortcuts.
    reference = engine.run(baseline)
    for field in ('exceeded', 'first_exceeded', 'substeps_accepted'):
        assert result['electrical'][field] == reference['electrical'][field]
    np.testing.assert_array_equal(result['t'], reference['t'])
    assert abs(result['transient_board_peak_C'] - reference['transient_board_peak_C']) < 1.e-7
    for key in ('copper_W', 'projected_W', 'max_drop_mV', 'peak_C'):
        np.testing.assert_allclose(result['electrical'][key], reference['electrical'][key], rtol=0., atol=1.e-7)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dll', type=Path, help='Also test a trusted native amg_cpu.dll')
    args = parser.parse_args()
    with fvm.mkl_threads(1), patch.dict('os.environ', PCB_THERMAL_NATIVE_64BIT='1',
                                        PCB_THERMAL_DISABLE_GPU='0', CUDA_VISIBLE_DEVICES='0'), \
            patch.object(transient_backend, 'sys', SimpleNamespace(platform='win32')), \
            patch('pcbthermal.cpu_policy.large_board_threads', return_value=2):
        check_limits()
        if args.dll:
            lib = native_amg._bind(ctypes.CDLL(str(args.dll.resolve(strict=True)), winmode=0x1100))
            for count in (1, 3):
                check(count, library=lib, expect_schur=True)
        check(expect_schur=True)
        check(1, expect_schur=True)
        check(disabled=True, expect_schur=True)
        check(mismatch=True)
        check(large_board_cpu=False)
        check(cpu_opt_out=['fast_pulse_cpu'])
        check(cpu_opt_out=['bordered_amg_cpu'])
        check(bordered_amg_cpu=False)
        check(admit_size=False)
    print('GPU enclosure CPU fallback OK')
