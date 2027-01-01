"""Test the full-operator diagonal rescue with --dll PATH to a trusted amg_cpu.dll."""
import argparse
from contextlib import closing
import ctypes
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import spsolve

from adaptive import bordered_amg, native_amg
from adaptive.boundaries import FrozenFactor
from pcbthermal import fvm, memory
from verify_diagonal_amg import operator


def system(border):
    board = operator(.4)
    n = board.shape[0]
    coupling = sparse.csr_matrix((np.full(n, -.001), (np.arange(n), np.arange(n) % border)),
                                 shape=(n, border))
    return sparse.bmat([[board, coupling], [coupling.T, sparse.eye(border)]], format='csr')


def check(border=3, *, block=False, pressure=False, mode='normal', mass=.02, **flags):
    matrix = system(border)
    if mode in ('invalid', 'validation_budget'):
        matrix.data[1] *= .5
    elif mode == 'weak':
        matrix[0, 0] = abs(matrix[0]).sum() - matrix[0, 0]
        # Keep the anchored graph SPD while violating strict row dominance.
        matrix[0, 0] -= 1.e-6
    rhs = np.linspace(.2, 1., matrix.shape[0])[:, None]
    seed = .1 * rhs
    if mode == 'balance':
        # A small coherent error passes the norm test but violates total heat balance.
        rhs.fill(0.)
        rhs[0] = 1.
        seed = spsolve(matrix, rhs.ravel() - 1.e-12)[:, None]
        error = rhs - matrix @ seed
        assert np.linalg.norm(error) < 2.e-10 < abs(error.sum())
    borrowed = (matrix.indptr, matrix.indices, matrix.data, rhs, seed)
    saved = [a.copy() for a in borrowed]
    stats = dict(large_board=True, threads=2, calls=330, setups=10, steady_calls=12,
                 steady_team_samples=12, team_samples=330)
    if block:
        stats.update(block_border=border, fixed_block=True, step_reuse=True)
    else:
        stats.update(schur_border=border, schur_calls=330)
    if mode in ('invalid', 'validation_budget'):
        # A prior failure means Schur will skip its own symmetry check.
        stats.update(fallback='AMGCL hierarchy rejected', fallback_code='hierarchy', hierarchy_failed_scale=mass)
    stats.update(flags)

    budget = memory.check_desktop_budget

    def guard(stage, size):
        ok, detail = budget(stage, size)
        denied = {'budget': 'diagonal_cg', 'validation_budget': 'diagonal_validation'}
        return ok and stage != denied.get(mode), detail

    def ordinary(a, b, x0, *, trial):
        assert not trial and a is matrix
        np.testing.assert_array_equal(b, saved[-2])
        np.testing.assert_array_equal(x0, saved[-1])
        return spsolve(a, b.ravel())[:, None]

    error = MemoryError('AMGCL host budget') if pressure else RuntimeError('AMGCL hierarchy rejected')
    target = native_amg if block else bordered_amg
    with closing(FrozenFactor(SimpleNamespace(iterative=True), border)) as factor, \
            patch.object(memory, 'check_desktop_budget', guard), \
            patch.object(target, 'FixedAMG', side_effect=error) as setup, \
            patch.object(factor, '_cg_once', side_effect=ordinary) as serial, \
            patch.object(native_amg, 'solve_diagonal', wraps=native_amg.solve_diagonal) as diagonal:
        factor.native_stats = stats
        if mass is not None:
            factor.mass_reference = mass
        if mode in ('invalid', 'validation_budget'):
            expected = memory.MemoryGuardError if mode == 'validation_budget' else native_amg.InvalidThermalOperator
            with np.testing.assert_raises(expected):
                factor.solve(matrix, rhs, None, seed)
            assert not serial.called, stats
            diagonal.assert_called_once()
        else:
            result = factor.solve(matrix, rhs, None, seed)
            if mode == 'normal':
                assert not serial.called, stats
                setup.assert_called_once()
                assert stats['fallback_code'] == ('memory_budget' if pressure else 'hierarchy'), stats
                assert bool(stats.get('memory_paused')) == pressure
                np.testing.assert_allclose(result.ravel(), spsolve(matrix, rhs.ravel()), rtol=0., atol=1.e-8)
                # A subsequent solve must not permanently degrade to serial CG.
                result = factor.solve(matrix, rhs, None, seed)
                assert not serial.called, stats
                assert diagonal.call_args.kwargs['large'] and diagonal.call_args.kwargs['stats'] is stats
                assert diagonal.call_count == stats['diagonal_calls'] == 2
                assert stats['diagonal_threads'] == 2 and stats['diagonal_samples'] == 2
                assert factor.cg_info['method'] == 'diagonal_omp'
            else:
                serial.assert_called_once()
                assert not stats.get('diagonal_calls')
                if mode == 'excluded':
                    diagonal.assert_not_called()
                else:
                    diagonal.assert_called_once()
            np.testing.assert_allclose(result.ravel(), spsolve(matrix, rhs.ravel()), rtol=0., atol=1.e-8)
            assert np.linalg.norm(rhs - matrix @ result) <= 1.e-10 * (1. + np.linalg.norm(rhs))
        for actual, before in zip(borrowed, saved):
            np.testing.assert_array_equal(actual, before)


def retry():
    """One fresh hierarchy at twice the failed scale, never on smaller steps."""
    from verify_bordered_amg import SampledInner

    stats = dict(large_board=True, threads=2, calls=330, setups=10, steady_calls=12,
                 steady_team_samples=12, team_samples=330, schur_border=3, schur_calls=330)
    base = system(3)
    rhs = np.linspace(.2, 1., base.shape[0])
    attempts = []

    def setup(matrix, log):
        attempts.append(scale)
        if len(attempts) < 3:
            raise RuntimeError('AMGCL hierarchy rejected')
        return SampledInner(matrix, log)

    with patch.object(bordered_amg, 'FixedAMG', side_effect=setup), \
            patch.object(FrozenFactor, '_cg_once', side_effect=AssertionError('unexpected serial fallback')):
        for scale in (.02, .01, .02, .039, .04, .04, .06, .08):
            matrix = base + (.01 / scale) * sparse.eye(base.shape[0], format='csr')
            with closing(FrozenFactor(SimpleNamespace(iterative=True), 3)) as factor:
                factor.native_stats = stats
                factor.mass_reference = scale
                result = factor.solve(matrix, rhs, None)
                np.testing.assert_allclose(result, spsolve(matrix, rhs), rtol=0., atol=1.e-8)
                assert factor.cg_info['method'] == ('amgcl+schur' if scale == .08 else 'diagonal_omp')
    assert attempts == [.02, .04, .08], attempts
    assert stats['hierarchy_retries'] == 2 and stats['diagonal_calls'] == 7
    assert not any(key in stats for key in ('fallback', 'fallback_code', 'diagonal_active', 'hierarchy_failed_scale'))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dll', type=Path, required=True)
    lib = native_amg._bind(ctypes.CDLL(str(parser.parse_args().dll.resolve(strict=True)), winmode=0x1100))
    with fvm.mkl_threads(1), patch.object(native_amg, '_load_library', return_value=lib), \
            patch.object(native_amg, 'LARGE_MIN_ROWS', 1), \
            patch.object(bordered_amg, 'supported_size', return_value=True):
        for border in (1, 3):
            for block in (False, True):
                check(border, block=block)
                check(border, block=block, pressure=True)
        for mass in (None, 0., -.1, np.inf, np.nan):
            check(mode='excluded', mass=mass)
        check(mode='excluded', block=True, fixed_block=False)
        check(mode='excluded', large_board=False)
        check(mode='excluded', variable_copper=True)
        check(mode='excluded', changing_boundary=True)
        check(mode='excluded', schur_border=1)
        check(mode='excluded', diagonal_disabled='RuntimeError')
        check(mode='excluded', fallback='AMGCL operator changed', fallback_code='operator_changed')
        check(mode='budget', pressure=True)
        check(mode='weak')
        check(mode='invalid')
        check(mode='validation_budget')
        check(mode='excluded', fallback='AMGCL hierarchy rejected', fallback_code='hierarchy')
        retry()
        with patch.object(lib, 'solve_diagonal', return_value=1), \
                patch.object(lib, 'solve_diagonal_workspace', return_value=1, create=True):
            # A success code with the untouched seed must fail true-residual verification.
            check(mode='stale')
            check(mode='balance')
    print('Enclosure diagonal fallback OK')
