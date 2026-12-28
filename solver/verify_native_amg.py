"""Verify FrozenFactor's native AMG path with a built amg_cpu.dll.

Run python solver/verify_native_amg.py path/to/amg_cpu.dll from the repository root.
"""

import argparse
import ctypes
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import scipy.sparse as sp

from adaptive import native_amg
from adaptive.boundaries import FrozenFactor
from pcbthermal import memory


ROWS = 100_000
SIGNATURE = np.array([1.0])


def make_system():
    # The positive diagonal shift gives a well-conditioned SPD test matrix.
    matrix = sp.diags((-1.0, 2.1, -1.0), (-1, 0, 1), shape=(ROWS, ROWS), format='csr')
    row = np.arange(ROWS, dtype=float)
    first = 1.0 + np.sin(row / 73)
    second = np.cos(row / 91) - 0.1 * np.sin(row / 5)
    return matrix, first, second


def check_solution(matrix, rhs, solution, expected):
    assert solution.shape == rhs.shape, (solution.shape, rhs.shape)
    assert np.isfinite(solution).all()
    residual = np.linalg.norm(rhs - matrix @ solution)
    assert residual <= 1e-10 * (1 + np.linalg.norm(rhs)), residual
    error = np.linalg.norm(solution - expected) / np.linalg.norm(expected)
    assert error <= 1e-8, error


def allow_budget(stage, required, **kwargs):
    return True, dict(stage=stage, required_bytes=required, budget_bytes=required)


def watch_library(library):
    return SimpleNamespace(create=Mock(wraps=library.create), solve=Mock(wraps=library.solve),
                           destroy=Mock(wraps=library.destroy))


@contextmanager
def factor_scope():
    factor = FrozenFactor(SimpleNamespace(iterative=True), None)
    assert factor.native_stats is None
    factor.native_stats = dict(threads=8, calls=0, setups=0)
    try:
        yield factor
    finally:
        factor.close()


def check_reuse(library, matrix, first, second):
    watched = watch_library(library)
    rhs = matrix @ first
    rhs_column = (matrix @ second)[:, None]
    initial = np.full_like(rhs, 400.0)
    with patch.object(native_amg, '_load_library', return_value=watched), factor_scope() as factor:
        from_zero = factor.solve(matrix, rhs, SIGNATURE)
        from_initial = factor.solve(matrix, rhs, SIGNATURE, initial)
        column_seed = initial[:, None].copy()
        other = factor.solve(matrix, rhs_column, SIGNATURE, column_seed)
        assert np.all(column_seed == 400.0)
        check_solution(matrix, rhs, from_zero, first)
        check_solution(matrix, rhs, from_initial, first)
        check_solution(matrix, rhs_column, other, second[:, None])
        np.testing.assert_allclose(from_initial, from_zero, atol=1e-8, rtol=1e-8)
        assert np.all(initial == 400.0)
        assert factor.native_stats['calls'] == 3, factor.native_stats
        assert factor.native_stats['setups'] == 1, factor.native_stats
        watched.create.assert_called_once()
        assert watched.create.call_args.args[-1] == 8
        assert watched.solve.call_count == 3
        watched.destroy.assert_not_called()

        handle = watched.solve.call_args.args[0]
        factor.close()
        watched.destroy.assert_called_once_with(handle)
    watched.destroy.assert_called_once_with(handle)


def check_changed_operator(library, matrix, expected):
    watched = watch_library(library)
    matrix = matrix.copy()
    with patch.object(native_amg, '_load_library', return_value=watched), factor_scope() as factor:
        rhs = matrix @ expected
        check_solution(matrix, rhs, factor.solve(matrix, rhs, SIGNATURE), expected)
        handle = watched.solve.call_args.args[0]

        # Keep identity, sparsity and signature to exercise the saved values check.
        matrix.setdiag(matrix.diagonal() + 0.15)
        rhs = matrix @ expected
        check_solution(matrix, rhs, factor.solve(matrix, rhs, SIGNATURE), expected)
        watched.create.assert_called_once()
        watched.solve.assert_called_once()
        assert factor.cg_info['method'] == 'amg', factor.cg_info
        assert 'operator changed' in factor.native_stats['fallback'], factor.native_stats
        watched.destroy.assert_called_once_with(handle)


def check_fallback(matrix, expected, reason, *, setups=0):
    rhs = matrix @ expected
    with factor_scope() as factor:
        recovered = factor.solve(matrix, rhs, SIGNATURE)
        check_solution(matrix, rhs, recovered, expected)
        assert factor.cg_info['method'] == 'amg', factor.cg_info
        assert factor.native_stats['calls'] == 0, factor.native_stats
        assert factor.native_stats['setups'] == setups, factor.native_stats
        assert reason in factor.native_stats['fallback'], factor.native_stats


def check_missing_library(matrix, expected):
    with patch.object(native_amg, '_load_library', side_effect=OSError('AMGCL not bundled')) as load:
        check_fallback(matrix, expected, 'not bundled')
        load.assert_called_once()


def check_bad_residual(library, matrix, expected):
    def write_incorrect_solution(handle, rhs, solution):
        pointer = ctypes.cast(solution, ctypes.POINTER(ctypes.c_double))
        np.ctypeslib.as_array(pointer, shape=(ROWS,)).fill(0.0)
        return 0

    watched = watch_library(library)
    watched.solve = Mock(side_effect=write_incorrect_solution)
    with patch.object(native_amg, '_load_library', return_value=watched):
        check_fallback(matrix, expected, 'solution rejected', setups=1)
    watched.create.assert_called_once()
    watched.solve.assert_called_once()
    watched.destroy.assert_called_once()


def check_tight_budget(matrix, expected):
    # Both backends use the same stage. A limit between their estimates allows PyAMG.
    with patch.object(memory, 'process_rss_bytes', return_value=0):
        limit = 180 * matrix.nnz + 224 * ROWS

        def check_budget(stage, required, **kwargs):
            return required <= limit, dict(stage=stage, required_bytes=required, budget_bytes=limit)

        with patch.object(memory, 'check_desktop_budget', side_effect=check_budget) as budget:
            with patch.object(native_amg, '_load_library') as load:
                check_fallback(matrix, expected, 'host budget')
                load.assert_not_called()
    native_check, pyamg_check = budget.call_args_list
    assert native_check.args[0] == pyamg_check.args[0] == 'amg_setup'
    assert pyamg_check.args[1] <= limit < native_check.args[1]


def check_iteration_cap(library, matrix, expected):
    watched = watch_library(library)

    def exhausted(handle, rhs, solution):
        pointer = ctypes.cast(solution, ctypes.POINTER(ctypes.c_double))
        np.ctypeslib.as_array(pointer, shape=(ROWS,))[:] = expected
        return 5000

    watched.solve = Mock(side_effect=exhausted)
    with patch.object(native_amg, '_load_library', return_value=watched):
        check_fallback(matrix, expected, 'solution rejected', setups=1)
    watched.destroy.assert_called_once()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('dll', type=Path, help='path to the built amg_cpu.dll')
    args = parser.parse_args()
    library = native_amg._bind(ctypes.CDLL(str(args.dll.resolve(strict=True))))
    matrix, first, second = make_system()
    with patch.object(memory, 'check_desktop_budget', side_effect=allow_budget):
        check_reuse(library, matrix, first, second)
        check_reuse(library, matrix.tocsc(), first, second)
        check_iteration_cap(library, matrix, first)
        check_changed_operator(library, matrix, second)
        check_missing_library(matrix, first)
        check_bad_residual(library, matrix, first)
        check_tight_budget(matrix, first)
    print('Native AMG verification passed')


if __name__ == '__main__':
    main()
