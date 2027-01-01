"""Small Windows checks for --dll <new amg_cpu.dll> [--old-dll <previous DLL>]."""
import argparse
import ctypes
import json
from contextlib import closing
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from scipy import sparse

from adaptive import native_amg as native
from pcbthermal import memory
from verify_diagonal_amg import operator


def load(path):
    return native._bind(ctypes.CDLL(str(path.resolve(strict=True)), winmode=0x1100))


def solve(a, b, seed=None, **options):
    return native.solve_diagonal(a, b, seed, 2, large=True, **options)


def abi(lib):
    assert not lib.create_diagonal_workspace(0, 2)
    assert not lib.create_diagonal_workspace(2, 0)
    handle = lib.create_diagonal_workspace(2, 2)
    assert handle
    try:
        a = sparse.eye(2, format='csr')
        b, x = np.ones(2), np.zeros(2)
        args = tuple(v.ctypes.data for v in (a.indptr, a.indices, a.data, b, x))
        call = lib.solve_diagonal_workspace
        assert call(handle, 3, 2, 2, 2, *args) == -1
        assert call(handle, 0, 2, 1, 2, *args) == -4
        assert call(handle, 0, 2, 2, 2, *args[:-1], handle) == -1
        assert call(handle, 0, 2, 2, 2, *args[:-1], b.ctypes.data) == -1
        assert not x.any() and lib.last_kernel_threads() == 0
        assert call(handle, 0, 2, 2, 2, *args) == 1
        np.testing.assert_array_equal(x, b)
    finally:
        lib.destroy_diagonal_workspace(handle)


def sequence(lib, old):
    a = operator(.6)
    n = a.shape[0]
    weak = sparse.kron(sparse.eye(n//2), [[1., -1.], [-1., 2.]], format='csc')
    easy = sparse.diags(np.linspace(1., 3., n), format='csr')
    ref = np.sin(np.arange(n)*.1)
    cases = [
        (weak, weak @ ref, None, dict(steady=True)),
        (easy, easy @ ref, -ref, dict(short=True)),
        (a, (a @ ref)[:, None], (.3*ref)[:, None], dict(enclosure=True)),
        (a, a @ ref, ref, {}),
        (a, np.zeros(n), ref, {}),
        (weak, weak @ (-ref), ref, dict(steady=True)),
    ]
    stats = {}
    with closing(native.DiagonalWorkspace()) as space:
        for index, (matrix, rhs, seed, opts) in enumerate(cases):
            with patch.object(native, '_load_library', return_value=old):
                expected, iterations, residual = solve(matrix, rhs, seed, **opts)
            with patch.object(native, '_load_library', return_value=lib), \
                    patch.object(memory, 'check_desktop_growth', wraps=memory.check_desktop_growth) as guard:
                x, it, error = solve(matrix, rhs, seed, workspace=space, stats=stats, **opts)
            guard.assert_called_once_with('diagonal_cg', (64 << 20) + (56 if index else 96)*n, reclaim=True)
            np.testing.assert_array_equal(x, expected)
            assert it == iterations and error == residual
            if index == 2:
                assert it > 40  # short mode must not survive the previous call
            if index in (3, 4):
                assert it == 0 and 'actual_threads' not in stats
            assert stats['diagonal_workspace_builds'] == 1
            assert stats.get('diagonal_workspace_reuses', 0) == index
            assert space.nbytes == stats['diagonal_workspace_bytes'] == n*40
            json.dumps(stats)
    space.close()
    assert stats['diagonal_workspace_releases'] == 1 and stats['diagonal_workspace_bytes'] == 0
    print('PASS steady/short/full/zero, identical to uncached reference', json.dumps(stats))


def failures(lib):
    a = sparse.eye(12, format='csr')
    b = np.ones(12)
    stats = {}
    with patch.object(native, '_load_library', return_value=lib), closing(native.DiagonalWorkspace()) as space:
        opts = dict(workspace=space, stats=stats)
        solve(a, b, **opts)
        solve(a[:6, :6], b[:6], **opts)
        assert stats['diagonal_workspace_releases'] == 1 and space.nbytes == 6*40
        with patch.object(memory, 'check_desktop_budget', return_value=(False, {})) as budget, \
                patch('pcbthermal.pressure.release_optional_caches', return_value={}) as reclaim:
            for _ in range(2):
                with np.testing.assert_raises(MemoryError):
                    solve(a[:6, :6], b[:6], **opts)
            assert stats['diagonal_reclaim_attempted'] and budget.call_count == 3
            reclaim.assert_called_once_with()
        assert space.nbytes == 0
        with patch.object(lib, 'create_diagonal_workspace', return_value=None), \
                np.testing.assert_raises(MemoryError):
            solve(a, b, **opts)
        assert space.nbytes == 0
        solve(a, b, **opts)
        with patch.object(lib, 'solve_diagonal_workspace', return_value=1), \
                np.testing.assert_raises_regex(RuntimeError, 'solution rejected'):
            solve(a, b, **opts)
        assert space.nbytes == 0
        island = sparse.csr_matrix([[1., -1.], [-1., 1.]])
        with np.testing.assert_raises(native.InvalidThermalOperator):
            solve(island, b[:2], steady=True, **opts)
        assert space.nbytes == 0
        with patch.object(memory, 'check_desktop_growth', side_effect=[(True, {}), (False, {})]) as guard, \
                np.testing.assert_raises(memory.MemoryGuardError):
            solve(island, b[:2], enclosure=True, **opts)
        guard.assert_called_with('diagonal_validation', (64 << 20) + 40*island.nnz + 48*2)
        assert space.nbytes == 0
        stiff = operator(.6)
        with np.testing.assert_raises_regex(RuntimeError, 'rejected .*[-]2'):
            solve(stiff, np.ones(stiff.shape[0]), short=True, **opts)
        assert space.nbytes == 0
        solve(a, b, **opts)
    assert stats['diagonal_workspace_releases'] == stats['diagonal_workspace_builds']
    print('PASS resize, pressure, allocation, independent residual, grounding and trial rejection')


def legacy(lib):
    a = sparse.eye(12, format='csr')
    b = np.ones(12)
    stats = {}
    with patch.object(native, '_load_library', return_value=lib), closing(native.DiagonalWorkspace()) as space:
        for opts in ({}, dict(short=True), dict(steady=True)):
            x, _, _ = solve(a, b, workspace=space, stats=stats, **opts)
            np.testing.assert_array_equal(x, b)
        assert space.nbytes == 0 and 'diagonal_workspace_builds' not in stats
    print('PASS legacy exports')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dll', type=Path, required=True)
    parser.add_argument('--old-dll', type=Path)
    args = parser.parse_args()
    dll = load(args.dll)
    abi(dll)
    # A partial extension must never allocate a handle without its destructor.
    partial = SimpleNamespace(solve_diagonal=dll.solve_diagonal,
                              solve_diagonal_short=dll.solve_diagonal_short,
                              solve_diagonal_steady=dll.solve_diagonal_steady,
                              create_diagonal_workspace=dll.create_diagonal_workspace)
    with patch.object(native, 'LARGE_MIN_ROWS', 1):
        old = load(args.old_dll) if args.old_dll else partial
        sequence(dll, old)
        failures(dll)
        legacy(partial)
        if args.old_dll:
            legacy(old)
