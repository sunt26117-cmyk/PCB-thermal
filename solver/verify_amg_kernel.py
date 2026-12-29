"""Small native PCG regression. Optionally compare against a pre-fusion DLL."""
import argparse
import ctypes as ct
from pathlib import Path

import numpy as np
from scipy import sparse

from adaptive.native_amg import _bind


def load(path):
    return _bind(ct.CDLL(str(path.resolve(strict=True)), winmode=0x1100))


def operator():
    """Four coupled anisotropic sheets, positive thermal mass on every row."""
    plane = sparse.diags([-1., 2., -1.], [-1, 0, 1], shape=(16, 16))
    block = sparse.kronsum(plane, .23*plane)
    vertical = sparse.diags([-.05, .1, -.05], [-1, 0, 1], shape=(4, 4))
    k = sparse.kronsum(block, vertical, format='csr')
    k.sort_indices()
    return k + sparse.diags(np.linspace(1.5, 2., k.shape[0]), format='csr')


def csr(a):
    assert a.has_canonical_format and a.indptr.dtype == a.indices.dtype == np.int32
    assert a.dtype == np.float64
    return a.indptr.ctypes.data, a.indices.ctypes.data, a.data.ctypes.data


def check_estimate(lib, factor, a, n):
    # Start with a residual between the two absolute stopping thresholds.
    # An exact estimate may skip work. The next regular solve must not do so.
    b = np.zeros(n)
    b[0] = .01
    x = np.zeros(n)
    args = factor, n, a.nnz, *csr(a), b.ctypes.data, x.ctypes.data
    assert lib.solve_current(*args) > 0
    b[0] += 1.e-11
    assert lib.solve_estimate_current(*args) == 0
    assert lib.last_kernel_threads() == 0
    assert lib.solve_current(*args) > 0
    assert np.linalg.norm(a@x-b) < 2.e-13
    b[0] += 1.e-11
    assert lib.solve_estimate_current(factor, n, a.nnz-1, *args[3:]) == -4
    assert lib.solve_current(*args) > 0
    assert np.linalg.norm(a@x-b) < 2.e-13


def run(lib, threads, verify):
    a = operator()
    n = a.shape[0]
    truth = np.sin(np.arange(n)*.019) + .3*np.cos(np.arange(n)*.27)
    answers = []

    def sample(expected):
        if verify:
            assert lib.last_kernel_threads() == lib.last_team_threads() == expected

    def solve(method, owner, mat, *, fixed=False, limit=5000):
        b = mat @ truth
        x = np.zeros(n)
        args = () if fixed else (n, mat.nnz, *csr(mat))
        it = method(owner, *args, b.ctypes.data, x.ctypes.data)
        assert 0 < it < limit, (method.__name__, it)
        sample(threads)
        assert np.linalg.norm(b - mat @ x) <= 1.e-10*(1. + np.linalg.norm(b))
        np.testing.assert_allclose(x, truth, atol=1.e-9, rtol=0.)
        answers.append((it, x.copy()))
        if verify:
            assert lib.solve_current(None, n, mat.nnz, *csr(mat), b.ctypes.data, x.ctypes.data) == -1
            sample(0)
        # An already converged initial guess must not inherit the last team.
        assert method(owner, *args, b.ctypes.data, x.ctypes.data) == 0
        sample(0)

    for create in (lib.create, lib.create_chebyshev):
        factor = create(n, *csr(a), threads)
        assert factor
        try:
            solve(lib.solve, factor, a, fixed=True)
            solve(lib.solve_current, factor, a)
            changed = a.copy()
            changed.setdiag(changed.diagonal() + .3)
            solve(lib.solve_current, factor, changed)
            changed.data *= .85
            solve(lib.solve_current, factor, changed)
            if verify:
                check_estimate(lib, factor, a, n)
                b, x = np.zeros(n), np.zeros(n)
                for k in (1, a.indptr[1]):  # both orientations of (0, 1)
                    bad = a.copy()
                    bad.data[-1] = 1.e15
                    bad.data[k] = 0.  # explicit zero, unchanged CSR pattern
                    assert not create(n, *csr(bad), threads)
                    for method, owner in ((lib.solve_current, factor), (lib.solve_diagonal, threads),
                                          (lib.solve_diagonal_short, threads)):
                        assert method(owner, n, bad.nnz, *csr(bad), b.ctypes.data, x.ctypes.data) == -5
                        sample(0)
                for values, key, value, status in (
                        (a.data, 0, np.nan, -5), (a.data, 0, -1., -5),
                        (a.indices, 1, n, -4), (a.indptr, 1, -1, -4)):
                    # Mutate the very same buffers passed to create(). A
                    # private reference must survive rejection and recovery.
                    ptrs = csr(a)
                    old = values[key]
                    values[key] = value
                    try:
                        assert lib.solve_current(factor, n, a.nnz, *ptrs, b.ctypes.data, x.ctypes.data) == status
                        sample(0)
                    finally:
                        values[key] = old
            solve(lib.solve_current, factor, a)
        finally:
            lib.destroy(factor)
    solve(lib.solve_diagonal, threads, a)
    solve(lib.solve_diagonal_short, threads, a, limit=40)
    if verify:
        # Unlike an invalid input, this candidate performs all 40 sweeps. A
        # failed trial must not count as a successful multicore solve.
        stiff = sparse.diags([-1., 2.00001, -1.], [-1, 0, 1], shape=(n, n), format='csr')
        b, x = np.ones(n), np.zeros(n)
        assert lib.solve_diagonal_short(threads, n, stiff.nnz, *csr(stiff), b.ctypes.data, x.ctypes.data) == -2
        assert x.any()
        sample(0)
    return answers


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dll', required=True, type=Path)
    parser.add_argument('--baseline', type=Path)
    args = parser.parse_args()
    candidate = load(args.dll)
    baseline = load(args.baseline) if args.baseline else None
    for team in (1, 2):
        results = run(candidate, team, True)
        if baseline:
            original = run(baseline, team, False)
            assert len(results) == len(original)
            for (it, x), (old_it, old_x) in zip(results, original):
                assert it == old_it
                np.testing.assert_allclose(x, old_x, atol=1.e-13, rtol=1.e-13)
        print(f'Native PCG verified on {team} thread(s), iterations {[it for it, _ in results]}')
