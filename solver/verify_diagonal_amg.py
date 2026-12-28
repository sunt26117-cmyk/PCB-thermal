"""Direct Windows DLL regression for diagonal-PCG. No board solve or MKL DLL calls.

Run desktop/.venv/Scripts/python.exe -B solver/verify_diagonal_amg.py --dll <amg_cpu.dll>.
"""
import argparse
import ctypes
from pathlib import Path

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import splu


def operator(scale):
    # Explicitly symmetric conductance edges and strictly positive transient mass.
    cells = np.arange(24 * 17).reshape(24, 17)
    first = np.r_[cells[:, :-1].ravel(), cells[:-1].ravel()]
    second = np.r_[cells[:, 1:].ravel(), cells[1:].ravel()]
    g = 1.0 + scale * np.sin(.037 * (first + second))
    mass = .3 + .01 * (cells.ravel() % 7)
    rows, cols = np.r_[first, second, first, second], np.r_[first, second, second, first]
    links = sparse.coo_matrix((np.r_[g, g, -g, -g], (rows, cols)),
                              shape=(cells.size, cells.size)).tocsr()
    return (links + sparse.diags(mass, format="csr")).tocsr()


def bind(path):
    lib = ctypes.CDLL(str(path.resolve(strict=True)), winmode=0x1100)
    solve = lib.solve_diagonal
    solve.argtypes = [ctypes.c_int] * 3 + [ctypes.c_void_p] * 5
    solve.restype = ctypes.c_int
    return solve


def solve_checked(solve, threads, a, b, initial):
    n = len(b)
    assert a.shape == (n, n) and a.has_canonical_format
    assert a.indptr.dtype == a.indices.dtype == np.int32 and a.data.dtype == b.dtype == np.float64
    x = initial.copy()
    arrays = (a.indptr, a.indices, a.data, b)
    before = [v.copy() for v in arrays]
    code = solve(threads, n, a.nnz, *(v.ctypes.data for v in (*arrays, x)))
    for v, saved in zip(arrays, before):
        np.testing.assert_array_equal(v, saved)
    assert code >= 0, code
    ref = splu(a.tocsc()).solve(b)
    residual = float(np.linalg.norm(b - a @ x))
    err = float(np.max(np.abs(x - ref)))
    assert residual <= 1e-10 * (1.0 + np.linalg.norm(b)), residual
    assert err <= 1e-8, err
    return code, residual, err, x


def check_valid(solve):
    cold = operator(0.0)
    hot = operator(.6)
    n = cold.shape[0]
    truth = 1.0 + np.sin(np.arange(n) * .1)
    seed = .25 * np.cos(np.arange(n) * .03)
    hot_rhs = hot @ truth
    for threads in (2, 4, 8):
        for label, a, b, x0 in (
            ("cold", cold, cold @ truth, np.zeros(n)),
            ("changed_from_nonzero_seed", hot, hot_rhs, seed),
            ("exact_seed", hot, hot_rhs, truth),
            ("zero_rhs", hot, np.zeros(n), seed),
        ):
            it, residual, err, x = solve_checked(solve, threads, a, b, x0)
            if label in ("exact_seed", "zero_rhs"):
                assert it == 0
                np.testing.assert_array_equal(x, truth if label == "exact_seed" else np.zeros(n))
            else:
                assert 0 < it < 5000
            if label == "changed_from_nonzero_seed":
                assert np.linalg.norm(b - cold @ x) > .01
            print(f"threads={threads} {label} iterations={it} residual_W={residual:.3e} "
                  f"max_delta_SuperLU_K={err:.3e}")


def check_invalid(solve):
    a = sparse.diags(([-1., -1.], [3., 3., 3.], [-1., -1.]), (-1, 0, 1), format="csr")
    rhs = np.ones(3)
    seed = np.array([.1, .2, .3])
    def reject(label, code, matrix=a, rowptr=None, col=None, val=None, b=rhs, initial=seed):
        vectors = (matrix.indptr if rowptr is None else rowptr,
                   matrix.indices if col is None else col,
                   matrix.data if val is None else val, b, initial.copy())
        actual = solve(2, matrix.shape[0], len(matrix.data), *(v.ctypes.data for v in vectors))
        assert actual == code, (label, actual, code)
        np.testing.assert_array_equal(vectors[-1], initial)
        print(f"rejection {label}: {actual}")

    invalid = a.data.copy()
    invalid[1] *= .5
    reject("asymmetry", -5, val=invalid)
    for label, idx, value in (("rowptr_start", 0, 1), ("rowptr_end", -1, a.nnz-1),
                              ("empty_row", 2, a.indptr[1]), ("decreasing_rowptr", 2, a.indptr[1]-1)):
        rowptr = a.indptr.copy()
        rowptr[idx] = value
        reject(label, -4, rowptr=rowptr)
    col = a.indices.copy()
    col[0] = 3
    reject("column_out_of_range", -5, col=col)
    missing = a.copy()
    missing[1, 1] = 0.
    missing.eliminate_zeros()
    reject("missing_diagonal", -5, matrix=missing)
    invalid = a.data.copy()
    invalid[1] = np.nan
    reject("nan_coefficient", -5, val=invalid)
    reject("nan_rhs", -5, b=np.full(3, np.nan))
    reject("nan_seed", -5, initial=np.full(3, np.nan))
    # SPD even at equality, but this standalone path deliberately requires
    # strict diagonal dominance in *every* row before entering CG.
    for label, diag in (("equal_diagonal_dominance", 2.), ("not_diagonally_dominant", 1.9)):
        weak = a.copy()
        weak[1, 1] = diag
        reject(label, -5, matrix=weak)
    solve_checked(solve, 2, a, rhs, seed)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    default_dll = Path(__file__).resolve().parents[1] / "desktop" / "amgcl" / "amg_cpu.dll"
    parser.add_argument("--dll", type=Path, default=default_dll)
    solve = bind(parser.parse_args().dll)
    check_valid(solve)
    check_invalid(solve)
    print("All native diagonal-PCG checks passed.")
