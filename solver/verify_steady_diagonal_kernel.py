"""Small Windows DLL checks for the steady, grounded diagonal-PCG kernel.

Run desktop/.venv/Scripts/python.exe -B solver/verify_steady_diagonal_kernel.py --dll <amg_cpu.dll>.
"""
import argparse
import ctypes
from pathlib import Path

import numpy as np
from scipy import sparse

from verify_diagonal_amg import solve_checked


def bind(path):
    lib = ctypes.CDLL(str(path.resolve(strict=True)), winmode=0x1100)
    for solve in (lib.solve_diagonal_steady, lib.solve_diagonal, lib.solve_diagonal_short):
        solve.argtypes = [ctypes.c_int] * 3 + [ctypes.c_void_p] * 5
        solve.restype = ctypes.c_int
    lib.last_kernel_threads.argtypes = []
    lib.last_kernel_threads.restype = ctypes.c_int
    return lib


def reject(lib, label, a, *, solve=None, threads=2, rhs=None, seed=None):
    # Zero RHS and zero seed would allow an unchecked CG to return immediately.
    n = a.shape[0]
    b = np.zeros(n) if rhs is None else rhs
    x = np.zeros(n) if seed is None else seed
    arrays = (a.indptr, a.indices, a.data, b, x)
    before = [v.copy() for v in arrays]
    assert a.indptr.dtype == a.indices.dtype == np.int32
    assert a.data.dtype == b.dtype == x.dtype == np.float64
    if solve is None:
        solve = lib.solve_diagonal_steady
    code = solve(threads, n, len(a.data), *(v.ctypes.data for v in arrays))
    assert code < 0, (label, code)
    assert lib.last_kernel_threads() == 0, label
    for v, saved in zip(arrays, before):
        np.testing.assert_array_equal(v, saved, err_msg=label)
    print(f"rejection {label}: {code}")


def check_valid(lib):
    weak = sparse.csr_matrix([[2., -1., 0.], [-1., 2., -1.], [0., -1., 1.]])
    # Two dense PCB-to-enclosure rows, with the only ground on the outer wall.
    shell = np.zeros((15, 15))
    shell[-3, :-3] = shell[:-3, -3] = -.25
    shell[-2, :-3] = shell[:-3, -2] = -.0625
    shell[-3, -2] = shell[-2, -3] = -.5
    shell[-2, -1] = shell[-1, -2] = -2.
    np.fill_diagonal(shell, -shell.sum(axis=1))
    shell[-1, -1] += 1.
    # The first diagonal is one rounding step below the FP64 sum .1 + .2.
    rounded = sparse.csr_matrix([[.3, -.1, -.2], [-.1, .1, 0.], [-.2, 0., 1.2]])
    # An extra board-to-wall contact can be smaller than one diagonal
    # ulp. It must not hide the strong path through the internal air.
    w = 2.0**-54
    shortcut = sparse.csr_matrix([[2., -w, -1.], [-w, 1., -1.], [-1., -1., 2.]])
    contact = sparse.csr_matrix([[1., -1., -w, 0.], [-1., 2., -1., 0.],
                                 [-w, -1., 2., -1.], [0., 0., -1., 2.]])
    for label, a in (
        ("strict", weak + sparse.eye(3, format="csr")),
        ("weak", weak),
        ("two_grounds", sparse.block_diag((weak, weak), format="csr")),
        ("enclosure", sparse.csr_matrix(shell)),
        ("roundoff", rounded),
        ("weak_shortcut", shortcut),
        ("weak_shell_contact", contact),
    ):
        n = a.shape[0]
        b, seed = np.linspace(.2, 1., n), np.linspace(.1, .3, n)
        it, residual, err, _ = solve_checked(lib.solve_diagonal_steady, 2, a, b, seed)
        assert 0 < it < 5000 and 0 < lib.last_kernel_threads() <= 2, label
        print(f"{label} iterations={it} residual_W={residual:.3e} max_delta_SuperLU_K={err:.3e}")
    exact = np.arange(3, dtype=np.float64)
    it, _, _, _ = solve_checked(lib.solve_diagonal_steady, 2, weak, weak @ exact, exact)
    assert it == 0 and lib.last_kernel_threads() == 0
    for solve in (lib.solve_diagonal, lib.solve_diagonal_short):
        reject(lib, solve.__name__ + "_still_strict", weak, solve=solve)


def check_grounding(lib):
    reject(lib, "floating", sparse.csr_matrix([[1., -1.], [-1., 1.]]))
    # Stored zeros between the grounded and floating components are not edges.
    island = np.array([[2., -1., 0., 0.], [-1., 1., 0., 0.],
                       [0., 0., 1., -1.], [0., 0., -1., 1.]])
    reject(lib, "floating_component", sparse.csr_matrix(island))
    full = sparse.csr_matrix((island.ravel(), np.tile(np.arange(4), 4), np.arange(0, 17, 4)),
                             shape=island.shape)
    reject(lib, "floating_component_with_stored_zeros", full)

    # All coefficients are exact binary fractions. Both graphs have a strong
    # anchor, positive total row sum and a deficit smaller than 64 eps locally.
    w = 2.0**-50
    singular = sparse.csr_matrix([[1., -1., 0.], [-1., 1. + w/2, -w], [0., -w, 2*w]])
    np.testing.assert_array_equal(singular @ [1., 1., .5], np.zeros(3))
    reject(lib, "singular_bridge", singular)
    w = 2.0**-54
    indefinite = sparse.csr_matrix([[1. - 2.0**-50, -1., 0.], [-1., 1., -w], [0., -w, 1.]])
    v = np.array([1., 1., 0.])
    assert v @ (indefinite @ v) < 0
    reject(lib, "indefinite_bridge", indefinite)


def check_invalid(lib):
    a = sparse.csr_matrix([[2., -1.], [-1., 2.]])
    reject(lib, "thread_count", a, threads=0)
    reject(lib, "nan_rhs", a, rhs=np.array([np.nan, 1.]))
    reject(lib, "infinite_seed", a, seed=np.array([0., np.inf]))
    for label, i, value in (("nan_conductance", 1, np.nan), ("zero_diagonal", 0, 0.),
                            ("one_ulp_asymmetry", 1, np.nextafter(-1., 0.))):
        bad = a.copy()
        bad.data[i] = value
        reject(lib, label, bad)
    reject(lib, "positive_off_diagonal", sparse.csr_matrix([[2., 1.], [1., 2.]]))
    reject(lib, "non_roundoff_deficit", sparse.csr_matrix([[.99, -1.], [-1., 2.]]))
    reject(lib, "inverse_overflow", sparse.csr_matrix([[np.nextafter(0., 1.)]]))
    reject(lib, "missing_mirror", sparse.csr_matrix([[2., -1.], [0., 2.]]))
    reject(lib, "missing_diagonal", sparse.csr_matrix([[0., -1.], [-1., 2.]]))
    for label, field, i, value in (("empty_row", "indptr", 1, 0),
                                   ("bad_end", "indptr", 2, 3),
                                   ("bad_column", "indices", 1, 2),
                                   ("duplicate_column", "indices", 1, 0)):
        bad = a.copy()
        getattr(bad, field)[i] = value
        reject(lib, label, bad)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    default_dll = Path(__file__).resolve().parents[1] / "desktop" / "amgcl" / "amg_cpu.dll"
    parser.add_argument("--dll", type=Path, default=default_dll)
    lib = bind(parser.parse_args().dll)
    check_valid(lib)
    check_grounding(lib)
    check_invalid(lib)
    print("All native steady diagonal-PCG checks passed.")
