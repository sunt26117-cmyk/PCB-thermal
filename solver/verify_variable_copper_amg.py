"""Verify variable-conductivity AMGCL against SuperLU without running a PCB.

Build desktop/amgcl/amg_cpu.dll, or pass --dll <build output>. With
--legacy-dll this also exercises the fallback against an actual older release.
"""
import argparse
import ctypes
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Event
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import splu

import engine
from adaptive import native_amg
from adaptive.boundaries import FrozenFactor


def thermal_operator(contrast, dt):
    """A grounded conductance graph plus C/dt. All edges and capacities are positive."""
    nodes = np.arange(40 * 40).reshape(40, 40)
    left = np.r_[nodes[:, :-1].ravel(), nodes[:-1].ravel()]
    right = np.r_[nodes[:, 1:].ravel(), nodes[1:].ravel()]
    conductance = (1.2 + .2*np.sin(.11*left)) * (1 + contrast*.58*np.sin(.023*(left + right)))
    capacitance = .03 + np.arange(nodes.size) % 3 * .01
    assert conductance.min() > 0 and dt > 0
    values = np.r_[conductance, conductance, -conductance, -conductance]
    rows = np.r_[left, right, left, right]
    cols = np.r_[left, right, right, left]
    matrix = sparse.coo_matrix((values, (rows, cols)), shape=(nodes.size, nodes.size)).tocsr()
    return (matrix + sparse.diags(capacitance/dt, format="csr")).tocsr()


def verified_solve(factor, matrix, truth, initial=None):
    rhs = matrix @ truth
    x, it, residual = factor.solve(matrix, rhs, initial)
    direct = splu(matrix.tocsc()).solve(rhs)
    error = float(np.max(np.abs(x-direct)))
    true_residual = np.linalg.norm(rhs-matrix@x)
    assert 0 <= it < 5000 and 0 <= true_residual <= 1e-10*(1+np.linalg.norm(rhs))
    np.testing.assert_allclose(residual, true_residual, atol=1e-14, rtol=1e-8)
    assert error < 1e-8, error
    return x, it, error


def rejects(factor, matrix, truth):
    try:
        factor.solve(matrix, truth, None)
    except (RuntimeError, ValueError):
        return
    raise AssertionError("invalid operator accepted")


def check_operators(lib):
    with patch.object(native_amg, "_load_library", return_value=lib):
        for threads in (1, 2):
            for polynomial in (False, True):
                cold = thermal_operator(0., 1.)
                truth = 25. + np.sin(.016*np.arange(cold.shape[0]))
                stats = dict(threads=threads, setups=0, variable_copper=True, chebyshev=polynomial)
                factor = native_amg.FixedAMG(cold, stats)
                try:
                    stage = thermal_operator(1., 1.)
                    later = thermal_operator(-.8, .75).tocsc()
                    worst = 0.
                    warm = None
                    for matrix in (cold, stage, later):
                        warm, _, error = verified_solve(factor, matrix, truth, warm)
                        worst = max(worst, error)
                        if matrix is not cold:
                            assert np.linalg.norm(matrix@truth - cold@warm) > .01

                    # Same Python object, changed coefficients. Detect a wrapper
                    # that accidentally solves or validates against the cold copy.
                    cold.data *= 1.04
                    verified_solve(factor, cold, truth)
                    changed = stage.copy()
                    changed[0, 1] = changed[1, 0] = 0.
                    changed.eliminate_zeros()
                    rejects(factor, changed, truth)
                    for invalid in (np.nan, .5):
                        bad = stage.copy()
                        bad.data[1] *= invalid
                        rejects(factor, bad, truth)
                    verified_solve(factor, stage, truth)
                    assert stats["setups"] == 1
                    if polynomial:
                        assert stats.get("chebyshev_setups") == 1, stats
                    print(f"threads={threads} chebyshev={polynomial} setups=1 "
                          f"max_3_stage_delta_K={worst:.3e} reuse/rejection/recovery PASS")
                finally:
                    factor.close()

        fixed = native_amg.FixedAMG(cold, dict(threads=1, setups=0))
        try:
            verified_solve(fixed, cold, truth)
            rejects(fixed, cold.copy(), truth)
            verified_solve(fixed, cold, truth)
        finally:
            fixed.close()
        print("Fixed operator compatibility and identity guard PASS")


def check_lifecycle(lib):
    matrix = thermal_operator(0., 1.)
    truth = np.ones(matrix.shape[0])
    rhs = matrix @ truth
    with patch.object(native_amg, "_load_library", return_value=lib):
        factor = native_amg.FixedAMG(matrix, dict(threads=1, setups=0, variable_copper=True))
    try:
        with patch.object(lib, "solve_current", return_value=-8):
            try:
                factor.solve(matrix, rhs, None)
            except MemoryError:
                pass
            else:
                raise AssertionError("native allocation failure did not reach the memory fallback")
        verified_solve(factor, matrix, truth)

        # Hold the call at the ABI boundary. No invalid native handle is ever
        # invoked even if a regression lets the concurrent close complete early.
        inside, close_started, close_done, release = (Event() for _ in range(4))

        def pause_at_abi(_handle, n, _nnz, _ptr, _col, _val, _rhs, x_ptr):
            inside.set()
            assert release.wait(5)
            np.ctypeslib.as_array((ctypes.c_double * n).from_address(x_ptr))[:] = truth
            return 0

        def close_factor():
            close_started.set()
            factor.close()
            close_done.set()

        with patch.object(lib, "solve_current", side_effect=pause_at_abi), ThreadPoolExecutor(2) as workers:
            pending = workers.submit(factor.solve, matrix, rhs, None)
            try:
                assert inside.wait(5)
                closing = workers.submit(close_factor)
                assert close_started.wait(5)
                assert not close_done.wait(.05), "destroy overlapped an in-flight solve"
            finally:
                release.set()
            x, _, _ = pending.result(timeout=5)
            closing.result(timeout=5)
            np.testing.assert_array_equal(x, truth)
        rejects(factor, matrix, truth)
        print("Injected native allocation failure, recovery, close/solve serialization and closed handle PASS")
    finally:
        factor.close()


def check_old_dll(old):
    assert not hasattr(old, "solve_current"), "legacy DLL already provides the current-operator API"
    # FrozenFactor requires >=100000 rows for AMGCL admission. A diagonal
    # operator at this minimum has only 100000 nonzeros and solves in one CG step.
    n = 100_000
    A = sparse.diags(np.linspace(1., 2., n), format="csr")
    rhs = np.ones(n)
    factor = FrozenFactor(SimpleNamespace(iterative=True), 0)
    stats = dict(threads=1, setups=0, variable_copper=True, calls=0)
    factor.native_stats = stats
    try:
        with patch.object(native_amg, "_load_library", return_value=old):
            x = factor.solve(A, rhs, np.zeros(1))
            assert stats["calls"] == stats["setups"] == 0 and "fallback" in stats, stats
            assert "current operator" in stats["fallback"], stats
            np.testing.assert_allclose(x, 1/A.diagonal(), rtol=1e-10)
        print(f"Legacy DLL fell back to CPU, true residual={np.linalg.norm(A@x-rhs):.3e} PASS")
    finally:
        factor.close()


def check_admission():
    electrical = dict(action="coupled", thermal_mode="smart", transient_backend="cpu",
                      fast_pulse_cpu=True, variable_copper_amg=True)
    net = SimpleNamespace(iterative=True, mesh=object(), boundary=SimpleNamespace(variable=False, law=SimpleNamespace(local=False)))
    context = dict(net=net, joule=object())

    def route(**changes):
        data = dict(runMode="pulse", electrical=dict(electrical, **changes), environment=dict(mode="bare"))
        with patch.object(engine, "_solve_prepared") as dispatch:
            engine.solve_prepared(data, context)
            return dispatch.call_args.args[-1]

    assert route()["variable_copper"] is True
    for cfg in (dict(variable_copper_amg=False), dict(fast_pulse_cpu=False),
                dict(auto_time_step=True), dict(thermal_mode="region"), dict(transient_backend="auto")):
        assert route(**cfg) is None, cfg
    net.boundary.law.local = True
    assert route() is None
    net.boundary.law = None
    assert not route(variable_copper_amg=False).get("variable_copper")
    print("Opt-in, global copper law, fixed-step CPU and fixed-matrix admission PASS")


def load(path):
    return native_amg._bind(ctypes.CDLL(str(path.resolve(strict=True)), winmode=0x1100))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dll", type=Path, default=Path(__file__).resolve().parents[1]/"desktop/amgcl/amg_cpu.dll")
    parser.add_argument("--legacy-dll", type=Path)
    args = parser.parse_args()
    lib = load(args.dll)
    old = (load(args.legacy_dll) if args.legacy_dll else
           SimpleNamespace(create=lib.create, solve=lib.solve, destroy=lib.destroy))
    check_operators(lib)
    check_lifecycle(lib)
    check_old_dll(old)
    check_admission()
    print("All variable-copper AMGCL checks passed")
