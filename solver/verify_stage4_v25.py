"""Stage 4 acceptance suite (V25): exact dof_ratio, 0.85/0.70 thresholds, memory CG fallback,
Pardiso SPD symbolic reuse, thread scaling (1/4/8), and phase=-1 RSS leak check."""
import gc
import json
import time
from unittest.mock import patch

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import splu

import engine
from adaptive import boundaries, coupled
from pcbthermal import fvm, memory, model
from verify_adaptive import coupled_payload
from verify_submodel import _make_outline_gerber


def report(name, **values):
    print(name, json.dumps(values, ensure_ascii=False, allow_nan=False), flush=True)


def _spd_grid_matrix(nx, ny, nz=1, diag_scale=1.0):
    """Build a genuine symmetric positive-definite 2D/3D finite-difference thermal matrix."""
    n = nx * ny * nz
    idx = np.arange(n, dtype=np.intp).reshape(nz, ny, nx)
    rows, cols, vals = [], [], []
    for a, b in (
        (idx[:, :, :-1].ravel(), idx[:, :, 1:].ravel()),
        (idx[:, :-1, :].ravel(), idx[:, 1:, :].ravel()),
        (idx[:-1, :, :].ravel(), idx[1:, :, :].ravel()) if nz > 1 else (np.empty(0, np.intp), np.empty(0, np.intp)),
    ):
        if a.size:
            g = np.full(a.size, -1.0, dtype=np.float64)
            rows.extend((a, b))
            cols.extend((b, a))
            vals.extend((g, g))
    r = np.concatenate(rows)
    c = np.concatenate(cols)
    v = np.concatenate(vals)
    adj = sp.csr_matrix((v, (r, c)), shape=(n, n))
    deg = -np.asarray(adj.sum(axis=1)).ravel()
    return (sp.diags(deg + diag_scale, format="csr") + adj).tocsr()


def test_dof_ratio_and_thresholds():
    # Rectangular multi-layer with partial copper and edge convection.
    p_rect = model.Problem.new(20.0, 10.0, 4, h_top=12.0, h_bottom=10.0, h_side=5.0)
    p_rect.add_zone(1, rect=(2.0, 2.0, 18.0, 8.0))
    p_rect.add_zone(4, rect=(4.0, 1.0, 16.0, 9.0))
    p_rect.add_heater(1, 1.0, rect=(8.0, 4.0, 12.0, 6.0))
    d_rect = coupled.exact_regular_dof(p_rect, 1.0)
    with patch.object(fvm.Network, "_assemble", side_effect=AssertionError("must not assemble")):
        d_rect_noasm = coupled.exact_regular_dof(p_rect, 1.0)
    assert d_rect == d_rect_noasm
    f_rect = fvm.Network(p_rect, d_rect["nx"], d_rect["ny"])
    assert d_rect["active_dof"] == int((f_rect.C > 0).sum())
    assert d_rect["solved_dof"] == int((~f_rect.drop).sum())
    assert d_rect["dense_dof"] == int(f_rect.K.shape[0])

    # Irregular holed L-shaped board with partial copper and h_side.
    outer_mm = [(0.0, 0.0), (24.0, 0.0), (24.0, 10.0), (14.0, 10.0), (14.0, 16.0), (0.0, 16.0)]
    outline = engine.gerber.read_outline(_make_outline_gerber(outer_mm))
    drill = engine.gerber.read_drill(
        "M48\nMETRIC,TZ\n;TYPE=NON_PLATED\nT1C2.000\n%\nT1\nX6.000Y8.000\nM30\n", "NPTH.drl"
    )
    rings = engine._mesh_rings(outline, [drill], outline.bbox)
    board = model.Board(
        width=24e-3, height=16e-3, layers=4, thickness=1.6e-3,
        copper_thickness=[35e-6] * 4, outline=rings[0], mesh_rings=rings,
        h_top=12.0, h_bottom=10.0, h_side=5.0,
    )
    p_irr = model.Problem(board=board)
    p_irr.add_zone(1, rect=(1.0, 1.0, 10.0, 14.0))
    p_irr.add_heater(1, 0.5, rect=(2.0, 2.0, 5.0, 5.0))
    d_irr = coupled.exact_regular_dof(p_irr, 1.0)
    f_irr = fvm.Network(p_irr, d_irr["nx"], d_irr["ny"])
    assert d_irr["active_dof"] == int((f_irr.C > 0).sum())
    assert d_irr["solved_dof"] == int((~f_irr.drop).sum())
    assert d_irr["dense_dof"] == int(f_irr.K.shape[0])

    # Metal blocks add one node layer per board face, but only the cells under
    # a block are active; the analytical count must match FVM's capacity mask.
    block_checks = []
    for layers in (1, 2, 4):
        pb = model.Problem.new(
            20.0, 10.0, layers, h_top=12.0, h_bottom=10.0, h_side=5.0)
        pb.add_zone(1, rect=(2.0, 2.0, 18.0, 8.0))
        pb.add_heater(1, 1.0, rect=(8.0, 4.0, 12.0, 6.0))
        pb.add_heatsink(
            layer=1, h_extra=20.0, rect=(2.0, 2.0, 8.0, 8.0),
            thickness_mm=5.0, k=204.0, name='block')
        db = coupled.exact_regular_dof(pb, 1.0)
        fb = fvm.Network(pb, db["nx"], db["ny"])
        assert db["active_dof"] == int((fb.C > 0).sum()), (layers, db, int((fb.C > 0).sum()))
        actual_solved = int(fb.K.shape[0]) if fb.drop is None else int((~fb.drop).sum())
        assert db["solved_dof"] == actual_solved
        assert db["dense_dof"] == int(fb.K.shape[0])
        block_checks.append(db["active_dof"])

    # Verify 0.85 threshold triggers fallback on high-coverage payload.
    data_hi, _ = coupled_payload(True, layers=4)
    data_hi.update(packages={}, sources=[["Q", 1, 10, 5, 20, 10, 0.01]])
    r_hi = engine.run(data_hi)
    assert r_hi["electrical"]["thermal_mesh"] == "full_fine"
    assert r_hi["electrical"]["adaptive_mesh"]["reason"] == "dense_refinement"
    assert r_hi["electrical"]["adaptive_mesh"]["dof_ratio"] >= 0.85

    # Verify 0.70 threshold stays quadtree when well below 0.70.
    data_lo, _ = coupled_payload(True, layers=4)
    data_lo["height"] = 20.0
    r_lo = engine.run(data_lo)
    assert r_lo["electrical"]["thermal_mesh"] == "quadtree"
    assert r_lo["electrical"]["adaptive_mesh"]["dof_ratio"] < 0.70
    report("V25_dof", rect_err=0, irregular_err=0, block_err=0,
           block_active_dof=block_checks,
           hi_ratio=r_hi["electrical"]["adaptive_mesh"]["dof_ratio"],
           lo_ratio=r_lo["electrical"]["adaptive_mesh"]["dof_ratio"])


def test_budget_cg_fallback():
    data, _ = coupled_payload(True, layers=4)
    data["height"] = 20.0
    # First measure normal direct vs CG estimates.
    r_ref = engine.run(data)
    meta_ref = r_ref["electrical"]["adaptive_mesh"]
    assert meta_ref["solver"] == "direct"
    est_dir = meta_ref["estimated_direct_bytes"]
    # Pick a budget strictly below the direct factor estimate but above the
    # CG estimate.  The calibrated Pardiso law makes the full-fine reference
    # more expensive than the adaptive direct estimate, so both full-fine and
    # direct guards may refuse while the quadtree CG path still fits.
    tight_avail = int(est_dir * 0.95 / 0.80)
    with patch.object(memory, "available_bytes", return_value=tight_avail):
        r_cg = engine.run(data)
    meta_cg = r_cg["electrical"]["adaptive_mesh"]
    assert meta_cg["solver"] == "cg" and meta_cg["budget_fallback"] == "cg"
    assert any(c["stage"] == "pre_direct_factor" for c in meta_cg["budget_checks"])
    np.testing.assert_allclose(r_cg["electrical"]["peak_C"], r_ref["electrical"]["peak_C"], atol=1e-6)

    # Also test FrozenFactor guard 4 (factor_cache) falls back to CG cleanly.
    A = _spd_grid_matrix(12, 12, 2, diag_scale=0.1)
    rhs = np.linspace(0.1, 1.0, A.shape[0])
    dummy_net = type("Net", (), {"iterative": False, "factor": fvm.lu_factor, "nl": 2})()
    ff = boundaries.FrozenFactor(dummy_net, None)
    with patch.object(memory, "check_desktop_budget", return_value=(False, dict(stage="factor_cache"))):
        x_cg = ff.solve(A, rhs, np.array([1.0]))
    assert ff.budget_fallback == "cg"
    x_ref = splu(A.tocsc()).solve(rhs)
    assert float(np.max(np.abs(x_cg - x_ref))) <= 1e-6
    report("V25_budget", direct_est_MiB=est_dir / 1024**2, tight_avail_MiB=tight_avail / 1024**2,
           cg_fallback=True, cache_cg_fallback=True)


def test_pardiso_reuse_threshold_and_accuracy():
    assert fvm.USE_PARDISO, "Expected pypardiso enabled in desktop venv"
    # Small uncached matrix (< 15000 DOF) must route straight to SuperLU.
    A_small = _spd_grid_matrix(40, 40, 2, diag_scale=0.2)  # 3,200 DOF
    f_small = fvm.lu_factor(A_small)
    assert not isinstance(f_small, fvm._PardisoFactor), "Small uncached matrix should use SuperLU"

    # Large matrix (>= 15000 DOF) must route to _PardisoFactor(mtype=2).
    A1 = _spd_grid_matrix(40, 40, 10, diag_scale=0.2)  # 16,000 DOF
    A2 = _spd_grid_matrix(40, 40, 10, diag_scale=0.5)  # same sparsity, updated values
    rhs = np.linspace(0.2, 2.0, A1.shape[0])

    s0 = fvm.pardiso_stats()
    pf = fvm.lu_factor(A1)
    assert isinstance(pf, fvm._PardisoFactor) and pf._mtype == 2
    x1_p = pf.solve(rhs)
    x1_s = splu(A1.tocsc()).solve(rhs)
    d1 = float(np.max(np.abs(x1_p - x1_s)))
    assert d1 <= 1e-6, d1

    # Same-structure symbolic reuse via lu_factor(..., reuse=pf) -> phase=22 only.
    pf2 = fvm.lu_factor(A2, reuse=pf)
    assert pf2 is pf
    x2_p = pf2.solve(rhs)
    x2_s = splu(A2.tocsc()).solve(rhs)
    d2 = float(np.max(np.abs(x2_p - x2_s)))
    assert d2 <= 1e-6, d2
    pf2.close()
    s1 = fvm.pardiso_stats()
    assert s1["symbolic_reuses"] >= s0["symbolic_reuses"] + 1
    assert s1["releases"] >= s0["releases"] + 1
    r_before = fvm.pardiso_stats()["releases"]
    pf2.close()
    assert fvm.pardiso_stats()["releases"] == r_before, "close must be idempotent"

    # Automatic fallback to SuperLU when Pardiso raises.
    f0 = fvm.pardiso_stats()["fallbacks"]
    with patch.object(fvm._PardisoFactor, "__init__", side_effect=RuntimeError("mock mkl error")):
        fb = fvm.lu_factor(A1)
    assert not isinstance(fb, fvm._PardisoFactor)
    d_fb = float(np.max(np.abs(fb.solve(rhs) - x1_s)))
    assert d_fb <= 1e-6
    assert fvm.pardiso_stats()["fallbacks"] >= f0 + 1

    # A failed same-structure refactorization must release the old factor
    # before the SuperLU fallback builds its replacement.
    pf_reuse = fvm.lu_factor(A1)
    assert isinstance(pf_reuse, fvm._PardisoFactor)
    r0 = fvm.pardiso_stats()
    with patch.object(fvm._PardisoFactor, "refactorize",
                      side_effect=RuntimeError("mock refactor failure")):
        fb_reuse = fvm.lu_factor(A2, reuse=pf_reuse)
    assert pf_reuse._closed, "failed reuse must close the old symbolic factor"
    assert not isinstance(fb_reuse, fvm._PardisoFactor)
    assert fvm.pardiso_stats()["releases"] >= r0["releases"] + 1
    assert fvm.pardiso_stats()["fallbacks"] >= r0["fallbacks"] + 1
    d_reuse_fb = float(np.max(np.abs(fb_reuse.solve(rhs) - x2_s)))
    assert d_reuse_fb <= 1e-6, d_reuse_fb

    # A rejected numerical factor (bad probe residual) is also closed before
    # falling back, and close/release counts remain balanced.
    r0 = fvm.pardiso_stats()
    with patch.object(fvm._PardisoFactor, "solve",
                      return_value=np.zeros(A1.shape[0])):
        fb_bad = fvm.lu_factor(A1)
    assert not isinstance(fb_bad, fvm._PardisoFactor)
    assert fvm.pardiso_stats()["releases"] >= r0["releases"] + 1
    assert fvm.pardiso_stats()["fallbacks"] >= r0["fallbacks"] + 1
    d_bad_fb = float(np.max(np.abs(fb_bad.solve(rhs) - x1_s)))
    assert d_bad_fb <= 1e-6, d_bad_fb
    report("V25_pardiso", small_superlu=True, dof=A1.shape[0],
           delta1_K=d1, delta2_K=d2, symbolic_reuses=s1["symbolic_reuses"] - s0["symbolic_reuses"],
           fallback_ok=True, reuse_failure_release=True, rejected_factor_release=True)


def test_threads_and_rss_leak():
    A = _spd_grid_matrix(50, 50, 6, diag_scale=0.2)  # 15,000 DOF
    rhs = np.linspace(0.5, 3.0, A.shape[0])
    x_ref = splu(A.tocsc()).solve(rhs)
    timings = {}
    for t in (1, 4, 8):
        with fvm.mkl_threads(t):
            assert fvm.current_mkl_threads() == t, (t, fvm.current_mkl_threads())
            t0 = time.perf_counter()
            pf = fvm.lu_factor(A)
            assert isinstance(pf, fvm._PardisoFactor)
            x = pf.solve(rhs)
            ms = (time.perf_counter() - t0) * 1000.0
            pf.close()
        err = float(np.max(np.abs(x - x_ref)))
        assert err <= 1e-6, (t, err)
        timings[str(t)] = dict(ms=round(ms, 2), max_delta_K=err)

    # 25 consecutive create/solve/close cycles to check phase=-1 release has no RSS leak.
    A_leak = _spd_grid_matrix(50, 50, 6, diag_scale=0.2)  # 15,000 DOF, public path
    rhs_leak = np.linspace(0.1, 1.0, A_leak.shape[0])
    rel0 = fvm.pardiso_stats()["releases"]
    rss_warm = None
    for i in range(25):
        pf = fvm.lu_factor(A_leak)
        assert isinstance(pf, fvm._PardisoFactor)
        _ = pf.solve(rhs_leak)
        pf.close()
        if i == 4:
            gc.collect()
            rss_warm = memory.process_rss_bytes() / 1024**2
    gc.collect()
    rss_end = memory.process_rss_bytes() / 1024**2
    rel_delta = fvm.pardiso_stats()["releases"] - rel0
    rss_delta = rss_end - rss_warm
    assert rel_delta == 25, rel_delta
    assert rss_delta < 64.0, rss_delta
    peak_rss = memory.peak_rss_bytes()
    current_rss = memory.process_rss_bytes()
    assert peak_rss is not None and peak_rss >= current_rss * 0.95, (peak_rss, current_rss)
    report("V25_threads_leak", threads=timings, cycles=25, releases=rel_delta,
           rss_warm_MiB=round(rss_warm, 2), rss_end_MiB=round(rss_end, 2),
           rss_delta_MiB=round(rss_delta, 2), peak_rss_MiB=round(peak_rss / 1024**2, 2))


if __name__ == "__main__":
    test_dof_ratio_and_thresholds()
    test_budget_cg_fallback()
    test_pardiso_reuse_threshold_and_accuracy()
    test_threads_and_rss_leak()
    print("PASS V25")
