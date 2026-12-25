"""Automated numerical verification & regression suite for Adaptive Thermal Submodeling (Phase 2A).

Covers:
  - Test 0A: 1D Steady Fin analytical unit test (Q_cut sign, face position, energy balance, profile)
  - Test 0B: 1D Transient Cosine eigenmode analytical unit test (non-zero theta_I(0), CN block elimination, Q_cut(t))
  - Case 1:  100x80 mm 4L BLDC power board (margin sweep 10/15/20/25 mm, steady + 2s pulse, >=2 cut edges)
  - Case 2:  100x80 mm 2L real RS-274X Gerber with narrow 1.5 mm copper necks, split pads & PTH vias
             (proves coarse error > 5% and raw Gerber window re-rasterization cuts error dramatically)
  - Case 3:  Sealed metal ECU enclosure + cross-boundary dynamic heatsink + 2-stage Cauer MOS Tj
             (verifies Air/Shell_in/cross-HS elimination with zero capacitance double-counting)
  - Case 4:  2s transient nonlinear electro-thermal coupling (MOS P(T) + k_Cu(T) + radiation + auto nat conv)
             (verifies full P_local_k(t) bidirectional waveform feedback + identical physics_nonlinear linearization)
  - Case 5:  Non-rectangular concave notched 100x80 mm Gerber board + edge-adjacent MOS + boundary vias
             (verifies per-cell real edge masking, zero h_side on cut edges, cut_edges_count == 2)
"""
import gc
import math
import time
import numpy as np

import engine
import submodel


def _base_payload(
    width=100.0,
    height=80.0,
    cu=(70, 35, 35, 70),
    thick=1.6,
    cell=2.0,
    h_top=12.0,
    h_bottom=10.0,
    h_side=8.0,
    ambient=25.0,
    run_mode='pulse',
    heat=2.0,
    cool=0.0,
    steps=8,
):
    return dict(
        width=float(width),
        height=float(height),
        cu=list(cu),
        thick=float(thick),
        cell=float(cell),
        top=float(h_top),
        bottom=float(h_bottom),
        side=float(h_side),
        ambient=float(ambient),
        plate=25.0,
        kz=0.3,
        kxy=0.35,
        rho=1850.0,
        cp=1100.0,
        kcu=398.0,
        gaps=[],
        vias=[],
        sources=[],
        probes=[],
        pads=[],
        heatsinkBlocks=[],
        packages={},
        environment=dict(mode='bare'),
        nonlinear=dict(enabled=False),
        files=[],
        edge=None,
        drill=None,
        mode='load',
        runMode=run_mode,
        heat=float(heat),
        cool=float(cool),
        steps=int(steps),
        copperOnly=False,
    )


def _solve_reference_full(d_base, cell_mm):
    """Run full-board reference via production engine.run() and return clean metrics + timing."""
    d_ref = dict(d_base)
    d_ref['cell'] = float(cell_mm)
    t0 = time.perf_counter()
    res = engine.run(d_ref)
    ms = (time.perf_counter() - t0) * 1000.0
    p_names = [p[0] for p in d_ref.get('probes') or []]
    steady_row = res['steady'][0] if res.get('steady') else []
    steady_probes = {nm: float(steady_row[i]) for i, nm in enumerate(p_names)}
    if res.get('z') and len(res['z']) > 0:
        end_row = res['z'][-1][0]
        end_probes = {nm: float(end_row[i]) for i, nm in enumerate(p_names)}
    else:
        end_probes = dict(steady_probes)

    aux_names = res.get('aux_names') or []
    aux_st_row = res['aux_steady'][0] if res.get('aux_steady') else []
    steady_aux = {nm: float(aux_st_row[i]) for i, nm in enumerate(aux_names)}
    if res.get('aux') and len(res['aux']) > 0 and len(aux_names) > 0:
        aux_end_row = res['aux'][-1][0]
        end_aux = {nm: float(aux_end_row[i]) for i, nm in enumerate(aux_names)}
    else:
        end_aux = dict(steady_aux)

    max_steady_rise = max(steady_probes.values() or [0.0])
    max_end_rise = max(end_probes.values() or [0.0])
    fmeta = res.get('fields_meta')
    if fmeta and engine.LAST_FIELD_BYTES is not None:
        arr = np.frombuffer(engine.LAST_FIELD_BYTES, dtype=np.float32).reshape(
            fmeta['moments'], fmeta['cases'], fmeta['layers'], fmeta['ny'], fmeta['nx']
        )
        max_steady_rise = float(arr[0, 0].max())
        max_end_rise = float(arr[-1, 0].max())
        engine.LAST_FIELD_BYTES = None

    nl_log = res.get('nonlinear_log') or {}
    fp_list = nl_log.get('final_powers_W') or []
    tp_list = nl_log.get('transient_end_powers_W') or []
    src_names = [s[0] for s in d_ref.get('sources') or []]
    final_powers = {src_names[i]: float(fp_list[i]) for i in range(min(len(src_names), len(fp_list)))}
    transient_end_powers = {src_names[i]: float(tp_list[i]) for i in range(min(len(src_names), len(tp_list)))}
    return dict(
        elapsed_ms=round(ms, 2),
        nx=res['nx'],
        ny=res['ny'],
        cells=len(d_ref['cu']) * res['nx'] * res['ny'],
        steady_probes_rise=steady_probes,
        end_probes_rise=end_probes,
        steady_aux_rise=steady_aux,
        end_aux_rise=end_aux,
        max_steady_rise=max_steady_rise,
        max_end_rise=max_end_rise,
        final_powers=final_powers,
        transient_end_powers=transient_end_powers,
    )


def _max_rel_err_pct(pred_map, ref_map, keys=None):
    """Max relative error (%) across selected keys using ref rise as denominator."""
    ks = list(keys) if keys is not None else [k for k in pred_map if k in ref_map]
    if not ks:
        return 0.0, 0.0
    max_pct = 0.0
    max_abs = 0.0
    for k in ks:
        rv = float(ref_map[k])
        pv = float(pred_map[k])
        err = abs(pv - rv)
        pct = 100.0 * err / max(abs(rv), 1e-6)
        max_abs = max(max_abs, err)
        max_pct = max(max_pct, pct)
    return round(max_pct, 3), round(max_abs, 4)


# ---------------------------------------------------------------------------
# Test 0A: 1D Steady Fin Analytical Unit Test
# ---------------------------------------------------------------------------
def test_0a_1d_steady_analytical():
    L_mm, W_mm = 100.0, 20.0
    a_mm = 4.0
    P_W = 2.0
    d = _base_payload(
        width=L_mm,
        height=W_mm,
        cu=(70, 70),
        thick=1.6,
        cell=2.0,
        h_top=25.0,
        h_bottom=25.0,
        h_side=0.0,
        run_mode='steady',
    )
    d['sources'] = [['H_left', 1, 0.5 * a_mm, 0.5 * W_mm, a_mm, W_mm, P_W]]
    # Also split power equally onto layer 2 so strictly 1D across thickness (zero z-gradient)
    d['sources'] = [
        ['H_top', 1, 0.5 * a_mm, 0.5 * W_mm, a_mm, W_mm, 0.5 * P_W],
        ['H_bot', 2, 0.5 * a_mm, 0.5 * W_mm, a_mm, W_mm, 0.5 * P_W],
    ]
    d['probes'] = [
        ['P_2', 1, 2.0, 10.0, 1.0, W_mm],
        ['P_10', 1, 10.0, 10.0, 1.0, W_mm],
        ['P_20', 1, 20.0, 10.0, 1.0, W_mm],
    ]

    res = submodel.run_submodel(d, margin_mm=20.0, fine_cell_mm=0.5, bidirectional_power=False)
    win = res['window']
    net_f = res['_sub_ctx']['net']
    # Exact 1D fin parameters from FVM sheet conductance S_tot and H_tot
    S_tot = float(net_f.S[:, 0, 0].sum())  # W/K (sheet conductance summed over layers)
    H_tot = 25.0 + 25.0  # W/(m^2 K)
    m = math.sqrt(H_tot / S_tot)
    L_m, W_m, a_m = L_mm * 1e-3, W_mm * 1e-3, a_mm * 1e-3
    q_pp = P_W / (a_m * W_m)
    theta_p = q_pp / H_tot

    # Solve 1D piecewise fin ODE:
    #   [0, a]: theta1(x) = A * cosh(m*x) + theta_p   (theta1'(0) = 0)
    #   [a, L]: theta2(x) = B * cosh(m*(L - x))       (theta2'(L) = 0)
    # Continuity at x = a:
    #   A cosh(m a) + theta_p = B cosh(m(L-a))
    #   A sinh(m a) = -B sinh(m(L-a))
    # => B = theta_p * sinh(m a) / sinh(m L),  A = -theta_p * sinh(m(L-a)) / sinh(m L)
    B_c = theta_p * math.sinh(m * a_m) / math.sinh(m * L_m)
    A_c = -theta_p * math.sinh(m * (L_m - a_m)) / math.sinh(m * L_m)

    def theta_exact(x_m):
        if x_m <= a_m:
            return A_c * math.cosh(m * x_m) + theta_p
        return B_c * math.cosh(m * (L_m - x_m))

    x_cut_m = win['x_I_max'] * 1e-3
    # Exact conductive flux leaving I across x = x_cut (positive to the right!)
    q_cut_exact = S_tot * W_m * m * B_c * math.sinh(m * (L_m - x_cut_m))

    # Compare interior 1D profile across all fine x inside I
    nx_f, ny_f, nl_f = net_f.nx, net_f.ny, net_f.nl
    j1 = nx_f - win['pad_r']
    T_f = res['_local_res']['steady_full'][: nl_f * ny_f * nx_f].reshape(nl_f, ny_f, nx_f)
    xs_m = (win['sub_x0'] + (np.arange(j1) + 0.5) * win['dx_f']) * 1e-3
    prof_num = T_f[0, ny_f // 2, :j1]
    prof_ref = np.array([theta_exact(float(xm)) for xm in xs_m])
    prof_err_pct = float(100.0 * np.max(np.abs(prof_num - prof_ref)) / np.max(prof_ref))

    q_loc = res['q_cut_steady']['local_total_W']
    q_err_pct = float(100.0 * abs(q_loc - q_cut_exact) / abs(q_cut_exact))
    bal_W = float(res['steady_energy_balance_W'])

    passed = (
        win['cut_edges'] == dict(left=False, right=True, bottom=False, top=False)
        and q_loc > 0.0
        and q_err_pct < 1.5
        and prof_err_pct < 1.5
        and bal_W < 1e-10
    )
    return dict(
        name='Test 0A: 1D Steady Fin Analytical',
        passed=bool(passed),
        cut_edges=win['cut_edges'],
        x_cut_mm=round(win['x_I_max'], 2),
        theta_peak_exact_K=round(float(prof_ref[0]), 4),
        theta_peak_sub_K=round(float(prof_num[0]), 4),
        profile_max_err_pct=round(prof_err_pct, 3),
        q_cut_exact_W=round(q_cut_exact, 5),
        q_cut_local_W=round(q_loc, 5),
        q_cut_global_W=round(res['q_cut_steady']['global_total_W'], 5),
        q_cut_err_pct=round(q_err_pct, 3),
        energy_balance_W=bal_W,
        elapsed_ms=res['perf']['elapsed_ms'],
    )


# ---------------------------------------------------------------------------
# Test 0B: 1D Transient Cosine Eigenmode Analytical Unit Test (Non-zero IC!)
# ---------------------------------------------------------------------------
def test_0b_1d_transient_analytical():
    L_mm, W_mm = 100.0, 20.0
    T0_K = 50.0
    t_end = 2.0
    h_tiny = 1e-4
    d = _base_payload(
        width=L_mm,
        height=W_mm,
        cu=(70, 70),
        thick=1.6,
        cell=2.0,
        h_top=h_tiny,
        h_bottom=h_tiny,
        h_side=0.0,
        run_mode='pulse',
        heat=t_end,
        cool=0.0,
        steps=10,
    )
    # Zero-power anchor on left edge so submodel cuts cleanly on right edge x_cut ~ 26 mm
    d['sources'] = [['Anchor', 1, 2.0, 10.0, 2.0, 4.0, 0.0]]
    d['probes'] = [['P_left', 1, 5.0, 10.0, 2.0, W_mm], ['P_mid', 1, 16.0, 10.0, 2.0, W_mm]]

    # Build initial global field theta_0(x) = T0 * cos(pi * x / L) on coarse grid
    g_ctx = submodel._prepare_global_network(d)
    net_g = g_ctx['net']
    dx_g_m = net_g.dx
    xs_g = (np.arange(net_g.nx) + 0.5) * dx_g_m
    L_m, W_m = L_mm * 1e-3, W_mm * 1e-3
    cos_x = T0_K * np.cos(math.pi * xs_g / L_m)
    theta0_3d = np.broadcast_to(cos_x[None, None, :], (net_g.nl, net_g.ny, net_g.nx)).copy()

    res = submodel.run_submodel(
        d,
        margin_mm=24.0,
        fine_cell_mm=0.5,
        bidirectional_power=False,
        theta_init_global=theta0_3d.ravel(),
    )
    win = res['window']
    net_f = res['_sub_ctx']['net']
    # Exact 1D sheet properties from net_f
    S_tot = float(net_f.S[:, 0, 0].sum())
    C_per_area = float(net_f.C[:, 0, 0].sum()) / (net_f.dx * net_f.dy)
    H_tot = 2.0 * h_tiny
    k_wave = math.pi / L_m
    gamma = (S_tot * k_wave * k_wave + H_tot) / C_per_area
    decay = math.exp(-gamma * t_end)

    nx_f, ny_f, nl_f = net_f.nx, net_f.ny, net_f.nl
    j1 = nx_f - win['pad_r']
    T_end = res['_local_res']['end_full'][: nl_f * ny_f * nx_f].reshape(nl_f, ny_f, nx_f)
    xs_f_m = (win['sub_x0'] + (np.arange(j1) + 0.5) * win['dx_f']) * 1e-3
    prof_num = T_end[0, ny_f // 2, :j1]
    prof_ref = T0_K * np.cos(k_wave * xs_f_m) * decay
    prof_err_pct = float(100.0 * np.max(np.abs(prof_num - prof_ref)) / T0_K)

    # Check non-zero initial condition was actually loaded at t=0!
    p0_num = float(res['_local_res']['probes_t'][0][0])
    p0_ref = T0_K * math.cos(k_wave * 5e-3)
    ic_err_pct = float(100.0 * abs(p0_num - p0_ref) / T0_K)

    x_cut_m = win['x_I_max'] * 1e-3
    q_cut_exact = S_tot * W_m * T0_K * k_wave * math.sin(k_wave * x_cut_m) * decay
    q_loc = res['q_cut_end']['local_total_W']
    q_err_pct = float(100.0 * abs(q_loc - q_cut_exact) / abs(q_cut_exact))
    bal_W = float(res['max_transient_balance_W'])

    passed = (
        win['cut_edges'] == dict(left=False, right=True, bottom=False, top=False)
        and ic_err_pct < 0.5
        and prof_err_pct < 1.0
        and q_loc > 0.0
        and q_err_pct < 2.0
        and bal_W < 1e-10
    )
    return dict(
        name='Test 0B: 1D Transient Cosine Eigenmode (Non-Zero IC)',
        passed=bool(passed),
        cut_edges=win['cut_edges'],
        x_cut_mm=round(win['x_I_max'], 2),
        ic_probe_exact_K=round(p0_ref, 3),
        ic_probe_sub_K=round(p0_num, 3),
        ic_err_pct=round(ic_err_pct, 3),
        profile_end_err_pct=round(prof_err_pct, 3),
        q_cut_exact_W=round(q_cut_exact, 5),
        q_cut_local_W=round(q_loc, 5),
        q_cut_global_W=round(res['q_cut_end']['global_total_W'], 5),
        q_cut_err_pct=round(q_err_pct, 3),
        max_cn_balance_W=bal_W,
        elapsed_ms=res['perf']['elapsed_ms'],
    )


# ---------------------------------------------------------------------------
# Case 1: 100x80 mm 4L BLDC Power Board — Margin Sweep (10/15/20/25 mm)
# ---------------------------------------------------------------------------
def case_1_baseline_margin_sweep():
    d = _base_payload(
        width=100.0,
        height=80.0,
        cu=(70, 35, 35, 70),
        thick=1.6,
        cell=2.5,
        h_top=14.0,
        h_bottom=12.0,
        h_side=8.0,
        run_mode='pulse',
        heat=2.0,
        cool=0.0,
        steps=8,
    )
    # 2 MOS (10 mm pitch) + Shunt, centered near (39, 40) on 100x80 mm board
    # Bounding box: x in [31.5, 46.5], y in [29.5, 42.0] -> margin=25 keeps >= 2 cut edges!
    d['sources'] = [
        ['Q1', 1, 34.0, 40.0, 5.0, 4.0, 4.5],
        ['Q2', 1, 44.0, 40.0, 5.0, 4.0, 4.5],
        ['Rsh', 1, 39.0, 31.0, 6.0, 3.0, 2.5],
    ]
    d['probes'] = [
        ['P_Q1_edge', 1, 36.8, 40.0, 1.0, 1.0],
        ['P_Q2_edge', 1, 41.2, 40.0, 1.0, 1.0],
        ['P_mid', 1, 39.0, 36.0, 1.0, 1.0],
    ]
    # Thermal via arrays under Q1 & Q2
    vias = []
    for cx in (34.0, 44.0):
        for dx in (-1.5, 0.0, 1.5):
            for dy in (-1.0, 1.0):
                vias.append([cx + dx, 40.0 + dy, 0.35])
    d['vias'] = vias

    fine_cell = 2.5 / 3.0  # exact 3x integer refinement (120x96x4 = 46k cells, fits WASM32 full-board truth!)
    ref_fine = _solve_reference_full(d, fine_cell)
    gc.collect()
    ref_coarse = _solve_reference_full(d, 2.5)
    gc.collect()

    coarse_st_err, _ = _max_rel_err_pct(ref_coarse['steady_probes_rise'], ref_fine['steady_probes_rise'])
    coarse_tr_err, _ = _max_rel_err_pct(ref_coarse['end_probes_rise'], ref_fine['end_probes_rise'])

    sweep = []
    for margin in (10.0, 15.0, 20.0, 25.0):
        sub = submodel.run_submodel(d, margin_mm=margin, fine_cell_mm=fine_cell, bidirectional_power=False)
        win = sub['window']
        st_err, st_abs = _max_rel_err_pct(sub['probe_steady_rise_K'], ref_fine['steady_probes_rise'])
        tr_err, tr_abs = _max_rel_err_pct(sub['probe_end_rise_K'], ref_fine['end_probes_rise'])
        pk_st_err = round(100.0 * abs(sub['max_steady_board_rise_K'] - ref_fine['max_steady_rise']) / max(ref_fine['max_steady_rise'], 1e-6), 3)
        pk_tr_err = round(100.0 * abs(sub['max_end_board_rise_K'] - ref_fine['max_end_rise']) / max(ref_fine['max_end_rise'], 1e-6), 3)
        sweep.append(
            dict(
                margin_mm=margin,
                cut_edges_count=win['cut_edges_count'],
                cut_edges=win['cut_edges'],
                window_area_ratio=win['window_area_ratio'],
                local_cells=sub['mesh']['local_cells'],
                probe_steady_err_pct=st_err,
                probe_steady_err_K=st_abs,
                probe_2s_err_pct=tr_err,
                probe_2s_err_K=tr_abs,
                peak_steady_err_pct=pk_st_err,
                peak_2s_err_pct=pk_tr_err,
                q_cut_steady=sub['q_cut_steady'],
                q_cut_2s=sub['q_cut_end'],
                elapsed_ms=sub['perf']['elapsed_ms'],
                peak_py_mb=sub['perf']['peak_python_mb'],
                hist_kb=sub['perf']['boundary_history_kb'],
            )
        )
        del sub
        gc.collect()

    # Also benchmark 0.5 mm (4x refinement) submodel timing/memory on 100x80 mm 4L board!
    sub_05 = submodel.run_submodel(d, margin_mm=20.0, fine_cell_mm=0.5, bidirectional_power=False)
    perf_05 = dict(
        fine_cell_mm=0.5,
        local_cells=sub_05['mesh']['local_cells'],
        elapsed_ms=sub_05['perf']['elapsed_ms'],
        peak_py_mb=sub_05['perf']['peak_python_mb'],
        hist_kb=sub_05['perf']['boundary_history_kb'],
        cut_edges_count=sub_05['window']['cut_edges_count'],
    )
    del sub_05
    gc.collect()

    all_have_cuts = all(row['cut_edges_count'] >= 2 for row in sweep)
    m10 = sweep[0]
    m25 = sweep[-1]
    non_brittle_ok = (
        m25['probe_2s_err_pct'] <= 2.5
        and m25['probe_steady_err_pct'] <= 2.5
        and m25['probe_2s_err_pct'] <= m10['probe_2s_err_pct'] + 0.5
        and m25['probe_steady_err_pct'] <= m10['probe_steady_err_pct'] + 0.5
    )
    passed = bool(all_have_cuts and non_brittle_ok)
    return dict(
        name='Case 1: 100x80 mm 4L BLDC Baseline (Margin Sweep)',
        passed=passed,
        fine_truth_cell_mm=round(fine_cell, 4),
        fine_truth_cells=ref_fine['cells'],
        fine_truth_ms=ref_fine['elapsed_ms'],
        fine_truth_peak_2s_rise_K=round(ref_fine['max_end_rise'], 3),
        coarse_2mm_probe_steady_err_pct=coarse_st_err,
        coarse_2mm_probe_2s_err_pct=coarse_tr_err,
        coarse_2mm_ms=ref_coarse['elapsed_ms'],
        sweep=sweep,
        submodel_05mm_perf=perf_05,
    )


# ---------------------------------------------------------------------------
# Synthetic RS-274X Gerber & Excellon Generators (Cases 2 & 5)
# ---------------------------------------------------------------------------
def _g_coord(mm):
    return f"{int(round(mm * 10000)):d}"


def _gerber_region(poly_mm):
    lines = ["G36*"]
    x0, y0 = poly_mm[0]
    lines.append(f"X{_g_coord(x0)}Y{_g_coord(y0)}D02*")
    for x, y in poly_mm[1:]:
        lines.append(f"X{_g_coord(x)}Y{_g_coord(y)}D01*")
    lines.append(f"X{_g_coord(x0)}Y{_g_coord(y0)}D01*")
    lines.append("G37*")
    return "\n".join(lines)


def _gerber_rect(x0, y0, x1, y1):
    return _gerber_region([(x0, y0), (x1, y0), (x1, y1), (x0, y1)])


def _wrap_gerber(body_blocks):
    hdr = [
        "%MOMM*%",
        "%FSLAX44Y44*%",
        "%LPD*%",
        "%ADD10C,0.2000*%",
        "G01*",
        "D10*",
    ]
    return "\n".join(hdr + list(body_blocks) + ["M02*"]) + "\n"


def _make_outline_gerber(poly_mm):
    lines = [
        "%MOMM*%",
        "%FSLAX44Y44*%",
        "%ADD10C,0.1000*%",
        "G01*",
        "D10*",
    ]
    x0, y0 = poly_mm[0]
    lines.append(f"X{_g_coord(x0)}Y{_g_coord(y0)}D02*")
    for x, y in poly_mm[1:]:
        lines.append(f"X{_g_coord(x)}Y{_g_coord(y)}D01*")
    lines.append(f"X{_g_coord(x0)}Y{_g_coord(y0)}D01*")
    lines.append("M02*")
    return "\n".join(lines) + "\n"


def _make_excellon(vias_mm):
    lines = [
        "M48",
        "METRIC,TZ",
        "T1C0.400",
        "%",
        "T1",
    ]
    for x, y in vias_mm:
        lines.append(f"X{x:.3f}Y{y:.3f}")
    lines.append("M30")
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------
# Case 2: 100x80 mm 2L Real Gerber with Narrow Copper Necks & Split Planes
# ---------------------------------------------------------------------------
def case_2_real_gerber_narrow_necks():
    # 100x80 mm rectangular outline
    edge_txt = _make_outline_gerber([(0, 0), (100, 0), (100, 80), (0, 80)])

    # Top copper:
    #  - Q1 drain pad [31, 37] x [37.5, 42.5] (6x5 mm)
    #  - Narrow 1.4 mm copper neck [37, 46] x [39.3, 40.7] connecting Q1 pad to right copper pour [46, 94] x [20, 62]
    #  - Isolated Q2 pad [31, 37] x [28.0, 33.0] separated by a sharp 1.5 mm FR4 gap from a small busbar [6, 29.5] x [20, 60]
    #    connected only by a 1.2 mm neck at [29.5, 31] x [29.9, 31.1]!
    #  Coarse 2.0 mm cells smear these 1.2~1.5 mm necks and gaps, creating >5% temperature error vs 0.5 mm Gerber truth!
    top_txt = _wrap_gerber([
        _gerber_rect(31.0, 37.5, 37.0, 42.5),  # Q1 pad
        _gerber_rect(37.0, 39.3, 46.0, 40.7),  # 1.4 mm copper neck right
        _gerber_rect(46.0, 20.0, 94.0, 62.0),  # Right power plane
        _gerber_rect(31.0, 28.0, 37.0, 33.0),  # Q2 pad
        _gerber_rect(29.5, 29.9, 31.0, 31.1),  # 1.2 mm copper neck left
        _gerber_rect(6.0, 20.0, 29.5, 60.0),   # Left power plane
    ])
    # Bottom copper: split ground plane with a 2.0 mm slot under y=34.5..36.5 + continuous ground elsewhere
    bot_txt = _wrap_gerber([
        _gerber_rect(4.0, 4.0, 96.0, 34.5),
        _gerber_rect(4.0, 36.5, 96.0, 76.0),
    ])
    # PTH vias on the right/left pours & inside Q1/Q2 pads
    via_pts = [
        (33.0, 40.0), (35.0, 40.0),
        (48.0, 40.0), (50.0, 40.0),
        (33.0, 30.5), (35.0, 30.5),
        (27.5, 30.5), (27.5, 32.0),
    ]
    drill_txt = _make_excellon(via_pts)

    d = _base_payload(
        width=100.0,
        height=80.0,
        cu=(70, 70),
        thick=1.6,
        cell=2.0,
        h_top=14.0,
        h_bottom=12.0,
        h_side=8.0,
        run_mode='pulse',
        heat=2.0,
        cool=0.0,
        steps=8,
    )
    d['files'] = [dict(name='top.gtl', text=top_txt), dict(name='bottom.gbl', text=bot_txt)]
    d['edge'] = dict(name='edge.gko', text=edge_txt)
    d['drill'] = dict(name='drill.drl', text=drill_txt)
    d['pth'] = True
    d['sources'] = [
        ['Q1', 1, 34.0, 40.0, 5.0, 4.0, 4.5],
        ['Q2', 1, 34.0, 30.5, 5.0, 4.0, 4.0],
    ]
    d['probes'] = [
        ['P_Q1_pad', 1, 34.0, 40.0, 1.0, 1.0],
        ['P_Q1_neck', 1, 41.0, 40.0, 1.0, 1.0],
        ['P_Q2_pad', 1, 34.0, 30.5, 1.0, 1.0],
    ]

    fine_cell = 2.0 / 3.0  # 150x120x2 = 36,000 unknowns -> fits WASM32 full-board Gerber truth cleanly!
    ref_fine = _solve_reference_full(d, fine_cell)
    gc.collect()
    ref_coarse = _solve_reference_full(d, 2.0)
    gc.collect()
    sub = submodel.run_submodel(d, margin_mm=20.0, fine_cell_mm=fine_cell, bidirectional_power=False)
    gc.collect()

    coarse_st_err, _ = _max_rel_err_pct(ref_coarse['steady_probes_rise'], ref_fine['steady_probes_rise'])
    coarse_tr_err, _ = _max_rel_err_pct(ref_coarse['end_probes_rise'], ref_fine['end_probes_rise'])
    sub_st_err, sub_st_abs = _max_rel_err_pct(sub['probe_steady_rise_K'], ref_fine['steady_probes_rise'])
    sub_tr_err, sub_tr_abs = _max_rel_err_pct(sub['probe_end_rise_K'], ref_fine['end_probes_rise'])
    win = sub['window']

    coarse_has_real_error = max(coarse_st_err, coarse_tr_err) > 5.0
    sub_beats_coarse = (
        sub_tr_err < 0.5 * coarse_tr_err
        and sub_tr_err <= 4.0
        and sub_st_err <= 4.0
    )
    passed = bool(win['cut_edges_count'] >= 2 and coarse_has_real_error and sub_beats_coarse)
    return dict(
        name='Case 2: 100x80 mm 2L Real Gerber (Narrow Necks + Split Planes)',
        passed=passed,
        cut_edges_count=win['cut_edges_count'],
        cut_edges=win['cut_edges'],
        window_area_ratio=win['window_area_ratio'],
        fine_truth_cells=ref_fine['cells'],
        fine_truth_ms=ref_fine['elapsed_ms'],
        local_cells=sub['mesh']['local_cells'],
        raster_pixel_mm=sub['mesh']['raster_pixel_mm'],
        raster_shape=sub['mesh']['raster_shape'],
        coarse_steady_err_pct=coarse_st_err,
        coarse_2s_err_pct=coarse_tr_err,
        submodel_steady_err_pct=sub_st_err,
        submodel_steady_err_K=sub_st_abs,
        submodel_2s_err_pct=sub_tr_err,
        submodel_2s_err_K=sub_tr_abs,
        q_cut_steady=sub['q_cut_steady'],
        q_cut_2s=sub['q_cut_end'],
        copper_seam_max_jump=sub['copper_seam_max_jump'],
        elapsed_ms=sub['perf']['elapsed_ms'],
        peak_py_mb=sub['perf']['peak_python_mb'],
        hist_kb=sub['perf']['boundary_history_kb'],
    )


# ---------------------------------------------------------------------------
# Case 3: Sealed ECU Enclosure + Cross-Boundary Dynamic HS + 2-Stage Cauer Tj
# ---------------------------------------------------------------------------
def case_3_enclosure_cross_hs_cauer():
    d = _base_payload(
        width=100.0,
        height=80.0,
        cu=(70, 35, 35, 70),
        thick=1.6,
        cell=2.5,
        h_top=8.0,
        h_bottom=8.0,
        h_side=6.0,
        run_mode='pulse',
        heat=2.0,
        cool=0.0,
        steps=8,
    )
    d['sources'] = [
        ['Q1', 1, 36.0, 40.0, 5.0, 4.0, 5.0],
        ['Q2', 1, 46.0, 40.0, 5.0, 4.0, 5.0],
    ]
    d['probes'] = [
        ['P_Q1_board', 1, 36.0, 40.0, 1.0, 1.0],
        ['P_Q2_board', 1, 46.0, 40.0, 1.0, 1.0],
    ]
    # Sealed metal ECU enclosure (exact thermal_ports.py schema)
    d['environment'] = dict(
        mode='metal',
        length=140.0,
        width=110.0,
        height=35.0,
        wall=2.5,
        density=2700.0,
        specific=900.0,
        conductivity=200.0,
        inside=8.0,
        outside=15.0,
        base=0.0,
    )
    # Cross-boundary dynamic heatsink spanning x in [15, 85] (crosses submodel boundary!)
    d['heatsinkBlocks'] = [
        dict(
            name='MainHS',
            dynamic=True,
            mass_g=45.0,
            cp=900.0,
            r_sink_K_W=0.25,
            pads=[
                [4, 50.0, 40.0, 70.0, 20.0, 1500.0],
            ],
        )
    ]
    # 2-stage Cauer packages for Q1 & Q2 (list of [R_th, C_th] pairs)
    d['packages'] = dict(
        Q1=[[0.6, 0.04], [1.2, 0.25]],
        Q2=[[0.6, 0.04], [1.2, 0.25]],
    )

    fine_cell = 2.5 / 3.0
    ref_fine = _solve_reference_full(d, fine_cell)
    gc.collect()
    ref_coarse = _solve_reference_full(d, 2.5)
    gc.collect()
    sub = submodel.run_submodel(d, margin_mm=20.0, fine_cell_mm=fine_cell, bidirectional_power=False)
    gc.collect()

    win = sub['window']
    cross_hs = sorted(list(sub['_sub_ctx']['cross_hs_names']))
    # Compare board probes + Tj_Q1 / Tj_Q2 (NOT claiming shell temperature improvement!)
    tj_keys = [k for k in ('Tj_Q1', 'Tj_Q2') if k in ref_fine['end_aux_rise']]
    coarse_tj_2s_err, _ = _max_rel_err_pct(ref_coarse['end_aux_rise'], ref_fine['end_aux_rise'], tj_keys)
    sub_tj_2s_err, sub_tj_2s_abs = _max_rel_err_pct(sub['aux_end_rise_K'], ref_fine['end_aux_rise'], tj_keys)
    sub_tj_st_err, sub_tj_st_abs = _max_rel_err_pct(sub['aux_steady_rise_K'], ref_fine['steady_aux_rise'], tj_keys)
    sub_prb_2s_err, _ = _max_rel_err_pct(sub['probe_end_rise_K'], ref_fine['end_probes_rise'])
    sub_prb_st_err, _ = _max_rel_err_pct(sub['probe_steady_rise_K'], ref_fine['steady_probes_rise'])

    # Honest shell temperature diagnostic
    shell_ref_st = ref_fine['steady_aux_rise'].get('Shell_in', 0.0)
    shell_sub_st = sub['aux_steady_rise_K'].get('Shell_in', 0.0)
    shell_glob_st = sub['global_aux_steady_rise_K'].get('Shell_in', 0.0)

    no_double_count = ('HS_MainHS' in cross_hs) and (abs(shell_sub_st - shell_glob_st) < 1e-9)
    passed = bool(
        win['cut_edges_count'] >= 2
        and no_double_count
        and sub_tj_2s_err <= 3.0
        and sub_tj_st_err <= 3.0
        and sub_prb_2s_err <= 3.0
    )
    return dict(
        name='Case 3: Sealed ECU + Cross-Boundary HS + Cauer Tj',
        passed=passed,
        shell_boundary_note=sub['shell_boundary_note'],
        cross_boundary_hs_in_B=cross_hs,
        cut_edges_count=win['cut_edges_count'],
        window_area_ratio=win['window_area_ratio'],
        coarse_Tj_2s_err_pct=coarse_tj_2s_err,
        submodel_Tj_2s_err_pct=sub_tj_2s_err,
        submodel_Tj_2s_err_K=sub_tj_2s_abs,
        submodel_Tj_steady_err_pct=sub_tj_st_err,
        submodel_Tj_steady_err_K=sub_tj_st_abs,
        submodel_probe_2s_err_pct=sub_prb_2s_err,
        submodel_probe_steady_err_pct=sub_prb_st_err,
        shell_in_steady_ref_K=round(shell_ref_st, 4),
        shell_in_steady_global_K=round(shell_glob_st, 4),
        q_cut_steady=sub['q_cut_steady'],
        q_cut_2s=sub['q_cut_end'],
        elapsed_ms=sub['perf']['elapsed_ms'],
        peak_py_mb=sub['perf']['peak_python_mb'],
    )


# ---------------------------------------------------------------------------
# Case 4: 2s Transient Nonlinear Electro-Thermal (P(T) + k_Cu(T) + Rad + NatConv)
# ---------------------------------------------------------------------------
def case_4_nonlinear_electrothermal():
    d = _base_payload(
        width=100.0,
        height=80.0,
        cu=(70, 35, 35, 70),
        thick=1.6,
        cell=2.5,
        h_top=10.0,
        h_bottom=8.0,
        h_side=6.0,
        run_mode='pulse',
        heat=2.0,
        cool=0.0,
        steps=8,
    )
    d['sources'] = [
        ['Q1', 1, 35.0, 40.0, 5.0, 4.0, 2.5],
        ['Q2', 1, 45.0, 40.0, 5.0, 4.0, 2.5],
    ]
    d['probes'] = [
        ['P_Q1', 1, 35.0, 40.0, 1.0, 1.0],
        ['P_Q2', 1, 45.0, 40.0, 1.0, 1.0],
        ['P_mid', 1, 40.0, 40.0, 1.0, 1.0],
    ]
    d['nonlinear'] = dict(
        enabled=True,
        tolT=0.02,
        tolP=0.001,
        maxIter=40,
        relax=0.5,
        convectionInputMode='conv_only',
        autoNaturalConv=True,
        orientation='horizontal',
        deductTimOcclusion=True,
        radiation=dict(enabled=True, emissivity=0.88),
        copperK=dict(enabled=True, kRef=398.0, aK=-0.13, tRef=25.0, level=2),
        powerModels=dict(
            Q1=dict(enabled=True, kind='alpha', alpha=0.005, tRef=25.0),
            Q2=dict(enabled=True, kind='alpha', alpha=0.005, tRef=25.0),
        ),
    )

    fine_cell = 2.5 / 3.0
    ref_fine = _solve_reference_full(d, fine_cell)
    gc.collect()
    ref_coarse = _solve_reference_full(d, 2.5)
    gc.collect()
    sub = submodel.run_submodel(d, margin_mm=20.0, fine_cell_mm=fine_cell, bidirectional_power=True)
    gc.collect()

    win = sub['window']
    coarse_2s_err, _ = _max_rel_err_pct(ref_coarse['end_probes_rise'], ref_fine['end_probes_rise'])
    sub_2s_err, sub_2s_abs = _max_rel_err_pct(sub['probe_end_rise_K'], ref_fine['end_probes_rise'])
    sub_st_err, sub_st_abs = _max_rel_err_pct(sub['probe_steady_rise_K'], ref_fine['steady_probes_rise'])

    # Compare steady & 2s end powers P_local_k(t) vs full-board fine nonlinear reference!
    p_st_ref = ref_fine['final_powers']
    p_st_sub = {nm: float(sub['_local_res']['steady_powers_sub'][i]) for i, nm in enumerate(sub['sources'])}
    p_st_err, _ = _max_rel_err_pct(p_st_sub, p_st_ref)

    wf_last = sub['_local_res']['seg_waveforms'][0][1][-1]
    p_2s_sub = {nm: float(wf_last[i]) for i, nm in enumerate(sub['sources'])}
    p_2s_ref = ref_fine['transient_end_powers'] or p_st_ref
    p_2s_err, _ = _max_rel_err_pct(p_2s_sub, p_2s_ref)

    fb = sub['outer_feedback']
    passed = bool(
        win['cut_edges_count'] >= 2
        and fb['enabled']
        and fb['status'] == 'converged'
        and sub_2s_err <= 3.0
        and sub_st_err <= 3.0
        and p_st_err <= 2.0
    )
    return dict(
        name='Case 4: 2s Nonlinear Electro-Thermal (P(T) + k_Cu(T) + Rad + NatConv)',
        passed=passed,
        coupling_mode=sub['coupling_mode'],
        cut_edges_count=win['cut_edges_count'],
        window_area_ratio=win['window_area_ratio'],
        outer_feedback=fb,
        coarse_2s_err_pct=coarse_2s_err,
        submodel_2s_err_pct=sub_2s_err,
        submodel_2s_err_K=sub_2s_abs,
        submodel_steady_err_pct=sub_st_err,
        submodel_steady_err_K=sub_st_abs,
        power_steady_ref_W={k: round(float(v), 4) for k, v in p_st_ref.items()},
        power_steady_sub_W={k: round(float(v), 4) for k, v in p_st_sub.items()},
        power_steady_err_pct=p_st_err,
        power_2s_sub_W={k: round(float(v), 4) for k, v in p_2s_sub.items()},
        power_2s_err_pct=p_2s_err,
        q_cut_steady=sub['q_cut_steady'],
        q_cut_2s=sub['q_cut_end'],
        elapsed_ms=sub['perf']['elapsed_ms'],
        peak_py_mb=sub['perf']['peak_python_mb'],
    )


# ---------------------------------------------------------------------------
# Case 5: Non-Rectangular Concave Notched Board + Edge-Adjacent MOS + Vias
# ---------------------------------------------------------------------------
def case_5_concave_notched_board():
    # 100x80 mm outer box with a concave notch cut out at bottom-left corner [0, 12] x [0, 10]
    # AND a larger cutout at top-right [65, 100] x [50, 80] (non-convex L + corner notch!)
    outline_poly = [
        (12.0, 0.0),
        (100.0, 0.0),
        (100.0, 50.0),
        (65.0, 50.0),
        (65.0, 80.0),
        (0.0, 80.0),
        (0.0, 10.0),
        (12.0, 10.0),
    ]
    edge_txt = _make_outline_gerber(outline_poly)
    # Full copper fill across board bounding box (import_copper clips outside outline automatically!)
    top_txt = _wrap_gerber([_gerber_rect(1.0, 1.0, 99.0, 79.0)])
    bot_txt = _wrap_gerber([_gerber_rect(1.0, 1.0, 99.0, 79.0)])
    # Vias near the MOS + near the expected cut boundary (x ~ 48, y ~ 40) to test via-radius clipping
    via_pts = [
        (18.0, 16.0), (20.0, 16.0), (28.0, 16.0), (30.0, 16.0),
        (47.8, 16.0), (48.1, 20.0), (24.0, 37.9),
    ]
    drill_txt = _make_excellon(via_pts)

    d = _base_payload(
        width=100.0,
        height=80.0,
        cu=(70, 70),
        thick=1.6,
        cell=2.0,
        h_top=14.0,
        h_bottom=12.0,
        h_side=20.0,  # strong real-edge convection so spurious h_side on cut edges would stand out!
        run_mode='pulse',
        heat=2.0,
        cool=0.0,
        steps=8,
    )
    d['files'] = [dict(name='top.gtl', text=top_txt), dict(name='bottom.gbl', text=bot_txt)]
    d['edge'] = dict(name='edge.gko', text=edge_txt)
    d['drill'] = dict(name='drill.drl', text=drill_txt)
    d['pth'] = True
    # Place Q1 & Q2 near real left/bottom edges (just above the [0,12]x[0,10] corner notch!)
    d['sources'] = [
        ['Q1', 1, 18.0, 16.0, 5.0, 4.0, 4.5],
        ['Q2', 1, 28.0, 16.0, 5.0, 4.0, 4.5],
    ]
    d['probes'] = [
        ['P_Q1', 1, 18.0, 16.0, 1.0, 1.0],
        ['P_Q2', 1, 28.0, 16.0, 1.0, 1.0],
        ['P_notch_corner', 1, 14.0, 12.0, 1.0, 1.0],
    ]

    fine_cell = 2.0 / 3.0  # 2L 100x80 mm at 0.667 mm -> 36,000 unknowns, fits WASM32 cleanly!
    ref_fine = _solve_reference_full(d, fine_cell)
    gc.collect()
    ref_coarse = _solve_reference_full(d, 2.0)
    gc.collect()
    sub = submodel.run_submodel(d, margin_mm=18.0, fine_cell_mm=fine_cell, bidirectional_power=False)
    gc.collect()

    win = sub['window']
    net_f = sub['_sub_ctx']['net']
    # Verify per-cell real edge masking:
    # 1) Inactive cells exist in the [0, 12] x [0, 10] corner notch!
    n_inactive = int(np.sum(~net_f.active))
    # 2) Artificial cut boundary cells on right (col -1) and top (row -1) have ZERO g_side!
    g_side_cut_right = float(net_f.g_side[:, 1:-1, -1].sum())
    g_side_cut_top = float(net_f.g_side[:, -1, 1:-1].sum())
    # 3) Real edges have strictly positive g_side!
    g_side_real_total = float(net_f.g_side.sum())

    coarse_2s_err, _ = _max_rel_err_pct(ref_coarse['end_probes_rise'], ref_fine['end_probes_rise'])
    sub_2s_err, sub_2s_abs = _max_rel_err_pct(sub['probe_end_rise_K'], ref_fine['end_probes_rise'])
    sub_st_err, sub_st_abs = _max_rel_err_pct(sub['probe_steady_rise_K'], ref_fine['steady_probes_rise'])

    passed = bool(
        win['cut_edges_count'] == 2
        and win['cut_edges'] == dict(left=False, right=True, bottom=False, top=True)
        and n_inactive > 50
        and sub['mesh']['vias_in_submodel'] >= 4
        and g_side_cut_right < 1e-12
        and g_side_cut_top < 1e-12
        and g_side_real_total > 1e-4
        and sub_2s_err <= 3.5
        and sub_st_err <= 3.5
    )
    return dict(
        name='Case 5: Concave Notched 100x80 mm Board + Edge-Adjacent MOS',
        passed=passed,
        cut_edges_count=win['cut_edges_count'],
        cut_edges=win['cut_edges'],
        window_area_ratio=win['window_area_ratio'],
        inactive_notch_cells=n_inactive,
        g_side_cut_right_W_K=g_side_cut_right,
        g_side_cut_top_W_K=g_side_cut_top,
        g_side_real_total_W_K=round(g_side_real_total, 5),
        vias_in_submodel=sub['mesh']['vias_in_submodel'],
        coarse_2s_err_pct=coarse_2s_err,
        submodel_2s_err_pct=sub_2s_err,
        submodel_2s_err_K=sub_2s_abs,
        submodel_steady_err_pct=sub_st_err,
        submodel_steady_err_K=sub_st_abs,
        q_cut_steady=sub['q_cut_steady'],
        q_cut_2s=sub['q_cut_end'],
        elapsed_ms=sub['perf']['elapsed_ms'],
        peak_py_mb=sub['perf']['peak_python_mb'],
    )


def run_all():
    t0 = time.perf_counter()
    results = []
    for fn in (
        test_0a_1d_steady_analytical,
        test_0b_1d_transient_analytical,
        case_1_baseline_margin_sweep,
        case_2_real_gerber_narrow_necks,
        case_3_enclosure_cross_hs_cauer,
        case_4_nonlinear_electrothermal,
        case_5_concave_notched_board,
    ):
        r = fn()
        results.append(r)
        gc.collect()
    total_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    all_passed = all(r['passed'] for r in results)
    return dict(
        all_passed=all_passed,
        passed_count=sum(1 for r in results if r['passed']),
        total_count=len(results),
        total_elapsed_ms=total_ms,
        results=results,
    )
