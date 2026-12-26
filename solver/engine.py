"""Linear and nonlinear board thermal port analysis. All public dimensions in mm except cu/plating (um)."""
import base64
import re
import numpy as np
import scipy.sparse as sp
from intake import candidates, attach_pins, combined_drills, extract_silkscreen, build_components
from port_area import contact
from thermal_ports import extend, Bordered
from pcbthermal import fvm, gerber, copper, memory
from pcbthermal.geometry import part_weights, exact_coverage, part_board_share
from pcbthermal.model import Problem, Dielectric, load_stackup_templates
from physics_nonlinear import (
    apply_nonlinear_state,
    build_tim_occlusion_masks,
    eval_component_powers,
    has_nonlinear,
)

# Binary transfer slot read by worker.js after dispatch()
LAST_FIELD_BYTES = None


def check(ok, message):
    if not ok:
        raise ValueError(message)


def vals(a, low, high):
    x = np.asarray(a, float)
    check(np.isfinite(x).all() and (x >= low).all() and (x <= high).all(), f'参数超出范围 {low} ~ {high}')
    return x


def _render_hi_fill(src, k, b, max_dim=1024):
    """Resample Gerber copper layer k onto a bottom-up uint8 [0..255] raster aligned 1:1 with [0, w] x [0, h]."""
    w_m = max(float(b.width), 1e-6)
    h_m = max(float(b.height), 1e-6)
    if w_m >= h_m:
        nw = int(max_dim)
        nh = max(1, int(round(max_dim * h_m / w_m)))
    else:
        nh = int(max_dim)
        nw = max(1, int(round(max_dim * w_m / h_m)))
    raw = src.raster(k)
    rh, rw = raw.shape
    if rw <= nw and rh <= nh:
        nw, nh = max(1, int(rw)), max(1, int(rh))
    # resample_coverage flips top-down raster to bottom-up (row 0 = yMm = 0) and area-averages exact [0, 1] coverage
    cov = copper.resample_coverage(raw, src.pix, w_m, h_m, nh, nw)
    out = np.clip(np.rint(cov * 255.0), 0, 255).astype(np.uint8)
    return int(nw), int(nh), base64.b64encode(out.tobytes()).decode('ascii')


def board(d, meta=None):
    cu = vals(d['cu'], 1, 500)
    L = len(cu)
    check(2 <= L <= 12, '请输入 2 至 12 层铜厚')
    h, cell = vals([d['thick'], d['cell']], 0.1, 10)
    files = d.get('files', [])
    notes = []
    if files:
        copper.clear_cache()
        check(len(files) == L, '铜层文件数与铜厚数量不符')
        layers = [gerber.parse_layer(a['text'], a['name']) for a in files]
        edge = gerber.read_outline(d['edge']['text']) if d.get('edge') else None
        drills = combined_drills(d['drill'], d.get('pth'), layers, notes) if d.get('drill') else []
        pixel = d.get('rasterMM', 0)
        if pixel:
            vals([pixel], 0.005, 0.2)
            check(pixel <= cell / 10 + 1e-9, '锁定的铜图像素太粗，请设为最细网格的 1/10 或更小')
            if pixel > min([t for t in (a.thinnest_feature_mm() for a in layers) if t] or [1]):
                notes.append('铜图像素大于最小图元，请减小像素或恢复自动')
        imp = copper.import_copper(layers, edge, drills, cell_mm=cell, pixel_mm=pixel or None)
        notes.extend(imp.warnings)
        check(not any('blind' in n for n in notes), '不支持盲埋孔，请检查钻孔文件')
        p = imp.to_problem(thickness_mm=h)
        if meta is not None:
            flashes, linked = attach_pins(candidates(layers, imp.box_mm), d.get('parts', {}), imp.box_mm, L)
            holes = {(round(v.x * 1000, 3), round(v.y * 1000, 3)) for v in p.vias}
            flashes = [f for f in flashes if f[5] or f[7] != 'C' or (round(f[1], 3), round(f[2], 3)) not in holes]
            silk = extract_silkscreen(d.get('silkscreen') or {}, imp.box_mm)
            comps = build_components(d.get('parts') or {}, flashes, imp.box_mm, L)
            meta.update(origin=imp.box_mm[:2], flashes=flashes, linked=linked, silkscreen=silk, components=comps)
    else:
        width, height = vals([d['width'], d['height']], 1, 500)
        p = Problem.new(width, height, L, h).add_full_copper()
        notes.append('手动板采用整层满铜，无自动过孔。')
    b = p.board
    b.copper_thickness = list(cu * 1e-6)
    b.ambient, b.h_top, b.h_bottom, b.h_side, b.via_plating = map(
        float, [d['ambient'], d['top'], d['bottom'], d['side'], d['plate'] * 1e-6]
    )
    vals([b.h_top, b.h_bottom, b.h_side], 0, 1e5)
    check(b.h_top + b.h_bottom > 0, '请设置至少一个板面换热系数')
    vals([d['plate']], 1, 150)
    vals([b.ambient], -100, 300)
    kz, kxy, rho, cp = vals([d['kz'], d['kxy'], d['rho'], d['cp']], 0.001, 30000)
    if d.get('kcu'):
        b.materials.k_copper = float(vals([d['kcu']], 50, 500)[0])
    gaps = d['gaps'] or [(h - sum(cu) * 0.001) / (L - 1)] * (L - 1)
    check(
        len(gaps) == L - 1 and abs(sum(gaps) + sum(cu) * 0.001 - h) < 0.0005,
        '介质厚度数量应等于层数减一，介质与铜厚之和须等于板厚',
    )
    b.dielectrics = [Dielectric(x * 0.001, 'FR4', kz, kxy, rho, cp) for x in vals(gaps, 0.001, 10)]
    for row in d.get('vias', []):
        p.add_via(*vals(row, 0, 500))
    b.validate()
    return p, notes


def _compute_boundary_flux(net, theta_board, b, amb):
    """Compute physical boundary heat flows Q = g * theta (W) and mean face temperatures."""
    L = b.layers
    ny, nx = net.ny, net.nx
    T3 = theta_board.reshape(net.nl, ny, nx)
    g_rad = getattr(net, 'g_rad_shell', np.zeros_like(net.g_top))
    q_top = float(((net.g_top + g_rad)[0] * T3[0]).sum())
    q_bot = float(((net.g_bottom + g_rad)[L - 1] * T3[L - 1]).sum())
    q_side = float((net.g_side * T3).sum())
    q_hs = float((net.g_heatsink * T3).sum())
    t_top_mean = float(T3[0][net.active].mean() + amb) if net.active.any() else amb
    t_bot_mean = float(T3[L - 1][net.active].mean() + amb) if net.active.any() else amb
    return dict(
        top_W=round(q_top, 4),
        bottom_W=round(q_bot, 4),
        side_W=round(q_side, 4),
        heatsink_W=round(q_hs, 4),
        T_top_mean_C=round(t_top_mean, 2),
        T_bot_mean_C=round(t_bot_mean, 2),
    )


def _build_base_state(net, d):
    b = net.problem.board
    L = b.layers
    tc = np.asarray(b.copper_thickness, dtype=float)[:, None, None]
    gaps = b.gap_thicknesses()
    diel_t = np.zeros(L, dtype=float)
    k_lam = np.full(L, b.materials.k_fr4_inplane, dtype=float)
    for k in range(L):
        t_adj = 0.0
        if k > 0:
            t_adj += 0.5 * gaps[k - 1]
        if k < L - 1:
            t_adj += 0.5 * gaps[k]
        diel_t[k] = t_adj
        if b.dielectrics:
            ks = []
            if k > 0:
                ks.append(b.dielectrics[k - 1].k_inplane)
            if k < L - 1:
                ks.append(b.dielectrics[k].k_inplane)
            if ks:
                k_lam[k] = float(np.mean(ks))
    top_occ, bot_occ = build_tim_occlusion_masks(net, d)
    return dict(
        S_base=net.S[:L].copy(),
        face_context=net._face_context,
        k_cu_base=float(b.materials.k_copper),
        tc=tc,
        diel_t=diel_t[:, None, None],
        k_lam=k_lam,
        g_side_base=net.g_side.copy(),
        h_side_base=float(b.h_side),
        top_occ=top_occ,
        bot_occ=bot_occ,
    )


def _parse_multistage_events(d):
    """Parse multistage power schedule [{t: float, powers: {name: float}}] sorted by t."""
    schedule = d.get('multistage') or []
    check(len(schedule) >= 2, '多段工况至少需要起始行和结束行')
    names = [s[0] for s in d['sources']]
    out = []
    last_t = -1.0
    for idx, entry in enumerate(schedule):
        t = float(entry['t'])
        check(np.isfinite(t) and ((idx == 0 and t == 0.0) or t > last_t), '多段工况时间须从 0 严格递增')
        pvec = []
        for n in names:
            pw = float(entry['powers'].get(n, 0.0))
            check(0.0 <= pw <= 1000.0, f'多段功耗 {n} 须在 0~1000 W 之间')
            pvec.append(pw)
        out.append((t, np.array(pvec, dtype=float)))
        last_t = t
    return out


def _build_periodic_schedule(d, notes):
    """Build piecewise power schedule for periodic pulse mode."""
    per = d.get('periodic') or {}
    period = float(vals([per.get('period_s', 2.0)], 1e-6, 1e5)[0])
    duty = float(vals([per.get('duty_pct', 50.0)], 0.1, 99.9)[0]) / 100.0
    peak_scale = float(vals([per.get('peak_scale', 1.0)], 0.0, 20.0)[0])
    valley_scale = float(vals([per.get('valley_scale', 0.0)], 0.0, 20.0)[0])
    cycles = int(vals([per.get('cycles', 5)], 1, 50)[0])
    base_p = np.array([float(s[6]) for s in d['sources']], dtype=float)
    avg_scale = duty * peak_scale + (1.0 - duty) * valley_scale

    if period < 0.005:
        total_t = float(vals([per.get('duration_s', 10.0)], 0.01, 1e5)[0])
        notes.append(
            f'周期 {period * 1e6:.1f} µs 属高频 PWM，板级热分析自动采用周期平均等效功耗（倍率 {avg_scale:.3f}）推进 {total_t:g} s；'
            '短时结温纹波需依赖经验证的器件封装瞬态热模型。'
        )
        return [(0.0, base_p * avg_scale), (total_t, np.zeros_like(base_p))], True

    sched = []
    t = 0.0
    on_t = period * duty
    for _ in range(cycles):
        sched.append((t, base_p * peak_scale))
        sched.append((t + on_t, base_p * valley_scale))
        t += period
    sched.append((t, np.zeros_like(base_p)))
    notes.append(f'周期脉冲工况：{cycles} 个周期，单周期 {period:g} s，占空比 {duty * 100:.1f}%，平均倍率 {avg_scale:.3f}。')
    return sched, False


def run(d, preview=False):
    global LAST_FIELD_BYTES
    LAST_FIELD_BYTES = None
    meta = {}
    p, notes = board(d, meta if preview else None)
    b = p.board
    w, h = b.width * 1000, b.height * 1000
    cell = d['cell']
    check(w * h / cell ** 2 * b.layers < 650000, '网格过密，请增大单元尺寸')
    n, L, nx, ny = fvm.unknowns(p, cell)
    info = dict(
        **meta,
        w=w,
        h=h,
        nx=nx,
        ny=ny,
        layers=b.layers,
        notes=notes,
        vias=[[v.x * 1000, v.y * 1000, v.diameter * 1000] for v in p.vias],
        nodes=n,
        stackup_gaps=[round(g * 1000, 4) for g in b.gap_thicknesses()],
    )
    if b.has_outline():
        info['outline'] = (np.asarray(b.outline) * 1000).round(4).tolist()
    if d.get('files'):
        src0 = copper.resolve(None, p)
        info['pixel_um'] = src0.pix * 1e6
        info['face_px'] = src0.pixels_per_cell(b.width / nx, b.height / ny)
        notes.append(f"铜图 {info['pixel_um']:.3g} µm/像素，单元面计算每边 {info['face_px']} 像素。")
    if preview:
        src = copper.resolve(None, p)
        cover = b.cover(nx, ny, b.width / nx, b.height / ny)
        info['fill'] = [
            np.where(cover > 0, np.rint(255 * src.fill(k, ny, nx, b.width, b.height)) if src else 255, -1).astype(int).tolist()
            for k in range(b.layers)
        ]
        if src is not None:
            hi = []
            for k in range(b.layers):
                rw, rh, b64 = _render_hi_fill(src, k, b, max_dim=1024)
                hi.append(dict(w=rw, h=rh, data=b64))
            info['hi_fill'] = hi
        try:
            info['stackup_templates'] = load_stackup_templates()['templates']
        except Exception:
            info['stackup_templates'] = {}
        return info

    limit = min(memory.limit_bytes(), (memory.available_bytes() or 8e9) * 0.8)
    estimate = memory.estimate_bytes('fvm', L * nx * ny, nx * ny, factor=1.9) + memory.copper_run_bytes(p)
    check(estimate < limit, f'内存估算 {estimate / 1e9:.1f} GB，建议加大网格尺寸')

    src_rows = d.get('sources') or []
    prb_rows = d.get('probes') or []
    check(1 <= len(src_rows) <= 24 and len(set(r[0] for r in src_rows)) == len(src_rows), '请至少配置 1 个热源（最多 24 个），且名称不可重复')
    check(0 <= len(prb_rows) <= 24 and len(set(r[0] for r in prb_rows)) == len(prb_rows), '测点最多 24 个，且名称不可重复')
    for key, rows in (('sources', src_rows), ('probes', prb_rows)):
        for name, layer, x, y, a, c, *pw in rows:
            check(re.fullmatch(r'[A-Za-z0-9_\u4e00-\u9fff-]+', name) and not name.startswith('-'), '名称请使用中英文、数字或下划线')
            check(layer == int(layer) and 1 <= layer <= b.layers, '层号无效')
            vals([a, c], 0.001, 500)
            check(x - a / 2 >= -1e-8 and x + a / 2 <= w + 1e-8 and y - c / 2 >= -1e-8 and y + c / 2 <= h + 1e-8, name + ' 超出板框')
            if key == 'sources':
                vals(pw, 0, 1000)
                if min(a, c) < cell * 3:
                    notes.append(name + ' 热源不足 3 格宽，建议细化网格比较')
                p.add_heater(int(layer), 1, rect=(x - a / 2, y - c / 2, x + a / 2, y + c / 2), name=name)

    seenpads = []
    static_pads = list(d.get('pads', []))
    for blk in d.get('heatsinkBlocks', []):
        if not blk.get('dynamic') and blk.get('pads'):
            for pad in blk['pads']:
                static_pads.append(pad)
    for l, x, y, a, c, extra in static_pads:
        check(
            l in (1, b.layers) and a > 0 and c > 0 and 0 <= x - a / 2 < x + a / 2 <= w
            and 0 <= y - c / 2 < y + c / 2 <= h and extra > 0,
            '检查散热接触区域、外层层号与附加换热系数',
        )
        for old in seenpads:
            m, u, v, w0, h0 = old
            check(m != l or abs(x - u) >= (a + w0) / 2 - 1e-7 or abs(y - v) >= (c + h0) / 2 - 1e-7, '同层散热区重叠，请核对，避免重复计热导')
        seenpads.append((l, x, y, a, c))
        p.add_heatsink(int(l), extra, rect=(x - a / 2, y - c / 2, x + a / 2, y + c / 2))

    net = fvm.Network(p, nx, ny)
    dx, dy = w / nx, h / ny
    masks = {}
    copper_only = bool(d.get('copperOnly', False))

    def weights(row):
        name, l, x, y, a, c, *_ = row
        poly = np.array([[x - a / 2, y - c / 2], [x + a / 2, y - c / 2], [x + a / 2, y + c / 2], [x - a / 2, y + c / 2]]) * 0.001
        check(part_board_share(poly, b.width, b.height, b.outline) > 0.99, name + ' 区域超出有效板框')
        if b.outline is None:
            mat = exact_coverage(poly, nx, ny, dx * 0.001, dy * 0.001) * net.active
        else:
            mat = part_weights(poly, b.outline, nx, ny, dx * 0.001, dy * 0.001, cover=net.cover) * net.active
        check(mat.sum() > 0, name + ' 区域未覆盖有效网格')
        frac = float((net.fill[int(l) - 1] * mat).sum() / mat.sum())
        actual = frac
        used_copper_overlap = False
        if d.get('files') and net.copper is not None:
            key = int(l) - 1
            if key in net.copper.layers:
                if key not in masks:
                    masks[key] = net.copper.raster(key)
                overlap = contact(masks[key], net.copper.pix * 1000, w, h, nx, ny, x, y, a, c) * net.active * (net.fill[key] > 0)
                actual = float(overlap.sum() / (a * c))
                if copper_only and role == 'source':
                    if actual > 0.01 and overlap.sum() > 0:
                        mat = overlap
                        used_copper_overlap = True
                    else:
                        notes.append(name + ' 下方未检测到有效铜焊盘，已回退为几何面积注热')
                if abs(actual - frac) > 0.1:
                    notes.append(f'{name} 铜图和网格覆盖差 {abs(actual - frac) * 100:.1f} 个百分点，建议加密')
        if actual < 0.5:
            notes.append(name + ' 区域铜覆盖率低于 50%')
        span = min(a / dx, c / dy)
        info['ports'].append(dict(role=role, name=name, cells=span, fill=frac, raw=actual, copperOnly=used_copper_overlap))
        if span < 3 and role == 'probe':
            notes.append(name + ' 测温区短边不足 3 格')
        return mat.ravel() / mat.sum(), used_copper_overlap

    info['ports'] = []
    role = 'source'
    Q_unit_board = net.Qw_matrix.toarray()
    for i, row in enumerate(d['sources']):
        vec, used_cu = weights(row)
        if used_cu:
            Q_unit_board[:, i] = 0.0
            j = (int(row[1]) - 1) * nx * ny
            Q_unit_board[j : j + nx * ny, i] = vec

    role = 'probe'
    W_board = sp.lil_matrix((len(d['probes']), net.K.shape[0]))
    for i, row in enumerate(d['probes']):
        j = (int(row[1]) - 1) * nx * ny
        vec, _ = weights(row)
        W_board[i, j : j + nx * ny] = vec
    W_board = W_board.tocsr()
    masks.clear()

    check(d['mode'] in ('load', 'unit'), '未知激励模式')
    check(np.allclose(Q_unit_board.sum(axis=0), 1, atol=1e-10, rtol=0), '热源分配未归一化')

    run_mode = d.get('runMode', 'pulse')
    check(run_mode in ('steady', 'pulse', 'multistage', 'periodic'), '未知运行工况模式')
    is_nl = has_nonlinear(d)
    if is_nl and d['mode'] == 'unit':
        raise ValueError('非线性电热耦合模式禁用 1 W 线性叠加，请切换至“同时发热”模式直接求解实际功耗')
    if run_mode in ('multistage', 'periodic') and d['mode'] == 'unit':
        raise ValueError('多段功耗与周期脉冲直算模式请切换至“同时发热”模式')

    size = net.K.shape[0]
    base_state = _build_base_state(net, d)
    nl_cfg = d.get('nonlinear') or {}

    if nl_cfg.get('enabled') or nl_cfg.get('deductTimOcclusion'):
        T0_layers = np.full((b.layers, ny, nx), float(d['ambient']), dtype=float)
        apply_nonlinear_state(net, base_state, T0_layers, d)

    def build_system(Q_board_unit, power_vec=None):
        K_sys, C_sys, Q_sys, amb_g, aux_idx, bdr = extend(net, d, Q_board_unit.copy(), info)
        if power_vec is not None:
            Q_col = Q_sys @ power_vec.reshape(-1, 1)
        elif d['mode'] == 'load':
            Q_col = Q_sys @ np.array([[row[6]] for row in d['sources']])
        else:
            Q_col = Q_sys
        W_sys = sp.hstack([W_board, sp.csr_matrix((W_board.shape[0], len(C_sys) - size))], format='csr')
        return K_sys, C_sys, Q_col, amb_g, aux_idx, bdr, W_sys, Q_sys

    K, C, Q, ambient_g, aux, border, W, Q_ext_unit = build_system(Q_unit_board)
    aux_map = {name: idx for name, idx in zip(info['aux_names'], aux)}

    def factor(A, bdr=border):
        return Bordered(A, bdr) if bdr else fvm.lu_factor(A)

    P = None
    if d.get('focus', 0):
        if is_nl:
            notes.append('非线性电热耦合模式下自动关闭局部降阶（Focus），以确保全板局部温度场守恒。')
        else:
            from focus import build
            P = build(net, d, info, len(C) - size)
            K = (P.T @ (K @ P)).tocsc()
            K = ((K + K.T) * 0.5).tocsc()
            C = P.T @ C
            Q = P.T @ Q
            W = W @ P
            ambient_g = P.T @ ambient_g
            aux = [i - size + P.shape[1] - (P.shape[0] - size) for i in aux]
            check(
                np.allclose(
                    Q.sum(axis=0),
                    np.ones(Q.shape[1]) if d['mode'] == 'unit' else sum(r[6] for r in d['sources']),
                    rtol=1e-10,
                    atol=1e-10,
                ),
                '降阶后热源功率不守恒',
            )

    if d.get('auditOnly'):
        from via_review import scan
        info['viaReview'] = scan(p, net, d, info)
        info.update(estimateMB=round(estimate / 1e6), actual_grid=[dx, dy])
        return info

    amb = float(d['ambient'])
    nl_log = None
    final_powers = [float(r[6]) for r in d['sources']]

    # --- Steady-state solve (linear or Picard nonlinear) ---
    if is_nl:
        tol_T = float(nl_cfg.get('tolT', 0.02))
        tol_P = float(nl_cfg.get('tolP', 0.001))
        max_iter = int(nl_cfg.get('maxIter', 50))
        relax = float(nl_cfg.get('relax', 0.5))
        t_limit = float(nl_cfg.get('tLimitC', 175.0))
        p_models = nl_cfg.get('powerModels') or {}

        theta = np.zeros((len(C), 1), dtype=float)
        prev_p = np.array([float(r[6]) for r in d['sources']], dtype=float)
        prev_dT = float('inf')
        grow_streak = 0
        converged = False
        status = 'not_converged'
        last_dT = 0.0
        last_dP = 0.0
        last_bal_pct = 0.0
        fb_temps = np.full(len(d['sources']), amb)
        eff_h_info = {}
        iter_used = 0
        fit_warns = []

        for it in range(1, max_iter + 1):
            iter_used = it
            T_vec_C = theta[:, 0] + amb
            T_layers_C = T_vec_C[:size].reshape(net.nl, ny, nx)[:b.layers]
            shell_in_C = float(T_vec_C[aux_map['Shell_in']]) if 'Shell_in' in aux_map else None

            eff_h_info = apply_nonlinear_state(net, base_state, T_layers_C, d, shell_in_C=shell_in_C)
            powers, fb_temps, fit_warns = eval_component_powers(
                d['sources'], p_models, T_vec_C, Q_unit_board, aux_map, amb
            )
            saved_notes = len(info['notes'])
            K, C, Q, ambient_g, aux, border, W, Q_ext_unit = build_system(Q_unit_board, powers)
            del info['notes'][saved_notes:]

            theta_new = factor(K, border).solve(Q)
            unrelaxed_dT = float(np.max(np.abs(theta_new - theta)))
            rel_dP = float(np.max(np.abs(powers - prev_p)) / max(float(np.max(np.abs(powers))), 1e-6))
            q_sum = max(float(Q.sum()), 1e-9)
            bal_err = float(np.max(np.abs(ambient_g @ theta_new - Q.sum(0))))
            bal_pct = 100.0 * bal_err / q_sum

            last_dT, last_dP, last_bal_pct = unrelaxed_dT, rel_dP, bal_pct
            max_T_C = float(np.max(theta_new) + amb)

            if max_T_C > t_limit + 50.0 or not np.isfinite(max_T_C):
                status = 'thermal_runaway_risk'
                theta = theta_new
                prev_p = powers
                break

            if unrelaxed_dT > prev_dT * 1.15 and it > 3:
                grow_streak += 1
                relax = max(0.15, relax * 0.7)
            else:
                grow_streak = 0

            if grow_streak >= 6 and np.any(powers > np.array([float(r[6]) for r in d['sources']]) * 1.5):
                status = 'thermal_runaway_risk'
                theta = relax * theta_new + (1.0 - relax) * theta
                prev_p = powers
                break

            theta = relax * theta_new + (1.0 - relax) * theta
            prev_p = powers
            prev_dT = unrelaxed_dT

            if unrelaxed_dT <= tol_T and rel_dP <= tol_P and bal_pct <= 0.1:
                converged = True
                status = 'limit_exceeded' if max_T_C > t_limit else 'converged'
                break

        steady = theta
        final_powers = prev_p.tolist()
        for fw in dict.fromkeys(fit_warns):
            notes.append(fw)
        if status == 'thermal_runaway_risk':
            notes.append(f'检测到正反馈热失控风险（第 {iter_used} 轮未稳定，请降低功耗或加强散热）。')
        elif status == 'limit_exceeded':
            notes.append(f'求解收敛，但最高温度超过设定限值 {t_limit:.1f} °C。')
        elif not converged:
            notes.append(f'Picard 迭代 {iter_used} 轮后未达容差（末轮 ΔT = {last_dT:.4f} K），请检查温漂系数。')
        nl_log = dict(
            enabled=True,
            iterations=iter_used,
            converged=converged,
            status=status,
            max_dT_K=round(last_dT, 5),
            rel_dP_pct=round(last_dP * 100.0, 4),
            balance_pct=round(last_bal_pct, 5),
            final_powers_W=[round(x, 5) for x in final_powers],
            feedback_temps_C=[round(float(x), 3) for x in fb_temps],
            eff_h=eff_h_info,
        )
    else:
        steady = factor(K, border).solve(Q)

    info['nonlinear_log'] = nl_log
    info['aux_steady'] = steady[aux].T.tolist()
    info['power_W'] = Q.sum(axis=0).tolist()
    info['residual_W'] = float(np.max(abs(K @ steady - Q)))
    info.update(
        steady=(W @ steady).T.tolist(),
        balance=float(np.max(abs(ambient_g @ steady - Q.sum(0)))),
        runMode=run_mode,
        nonlinearMode=is_nl,
    )

    def extract_all_layers(state):
        if d.get('checkOnly'):
            return None, None
        full = P @ state if P is not None else state
        arr = full[:size].reshape(net.nl, ny, nx, -1)[:b.layers].transpose(3, 0, 1, 2).astype(np.float32)
        fluxes = [_compute_boundary_flux(net, full[:size, j], b, amb) for j in range(full.shape[1])]
        return arr, fluxes

    field_moments = []
    flux_moments = []
    moment_labels = []

    arr0, flux0 = extract_all_layers(steady)
    if arr0 is not None:
        field_moments.append(arr0)
        flux_moments.append(flux0)
        moment_labels.append('持续发热稳态')

    if run_mode == 'steady':
        info.update(
            t=[0.0, 1.0],
            z=[[[0.0] * len(d['probes']) for _ in range(Q.shape[1])], info['steady']],
            aux=[[[0.0] * len(aux) for _ in range(Q.shape[1])], info['aux_steady']],
            transient_balance_W=info['balance'],
            moment_labels=moment_labels,
            boundary_flux=flux_moments,
            maps=[],
        )
        if field_moments:
            stacked = np.stack(field_moments, axis=0)
            LAST_FIELD_BYTES = stacked.tobytes()
            info['fields_meta'] = dict(
                moments=int(stacked.shape[0]),
                cases=int(stacked.shape[1]),
                layers=int(stacked.shape[2]),
                ny=int(stacked.shape[3]),
                nx=int(stacked.shape[4]),
                dtype='float32',
            )
        return info

    steps = int(vals([d['steps']], 4, 60)[0])
    check(steps == d['steps'], '时间步数必须为整数')
    x = np.zeros_like(Q)
    time = [0.0]
    extra = [x[aux].T.tolist()]
    z = [(W @ x).T.tolist()]
    loss = ambient_g @ x
    energy_error = 0.0

    def audit(before, after, out, src_col, dt_val):
        sink = ambient_g @ after
        err = (C / dt_val) @ (after - before) + 0.5 * (out + sink) - src_col.sum(axis=0)
        return sink, float(np.max(abs(err)))

    def advance_segment(duration, Q_seg, n_steps, is_first_seg=False, seg_power_scale=None):
        nonlocal x, loss, energy_error, K, C, ambient_g, aux, border, W, Q_ext_unit
        if duration <= 0:
            return
        count = (
            max(2, int(np.ceil(np.log2(duration / 0.01 + 1))))
            if is_first_seg or run_mode == 'pulse'
            else max(1, min(3, int(np.ceil(np.log2(duration / 0.05 + 1)))))
        )
        start = time[-1]
        for stage in range(count):
            dt = duration * (2 ** stage) / (((2 ** count) - 1) * n_steps)
            if is_nl:
                T_vec_C = x[:, 0] + amb
                T_layers_C = T_vec_C[:size].reshape(net.nl, ny, nx)[:b.layers]
                shell_in_C = float(T_vec_C[aux_map['Shell_in']]) if 'Shell_in' in aux_map else None
                apply_nonlinear_state(net, base_state, T_layers_C, d, shell_in_C=shell_in_C)
                p_models = nl_cfg.get('powerModels') or {}
                powers, _, _ = eval_component_powers(d['sources'], p_models, T_vec_C, Q_unit_board, aux_map, amb)
                if seg_power_scale is not None:
                    powers = powers * seg_power_scale
                elif Q_seg.sum() == 0:
                    powers = np.zeros_like(powers)
                saved_n = len(info['notes'])
                K, C, Q_cur, ambient_g, aux, border, W, Q_ext_unit = build_system(Q_unit_board, powers)
                del info['notes'][saved_n:]
                src_col = Q_cur
                loss = ambient_g @ x
            else:
                src_col = Q_seg
            D = sp.diags(C / dt)
            lu = factor((D + 0.5 * K).tocsc(), border)
            B = (D - 0.5 * K).tocsr()
            for i in range(n_steps):
                before = x
                if is_nl and i > 0:
                    T_vec_s = x[:, 0] + amb
                    p_models = nl_cfg.get('powerModels') or {}
                    step_p, _, _ = eval_component_powers(d['sources'], p_models, T_vec_s, Q_unit_board, aux_map, amb)
                    if seg_power_scale is not None:
                        step_p = step_p * seg_power_scale
                    elif Q_seg.sum() == 0:
                        step_p = np.zeros_like(step_p)
                    src_step = Q_ext_unit @ step_p.reshape(-1, 1)
                    if P is not None:
                        src_step = P.T @ src_step
                    if nl_log is not None:
                        nl_log['transient_end_powers_W'] = [round(float(v), 5) for v in step_p]
                else:
                    src_step = src_col
                    if is_nl and nl_log is not None:
                        nl_log['transient_end_powers_W'] = [round(float(v), 5) for v in powers]
                if stage == 0 and i == 0:
                    mid = lu.solve((C / dt)[:, None] * x + 0.5 * src_step)
                    x = lu.solve((C / dt)[:, None] * mid + 0.5 * src_step)
                    loss, err = audit(before, x, ambient_g @ mid, src_step, dt)
                else:
                    x = lu.solve(B @ x + src_step)
                    loss, err = audit(before, x, loss, src_step, dt)
                energy_error = max(energy_error, err)
                extra.append(x[aux].T.tolist())
                time.append(time[-1] + dt)
                z.append((W @ x).T.tolist())
            del lu
        time[-1] = start + duration

    if run_mode == 'pulse':
        vals([d['heat']], 0.001, 1e6)
        vals([d['cool']], 0, 1e6)
        if d['heat'] > 0:
            advance_segment(float(d['heat']), Q, steps, is_first_seg=True)
            arr_h, flux_h = extract_all_layers(x)
            if arr_h is not None:
                field_moments.append(arr_h)
                flux_moments.append(flux_h)
                moment_labels.append('加热结束')
        if d['cool'] > 0:
            advance_segment(float(d['cool']), np.zeros_like(Q), steps, is_first_seg=True)
            arr_c, flux_c = extract_all_layers(x)
            if arr_c is not None:
                field_moments.append(arr_c)
                flux_moments.append(flux_c)
                moment_labels.append('冷却结束')
    else:
        if run_mode == 'multistage':
            sched = _parse_multistage_events(d)
        else:
            sched, _ = _build_periodic_schedule(d, notes)
        base_p = np.array([max(float(s[6]), 1e-9) for s in d['sources']], dtype=float)
        peak_state = None
        peak_max = -1.0
        for seg_i in range(len(sched) - 1):
            t0, pvec = sched[seg_i]
            t1, _ = sched[seg_i + 1]
            dur = t1 - t0
            Q_seg = Q_ext_unit @ pvec.reshape(-1, 1)
            if P is not None:
                Q_seg = P.T @ Q_seg
            seg_steps = max(4, min(steps, 12))
            advance_segment(dur, Q_seg, seg_steps, is_first_seg=(seg_i == 0), seg_power_scale=(pvec / base_p))
            cur_max = float(np.max(x))
            if cur_max > peak_max:
                peak_max = cur_max
                peak_state = x.copy()
        if peak_state is not None:
            arr_p, flux_p = extract_all_layers(peak_state)
            if arr_p is not None:
                field_moments.append(arr_p)
                flux_moments.append(flux_p)
                moment_labels.append('峰值时刻')
        arr_e, flux_e = extract_all_layers(x)
        if arr_e is not None:
            field_moments.append(arr_e)
            flux_moments.append(flux_e)
            moment_labels.append('工况结束')

    if len(d.get('probes') or []) > 0 and np.min(z) < -1e-6:
        notes.append('出现负温升，请关闭局部降阶并加倍时间步数复核，勿直接用于设计。')

    info.update(
        t=time,
        z=z,
        aux=extra,
        transient_balance_W=energy_error,
        moment_labels=moment_labels,
        boundary_flux=flux_moments,
        maps=[],
    )
    if field_moments:
        stacked = np.stack(field_moments, axis=0)
        LAST_FIELD_BYTES = stacked.tobytes()
        info['fields_meta'] = dict(
            moments=int(stacked.shape[0]),
            cases=int(stacked.shape[1]),
            layers=int(stacked.shape[2]),
            ny=int(stacked.shape[3]),
            nx=int(stacked.shape[4]),
            dtype='float32',
        )
    return info
