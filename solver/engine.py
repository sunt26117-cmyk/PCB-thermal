"""Linear and nonlinear board thermal port analysis. All public dimensions in mm except cu/plating (um)."""
import base64
from functools import lru_cache
import re
import numpy as np
import scipy.sparse as sp
from intake import candidates, attach_pins, combined_drills, extract_silkscreen, build_components
from port_area import contact
from nonlinear_step import (
    PicardStepper,
    solve_steady_picard,
    advance_linear_cn_step,
    thermal_status,
    is_fuse_status,
    evaluate_verdict,
)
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


@lru_cache(maxsize=1)
def _parse_artwork(files, edge):
    return ([gerber.parse_layer(text, name) for name, text in files],
            gerber.read_outline(edge) if edge else None)


@lru_cache(maxsize=1)
def _import_artwork(files, edge, drill, pth, cell, pixel):
    import json
    layers, outline = _parse_artwork(files, edge)
    messages = []
    drills = combined_drills(json.loads(drill), pth, layers, messages) if drill else []
    imp = copper.import_copper(layers, outline, drills, cell_mm=cell, pixel_mm=pixel or None)
    return imp, drills, messages


def _mesh_rings(edge, drills, box):
    origin = np.asarray(box[:2])
    outer = edge.polygons[0].outer if edge else [
        box[:2], (box[2], box[1]), box[2:], (box[0], box[3])]
    rings = [np.asarray(outer, float)]
    if edge:
        rings.extend(np.asarray(h, float) for h in edge.polygons[0].holes)
    for drill in drills:
        for hole in drill.holes:
            if not hole.is_slot:
                continue
            direction = np.arctan2(hole.y_end - hole.y, hole.x_end - hole.x)
            angles = direction + np.linspace(-np.pi / 2, np.pi / 2, 33)
            arc = hole.diameter / 2 * np.column_stack((np.cos(angles), np.sin(angles)))
            rings.append(np.vstack((arc + (hole.x_end, hole.y_end), (hole.x, hole.y) - arc)))
    return tuple((ring - origin) * 0.001 for ring in rings) if len(rings) > 1 else ()


def board(d, meta=None, artwork=None):
    cu = vals(d['cu'], 1, 500)
    L = len(cu)
    check(2 <= L <= 12, '请输入 2 至 12 层铜厚')
    h, cell = vals([d['thick'], d['cell']], 0.1, 10)
    files = d.get('files', [])
    notes = []
    if files:
        import json
        check(len(files) == L, '铜层文件数与铜厚数量不符')
        file_key = tuple((a['name'], a['text']) for a in files)
        edge_text = d['edge']['text'] if d.get('edge') else None
        layers, edge = _parse_artwork(file_key, edge_text)
        pixel = d.get('rasterMM', 0)
        if pixel:
            vals([pixel], 0.005, 0.2)
            check(pixel <= cell / 10 + 1e-9, '锁定的铜图像素太粗，请设为最细网格的 1/10 或更小')
            if pixel > min([t for t in (a.thinnest_feature_mm() for a in layers) if t] or [1]):
                notes.append('铜图像素大于最小图元，请减小像素或恢复自动')
        drill = json.dumps(d['drill'], sort_keys=True) if d.get('drill') else None
        imp, drills, warnings = _import_artwork(file_key, edge_text, drill, d.get('pth'), cell, pixel)
        notes.extend(warnings)
        notes.extend(msg for msg in imp.warnings if 'routed slots' not in msg and 'cut-outs' not in msg)
        if artwork is not None:
            artwork.update(gerber_layers=layers, edge_outline=edge, board_box_mm=imp.box_mm)
        check(not any('blind' in n for n in notes), '不支持盲埋孔，请检查钻孔文件')
        p = imp.to_problem(thickness_mm=h)
        p.board.mesh_rings = _mesh_rings(edge, drills, imp.box_mm)
        if p.board.mesh_rings:
            notes.append('已计入内轮廓及直线槽孔的开口与侧壁，槽端以折线近似，未计槽壁镀铜。')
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
    if d.get('kcu') is not None:
        b.materials.k_copper = float(vals([d['kcu']], 50, 500)[0])
    gaps = d['gaps'] or [(h - sum(cu) * 0.001) / (L - 1)] * (L - 1)
    check(
        len(gaps) == L - 1 and abs(sum(gaps) + sum(cu) * 0.001 - h) < 0.0005,
        '介质厚度数量应等于层数减一，介质与铜厚之和须等于板厚',
    )
    b.dielectrics = [Dielectric(x * 0.001, 'FR4', kz, kxy, rho, cp) for x in vals(gaps, 0.001, 10)]
    from pcbthermal.model import via_fill_k
    for row in d.get('vias', []):
        if isinstance(row, dict):
            x, y, diameter = vals([row['x_mm'], row['y_mm'], row.get('diameter_mm', 0.3)], 0, 500)
            fill_k = float(vals([row.get('fill_k_w_per_mk', row.get('fill_k', via_fill_k(row.get('fill'))))], 0, 500)[0])
            p.add_via(x, y, diameter, filled=bool(row.get('filled')), fill_k=fill_k,
                      fill=str(row.get('fill', '')), name=str(row.get('name', '')))
        else:
            p.add_via(*vals(row[:3], 0, 500), filled=bool(row[3]) if len(row) > 3 else False,
                      fill_k=float(vals([row[4]], 0, 500)[0]) if len(row) > 4 else 0.)
    for via in p.vias:
        check(via.diameter > 0 and 0 <= via.x <= b.width and 0 <= via.y <= b.height,
              '过孔直径或位置无效')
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
        face_context=net._face_reference,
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


def check_budget(problem, d, layers, nx, ny, extra=0):
    cells = nx * ny
    ports = len(d.get('sources', []))
    auxiliary = sum(len(branch) for branch in (d.get('packages') or {}).values())
    auxiliary += sum(bool(block.get('dynamic')) for block in d.get('heatsinkBlocks', []))
    if (d.get('environment') or {}).get('mode', 'bare') != 'bare':
        auxiliary += 3
    nodes = cells * layers + auxiliary
    spacing = 1000 * min(problem.board.width / nx, problem.board.height / ny)
    # Both time steppers release the previous factor before refactoring.
    factor = 1.0 if d.get('runMode') == 'steady' else 1.3
    estimate = memory.estimate_bytes('fvm', nodes, cells, factor=factor,
                                     via_footprint_cells=memory.via_cells(problem, spacing))
    frames = 0 if d.get('checkOnly') or d.get('fields') is False else (1 if d.get('runMode') == 'steady' else 3)
    cases = ports if d.get('mode') == 'unit' else 1
    estimate += memory.copper_run_bytes(problem) + extra + nodes * (24 * ports + 12 * frames * cases)
    available = memory.available_bytes(include_commit=True)
    limit = min(memory.limit_bytes(), (available if available is not None else 8e9) * 0.8)
    if np.dtype(np.intp).itemsize == 4:
        limit = min(limit, 1_600_000_000)
    check(estimate < limit, f'预计 {nodes} 个矩阵节点，内存 {estimate/1e9:.2f} GB 超出预算 {limit/1e9:.2f} GB，请调粗网格')
    return int(estimate)


def prepare(d, preview=False):
    artwork = dict(gerber_layers=None, edge_outline=None, board_box_mm=None)
    cfg = d.get('nonlinear') or {}
    if not preview:
        check(1 <= len(d.get('sources') or []) <= 24 and len(d.get('probes') or []) <= 24, '热源或测点数量无效')
    if cfg.get('enabled'):
        vals([cfg.get('tolT', 0.02), cfg.get('tolP', 0.001)], 1e-14, 100)
        vals([cfg.get('relax', 0.5)], 1e-6, 1)
        vals([cfg.get('maxIter', 50)], 1, 1000)
        check(int(cfg.get('maxIter', 50)) == cfg.get('maxIter', 50), '迭代上限必须为整数')
        for model in (cfg.get('powerModels') or {}).values():
            for key in ('alpha', 'beta', 'tRef', 'p0', 'pCond', 'pSw', 'pOther'):
                if key in model:
                    check(np.isfinite(float(model[key])), '功耗参数必须为有限数值')
        vals([cfg.get('tLimitC', 175)], -100, 2000)
    meta = {}
    p, notes = board(d, meta if preview else None, artwork)
    b = p.board
    w, h = b.width * 1000, b.height * 1000
    cell = d['cell']
    check(w * h / cell ** 2 * b.layers < 650000, '网格过密，请增大单元尺寸')
    # Guard before allocating dense coverage and copper masks in unknowns().
    check_budget(p, d, b.layers, max(2, round(w / cell)), max(2, round(h / cell)))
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

    estimate = check_budget(p, d, L, nx, ny)
    info['estimated_bytes'] = estimate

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
    if net.nl != L:
        estimate = info['estimated_bytes'] = check_budget(p, d, net.nl, nx, ny)
    info['nodes'] = net.K.shape[0]
    dx, dy = w / nx, h / ny
    masks = {}
    copper_only = bool(d.get('copperOnly', False))

    def weights(row):
        name, l, x, y, a, c, *_ = row
        poly = np.array([[x - a / 2, y - c / 2], [x + a / 2, y - c / 2], [x + a / 2, y + c / 2], [x - a / 2, y + c / 2]]) * 0.001
        check(part_board_share(poly, b.width, b.height, net.mesh_polygon) > 0.99, name + ' 区域超出有效板框')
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
        via_count = sum(
            1 for v in p.vias
            if (x - a / 2 - 1e-6) <= v.x * 1000.0 <= (x + a / 2 + 1e-6)
            and (y - c / 2 - 1e-6) <= v.y * 1000.0 <= (y + c / 2 + 1e-6)
        )
        port_warns = []
        if d.get('files') and abs(actual - frac) > 0.1:
            port_warns.append(f'铜图/网格差 {abs(actual - frac) * 100:.1f}%')
        if actual < 0.5:
            port_warns.append('铜覆盖 <50%')
        if span < 3:
            port_warns.append('短边 <3 格')
        if role == 'source' and via_count == 0 and len(p.vias) > 0:
            port_warns.append('框内无过孔')
        info['ports'].append(dict(
            role=role,
            name=name,
            layer=int(l),
            power_W=float(row[6]) if role == 'source' and len(row) > 6 else None,
            area_mm2=round(float(a * c), 3),
            cells=round(float(span), 2),
            fill=round(float(frac), 4),
            raw=round(float(actual), 4),
            copperOnly=used_copper_overlap,
            via_count=int(via_count),
            warnings=port_warns,
        ))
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

    check(np.isfinite(net.C).all() and (net.C >= 0).all(), '热容无效')
    check(d['mode'] in ('load', 'unit'), '未知激励模式')
    check(np.allclose(Q_unit_board.sum(axis=0), 1, atol=1e-10, rtol=0), '热源分配未归一化')

    run_mode = d.get('runMode', 'pulse')
    check(run_mode in ('steady', 'pulse', 'multistage', 'periodic'), '未知运行工况模式')
    is_nl = has_nonlinear(d)
    if is_nl and d['mode'] == 'unit':
        raise ValueError('非线性电热耦合模式禁用 1 W 线性叠加，请切换至“同时发热”模式直接求解实际功耗')
    if run_mode in ('multistage', 'periodic') and d['mode'] == 'unit':
        raise ValueError('多段功耗与周期脉冲直算模式请切换至“同时发热”模式')

    return dict(prob=p, net=net, info=info, notes=notes, w=w, h=h, nx=nx, ny=ny,
                Q_unit_board=Q_unit_board, W_board=W_board, estimate=estimate,
                base_state=_build_base_state(net, d), **artwork)


def run(d, preview=False):
    global LAST_FIELD_BYTES
    LAST_FIELD_BYTES = None
    context = prepare(d, preview)
    if preview:
        return context
    return solve_prepared(d, context)


def solve_prepared(d, context, observer=None):
    global LAST_FIELD_BYTES
    p = context['prob']
    net = context['net']
    b = net.problem.board
    nx, ny = net.nx, net.ny
    Q_unit_board, W_board = context['Q_unit_board'], context['W_board']
    info = dict(context['info'], notes=list(context['notes']))
    notes = info['notes']
    estimate = context['estimate']
    dx, dy = context['w'] / nx, context['h'] / ny
    is_nl = has_nonlinear(d)
    run_mode = d.get('runMode', 'pulse')
    size = net.K.shape[0]
    base_state = context['base_state']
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

    # --- Steady-state solve (linear or shared Picard nonlinear) ---
    if is_nl:
        t_limit = float(nl_cfg.get('tLimitC', 175.0))
        p_models = nl_cfg.get('powerModels') or {}

        theta0 = np.zeros((len(C), 1), dtype=float)
        init_p = np.array([float(r[6]) for r in d['sources']], dtype=float)
        if observer is not None and observer.steady_override is not None:
            init_p = observer.steady_override.copy()

        def _global_picard_step(cur_theta, _it):
            nonlocal K, C, Q, ambient_g, aux, border, W, Q_ext_unit
            T_vec_C = cur_theta[:, 0] + amb
            T_layers_C = T_vec_C[:size].reshape(net.nl, ny, nx)[:b.layers]
            shell_in_C = float(T_vec_C[aux_map['Shell_in']]) if 'Shell_in' in aux_map else None

            eff_h_step = apply_nonlinear_state(
                net, base_state, T_layers_C, d, shell_in_C=shell_in_C,
                air_C=T_vec_C[aux_map['Air']] if 'Air' in aux_map else None,
            )
            powers, fb_t, f_warns = eval_component_powers(
                d['sources'], p_models, T_vec_C, Q_unit_board, aux_map, amb
            )
            if observer is not None and observer.steady_override is not None:
                powers[observer.indices] = observer.steady_override[observer.indices]
            saved_notes = len(info['notes'])
            K, C, Q, ambient_g, aux, border, W, Q_ext_unit = build_system(Q_unit_board, powers)
            del info['notes'][saved_notes:]

            theta_new = factor(K, border).solve(Q) if border else fvm.direct_solve(K, Q)
            return dict(
                theta_new=theta_new,
                powers=powers,
                q_sum=max(float(Q.sum()), 1e-9),
                fb_temps=fb_t,
                fit_warns=f_warns,
                eff_h_info=eff_h_step,
            )

        def _global_picard_conv(relaxed_theta, _powers, _dT, _dP, step_info):
            bal_err = float(np.max(np.abs(ambient_g @ relaxed_theta - Q.sum(0))))
            return bal_err <= max(1e-8, 0.001 * step_info['q_sum'])

        pic_res = solve_steady_picard(theta0, init_p, nl_cfg, amb, _global_picard_step, _global_picard_conv)
        steady = pic_res['theta']
        final_powers = pic_res['powers'].tolist()
        iter_used = pic_res['iterations']
        converged = pic_res['converged']
        status = pic_res['status']
        max_T_C = pic_res['peak_C']
        last_dT = pic_res['max_dT_K']
        last_dP = pic_res['rel_dP']
        q_sum = pic_res['info'].get('q_sum', max(float(Q.sum()), 1e-9))
        fb_temps = pic_res['info'].get('fb_temps', np.full(len(d['sources']), amb))
        fit_warns = pic_res['info'].get('fit_warns', [])
        eff_h_info = pic_res['info'].get('eff_h_info', {})

        for fw in dict.fromkeys(fit_warns):
            notes.append(fw)
        if status == 'extreme_temp_fuse':
            notes.append(f'触发极端高温熔断（峰值 {max_T_C:.1f} °C，第 {iter_used} 轮停止，请检查热源密度/边界/物性）。')
        elif status == 'thermal_runaway_risk':
            notes.append(f'检测到正反馈热失控熔断（第 {iter_used} 轮未稳定，请降低功耗或加强散热）。')
        elif status == 'non_finite':
            notes.append(f'第 {iter_used} 轮迭代出现非有限数值，已触发熔断停止求解。')
        elif status == 'limit_exceeded':
            notes.append(f'求解正常收敛，但最高温度超过设定限值 {t_limit:.1f} °C（已按“超限”判定）。')
        elif not converged:
            notes.append(f'Picard 迭代 {iter_used} 轮后未达容差（末轮 ΔT = {last_dT:.4f} K），请检查温漂系数。')
        nl_log = dict(
            enabled=True,
            iterations=iter_used,
            converged=converged,
            status=status,
            peak_C=max_T_C,
            max_dT_K=round(last_dT, 5),
            rel_dP_pct=round(last_dP * 100.0, 4),
            balance_pct=100 * float(np.max(np.abs(ambient_g @ steady - Q.sum(0)))) / q_sum,
            final_powers_W=[round(x, 5) for x in final_powers],
            feedback_temps_C=[round(float(x), 3) for x in fb_temps],
            eff_h=eff_h_info,
        )
    else:
        steady = factor(K, border).solve(Q)

    check(np.isfinite(steady).all(), '稳态求解失败，存在非有限温度')
    if observer is not None:
        observer.steady(steady[:, 0], aux_map, np.asarray(final_powers), nl_log)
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
        if d.get('checkOnly') or d.get('fields') is False:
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

    def _build_verdict_meta(peak_rise_board, aux_matrix=None, converged_flag=True, stop_reason_val='completed', fuse_flag=False):
        t_lim = float(nl_cfg.get('tLimitC', 175.0))
        has_tj = any(nm.startswith('Tj_') for nm in info.get('aux_names', []))
        peak_ref = amb + float(peak_rise_board)
        if has_tj and aux_matrix is not None:
            tj_ids = [i for i, nm in enumerate(info['aux_names']) if nm.startswith('Tj_')]
            arr_aux = np.asarray(aux_matrix, dtype=float)
            if arr_aux.size and tj_ids:
                peak_tj = amb + float(np.max(arr_aux[..., tj_ids]))
                peak_ref = max(peak_ref, peak_tj)
        verdict = evaluate_verdict(
            peak_ref, t_lim, converged=converged_flag, stop_reason=stop_reason_val,
            has_cauer_tj=has_tj, fuse=fuse_flag
        )
        rss = memory.peak_rss_bytes()
        verdict['refinement_status'] = 'not_enabled'
        verdict['perf'] = dict(
            peak_os_mb=round(rss / (1024.0 * 1024.0), 3) if rss is not None else None,
            peak_python_mb=None,
            memory_scope='native_process_peak' if rss is not None else 'wasm_python_tracemalloc',
        )
        return verdict

    if run_mode == 'steady':
        steady_fuse = bool(nl_log and is_fuse_status(nl_log.get('status')))
        steady_conv = True if not nl_log else bool(nl_log.get('converged'))
        steady_reason = (nl_log['status'] if steady_fuse else ('completed' if steady_conv else 'not_converged')) if nl_log else 'completed'
        peak_board_rise = float(np.max(steady[:size])) if steady.size else 0.0
        info.update(_build_verdict_meta(peak_board_rise, info['aux_steady'], steady_conv, steady_reason, steady_fuse))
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
    if observer is not None and observer.initial is not None:
        initial = np.asarray(observer.initial).ravel()
        count = min(initial.size, len(x))
        x[:count, 0] = initial[:count]
    time = [0.0]
    extra = [x[aux].T.tolist()]
    z = [(W @ x).T.tolist()]
    loss = ambient_g @ x
    energy_error = 0.0

    stepper = None
    if is_nl:
        stepper = PicardStepper(net, base_state, d, Q_unit_board, aux_map)
        nl_log['transient'] = stepper.log

    def audit(before, after, out, src_col, dt_val):
        sink = ambient_g @ after
        err = (C / dt_val) @ (after - before) + 0.5 * (out + sink) - src_col.sum(axis=0)
        return sink, float(np.max(abs(err)))

    def advance_segment(duration, Q_seg, n_steps, is_first_seg=False, seg_power_scale=None):
        nonlocal x, loss, energy_error
        if duration <= 0:
            return
        count = (
            max(2, int(np.ceil(np.log2(duration / 0.01 + 1))))
            if is_first_seg or run_mode == 'pulse'
            else max(1, min(3, int(np.ceil(np.log2(duration / 0.05 + 1)))))
        )
        start = time[-1]
        if observer is not None:
            observer.start(start, x[:, 0])
        for stage in range(count):
            dt = duration * (2 ** stage) / (((2 ** count) - 1) * n_steps)
            lu = None
            B = None
            if not is_nl:
                D = sp.diags(C / dt)
                lu = factor((D + 0.5 * K).tocsc(), border)
                B = (D - 0.5 * K).tocsr()
            try:
                for i in range(n_steps):
                    before = x
                    startup = stage == 0 and i == 0
                    if is_nl:
                        forced = observer.forced(time[-1] + 0.5 * dt) if observer is not None else None
                        state, applied, _ = stepper.advance(x[:, 0], time[-1], dt, seg_power_scale, startup, forced=forced)
                        x = state[:, None]
                        err = stepper.log['max_balance_W']
                        nl_log['transient_end_powers_W'] = applied.tolist()
                        if d.get('recordPowerHistory'):
                            nl_log.setdefault('step_powers_W', []).append(applied.tolist())
                    else:
                        x, audit_state, _ = advance_linear_cn_step(
                            lu, C, before, Q_seg, dt, startup=startup, B_mat=B
                        )
                        out_loss = ambient_g @ audit_state if startup else loss
                        loss, err = audit(before, x, out_loss, Q_seg, dt)
                    energy_error = max(energy_error, err)
                    extra.append(x[aux].T.tolist())
                    time.append(time[-1] + dt)
                    z.append((W @ x).T.tolist())
                    if observer is not None:
                        observer.step(time[-1], x[:, 0], applied if is_nl else None)
            finally:
                lu = None
                B = None
        time[-1] = start + duration
        if observer is not None:
            observer.finish(time[-1], x[:, 0])

    try:
        if run_mode == 'pulse':
            vals([d['heat']], 0.001, 1e6)
            vals([d['cool']], 0, 1e6)
            if d['heat'] > 0:
                advance_segment(float(d['heat']), Q, steps, is_first_seg=True, seg_power_scale=1.0)
                arr_h, flux_h = extract_all_layers(x)
                if arr_h is not None:
                    field_moments.append(arr_h)
                    flux_moments.append(flux_h)
                    moment_labels.append('加热结束')
            if d['cool'] > 0:
                advance_segment(float(d['cool']), np.zeros_like(Q), steps, is_first_seg=True, seg_power_scale=0.0)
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
    except Exception:
        LAST_FIELD_BYTES = None
        raise
    finally:
        if stepper is not None:
            stepper.close()

    if is_nl:
        nl_log['peak_C'] = max(nl_log['peak_C'], stepper.log['peak_C'])
    if is_nl:
        t_stat = thermal_status(stepper.log['peak_C'], nl_cfg)
        if is_fuse_status(t_stat):
            notes.append(f"瞬态峰值 {stepper.log['peak_C']:.2f} °C 触发熔断条件 ({t_stat})。")
            nl_log['status'] = t_stat
        elif t_stat == 'limit_exceeded':
            notes.append(f"瞬态峰值 {stepper.log['peak_C']:.2f} °C 超过设定温度限值（已按“超限”判定）。")
            if nl_log['status'] == 'converged':
                nl_log['status'] = 'limit_exceeded'
    if len(d.get('probes') or []) > 0 and np.min(z) < -1e-6:
        notes.append('出现负温升，请关闭局部降阶并加倍时间步数复核，勿直接用于设计。')

    peak_tr_rise = float(np.max(steady[:size])) if steady.size else 0.0
    for arr_m in field_moments:
        if arr_m.size:
            peak_tr_rise = max(peak_tr_rise, float(np.max(arr_m)))
    tr_fuse = bool(nl_log and is_fuse_status(nl_log.get('status')))
    tr_conv = True if not nl_log else bool(nl_log.get('converged'))
    tr_reason = (nl_log['status'] if tr_fuse else ('completed' if tr_conv else 'not_converged')) if nl_log else 'completed'
    info.update(_build_verdict_meta(peak_tr_rise, [info['aux_steady'], *extra], tr_conv, tr_reason, tr_fuse))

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
