"""Linear and nonlinear board thermal port analysis. All public dimensions in mm except cu/plating (um)."""
import base64
import sys
from functools import lru_cache
import re
import numpy as np
import scipy.sparse as sp
from intake import candidates, attach_pins, combined_drills, extract_silkscreen, build_components
from port_area import contact
from source_pads import apply_pads, mark_envelopes, path_nodes, PathFlows
from nonlinear_step import (
    PicardStepper,
    solve_steady_picard,
    advance_linear_cn_step,
    thermal_status,
    is_fuse_status,
    evaluate_verdict,
)
from thermal_ports import extend, Bordered, contacts
from pcbthermal import fvm, gerber, copper, memory
import progress
from pcbthermal.geometry import part_weights, exact_coverage, part_board_share
from pcbthermal.model import Problem, Dielectric, load_stackup_templates
from physics_nonlinear import (
    apply_nonlinear_state,
    build_tim_occlusion_masks,
    eval_component_powers,
    has_nonlinear,
    table_feedback,
    validate_power_table,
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


def _ring_contained_in_any(ring, existing_holes):
    """Return True if all vertices (and centroid) of `ring` already lie inside one of `existing_holes`."""
    if not existing_holes:
        return False
    from pcbthermal.geometry import points_in_polygon
    pts = np.vstack((ring, ring.mean(axis=0, keepdims=True)))
    for h in existing_holes:
        lo = h.min(axis=0)
        hi = h.max(axis=0)
        if np.all((pts[:, 0] >= lo[0]) & (pts[:, 0] <= hi[0]) & (pts[:, 1] >= lo[1]) & (pts[:, 1] <= hi[1])):
            if np.all(points_in_polygon(pts[:, 0], pts[:, 1], h)):
                return True
    return False


def _slot_rings(hole):
    """Sweep one tool path without turning a curved slot into its end chord."""
    path = getattr(hole, 'path', ())
    if path:
        from shapely import LineString
        cut = LineString(path).buffer(hole.diameter / 2, quad_segs=16)
        if not cut.interiors:
            yield np.asarray(cut.exterior.coords[:-1]), path[len(path) // 2]
            return
        # A loop may enclose material. The board model takes the union of
        # voids, so sweep each segment rather than filling the entire exterior.
    else:
        path = ((hole.x, hole.y), (hole.x_end, hole.y_end))
    for a, b in zip(path, path[1:]):
        direction = np.arctan2(b[1] - a[1], b[0] - a[0])
        angles = direction + np.linspace(-np.pi / 2, np.pi / 2, 33)
        arc = hole.diameter / 2 * np.column_stack((np.cos(angles), np.sin(angles)))
        yield np.vstack((arc + b, a - arc)), (np.asarray(a) + b) / 2


def _mesh_rings(edge, drills, box, *, plated_slots=None):
    from pcbthermal.geometry import points_in_polygon, polygon_area_signed
    if plated_slots is None:
        plated_slots = []
    origin = np.asarray(box[:2], float)
    outer = np.asarray(edge.polygons[0].outer if edge else [
        box[:2], (box[2], box[1]), box[2:], (box[0], box[3])], float)
    if polygon_area_signed(outer) < 0:
        outer = outer[::-1]
    holes = []
    if edge:
        for h in edge.polygons[0].holes:
            hr = np.asarray(h, float)
            if polygon_area_signed(hr) > 0:
                hr = hr[::-1]
            holes.append(hr)
    box_lo, box_hi = np.asarray(box[:2], float), np.asarray(box[2:], float)
    # Only original profile cutouts can duplicate an Excellon PTH. Keep
    # drill-file NPTHs separate, even when add_opening skips a contained cut.
    profile_count = len(holes)
    others = []

    def add_opening(ring, center):
        rlo, rhi = ring.min(axis=0), ring.max(axis=0)
        if np.any(rhi < box_lo) or np.any(rlo > box_hi):
            return
        if not np.any(points_in_polygon(np.r_[ring[:, 0], center[0]], np.r_[ring[:, 1], center[1]], outer)):
            return
        if not _ring_contained_in_any(ring, holes):
            holes.append(ring[::-1] if polygon_area_signed(ring) > 0 else ring)

    for drill in drills:
        df_plated = getattr(drill, 'plated', None)
        for hole in drill.holes:
            h_plated = getattr(hole, 'plated', None)
            plated = df_plated if h_plated is None else h_plated
            if hole.is_slot:
                for piece, (ring, center) in enumerate(_slot_rings(hole)):
                    if plated:
                        from pcbthermal.slotwall import PlatedSlot
                        check(not piece, '金属化槽孔暂不支持围出孤岛的闭合铣削路径')
                        clockwise = ring[::-1] if polygon_area_signed(ring) > 0 else ring
                        path = np.asarray(hole.centreline, float)
                        plated_slots.append(PlatedSlot((clockwise-origin)*.001,
                                                       (path-origin)*.001, hole.diameter*.001))
                        # Validated below, including any matching profile hole.
                        holes.append(clockwise)
                        continue
                    others.append(ring)
                    add_opening(ring, center)
            elif plated is False and hole.diameter > 0:
                # An inscribed 128-gon differs from the analytic circle by 0.0402% in area.
                angles = np.linspace(0.0, -2.0 * np.pi, 128, endpoint=False)
                r = hole.diameter * 0.5
                ring = np.column_stack((hole.x + r * np.cos(angles), hole.y + r * np.sin(angles)))
                others.append(ring)
                add_opening(ring, (hole.x, hole.y))
    if plated_slots:
        from pcbthermal.slotwall import validate_openings
        duplicate = validate_openings(
            plated_slots, (outer-origin)*.001, ((h-origin)*.001 for h in others),
            profile=((h-origin)*.001 for h in holes[:profile_count]), origin_mm=origin)
        if duplicate:
            holes = [h for i, h in enumerate(holes) if i not in duplicate]
    rings = [outer, *holes]
    return tuple((ring - origin) * 0.001 for ring in rings) if len(rings) > 1 else ()


def board(d, meta=None, artwork=None):
    cu = vals(d['cu'], 1, 500)
    L = len(cu)
    check(1 <= L <= 12, '请输入 1 至 12 层铜厚')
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
        notes.extend(msg for msg in imp.warnings if 'routed slots' not in msg and 'cut-outs' not in msg and 'not plated' not in msg)
        if artwork is not None:
            artwork.update(gerber_layers=layers, edge_outline=edge, board_box_mm=imp.box_mm)
            artwork['non_plated'] = [
                (hole.x-imp.box_mm[0], hole.y-imp.box_mm[1], hole.diameter)
                for drill_file in drills for hole in drill_file.holes
                if not hole.is_slot and not (drill_file.plated if hole.plated is None else hole.plated)
            ]
        check(not any('blind' in n for n in notes), '不支持盲埋孔，请检查钻孔文件')
        p = imp.to_problem(thickness_mm=h)
        plated_slots = []
        p.board.mesh_rings = _mesh_rings(edge, drills, imp.box_mm, plated_slots=plated_slots)
        p.board.plated_slots = tuple(plated_slots)
        if p.board.mesh_rings:
            notes.append('已计入内轮廓、槽孔及非金属化安装孔的开口与侧壁，圆弧以折线近似。')
        if meta is not None:
            flashes, linked = attach_pins(candidates(layers, imp.box_mm), d.get('parts', {}), imp.box_mm, L)
            holes = {(round(v.x * 1000, 3), round(v.y * 1000, 3)) for v in p.vias}
            flashes = [f for f in flashes if f[5] or f[7] != 'C' or (round(f[1], 3), round(f[2], 3)) not in holes]
            silk = extract_silkscreen(d.get('silkscreen') or {}, imp.box_mm)
            comps = build_components(d.get('parts') or {}, flashes, imp.box_mm, L)
            meta.update(origin=imp.box_mm[:2], flashes=flashes, linked=linked, silkscreen=silk, components=comps)
    else:
        width, height = vals([d['width'], d['height']], 1, 500)
        p = Problem.new(width, height, L, h)
        electrical = d.get('electrical') or {}
        if not electrical.get('enabled') or not electrical.get('rects'):
            p.add_full_copper()
            notes.append('手动板采用整层满铜。')
        if electrical.get('enabled'):
            from electrical.topology import configure_manual
            configure_manual(p, electrical)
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
    if d.get('rhoCu') is not None:
        b.materials.rho_copper = float(vals([d['rhoCu']], 5000, 12000)[0])
    if d.get('cpCu') is not None:
        b.materials.cp_copper = float(vals([d['cpCu']], 1, 30000)[0])
    if L == 1:
        check(not d.get('gaps') and h > cu[0]*.001, '单层板须保留基材厚度且无层间介质')
        b.materials.k_fr4_through, b.materials.k_fr4_inplane = kz, kxy
        b.materials.rho_fr4, b.materials.cp_fr4 = rho, cp
        b.dielectrics = None
    else:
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
    if b.plated_slots:
        from pcbthermal.slotwall import validate_vias
        validate_vias(b, p.vias)
        notes.append(f'金属化槽孔 {len(b.plated_slots)} 个，按孔壁镀铜厚 {b.via_plating*1e6:g} µm 计入垂向导热和热容。')
    b.validate()
    return p, notes


def _compute_boundary_flux(net, state, b, amb, aux=None):
    """Board-side fluxes. Inside a case the air and wall are dynamic nodes."""
    L = b.layers
    ny, nx = net.ny, net.nx
    T3 = state[:net.nl*ny*nx].reshape(net.nl, ny, nx)
    aux = aux or {}
    air = state[aux['Air']] if 'Air' in aux else 0.
    wall = state[aux['Shell_in']] if 'Shell_in' in aux else 0.
    ecu = getattr(net, 'ecu', None)
    if ecu is not None:
        wall = ecu.mean_inside(state)
    bottom = net.laminate_layers[-1] if L == 1 and net.laminate_layers else L-1
    t_top_mean = float(T3[0][net.active].mean() + amb) if net.active.any() else amb
    t_bot_mean = float(T3[bottom][net.active].mean() + amb) if net.active.any() else amb
    geometry = getattr(net,'flux_geometry',None)
    if geometry is None:
        q_top = float((net.g_top[0]*(T3[0]-air)).sum())
        q_bot = float((net.g_bottom[bottom]*(T3[bottom]-air)).sum())
        q_side = float((net.g_side*(T3-air)).sum())
    else:
        from physics_nonlinear import film_coefficients, local_radiation_h
        cfg, master, top_area, bot_area, side_area = geometry
        ht,hb,hs,rt,rb,rs = film_coefficients(
            b,cfg,t_top_mean,t_bot_mean,amb+air,amb+wall,master)
        q_top = float((top_area * ht * (T3[0]-air)).sum())
        q_bot = float((bot_area * hb * (T3[bottom]-air)).sum())
        q_side = float((side_area * hs * (T3-air)).sum())
        if rt or rb or rs:
            target = state[ecu.radiation].reshape(T3.shape) if ecu is not None and ecu.radiation is not None else wall
            flux = local_radiation_h(T3+amb, target+amb, cfg) * (T3-target)
            q_top += float((top_area * flux[0]).sum())
            q_bot += float((bot_area * flux[bottom]).sum())
            q_side += float((side_area * flux).sum())
    q_hs = float((net.g_heatsink*(T3-wall)).sum())
    for block, ids, g in getattr(net,'block_contacts',()):
        q_hs += float(g @ (state[ids]-state[block]))
    if ecu is not None:
        q_hs = ecu.sink(state)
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
        side_area=net.g_side / b.h_side if b.h_side else net.side_area,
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
    """Return (time, linear watts, nonlinear multiplier) events and PWM flag."""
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
        return [(0.0, base_p * avg_scale, avg_scale), (total_t, np.zeros_like(base_p), 0.)], True

    sched = []
    t = 0.0
    on_t = period * duty
    for _ in range(cycles):
        sched.append((t, base_p * peak_scale, peak_scale))
        sched.append((t + on_t, base_p * valley_scale, valley_scale))
        t += period
    sched.append((t, np.zeros_like(base_p), 0.))
    notes.append(f'周期脉冲工况：{cycles} 个周期，单周期 {period:g} s，占空比 {duty * 100:.1f}%，平均倍率 {avg_scale:.3f}。')
    return sched, False


def _scheduled_loads(d, notes):
    """Share linear watts and nonlinear drive between global and local grids."""
    if d['runMode'] == 'multistage':
        return [(t, watts, watts) for t, watts in _parse_multistage_events(d)]
    return _build_periodic_schedule(d, notes)[0]


def check_budget(problem, d, layers, nx, ny, extra=0, *, steady_cg=False, isolated_fvm=False,
                 cells_override=None):
    cells = nx * ny if cells_override is None else cells_override
    ports = len(d.get('sources', []))
    auxiliary = sum(len(branch) for branch in (d.get('packages') or {}).values())
    auxiliary += path_nodes(d)
    auxiliary += sum(bool(block.get('dynamic')) for block in d.get('heatsinkBlocks', []))
    if (d.get('environment') or {}).get('mode') == 'ecu':
        from ecu_mesh import estimated_nodes, layout
        auxiliary += estimated_nodes(layout(d, problem.board))
        extra += 48*cells*layers
    elif (d.get('environment') or {}).get('mode', 'bare') != 'bare':
        auxiliary += 3
    nodes = cells * layers + auxiliary
    spacing = 1000 * min(problem.board.width / nx, problem.board.height / ny)
    # Both time steppers release the previous factor before refactoring.
    factor = 1.0 if d.get('runMode') == 'steady' else 1.3
    serial_grid = None
    if steady_cg:
        # The offline uniform reference has no sparse LU. Allow for thermal
        # operators, CG workspace, a bounded AMG hierarchy and recycled starts.
        # The actual hierarchy is checked again with the assembled nnz and RSS.
        check(not auxiliary and d.get('runMode') == 'steady' and d.get('mode') == 'load',
              '迭代参考仅支持无附加节点的稳态整板工况')
        estimate = memory.baseline_bytes() + 2048*nodes + 1024*cells
    else:
        footprint = memory.via_cells(problem, spacing)
        isolated = isolated_fvm and not (auxiliary or extra or footprint)
        if isolated and factor == 1.0 and fvm.USE_PARDISO and 15000 <= nodes and np.dtype(np.intp).itemsize == 8:
            serial_grid = (nx, ny)
        estimate = memory.estimate_bytes('fvm', nodes, cells, factor=factor,
                                         via_footprint_cells=footprint,
                                         isolated_fvm=isolated)
    frames = 0 if d.get('checkOnly') or d.get('fields') is False else (1 if d.get('runMode') == 'steady' else 3)
    cases = ports if d.get('mode') == 'unit' else 1
    estimate += memory.copper_run_bytes(problem, serial_grid=serial_grid) + extra + nodes * (24 * ports + 12 * frames * cases)
    available = memory.available_bytes(include_commit=True)
    limit = min(memory.limit_bytes(), (available if available is not None else 8e9) * 0.8)
    if np.dtype(np.intp).itemsize == 4:
        limit = min(limit, 1_600_000_000)
    if not estimate < limit:
        raise memory.MemoryGuardError(f'预计 {nodes} 个矩阵节点，内存 {estimate/1e9:.2f} GB 超出预算 {limit/1e9:.2f} GB，请调粗网格')
    return int(estimate)


def prepare(d, preview=False, *, distributed=False, circuit=None, extra_bytes=0, _steady_reference=None,
            isolated_fvm=False, _network_factory=None, _thermal_candidate=None):
    # This object is supplied by the in-process verifier only, never a request key.
    use_cg = _steady_reference is not None
    if use_cg:
        check(distributed and not preview and circuit is None and d.get('runMode') == 'steady',
              '迭代参考需要稳态规则电热网格')
    if not preview and (d.get('ecu') or (d.get('environment') or {}).get('mode') == 'ecu'):
        check((d.get('environment') or {}).get('mode') == 'ecu' and
              isinstance(d.get('ecu'), dict) and d['ecu'].get('enabled') is True,
              'ECU 装配必须匹配独立外壳边界')
    if not preview and progress.is_active():
        progress.enter_phase('mesh', 'thermal_mesh')
    artwork = dict(gerber_layers=None, edge_outline=None, board_box_mm=None)
    cfg = d.get('nonlinear') or {}
    if not preview:
        check((0 if distributed else 1) <= len(d.get('sources') or []) <= 24
              and len(d.get('probes') or []) <= 24, '热源或测点数量无效')
    if cfg.get('enabled'):
        vals([cfg.get('tolT', 0.02), cfg.get('tolP', 0.001)], 1e-14, 100)
        vals([cfg.get('relax', 0.5)], 1e-6, 1)
        vals([cfg.get('maxIter', 50)], 1, 1000)
        check(int(cfg.get('maxIter', 50)) == cfg.get('maxIter', 50), '迭代上限必须为整数')
        for ref, model in (cfg.get('powerModels') or {}).items():
            if model.get('enabled', True) and model.get('kind') == 'power_table':
                validate_power_table(ref, model)
            for key in ('alpha', 'beta', 'tRef', 'p0', 'pCond', 'pSw', 'pOther'):
                if key in model:
                    check(np.isfinite(float(model[key])), '功耗参数必须为有限数值')
            if model.get('enabled', True) and model.get('kind') == 'mos_split' and model.get('krTable'):
                try:
                    table = np.asarray(model['krTable'], dtype=float)
                except (TypeError, ValueError) as exc:
                    raise ValueError(f'{ref} 的 Rds(on) 倍率表格式错误') from exc
                check(table.ndim == 2 and table.shape[1] == 2 and len(table) >= 2
                      and np.isfinite(table).all() and (table[:, 1] > 0).all()
                      and len(np.unique(table[:, 0])) == len(table),
                      f'{ref} 的 Rds(on) 倍率表需要至少两个不同温度，每个温度对应一个正倍率')
        vals([cfg.get('tLimitC', 175)], -100, 2000)
    meta = {}
    p, notes = board(d, meta if preview else None, artwork)
    b = p.board
    w, h = b.width * 1000, b.height * 1000
    cell = d['cell']
    nx, ny = max(2, round(w / cell)), max(2, round(h / cell))
    # A single direct thermal load. Coupled solves, submodels and caches
    # also call the budget guard and must keep its default full allowance.
    isolated = (isolated_fvm and not distributed and circuit is None and not use_cg
                and d.get('runMode') == 'steady' and d.get('mode') == 'load'
                and not d.get('focus') and not (d.get('nonlinear') or {}).get('enabled')
                and not (d.get('electrical') or {}).get('enabled'))
    budget_options = dict(steady_cg=use_cg, isolated_fvm=isolated)
    regular_refusal = None
    smart_ecu = _thermal_candidate is not None and d.get('thermal_smart_board') is True and d.get('ecu')
    if circuit is None:
        check(w * h / cell ** 2 * b.layers < 650000, '网格过密，请增大单元尺寸')
        try:
            check_budget(p, d, b.layers, nx, ny, extra_bytes, **budget_options)
        except memory.MemoryGuardError as exc:
            if not smart_ecu:
                raise
            # The uniform LU estimate is not a precondition for a tree.
            # Do not construct even the regular laminate map on this branch.
            regular_refusal = str(exc)
        if regular_refusal is None:
            n, L, nx, ny = fvm.unknowns(p, cell)
        else:
            n, L = nx*ny*b.layers, b.layers
    else:
        n, L = nx*ny*b.layers, b.layers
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
        info['grid_cell_mm'] = cell
        info['non_plated'] = artwork.get('non_plated', [])
        if sys.platform != 'emscripten':
            try:
                from adaptive.auto_window import recommended_sizes
            except ImportError:
                pass  # Legacy installations without the desktop CAD backend.
            else:
                info['hybrid_sizes'] = recommended_sizes(dict(
                    d, vias=info['vias'], non_plated=info['non_plated']))
        src = copper.resolve(None, p)
        cover = b.cover(nx, ny, b.width / nx, b.height / ny)
        if src is None and (d.get('electrical') or {}).get('enabled'):
            fill = copper.problem_fill(p, nx, ny, b.width / nx, b.height / ny)
            info['fill'] = np.where(cover > 0, np.rint(255 * fill), -1).astype(int).tolist()
        else:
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
            if artwork['gerber_layers']:
                import json
                from preview_copper import layers_for_preview
                vectors = layers_for_preview(tuple(artwork['gerber_layers']), tuple(artwork['board_box_mm']),
                                             (d.get('edge') or {}).get('text'),
                                             json.dumps(d['drill'], sort_keys=True) if d.get('drill') else '',
                                             d.get('pth'))
                if vectors is not None:
                    info['copper_vectors'], info['copper_domain'] = vectors
                raster_layers = [f'L{k+1}' for k in range(b.layers)
                                 if vectors is None or vectors[0][k] is None]
                if raster_layers:
                    notes.append(f"铜皮位图预览（{'、'.join(raster_layers)}）"
                                 "。这些层未生成矢量轮廓，放大时细节有限。此提示仅涉及显示。")
        try:
            info['stackup_templates'] = load_stackup_templates()['templates']
        except Exception:
            info['stackup_templates'] = {}
        return info

    estimate = 0
    if circuit is None and regular_refusal is None:
        try:
            estimate = check_budget(p, d, L, nx, ny, extra_bytes, **budget_options)
        except memory.MemoryGuardError as exc:
            if not smart_ecu:
                raise
            regular_refusal = str(exc)
    info['estimated_bytes'] = estimate

    src_rows = d.get('sources') or []
    prb_rows = d.get('probes') or []
    check((0 if distributed else 1) <= len(src_rows) <= 24 and len(set(r[0] for r in src_rows)) == len(src_rows),
          '热源数量无效（最多 24 个），或名称重复')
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

    mark_envelopes(p, d)
    for owner, layer, x, y, a, c, extra in contacts(d, b, check_profile=True):
        if owner is None:
            p.add_heatsink(layer + 1, extra, rect=(x - a / 2, y - c / 2, x + a / 2, y + c / 2))

    if _thermal_candidate is not None:
        # A desktop smart-thermal candidate needs validated geometry and
        # ports, but no assembled coarse matrix or electrical circuit.
        if regular_refusal is not None:
            info['regular_budget_refusal'] = regular_refusal
        candidate = _thermal_candidate(p, info, artwork)
        if candidate is not None:
            return candidate
        if regular_refusal is not None:
            raise memory.MemoryGuardError(regular_refusal)

    if circuit is not None:
        from adaptive.coupled import prepare as prepare_adaptive
        ctx, meta = prepare_adaptive(p, d, circuit, info, artwork)
        if ctx is not None:
            return ctx
        fine = dict(d, cell=meta['fine_cell_mm'])
        if fine.get('files'):
            fine['rasterMM'] = min(fine['rasterMM'], fine['cell']/10)
        ctx = prepare(fine, distributed=True, extra_bytes=circuit.budget_bytes)
        ctx['info']['adaptive_mesh'] = meta
        ctx['notes'].append('自适应热网格回退至整板细网格：' + meta['reason'])
        return ctx

    net = (_network_factory or fvm.Network)(p, nx, ny)
    if net.nl != L:
        estimate = info['estimated_bytes'] = check_budget(p, d, net.nl, nx, ny, extra_bytes, **budget_options)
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
    apply_pads(net, d['sources'], d, Q_unit_board, info)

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
                base_state=_build_base_state(net, d), _steady_reference=_steady_reference, **artwork)


def run(d, preview=False):
    global LAST_FIELD_BYTES
    LAST_FIELD_BYTES = None
    if preview:
        with progress.task_scope('preview', '预览板框与铜层'):
            return prepare(d, preview)
    if 'independent_thermal' in d:
        from adaptive.independent_board import run as independent_board
        with progress.task_scope('thermal_steady' if d.get('runMode') == 'steady' else 'thermal_transient'):
            result, LAST_FIELD_BYTES = independent_board(d)
            return result
    if 'local_hybrid' in d:
        from adaptive.hybrid_patch import run as run_hybrid
        with progress.task_scope('local_hybrid', '局部混合网格复核'):
            return {'local_hybrid': run_hybrid(d)}
    if 'signal_integrity' in d:
        if not isinstance(d['signal_integrity'], dict):
            raise ValueError('信号耦合请求格式无效')
        if (d.get('electrical') or {}).get('enabled'):
            raise ValueError('信号耦合与电热计算请分别运行')
        # Separate response namespace. No thermal assembly, field buffer or Joule load.
        from signal_integrity import run as run_signal
        with progress.task_scope('signal_integrity', '信号耦合分析'):
            return {'signal_integrity': run_signal(d)}
    if (d.get('electrical') or {}).get('enabled'):
        from electrical.coupling import run_electrical
        el = d['electrical']
        if (el.get('save_stage_data') is True and el.get('action') == 'coupled'
                and el.get('thermal_mode') in ('smart', 'region')):
            from stage_archive import record
            return record(d, lambda: run_electrical(d), lambda: LAST_FIELD_BYTES)
        return run_electrical(d)
    sub = d.get('submodel') or {}
    if sub.get('enabled') and sub.get('smart_mesh') is True and sys.platform != 'emscripten':
        from submodel import run_submodel_ui
        return run_submodel_ui(d)
    task_type = 'thermal_steady' if d.get('runMode', 'pulse') == 'steady' else 'thermal_transient'
    with progress.task_scope(task_type):
        if (d.get('thermal_smart_board') is True and sys.platform != 'emscripten'
                and not d.get('auditOnly') and not d.get('checkOnly')):
            from adaptive.thermal_board import run_ecu
            if d.get('hybrid_primary') is True:
                from adaptive.mixed_primary import dispatch
                return dispatch(d, lambda: run_ecu(d))
            return run_ecu(d)
        if isinstance(d.get('thermal_rom'), dict) and d['thermal_rom'].get('enabled') is True:
            from thermal_rom_cache import regular_context
            context, reused = regular_context(
                d, lambda: prepare(d, False, isolated_fvm=task_type == 'thermal_steady'), check_budget)
            result = solve_prepared(d, context)
            if 'thermal_rom' in result:
                result['thermal_rom']['mesh_reused'] = reused
            return result
        context = prepare(d, False, isolated_fvm=task_type == 'thermal_steady')
        return solve_prepared(d, context)


def _native_cpu_stats(cfg, *, large=False):
    # Native DLLs consume an explicit thread count, independent of MKL's
    # single-thread context around each call. A two-core team is large-board only.
    stats = dict(threads=8, calls=0, setups=0)
    if sys.platform == 'win32':
        from pcbthermal.cpu_policy import cpu_profile, large_board_threads
        profile = cpu_profile()
        stats.update(threads=large_board_threads(profile) if large else profile['native_threads'], cpu=profile)
        if not stats['threads']:
            stats['fallback'] = 'cpu_thread_limit'
    if large:
        stats['large_board'] = True
    if cfg.get('cpu_chebyshev') is True or (
            large and cfg.get('cpu_chebyshev') is not False
            and 'cpu_chebyshev' not in (cfg.get('cpu_opt_out') or ())):
        stats['chebyshev'] = True
    return stats


def _large_pulse_stats(d, context, observer):
    """Admit the main smart pulse only, keeping probe/ampacity work isolated."""
    cfg = d.get('electrical') or {}
    net = context['net']
    if (cfg.get('large_board_cpu') is not True or d.get('runMode') != 'pulse'
            or observer is not None or context.get('joule') is None
            or not hasattr(net, 'mesh') or not net.iterative):
        return None
    from adaptive.native_amg import large_requested, supported_size
    if not large_requested(d, net.K):
        return None
    stats = _native_cpu_stats(cfg, large=True)
    stats.update(rows=net.K.shape[0], nnz=net.K.nnz)
    if not supported_size(net.K, large=True):
        stats['fallback'] = 'large_operator_size'
        return stats
    from adaptive.bordered_amg import enclosure_border, variable_border
    border = enclosure_border(d)
    if net.boundary.variable or net.boundary.law is not None:
        # Borrow the actual CSR on every solve. Reuse only the SPD preconditioner.
        stats['variable_copper'] = net.boundary.law is not None
        stats['changing_boundary'] = bool(net.boundary.variable)
        block = variable_border(d, net.K)
        if block:
            stats.update(block_border=block, block_calls=0)
        elif border or getattr(net.boundary, 'blocks', None):
            stats.setdefault('fallback', 'schur_variable_operator')
    else:
        if (border and cfg.get('bordered_amg_cpu') is not False and
                'bordered_amg_cpu' not in (cfg.get('cpu_opt_out') or ())):
            stats['schur_border'] = border
        elif not border:
            automatic = cfg.get('auto_time_step') is True
            if automatic:
                stats['step_reuse'] = True
            # Same-operator initial guesses do not require reusing a hierarchy
            # across different dt. In particular the fixed schedule keeps its
            # original fixed-matrix native solver and its exact mutation guard.
            if (not cfg.get('reject_over_target') and not cfg.get('fast_pulse_reference')
                    and cfg.get('transient_backend', 'cpu') == 'cpu'
                    and not cfg.get('quadtree_gpu')
                    and (automatic or cfg.get('krylov_history') is not True)
                    and 'krylov_history' not in (cfg.get('cpu_opt_out') or ())):
                # The steady reference repeatedly solves exactly the same
                # operator. Recycle only verified (x, Ax) initial guesses.
                # Its factor (including the history) dies before time zero.
                if cfg.get('steady_history') is not False:
                    stats['steady_history'] = True
                if cfg.get('krylov_history') is True:
                    stats['krylov_history'] = True
                elif (cfg.get('predict_increment') is not False
                      and 'predict_increment' not in (cfg.get('cpu_opt_out') or ())):
                    stats['predict_increment'] = True
    return stats


def _large_steady_cpu_stats(d, context, observer):
    """Only a standalone smart steady trial owns this fixed native hierarchy."""
    cfg = d.get('electrical') or {}
    net = context['net']
    # GPU and automatic selections apply to the transient solver. Steady
    # iterations are CPU-only, independent of those pulse settings.
    if (cfg.get('large_board_cpu') is not True or d.get('runMode') != 'steady'
            or getattr(net, 'aggregate_steady', False)
            or observer is not None or context.get('joule') is None
            or not hasattr(net, 'mesh') or not net.iterative):
        return None
    from adaptive.native_amg import large_requested
    if not large_requested(d, net.K):
        return None
    stats = _native_cpu_stats(cfg, large=True)
    stats.update(steady=True)
    if net.boundary.variable or net.boundary.law is not None:
        stats['fallback'] = 'steady_variable_operator'
    return stats


def _pure_regular_gpu_reason(d, context, observer):
    """Conservative explicit first step: bare, fixed linear regular heat only."""
    net = context['net']
    if context.get('joule') is not None or (d.get('electrical') or {}).get('enabled'):
        return 'not_pure_thermal'
    if hasattr(net, 'mesh') or hasattr(net, 'mixed_backend'):
        return 'not_regular_grid'
    if observer is not None:
        return 'observer_owns_solver'
    if (d.get('mode') != 'load' or d.get('runMode', 'pulse') not in ('steady', 'pulse')
            or d.get('auditOnly') or d.get('checkOnly')):
        return 'unsupported_thermal_mode'
    if (d.get('nonlinear') or {}).get('enabled') or has_nonlinear(d):
        return 'variable_thermal_operator'
    if (getattr(net, 'correction', None) is not None
            or (d.get('environment') or {}).get('mode', 'bare') != 'bare'
            or d.get('ecu') or d.get('packages') or d.get('packagePaths')
            or d.get('heatsinkBlocks') or d.get('focus')
            or (d.get('thermal_rom') or {}).get('enabled')):
        return 'extended_or_bordered_thermal_model'
    return None


def _pure_tree_gpu_reason(d, context, observer):
    """Explicit legacy whole-board tree, fixed bare board, deferred flux only."""
    net = context['net']
    if context.get('joule') is not None or (d.get('electrical') or {}).get('enabled'):
        return 'not_pure_thermal'
    if not hasattr(net, 'mesh') or hasattr(net, 'mixed_backend'):
        return 'not_legacy_tree'
    if observer is not None:
        return 'observer_owns_solver'
    if (d.get('mode') != 'load' or d.get('runMode', 'pulse') not in ('steady', 'pulse')
            or d.get('auditOnly') or d.get('checkOnly')):
        return 'unsupported_thermal_mode'
    if (d.get('nonlinear') or {}).get('enabled') or has_nonlinear(d) or net.boundary.variable or net.boundary.law is not None:
        return 'variable_thermal_operator'
    if ((d.get('environment') or {}).get('mode', 'bare') != 'bare'
            or d.get('ecu') or d.get('packages') or d.get('packagePaths')
            or d.get('heatsinkBlocks') or d.get('focus') or (d.get('thermal_rom') or {}).get('enabled')
            or getattr(net, 'aggregate_steady', False)):
        return 'extended_or_bordered_thermal_model'
    if getattr(net, 'correction', None) is None:
        return 'tree_no_deferred_flux'
    return None


def solve_prepared(d, context, observer=None):
    # Never share a CUDA session between trials, including failed steady solves.
    net = context['net']
    cfg = d.get('electrical') or {}
    pure_request = d.get('pure_thermal_backend')
    # The smart-board geometry selector can choose an equally fine regular
    # board before any linear solve. Preserve that decision and allow the
    # explicit pure GPU preference to use the regular path on its actual K.
    fine_fallback = (pure_request == 'cudss_tree' and not hasattr(net, 'mesh')
                     and (context['info'].get('adaptive_mesh') or {}).get('mode') == 'full_fine')
    if fine_fallback:
        pure_request = 'cudss'
    if pure_request == 'cudss_tree':
        reason = _pure_tree_gpu_reason(d, context, observer)
        context = dict(context, pure_gpu_info=dict(requested='cudss', mesh='quadtree',
                       eligible=reason is None, reason=reason))
        if reason is None:
            from electrical.transient_backend import TransientBackend
            # Reuse the already validated quadtree admission and strict FP64
            # residual gate. No electrical circuit is attached to the model.
            gpu_data = dict(d, electrical=dict(transient_backend='gpu', quadtree_gpu=True))
            gpu = TransientBackend(gpu_data, True, quadtree=True)
            context['pure_gpu_info']['tree_backend'] = gpu.stats
            try:
                return _solve_prepared(d, context, observer, gpu, False)
            finally:
                factor = context.pop('thermal_factor', None)
                if factor is not None:
                    factor.close()
                gpu.close()
    elif pure_request is not None:
        if pure_request != 'cudss':
            raise ValueError('Unsupported explicit pure regular thermal backend')
        reason = _pure_regular_gpu_reason(d, context, observer)
        context = dict(context, pure_gpu_info=dict(requested='cudss',
                       eligible=reason is None, reason=reason))
        if fine_fallback:
            context['pure_gpu_info'].update(mesh='regular', requested_mesh='quadtree')
        if reason is None:
            from adaptive.mixed_backend import Backend
            gpu = Backend('cudss', {'retain_cudss_slots': d.get('retain_cudss_slots') is True})
            context['pure_gpu_backend'] = gpu
            context['pure_gpu_info']['backend'] = gpu.stats
            try:
                return _solve_prepared(d, context, observer, None, False)
            finally:
                gpu.close()
    if hasattr(net, 'mixed_backend'):
        # Use the same physical integration, event locator and output packer.
        # The mixed network owns both CPU and GPU sessions.
        automatic = (context.get('joule') is not None and d.get('runMode') == 'pulse'
                     and cfg.get('auto_time_step') is True)
        return _solve_prepared(d, context, observer, None, automatic)
    coupled_tree = (observer is None and context.get('joule') is not None
                    and d.get('runMode') == 'pulse' and cfg.get('action', 'coupled') == 'coupled'
                    and hasattr(net, 'mesh'))
    tree_pulse = coupled_tree and not net.boundary.variable
    eligible = tree_pulse and net.boundary.law is None
    if eligible and getattr(net, 'auto_cudss', False):
        # The request and saved project retain their original settings. Failure
        # of the standard GPU path reuses the existing same-RHS CPU fallback.
        cfg = dict(cfg, transient_backend='gpu', quadtree_gpu=True)
        d = dict(d, electrical=cfg)
    if context.get('joule') is not None and cfg.get('reject_over_target') is True:
        check(eligible and cfg.get('auto_time_step') is True
              and cfg.get('transient_backend', 'cpu') == 'cpu' and not cfg.get('quadtree_gpu'),
              '曲率超标拒步需开启自动时间步，仅支持固定热边界及热导率的 CPU 四叉树单脉冲电热耦合')
    backend = None
    allow_native = getattr(net, 'auto_native', True)
    native_stats = _large_steady_cpu_stats(d, context, observer) if allow_native else None
    # Optional CPU fallback for oversized GPU requests. The GPU backend still
    # owns its admission checks and reports the actual reason for declining.
    cpu_only = cfg.get('transient_backend', 'cpu') == 'cpu' and not cfg.get('quadtree_gpu')
    # C is [layer, leaf] on a quadtree. Use the assembled thermal row count,
    # as the GPU size check does, not the number of layers.
    gpu_requested = cfg.get('quadtree_gpu') is True and cfg.get('transient_backend') == 'gpu'
    extended = False
    if tree_pulse and gpu_requested:
        from electrical.transient_backend import extended_quadtree_requested
        extended = extended_quadtree_requested(d)
    # Keep fixed-operator CPU shortcuts and the retry policy out of K(T).
    gpu_copper = (extended and net.boundary.law is not None and not net.boundary.law.local
                  and ((d.get('nonlinear') or {}).get('copperK') or {}).get('enabled'))
    large_gpu = (eligible and gpu_requested and not extended and net.K.shape[0] > 500000)
    variable_copper = (cfg.get('variable_copper_amg') is True and cpu_only
                       and observer is None and context.get('joule') is not None
                       and d.get('runMode') == 'pulse' and cfg.get('action') == 'coupled'
                       and hasattr(net, 'mesh') and not net.boundary.variable
                       and net.boundary.law is not None and not net.boundary.law.local
                       and (d.get('environment') or {}).get('mode', 'bare') == 'bare'
                       and not d.get('ecu') and not d.get('heatsinkBlocks') and not d.get('sources')
                       and not cfg.get('additional_networks') and not cfg.get('auto_time_step'))
    if (allow_native and (eligible or variable_copper) and net.iterative and cfg.get('thermal_mode') == 'smart'
            and cfg.get('fast_pulse_cpu') is True and (cpu_only or large_gpu)):
        native_stats = _native_cpu_stats(cfg)
        if variable_copper:
            native_stats['variable_copper'] = True
        if cpu_only and not variable_copper and cfg.get('bordered_amg_cpu') is True:
            from adaptive.bordered_amg import enclosure_border
            expected = enclosure_border(d)
            if expected:
                native_stats['schur_border'] = expected
                if (expected == 3 and cfg.get('cpu_chebyshev') is True
                        and cfg.get('krylov_history') is True):
                    native_stats['krylov_history'] = True
        if large_gpu:
            native_stats['gpu_size_fallback'] = True
    if (eligible or gpu_copper) and net.iterative and gpu_requested:
        from electrical.transient_backend import TransientBackend
        backend = TransientBackend(d, True, quadtree=True)
        # Do not build a second hierarchy during a successful GPU run. Only
        # arm the explicitly requested CPU fallback for eligible main steps.
        if (allow_native and not large_gpu and not gpu_copper and cfg.get('fast_pulse_cpu') is True
                and cfg.get('thermal_mode') == 'smart' and net.K.shape[0] >= 100000):
            backend.cpu_fallback = _native_cpu_stats(cfg)
    large = _large_pulse_stats(d, context, observer) if allow_native else None
    if large is not None:
        if backend is None:
            native_stats = large
        else:
            # The CPU hierarchy is lazy. A successful GPU pass never allocates
            # it, including when the request exceeds the legacy 500k limit.
            native_stats = None
            backend.cpu_fallback = large
    if eligible and native_stats is not None and getattr(net, 'auto_gpu_backup', False):
        from electrical.transient_backend import TransientBackend
        # No CUDA allocation until the native CPU path actually fails. The
        # project remains a CPU solve, including initial guesses and probes.
        gpu_data = dict(d, electrical=dict(cfg, transient_backend='gpu', quadtree_gpu=True))
        backend = TransientBackend(gpu_data, True, quadtree=True)
        backend.stats['requested'] = 'auto'
        if backend.enabled:
            backend.wait_for_native = not native_stats.get('fallback')
            net.gpu_retry = backend
    # The next-step controller uses accepted temperatures only. CPU Picard
    # already rebuilds K(T) and film terms at every iteration. These variable
    # operators must not use fixed-matrix shortcuts or the reject/retry path.
    cpu_clock = coupled_tree and cpu_only and cfg.get('thermal_mode') == 'smart'
    auto_time = (eligible or cpu_clock) and cfg.get('auto_time_step') is True
    if (cpu_clock and not net.iterative and native_stats is None and getattr(net, 'auto_cpu_skip', None) == 'macro_nodes'
            and (getattr(net, 'auto_pending', False) or net.boundary.variable or net.boundary.law is not None)):
        # Keep the same stats owner through the finally clause. The full
        # operator (including shell and package rows) is available only later.
        native_stats = dict(pending_enclosure=True)
    try:
        return _solve_prepared(d, context, observer, backend, auto_time, native_stats)
    finally:
        if native_stats is None and backend is not None:
            native_stats = backend.cpu_fallback
        if native_stats is not None:
            factor = context.get('thermal_factor')
            if factor is not None and factor.native_stats is native_stats:
                context.pop('thermal_factor').close()
        if backend is not None:
            backend.close()
            if getattr(net, 'gpu_retry', None) is backend:
                net.gpu_retry = None


def _amgcl_reason(d, net, joule, observer, stats, border):
    """Explain the selected quadtree route without changing it."""
    if stats and stats.get('steady'):
        return {
            'cpu_thread_limit': 'AMGCL 未启用，大板多核至少需要 2 个可用原生线程',
            'steady_variable_operator': 'AMGCL 未启用，大板稳态要求固定热边界及铜热导率',
            'steady_border': 'AMGCL 未启用，大板稳态不支持附加边界节点',
            'steady_size': 'AMGCL 未启用，稳态热矩阵规模超出支持范围',
        }.get(stats.get('fallback'))
    cfg = d.get('electrical') or {}
    if (joule is None or observer is not None
            or d.get('runMode') != 'pulse' or cfg.get('action', 'coupled') != 'coupled'):
        return None
    if not net.iterative:
        from adaptive.native_amg import large_requested
        if (cfg.get('transient_backend', 'cpu') != 'cpu'
                or not large_requested(d, getattr(net, 'K', None))):
            return None
        if (cfg.get('adaptive_mesh') or {}).get('solver') == 'direct':
            return '已选直接法，未启用大板 CG'
        skip = getattr(net, 'auto_cpu_skip', None)
        reason = {
            'cpu_thread_limit': '可用原生线程不足 2 个',
            'memory_budget': '大板多核预估内存超过预算',
            'old_library': '原生库版本较旧，请使用同版本的完整版',
            'load_failed': '未能加载原生多核库，请检查完整版和 VC++ 运行库',
            'manual_time_step': '自动切换大板 CG 需要自动时间步',
            'gpu_requested': '工程仍启用四叉树 GPU',
            'macro_nodes': '附加热节点需单独选择 CG 路径',
            'large_operator_size': '矩阵超出大板多核支持范围',
        }.get(skip)
        return '自动选择直接法，' + reason if reason else '本次使用直接法，未启用大板 CG'
    if stats is None:
        # A GPU request has its own admission and fallback messages.
        backend = cfg.get('transient_backend', 'cpu')
        if backend == 'gpu':
            return None
        if net.boundary.variable and net.boundary.law is not None:
            return 'AMGCL 未启用，热边界和铜热导率随温度变化'
        if net.boundary.variable:
            return 'AMGCL 未启用，热边界随温度变化'
        if net.boundary.law is not None:
            return 'AMGCL 未启用，铜热导率随温度变化'
        if cfg.get('thermal_mode') != 'smart':
            return 'AMGCL 未启用，需要智能电热模式'
        if backend == 'auto':
            return 'AMGCL 未启用，自动后端未选择「仅 CPU」'
        if backend != 'cpu' or cfg.get('quadtree_gpu'):
            return 'AMGCL 未启用，需要「仅 CPU」且关闭四叉树 GPU'
        if cfg.get('fast_pulse_cpu') is not True:
            return 'AMGCL 未启用，未勾选「CPU 多核与初值复用」'
        return None
    if stats.get('fallback') == 'cpu_thread_limit':
        if stats.get('large_board'):
            return 'AMGCL 未启用，大板多核至少需要 2 个可用原生线程'
        return 'AMGCL 未启用，可用线程少于 4 个'
    if stats.get('fallback') == 'large_operator_size':
        return 'AMGCL 未启用，大板矩阵超过 300 万行或 2400 万非零元，或不符合稀疏矩阵要求'
    if stats.get('fallback') == 'schur_variable_operator':
        return 'AMGCL 未启用，附加边界节点的 Schur 补要求固定热边界和铜热导率。本次使用常规 CPU'
    if stats.get('block_border'):
        if border != stats['block_border'] or stats.get('fallback'):
            return 'AMGCL 未启用，外壳边界节点数或总矩阵规模超出分块预条件范围'
        return None
    if (border or 0) != stats.get('schur_border', 0):
        if stats.get('gpu_size_fallback'):
            return 'AMGCL 未启用，GPU 超规模转 CPU 不支持附加边界节点'
        if cfg.get('bordered_amg_cpu') is not True:
            return 'AMGCL 未启用，有附加边界节点且未勾选「外壳多核加速」'
        return 'AMGCL 未启用，外壳或动态散热块配置不支持 Schur 补'
    if stats.get('schur_border') and 'fallback' in stats:
        return 'AMGCL 未启用，外壳矩阵规模超出 Schur 补范围'
    return None


def _pulse_pad_map(unit):
    """Keep every contact weight. Skip dense footprints or low-memory jobs."""
    if not unit.size:
        return unit
    nnz = np.count_nonzero(unit)
    if nnz * 8 > unit.size or not nnz:
        return unit
    # Dense -> CSC uses temporary COO coordinates. A declined optimization
    # leaves the original, already validated source matrix untouched.
    if not memory.check_desktop_growth('pulse_pads', 64 * nnz)[0]:
        return unit
    try:
        return sp.csc_matrix(unit)
    except MemoryError:
        return unit


def _solve_prepared(d, context, observer, tree_backend, auto_time, native_stats=None):
    global LAST_FIELD_BYTES
    p = context['prob']
    net = context['net']
    b = net.problem.board
    nx, ny = net.nx, net.ny
    Q_unit_board, W_board = context['Q_unit_board'], context['W_board']
    info = dict(context['info'], notes=list(context['notes']))
    pure_gpu = context.get('pure_gpu_backend')
    if 'pure_gpu_info' in context:
        info['pure_thermal_backend'] = context['pure_gpu_info']
    notes = info['notes']
    estimate = context['estimate']
    dx, dy = context['w'] / nx, context['h'] / ny
    joule = context.get('joule')
    nonlinear_physics = joule is not None or has_nonlinear(d)
    # Hanging faces need deferred flux iterations even on a linear board.
    # The direct regular and conforming FEM paths have no such correction.
    is_nl = nonlinear_physics or getattr(net, 'correction', None) is not None
    run_mode = d.get('runMode', 'pulse')
    size = net.K.shape[0]
    base_state = context['base_state']
    nl_cfg = d.get('nonlinear') or {}

    adaptive = hasattr(net, 'mesh')
    board_size = getattr(net, 'board_size', b.layers * nx * ny)
    if not adaptive and (nl_cfg.get('enabled') or nl_cfg.get('deductTimOcclusion') or d.get('ecu')):
        T0_layers = np.full(net.C.shape, float(d['ambient']), dtype=float)
        apply_nonlinear_state(net, base_state, T0_layers, d)

    compact_pulse = (context.get('compact_pulse') and native_stats and native_stats.get('large_board')
                     and run_mode == 'pulse' and not tree_backend and observer is None)
    if compact_pulse:
        # The same matrix injects P and samples T by transpose. Only the
        # bare-board path may bypass extend(), which modifies package columns.
        Q_unit_board = _pulse_pad_map(Q_unit_board)
        if sp.issparse(Q_unit_board):
            native_stats['pad_weights_nnz'] = int(Q_unit_board.nnz)

    def build_system(Q_board_unit, power_vec=None):
        aggregate = getattr(net, 'aggregate_steady', False)
        if aggregate:
            from adaptive.coupled import aggregate_eligible
            if not aggregate_eligible(net.problem, d) or not net.iterative or net._mapped_faces is None:
                raise ValueError('分层聚合仅可用于已映射的固定裸板稳态 CG')
        if aggregate or compact_pulse:
            # Shared immutable board columns. The matrix product below owns
            # the mutable RHS. No package, block or shell rows were requested.
            K_sys, C_sys, Q_sys = net.K, net.C.ravel(), Q_board_unit
            amb_g, aux_idx, bdr = net.g_amb.ravel(), [], 0
            info['aux_names'] = []
        else:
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
    # The FEM network also has immutable pad columns. Only share the map
    # when the validated system has no extra package / enclosure rows.
    mixed_pads = (hasattr(net, 'mixed_backend') and joule is not None
                  and run_mode == 'pulse' and not border and not aux
                  and d.get('mode') == 'load' and not d.get('packages')
                  and not d.get('packagePaths') and Q_ext_unit.shape == Q_unit_board.shape)
    if mixed_pads:
        Q_ext_unit = Q_unit_board = _pulse_pad_map(Q_unit_board)
    if getattr(net, 'auto_pending', False) and net.iterative:
        # The direct-factor budget already forced CG. Check the complete
        # enclosure before reporting which native preconditioner can run.
        from adaptive.coupled import select_enclosure_cpu
        select_enclosure_cpu(d, context, K, border)
        if not getattr(net, 'auto_native', True):
            native_stats = None
    if tree_backend is not None and border and native_stats is None:
        # CUDA cannot solve an enclosure. Route before creating the steady
        # factor so the same checked CPU policy reaches the transient stepper.
        native_stats = tree_backend.prepare_enclosure_cpu(K, border)
    if native_stats and native_stats.pop('pending_enclosure', False):
        from adaptive.coupled import select_enclosure_cpu
        if select_enclosure_cpu(d, context, K, border):
            selected = _large_pulse_stats(d, context, observer)
            if selected is None:
                selected = _native_cpu_stats(d['electrical'])
                selected['schur_border'] = border
            native_stats.update(selected)
            estimate = info['estimated_bytes'] = context['estimate']
        else:
            native_stats = None
    if native_stats and native_stats.get('steady'):
        from adaptive.native_amg import supported_size as native_size
        native_stats.update(rows=K.shape[0], nnz=K.nnz)
        if border:
            native_stats['fallback'] = 'steady_border'
        elif not native_size(K, large=True):
            native_stats['fallback'] = 'steady_size'
    if native_stats and native_stats.get('block_border'):
        from adaptive.bordered_amg import supported_size
        native_stats.update(rows=K.shape[0], nnz=K.nnz)
        if native_stats['block_border'] != border or not supported_size(K, border, large=True):
            native_stats.setdefault('fallback', 'enclosure block or operator size unsupported')
    if native_stats and native_stats.get('schur_border'):
        from adaptive.bordered_amg import supported_size
        if native_stats['schur_border'] != border or not supported_size(
                K, border, large=bool(native_stats.get('large_board'))):
            native_stats['fallback'] = 'enclosure border or operator size unsupported'
        elif getattr(net, '_fixed_faces', None) is not None:
            # This one-use pulse has completed board-to-shell assembly. The
            # extended K now owns all coefficients for both CPU paths and probes.
            net.K = None
    aux_map = {name: idx for name, idx in zip(info['aux_names'], aux)}
    if adaptive:
        from adaptive.boundaries import FrozenFactor
        base_matrix, base_ground = K, ambient_g
        if 'thermal_factor' not in context:
            context['thermal_factor'] = FrozenFactor(net, border)
            context['thermal_factor'].native_stats = native_stats
            # Transient steps and event probes own separate FrozenFactors.
            context['thermal_factor'].steady_sweeps = bool(
                native_stats and native_stats.get('variable_copper') and not border
                and getattr(net.boundary.law, 'raster_k0', None) is not None)
        if (run_mode == 'steady' and joule is not None and net.iterative and not border
                and not net.boundary.variable and net.boundary.law is None
                and K.shape[0] >= 100000 and np.dtype(np.intp).itemsize == 8):
            context['thermal_factor'].begin_fixed_steady()
    # Check that every active thermal connected component has at least one dissipation anchor.
    anchored = (adaptive and getattr(net, 'aggregate_steady', False)
                and getattr(net, 'anchors_preserved', False) and not border and K is net.K)
    if not anchored and not np.all(ambient_g > 0):
        if adaptive:
            _, component = sp.csgraph.connected_components(K, directed=False)
            check(np.all(np.bincount(component, weights=ambient_g) > 0),
                  '存在没有散热路径的热网络连通分量')
        else:
            active_nodes = np.ones(len(C), dtype=bool)
            if hasattr(net, 'active'):
                act_board = np.broadcast_to(net.active[None], (net.nl, ny, nx)).ravel()
                if net.drop is not None:
                    act_board = act_board & ~net.drop.ravel()
                active_nodes[:size] = act_board
            keep = np.flatnonzero(active_nodes)
            if keep.size:
                _, component = sp.csgraph.connected_components(K.tocsr()[keep][:, keep], directed=False)
                check(np.all(np.bincount(component, weights=ambient_g[keep]) > 0),
                      '存在没有散热路径的热网络连通分量')

    def factor(A, bdr=border):
        if adaptive:
            return net.factor(A)
        if bdr:
            if pure_gpu is not None:
                info['pure_thermal_backend'].update(reason='bordered_matrix', eligible=False)
            return Bordered(A, bdr)
        if pure_gpu is not None and not is_nl and observer is None:
            return pure_gpu.factor(A, kind='thermal')
        if not is_nl and observer is not None:
            return getattr(observer, 'linear_factor', fvm.lu_factor)(A)
        return fvm.lu_factor(A)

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
    progress.enter_phase('steady_picard', 'pre_steady', 'steady', 'steady_ref', reset_metrics=True)
    if progress.is_active():
        _req_backend = (tree_backend.stats.get('requested') if tree_backend is not None else
                        (d.get('electrical') or {}).get('transient_backend') if joule is not None else None)
        progress.emit_now(
            thermal_mesh='mixed' if hasattr(net, 'mixed_backend') else 'quadtree' if adaptive else 'regular',
            requested_backend=net.mixed_backend.requested if hasattr(net, 'mixed_backend') else _req_backend,
            actual_backend=None if hasattr(net, 'mixed_backend') else 'cpu',
            fallback_reason=tree_backend.stats.get('fallback') if tree_backend else None,
        )
        if adaptive and not hasattr(net, 'mixed_backend'):
            factor_obj = context.get('thermal_factor')
            iterative = bool(getattr(factor_obj, 'net', net).iterative) if factor_obj is not None else bool(getattr(net, 'iterative', False))
            am = info.get('adaptive_mesh') or {}
            fields = dict(
                # CUDA admission is provisional until the first accepted solve.
                adaptive_solver='cg' if iterative else 'direct',
                adaptive_fallback=(getattr(factor_obj, 'cg_info', {}) or {}).get('fallback'),
                amgcl_reason=_amgcl_reason(d, net, joule, observer, native_stats, border),
            )
            if am.get('estimated_direct_bytes') is not None:
                fields['direct_est_mb'] = round(float(am['estimated_direct_bytes']) / 1048576, 2)
                fields['direct_budget_mb'] = round(float(memory.desktop_budget_bytes()) / 1048576, 2)
            progress.emit_now(**fields)
    rom = None
    if isinstance(d.get('thermal_rom'), dict) and d['thermal_rom'].get('enabled') is True:
        from thermal_rom import prepare as prepare_rom
        rom, diagnostics = prepare_rom(
            d, net, K, C, Q_ext_unit, Q, border=border,
            linear_board=not is_nl and P is None and observer is None and not d.get('checkOnly'),
        )
        info['thermal_rom'] = diagnostics
        if rom is None:
            notes.append('热降阶回退至全阶求解 · ' + diagnostics['reason'])
    coupled = None
    if joule is not None and isinstance((d.get('electrical') or {}).get('thermal_rom'), dict):
        from coupled_rom import bind
        coupled = bind(d, net, K, C, observer)
        if coupled is not None and not adaptive:
            coupled.diag['setup_reused'] = bool(context.get('_coupled_setup_reused'))
    if is_nl:
        t_limit = float(nl_cfg.get('tLimitC', 175.0))
        p_models = nl_cfg.get('powerModels') or {}

        theta0 = np.zeros((len(C), 1), dtype=float)
        init_p = np.array([float(r[6]) for r in d['sources']], dtype=float)
        if observer is not None and observer.steady_override is not None:
            init_p = observer.steady_override.copy()
        if joule is not None:
            init_p = np.append(init_p, joule(theta0[:, 0], 1.)[1])

        def _global_picard_step(cur_theta, _it):
            nonlocal K, C, Q, ambient_g, aux, border, W, Q_ext_unit, native_stats
            progress.update(picard_iteration=int(_it))
            T_vec_C = cur_theta[:, 0] + amb
            if adaptive:
                K, ambient_g, eff_h_step, hanging, signature = net.boundary.system(base_matrix, base_ground, cur_theta[:, 0])
            else:
                T_layers_C = T_vec_C[:size].reshape(net.nl, ny, nx)
                shell_in_C = float(T_vec_C[aux_map['Shell_in']]) if 'Shell_in' in aux_map else None
                if hasattr(net, 'ecu'):
                    shell_in_C = net.ecu.mean_inside(T_vec_C)
                eff_h_step = apply_nonlinear_state(
                    net, base_state, T_layers_C, d, shell_in_C=shell_in_C, state_C=T_vec_C,
                    air_C=T_vec_C[aux_map['Air']] if 'Air' in aux_map else None,
                )
            powers, fb_t, f_warns = eval_component_powers(
                d['sources'], p_models, T_vec_C, Q_unit_board, aux_map, amb
            )
            if observer is not None and observer.steady_override is not None:
                powers[observer.indices] = observer.steady_override[observer.indices]
            saved_notes = len(info['notes'])
            if adaptive:
                Q = Q_ext_unit @ powers[:, None]
                deferred = net.correction_rhs(cur_theta, hanging)
                Q[:size, 0] += deferred
            else:
                K, C, Q, ambient_g, aux, border, W, Q_ext_unit = build_system(Q_unit_board, powers)
            if joule is not None:
                heat, loss = joule(cur_theta[:, 0], 1.)
                Q[:size, 0] += heat
                powers = np.append(powers, loss)
            del info['notes'][saved_notes:]

            proposed = coupled.predict(K, Q[:, 0]) if coupled is not None else None
            if proposed is not None:
                theta_new = proposed[:, None]
            elif adaptive:
                gpu = tree_backend.try_gpu(K, Q[:, 0], border, False) if tree_backend is not None else None
                if gpu is not None:
                    theta_new = gpu[:, None]
                else:
                    adaptive_factor = context['thermal_factor']
                    if tree_backend is not None and not border and native_stats is None:
                        native_stats = tree_backend.fallback_stats()
                        adaptive_factor.native_stats = native_stats
                    if native_stats and (native_stats.get('krylov_history') or native_stats.get('steady_history')):
                        adaptive_factor.history_step = dict(stage='steady', iteration=_it, start=None,
                                                            dt=None, weight=None, scale=None)
                    # Only this full pre-pulse operator has the steady graph
                    # contract. Transient factors and event probes are distinct.
                    adaptive_factor.pre_steady = (run_mode == 'pulse' and joule is not None
                                                  and observer is None and native_stats is not None)
                    theta_new = adaptive_factor.solve(K, Q, signature, cur_theta)
                    if (d.get('electrical') or {}).get('save_stage_data') is True:
                        from stage_archive import current
                        archive = current()
                        if archive is not None:
                            archive.linear('steady', K, Q, cur_theta, theta_new, border)
            elif context.get('_steady_reference') is not None:
                check(joule is not None and run_mode == 'steady' and not border, '迭代参考不支持此工况')
                theta_new = context['_steady_reference'].solve(K, Q, cur_theta)
            elif joule is not None and (run_mode == 'steady' or coupled is not None) and not border:
                # Reuse only identical thermal operators within this electrical search.
                cached = context.get('thermal_lu')
                if cached is None or (cached[0] != K).nnz:
                    context.pop('thermal_lu', None)
                    cached = None
                    cached = context['thermal_lu'] = (K.copy(), factor(K, border))
                theta_new = cached[1].solve(Q)
            else:
                theta_new = factor(K, border).solve(Q) if border else fvm.direct_solve(K, Q)
            if coupled is not None and proposed is None:
                coupled.learn(theta_new[:, 0])
            return dict(
                theta_new=theta_new,
                deferred=deferred if adaptive else None,
                hanging=hanging if adaptive else None,
                powers=powers,
                q_sum=max(float(Q.sum()), 1e-9),
                fb_temps=fb_t,
                fit_warns=f_warns,
                eff_h_info=eff_h_step,
            )

        def _global_picard_conv(relaxed_theta, _powers, _dT, _dP, step_info):
            bal_err = float(np.max(np.abs(ambient_g @ relaxed_theta - Q.sum(0))))
            if bal_err > max(1e-8, 0.001 * step_info['q_sum']):
                return False
            if adaptive:
                change = net.correction_rhs(relaxed_theta, step_info['hanging']) - step_info['deferred']
                return np.max(abs(change)) <= max(1e-12, 1e-5 * step_info['q_sum'])
            return True

        pic_res = None
        if native_stats is not None and run_mode == 'pulse':
            import pulse_reference
            if pulse_reference.eligible(d, net, joule, native_stats):
                pic_res = pulse_reference.try_reference(
                    theta0, init_p, nl_cfg, amb, _global_picard_step,
                    _global_picard_conv, joule, native_stats)
                if pic_res is None:
                    context.pop('thermal_factor').close()
                    context['thermal_factor'] = FrozenFactor(net, border)
                    context['thermal_factor'].native_stats = native_stats
                    notes.append('前置稳态加速不适用，已从环境温度按原松弛策略重算。')
        if pic_res is None:
            pic_res = solve_steady_picard(theta0, init_p, nl_cfg, amb, _global_picard_step, _global_picard_conv,
                                           accept_candidate=hasattr(net, 'mixed_backend'))
        if coupled is not None and run_mode == 'pulse':
            coupled.steady_converged = bool(pic_res['converged'])
            context.pop('thermal_lu', None)
        steady = pic_res['theta']
        if adaptive:
            info['cg_iterations'] = context['thermal_factor'].cg_iterations
            info['cg_preconditioner'] = context['thermal_factor'].cg_info.copy()
            info['cg_max_residual_W'] = context['thermal_factor'].cg_residual
            info['boundary_factorizations'] = context['thermal_factor'].count
            info['boundary_refactors'] = context['thermal_factor'].retries
            if native_stats and native_stats.get('steady'):
                actual = info['cg_preconditioner']
                native_stats.update(method=actual.get('method'))
                info['native_amg'] = native_stats
            if run_mode != 'steady':
                released = context.pop('thermal_factor')
                if native_stats is not None:
                    released.close()
                    native_stats['steady_calls'] = native_stats['calls']
                    native_stats['steady_team_samples'] = native_stats.get('team_samples', 0)
                    native_stats['main_team_samples'] = 0
                    if native_stats['steady_team_samples']:
                        native_stats['steady_min_observed_threads'] = native_stats['min_observed_threads']
                del released
            # Report the flux at the accepted state, including tangential correction.
            change = net.correction_rhs(steady, pic_res['info']['hanging']) - pic_res['info']['deferred']
            Q[:size, 0] += change
            info['deferred_change_W'] = float(np.max(abs(change)))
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
        reference_start = len(notes)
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
        if run_mode != 'steady':
            for i in range(reference_start, len(notes)):
                notes[i] = '持续稳态参考（不参与瞬态判定）' + notes[i].replace('（已按“超限”判定）', '')
        nl_log = dict(
            enabled=True,
            iterations=iter_used,
            converged=converged,
            status=status,
            peak_C=max_T_C,
            max_dT_K=round(last_dT, 5),
            rel_dP_pct=round(last_dP * 100.0, 4),
            balance_pct=100 * float(np.max(np.abs(ambient_g @ steady - Q.sum(0)))) / q_sum,
            final_powers_W=[float(x) for x in final_powers],
            feedback_temps_C=[round(float(x), 3) for x in fb_temps],
            eff_h=eff_h_info,
        )
        lookups = table_feedback(d['sources'], p_models, fb_temps, final_powers, aux_map)
        if lookups:
            nl_log['table_feedback'] = lookups
    else:
        steady = rom.steady if rom is not None else factor(K, border).solve(Q)

    check(np.isfinite(steady).all(), '稳态求解失败，存在非有限温度')
    flow_check = getattr(net, 'audit_heat_flow', None)
    if flow_check is not None and run_mode == 'steady' and (not is_nl or converged):
        flow_check(steady[:, 0], None)
    flows = None
    if d.get('packagePaths') and d['mode'] == 'load':
        # Each trial owns its results, including ampacity searches.
        info['ports'] = [dict(port) for port in info['ports']]
        flows = PathFlows(net, amb, info['ports'], P)
        if run_mode == 'steady':
            flows.sample(steady[:, 0])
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
        time_kind='steady' if run_mode == 'steady' else 'transient',
        nonlinearMode=nonlinear_physics,
    )

    if hasattr(net, 'ecu'):
        info['ecu'] = net.ecu.report(steady[:, 0], amb, info['balance'])
        info['nodes'] = len(C)

    def extract_all_layers(state):
        if d.get('checkOnly') or d.get('fields') is False:
            return None, None
        full = P @ state if P is not None else state
        if adaptive:
            from adaptive.recovery import display_field
            arr = (net.display_field(full[:board_size]) if hasattr(net, 'display_field')
                   else display_field(net, full[:board_size]))
            return arr, [net.boundary.flux(column)
                         for column in full.T]
        arr = full[:size].reshape(net.nl, ny, nx, -1)[:b.layers].transpose(3, 0, 1, 2).astype(np.float32)
        fluxes = [_compute_boundary_flux(net, full[:, j], b, amb, aux_map) for j in range(full.shape[1])]
        return arr, fluxes

    def _fmt_moment_time(sec):
        v = float(sec)
        if abs(v) < 1e-9:
            return '0 s'
        if abs(v) < 1.0:
            ms = round(v * 1000.0, 2)
            return f'{ms:g} ms'
        if abs(v) < 10.0:
            return f'{round(v, 2):g} s'
        return f'{round(v, 1):g} s'

    def _build_snapshot_targets(total_dur, key_marks, bytes_per_frame):
        raw_step = d.get('snapshotStep')
        if raw_step is None or total_dur <= 0:
            return None, None
        try:
            req_step = float(raw_step)
        except Exception:
            return None, None
        if not np.isfinite(req_step) or req_step <= 0:
            return None, None
        window_clock = context.get('window_clock')
        max_frames = max(4, min(60 if window_clock else 200, int(d.get('snapshotMaxFrames', 120))))
        max_bytes = (48 if window_clock else 64) * 1024 * 1024
        mem_cap = max(4, int(max_bytes // max(1, bytes_per_frame)) - 1)
        cap = max(4, min(max_frames, mem_cap))

        from snapshot_times import bounded_times
        dedup, truncated = bounded_times(total_dur, req_step, key_marks, cap)
        eff_step = total_dur/(cap-1) if truncated else req_step

        est_mb = round(((1 + len(dedup)) * bytes_per_frame) / (1024.0 * 1024.0), 2)
        meta = dict(
            requested_step_s=round(req_step, 6),
            effective_step_s=round(eff_step, 6),
            count=len(dedup),
            truncated=truncated,
            est_mb=est_mb,
        )
        return dedup, meta

    field_moments = []
    flux_moments = []
    moment_labels = []
    moment_times_s = []

    arr0, flux0 = extract_all_layers(steady)
    if arr0 is not None:
        field_moments.append(arr0)
        flux_moments.append(flux0)
        moment_labels.append('持续发热稳态')
        moment_times_s.append(None)

    def _build_verdict_meta(peak_rise_board, aux_matrix=None, converged_flag=True, stop_reason_val='completed', fuse_flag=False, accepted_tj=None):
        t_lim = float(nl_cfg.get('tLimitC', 175.0))
        has_tj = any(nm.startswith('Tj_') for nm in info.get('aux_names', []))
        peak_ref = amb + float(peak_rise_board)
        if has_tj and aux_matrix is not None:
            tj_ids = [i for i, nm in enumerate(info['aux_names']) if nm.startswith('Tj_')]
            arr_aux = np.asarray(aux_matrix, dtype=float)
            if arr_aux.size and tj_ids:
                peak_tj = amb + float(np.max(arr_aux[..., tj_ids]))
                peak_ref = max(peak_ref, peak_tj)
        if accepted_tj is not None:
            peak_ref = max(peak_ref, amb + accepted_tj)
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

    def _guard_result_pack():
        if not field_moments:
            return
        # Stacking plus the contiguous byte export is about twice the stored fields.
        pack_bytes = 2 * sum(np.asarray(block).nbytes for block in field_moments)
        ok_pack, _ = memory.check_desktop_budget('pre_result_pack', pack_bytes)
        check(ok_pack, '结果打包超出桌面内存预算')

    if run_mode == 'steady':
        steady_fuse = bool(nl_log and is_fuse_status(nl_log.get('status')))
        steady_conv = True if not nl_log else bool(nl_log.get('converged'))
        steady_reason = (nl_log['status'] if steady_fuse else ('completed' if steady_conv else 'not_converged')) if nl_log else 'completed'
        full_steady = P @ steady if P is not None else steady
        peak_board_rise = float(np.max(full_steady[:board_size]))
        if joule is not None:
            joule.capture(steady[:, 0], None, aux_map, powered=True)
        info.update(_build_verdict_meta(peak_board_rise, info['aux_steady'], steady_conv, steady_reason, steady_fuse))
        info.update(
            # Static values live in steady and aux_steady. No time steps were taken.
            t=[], z=[], aux=[],
            # Keep the numeric alias for existing balance checks.
            transient_balance_W=info['balance'],
            moment_labels=moment_labels,
            moment_times_s=moment_times_s,
            default_moment_idx=0,
            snapshot_meta=None,
            boundary_flux=flux_moments,
            maps=[],
        )
        if field_moments:
            progress.enter_phase('pack')
            progress.emit_now(frames_done=0, frames_total=len(field_moments))
            _guard_result_pack()
            stacked = np.stack(field_moments, axis=0)
            LAST_FIELD_BYTES = stacked.tobytes()
            progress.emit_now(frames_done=len(field_moments), frames_total=len(field_moments))
            info['fields_meta'] = dict(
                moments=int(stacked.shape[0]),
                cases=int(stacked.shape[1]),
                layers=int(stacked.shape[2]),
                ny=int(stacked.shape[3]),
                nx=int(stacked.shape[4]),
                dtype='float32',
            )
        return info

    if compact_pulse or (native_stats and native_stats.get('schur_border') and getattr(net, '_fixed_faces', None) is not None):
        # Steady diagnostics and the first output frame have consumed these
        # vectors. Keep the assembled system, Q and the independent unit loads.
        theta0 = change = pic_res = steady = component = None
    steps = int(vals([d['steps']], 4, 60)[0])
    check(steps == d['steps'], '时间步数必须为整数')
    x = np.zeros_like(Q)
    if observer is not None and observer.initial is not None:
        initial = np.asarray(observer.initial).ravel()
        count = min(initial.size, len(x))
        x[:count, 0] = initial[:count]
    time = [0.0]
    if flows is not None:
        flows.sample(x[:, 0], 0.)
    extra = [x[aux].T.tolist()]
    z = [(W @ x).T.tolist()]
    loss = ambient_g @ x
    energy_error = 0.0

    # Prepare transient snapshot schedule when fields are requested (non-observer direct solve)
    can_emit_fields = (observer is None) and (not d.get('checkOnly')) and (d.get('fields') is not False)
    bytes_per_frame = int(Q.shape[1] * b.layers * ny * nx * 4)
    snap_targets = None
    snap_meta = None
    key_marks = {}
    sched_pre = None
    if run_mode == 'pulse':
        vals([d['heat']], 0.001, 1e6)
        vals([d['cool']], 0, 1e6)
        total_dur_s = float(d['heat']) + float(d['cool'])
        if float(d['heat']) > 0:
            key_marks[float(d['heat'])] = '加热结束'
        if float(d['cool']) > 0:
            key_marks[total_dur_s] = '冷却结束'
    else:
        sched_pre = _scheduled_loads(d, notes)
        total_dur_s = float(sched_pre[-1][0]) if sched_pre else 0.0
        if total_dur_s > 0:
            key_marks[total_dur_s] = '工况结束'

    if can_emit_fields:
        snap_targets, snap_meta = _build_snapshot_targets(total_dur_s, key_marks, bytes_per_frame)
    snap_cursor = 0
    snap_peak_idx = None
    snap_peak_val = -1.0
    snap_heat_end_idx = None

    from snapshot_times import frame_label

    def _record_snap_frame(t_val, state_vec):
        nonlocal snap_peak_idx, snap_peak_val, snap_heat_end_idx
        arr_s, flux_s = extract_all_layers(state_vec)
        if arr_s is None:
            return
        idx = len(field_moments)
        field_moments.append(arr_s)
        flux_moments.append(flux_s)
        moment_labels.append(frame_label(t_val, key_marks))
        moment_times_s.append(float(t_val))
        cur_mx = float(np.max(arr_s)) if arr_s.size else 0.0
        if cur_mx > snap_peak_val:
            snap_peak_val = cur_mx
            snap_peak_idx = idx
        if run_mode == 'pulse' and t_val == float(d['heat']):
            snap_heat_end_idx = idx

    if snap_targets:
        while snap_cursor < len(snap_targets) and snap_targets[snap_cursor] <= 1e-9:
            _record_snap_frame(0.0, x)
            snap_cursor += 1

    stepper = None
    lin_steps = 0
    progress.enter_phase('transient', reset_metrics=True)
    if progress.is_active():
        progress.emit_now(
            sim_time_s=0.0,
            sim_time_total_s=float(total_dur_s),
            accepted_steps=0,
            frames_done=0 if snap_targets else None,
            frames_total=(len(snap_targets) if snap_targets else None),
            actual_backend='cpu',
            fallback_reason=tree_backend.stats.get('fallback') if tree_backend else None,
        )
    accepted_hook = getattr(observer, 'accepted', None)
    tj_rows = [idx for label,idx in zip(info['aux_names'],aux) if label.startswith('Tj_')]
    accepted_tj = None

    def observe_state(t, state):
        nonlocal peak_tr_rise, peak_time, peak_state, accepted_tj
        peak = board_peak(state)
        if peak > peak_tr_rise:
            peak_tr_rise, peak_time = peak, t
            if run_mode != 'pulse' and d.get('fields') is not False:
                peak_state = state.copy()
        if tj_rows:
            tj = float(np.max(state[tj_rows]))
            accepted_tj = tj if accepted_tj is None else max(accepted_tj,tj)
        if accepted_hook is not None:
            accepted_hook(t,state[:,0])

    def thermal_accepted(_stepper, _before, after, start, dt, *_):
        observe_state(start+dt, after[:,None])

    if is_nl:
        on_accept = joule.attach_tracker(aux_map) if joule is not None else thermal_accepted
        stepper = PicardStepper(net, base_state, d, Q_unit_board, aux_map, joule=joule, on_accept=on_accept,
                                tree_backend=tree_backend, allow_warm_start=observer is None)
        stepper.coupled_rom = coupled
        if mixed_pads:
            stepper.system = base_matrix, C, Q_ext_unit, base_ground, 0, None
        if native_stats is not None:
            # Fast-reference and retry paths can start without a native prelude.
            native_stats.setdefault('steady_team_samples', 0)
            native_stats.setdefault('main_team_samples', 0)
            stepper.log['native_amg'] = native_stats
            if compact_pulse:
                # Reuse K and the original unit columns. The steady RHS
                # includes Joule power and must never become a source map.
                stepper.system = base_matrix, C, Q_ext_unit, base_ground, 0, None
                native_stats['compact_pulse'] = True
            elif (border and native_stats.get('schur_border') == border
                    and stepper.fixed_matrix and stepper._cache_adaptive_matrix):
                # Same fixed extend() as the reference solve. Q itself includes
                # the last Picard load; only the unit columns may be reused.
                stepper.system = base_matrix, C, Q_ext_unit, base_ground, border, None
                if auto_time and stepper._tree_probe_cache:
                    from adaptive.bordered_amg import begin_fixed_pulse
                    begin_fixed_pulse(d, base_matrix, border, native_stats,
                                      enclosure_cpu=stepper._enclosure_cpu)
        nl_log['transient'] = stepper.log
        if (joule is not None and run_mode == 'pulse' and not auto_time
                and (d.get('electrical') or {}).get('auto_time_step') is True):
            reason = ('当前使用规则网格' if not adaptive else
                      '局部细窗使用同步步长' if observer is not None else
                      '温变铜或非线性边界的自动步长需选择智能加密和仅 CPU')
            stepper.log['auto_time_step_skipped'] = reason
            notes.append('自动时间步未启用，按分段时间步求解。' + reason)
        nl_log['steady_reference'] = dict(status=nl_log['status'], converged=nl_log['converged'],
                                          peak_C=nl_log['peak_C'])
        nl_log.update(status='converged', converged=True)

    def board_peak(state):
        values = P @ state if P is not None else state
        return float(np.max(values[:board_size]))

    peak_tr_rise = board_peak(x)
    peak_time = 0.
    peak_state = None
    observe_state(0., x)
    if joule is not None and joule.via_recorder is not None:
        joule.via_recorder.sample(x[:,0],0.,amb,joule.current,True,initial=True)

    def audit(before, after, out, src_col, dt_val):
        sink = ambient_g @ after
        err = (C / dt_val) @ (after - before) + 0.5 * (out + sink) - src_col.sum(axis=0)
        return sink, float(np.max(abs(err)))

    # One owner per transient. Never share a live numeric factor with the
    # steady reference, another solve, or nonlinear event probes.
    stage_factor = None

    def advance_segment(duration, Q_seg, n_steps, is_first_seg=False, seg_power_scale=None):
        nonlocal stage_factor
        nonlocal x, loss, energy_error, snap_cursor, peak_tr_rise, peak_time, peak_state, lin_steps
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
        # A smart window and its whole-board alternative share the original
        # geometric time grid. Snapshot requests only interpolate that grid.
        snap_dt_cap = snap_meta['effective_step_s'] if snap_meta and not context.get('window_clock') else None
        clock = None
        if auto_time:
            from adaptive_time import ThermalClock
            cfg = d.get('electrical') or {}
            fast = (cfg.get('fast_auto_step') is True and cfg.get('thermal_mode') == 'smart'
                    and cfg.get('transient_backend', 'cpu') == 'cpu'
                    and cfg.get('reject_over_target') is not True)
            # Only explicit CPU pulse studies can use the coarsest clock.
            # A stored UI preference must never loosen an ampacity search.
            estimate = (fast and cfg.get('quick_estimate') is True and cfg.get('action') == 'coupled'
                        and d.get('runMode') == 'pulse' and cfg.get('transient_backend') == 'cpu')
            if estimate and native_stats and native_stats.get('step_reuse') and not native_stats.get('fallback'):
                # Main steps only. Steady iteration is already complete and
                # event probes construct separate, strict solver statistics.
                native_stats['estimate_transient'] = True
            clock = ThermalClock(stepper.log, reject=cfg.get('reject_over_target') is True,
                                 fast=fast and cfg.get('action') != 'ampacity', estimate=estimate)
        for stage in range(count):
            stage_dur = duration * (2 ** stage) / ((2 ** count) - 1)
            stage_steps = n_steps
            if snap_dt_cap is not None and observer is None and (stage_dur / n_steps) > snap_dt_cap * 1.05:
                stage_steps = min(400, max(n_steps, int(np.ceil(stage_dur / snap_dt_cap))))
            dt = stage_dur / stage_steps
            lu = None
            B = None
            try:
                if not is_nl and rom is None:
                    D = sp.diags(C / dt)
                    A_step = (D + 0.5 * K).tocsc()
                    if stage_factor is None:
                        lu = factor(A_step, border)
                    else:
                        # prepare checks the graph and refreshes numeric factors
                        # and shell responses for the actual C/dt.
                        lu = stage_factor
                        lu.prepare(A_step)
                    del A_step
                    B = (D - 0.5 * K).tocsr()
                if clock is not None:
                    stage_end = start + duration * ((2 ** (stage+1))-1) / ((2 ** count)-1)
                    intervals = clock.intervals(time[-1], stage_end, dt, snap_dt_cap)
                else:
                    intervals = (dt for _ in range(stage_steps))
                for i, dt in enumerate(intervals):
                    t_prev = time[-1]
                    before = x
                    startup = stage == 0 and i == 0
                    if is_nl:
                        forced = observer.forced(t_prev + 0.5 * dt) if observer is not None else None
                        if clock is not None and clock.reject:
                            state, applied, dt = clock.advance(stepper, x[:, 0], t_prev, dt, seg_power_scale, startup)
                        else:
                            subdivisions = stepper.log['subdivisions']
                            state, applied, _ = stepper.advance(x[:, 0], t_prev, dt, seg_power_scale, startup, forced=forced)
                            if clock is not None:
                                clock.accepted(x[:, 0], state, dt, stepper.log['subdivisions'] != subdivisions,
                                               projected=coupled is not None and coupled.diag['reduced_solves'] > 0)
                        x = state[:, None]
                        err = stepper.log['max_balance_W']
                        nl_log['transient_end_powers_W'] = applied.tolist()
                        if d.get('recordPowerHistory'):
                            nl_log.setdefault('step_powers_W', []).append(applied.tolist())
                    else:
                        if rom is not None:
                            x, audit_state = rom.advance(dt, startup, seg_power_scale)
                        else:
                            x, audit_state, _ = advance_linear_cn_step(
                                lu, C, before, Q_seg, dt, startup=startup, B_mat=B
                            )
                        out_loss = ambient_g @ audit_state if startup else loss
                        if startup:
                            observe_state(t_prev + .5 * dt, audit_state)
                        loss, err = audit(before, x, out_loss, Q_seg, dt)
                        lin_steps += 1
                    energy_error = max(energy_error, err)
                    t_curr = t_prev + dt
                    if abs(t_curr - (start+duration)) <= 1.e-12 * duration:
                        t_curr = start+duration
                    if flows is not None:
                        flows.sample(x[:, 0], t_curr)
                    extra.append(x[aux].T.tolist())
                    time.append(t_curr)
                    z.append((W @ x).T.tolist())
                    if not is_nl or joule is not None:
                        observe_state(t_curr,x)
                    if joule is not None:
                        joule.capture(x[:, 0], time[-1], aux_map, powered=bool(seg_power_scale))
                    if observer is not None:
                        observer.step(t_curr, x[:, 0], applied if is_nl else None)
                    if snap_targets:
                        while snap_cursor < len(snap_targets) and snap_targets[snap_cursor] <= t_curr + 1e-9:
                            t_cap = snap_targets[snap_cursor]
                            if abs(t_cap - t_curr) <= 1e-9:
                                x_cap = x
                            elif abs(t_cap - t_prev) <= 1e-9:
                                x_cap = before
                            else:
                                alpha = max(0.0, min(1.0, (t_cap - t_prev) / max(1e-12, t_curr - t_prev)))
                                x_cap = before + alpha * (x - before)
                            _record_snap_frame(t_cap, x_cap)
                            snap_cursor += 1
                    if progress.is_active():
                        _steps_done = int(stepper.log['steps']) if is_nl else int(lin_steps)
                        progress.update(
                            sim_time_s=float(t_curr),
                            sim_time_total_s=float(total_dur_s),
                            accepted_steps=_steps_done,
                            frames_done=(len(field_moments) - 1 if snap_targets else None),
                        )
            finally:
                if hasattr(lu, 'retain_linear_stage'):
                    if lu.retain_linear_stage():
                        stage_factor = lu
                    else:
                        lu.close()
                        stage_factor = None
                lu = None
                B = None
        time[-1] = start + duration
        if snap_targets:
            while snap_cursor < len(snap_targets) and snap_targets[snap_cursor] <= time[-1] + 1e-6:
                _record_snap_frame(snap_targets[snap_cursor], x)
                snap_cursor += 1
        if observer is not None:
            observer.finish(time[-1], x[:, 0])

    try:
        if run_mode == 'pulse':
            if d['heat'] > 0:
                switches = getattr(joule.circuit,'profile_times',()) if joule is not None else ()
                heat = float(d['heat'])
                if switches:
                    for left, right in zip([0., *switches], [*switches, heat]):
                        joule.circuit.set_profile_time(left)
                        # Re-start the integration at the exact switch. The
                        # previous segment already checked its left limit.
                        joule(x[:,0],1.)
                        joule.drop = max(joule.drop, joule.last_drop)
                        advance_segment(right-left,Q,steps,is_first_seg=True,seg_power_scale=1.)
                else:
                    advance_segment(heat, Q, steps, is_first_seg=True, seg_power_scale=1.0)
                if flow_check is not None:
                    flow_check(x[:, 0], heat)
                if not snap_targets:
                    arr_h, flux_h = extract_all_layers(x)
                    if arr_h is not None:
                        field_moments.append(arr_h)
                        flux_moments.append(flux_h)
                        moment_labels.append('加热结束')
                        moment_times_s.append(float(d['heat']))
            if d['cool'] > 0:
                advance_segment(float(d['cool']), np.zeros_like(Q), steps, is_first_seg=True, seg_power_scale=0.0)
                if not snap_targets:
                    arr_c, flux_c = extract_all_layers(x)
                    if arr_c is not None:
                        field_moments.append(arr_c)
                        flux_moments.append(flux_c)
                        moment_labels.append('冷却结束')
                        moment_times_s.append(float(d['heat']) + float(d['cool']))
        else:
            sched = sched_pre

            for seg_i in range(len(sched) - 1):
                t0, pvec, drive = sched[seg_i]
                t1 = sched[seg_i + 1][0]
                dur = t1 - t0
                Q_seg = Q_ext_unit @ pvec.reshape(-1, 1)
                if P is not None:
                    Q_seg = P.T @ Q_seg
                seg_steps = max(4, min(steps, 12))
                advance_segment(dur, Q_seg, seg_steps, is_first_seg=(seg_i == 0), seg_power_scale=drive)
            if peak_state is None:
                peak_state = x
            if not snap_targets:
                if peak_state is not None:
                    arr_p, flux_p = extract_all_layers(peak_state)
                    if arr_p is not None:
                        field_moments.append(arr_p)
                        flux_moments.append(flux_p)
                        moment_labels.append('峰值时刻')
                        moment_times_s.append(float(peak_time))
                arr_e, flux_e = extract_all_layers(x)
                if arr_e is not None:
                    field_moments.append(arr_e)
                    flux_moments.append(flux_e)
                    moment_labels.append('工况结束')
                    moment_times_s.append(float(time[-1]))
    except Exception:
        LAST_FIELD_BYTES = None
        raise
    finally:
        if stage_factor is not None:
            stage_factor.close()
        if stepper is not None:
            stepper.close()

    if is_nl:
        for warning in stepper.log.get('power_warnings', ()):
            if warning not in notes:
                notes.append(warning)
        nl_log['peak_C'] = stepper.log['peak_C']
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

    if snap_meta and snap_meta.get('truncated'):
        notes.append(
            f"云图帧数按内存上限自动稀疏至 {snap_meta['count']} 帧（等效步进 {_fmt_moment_time(snap_meta['effective_step_s'])}，约 {snap_meta['est_mb']} MB）。"
        )
    info.update(transient_board_peak_C=amb+peak_tr_rise, transient_board_peak_s=peak_time)
    if hasattr(net, 'ecu'):
        info['ecu']['end'] = net.ecu.report(x[:, 0], amb)
        info['ecu']['end_time_s'] = float(time[-1])
    tr_fuse = bool(nl_log and is_fuse_status(nl_log.get('status')))
    tr_conv = True if not nl_log else bool(nl_log.get('converged'))
    tr_reason = (nl_log['status'] if tr_fuse else ('completed' if tr_conv else 'not_converged')) if nl_log else 'completed'
    info.update(_build_verdict_meta(peak_tr_rise, extra, tr_conv, tr_reason, tr_fuse, accepted_tj))

    default_moment_idx = 0
    if len(field_moments) > 1:
        if snap_heat_end_idx is not None:
            default_moment_idx = snap_heat_end_idx
        elif snap_peak_idx is not None:
            default_moment_idx = snap_peak_idx
        else:
            default_moment_idx = 1

    info.update(
        t=time,
        z=z,
        aux=extra,
        transient_balance_W=energy_error,
        moment_labels=moment_labels,
        moment_times_s=moment_times_s,
        default_moment_idx=int(default_moment_idx),
        snapshot_meta=snap_meta,
        boundary_flux=flux_moments,
        maps=[],
    )
    if field_moments:
        progress.enter_phase('pack')
        progress.emit_now(frames_done=0, frames_total=len(field_moments))
        _guard_result_pack()
        stacked = np.stack(field_moments, axis=0)
        LAST_FIELD_BYTES = stacked.tobytes()
        progress.emit_now(frames_done=len(field_moments), frames_total=len(field_moments))
        info['fields_meta'] = dict(
            moments=int(stacked.shape[0]),
            cases=int(stacked.shape[1]),
            layers=int(stacked.shape[2]),
            ny=int(stacked.shape[3]),
            nx=int(stacked.shape[4]),
            dtype='float32',
        )
    return info
