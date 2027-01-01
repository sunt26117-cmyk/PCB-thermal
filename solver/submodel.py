"""Adaptive Thermal Submodeling solver for multi-layer PCB FVM analysis.

Implements:
- Exact global coarse-face snapping for the I-B artificial cut interface with integer
  local mesh refinement so Q_cut is evaluated on the exact same geometric plane.
- Raw Gerber re-rasterization on the local window via gerber.Window(board_x0 + sub_x0,
  board_y0 + sub_y1, sub_w, sub_h) with WASM memory/pixel/timestep guardrails.
- Exact Dirichlet block elimination (steady K_II and transient Crank-Nicolson
  C_II/dt + K_II/2 with Rannacher startup, non-zero initial condition interpolation,
  and hard power-switching breakpoints).
- Zero double-counting of global shared nodes (Air, Shell_in, cross-boundary HS_*).
- Strict reuse of physics_nonlinear.py linearization functions (k_Cu(T), natural
  convection, Stefan-Boltzmann radiation, P(T) power models).
- Honest coupling semantics: one-way thermal boundary + bidirectional P_local_k(t)
  waveform power feedback with relaxation and divergence protection.
- Four-side (left/right/bottom/top) + copper/dielectric Q_cut verification to catch
  directional flux cancellation.
"""
from contextlib import contextmanager
import submodel_cache
import submodel_cpu
import submodel_mesh
import gc
import math
import os
import sys
import time as _time
import tracemalloc
import numpy as np
import scipy.sparse as sp

from engine import check_budget, prepare, solve_prepared, _build_base_state, _scheduled_loads
from port_area import contact
from source_pads import apply_pads, mark_envelopes, PathFlows
from thermal_ports import extend
from pcbthermal import fvm, gerber, copper, memory
from pcbthermal.geometry import part_weights
from pcbthermal.model import Problem, Dielectric, ImportedCopper
from physics_nonlinear import active_config, apply_nonlinear_state, eval_component_powers, has_nonlinear, table_feedback
from nonlinear_step import (
    PicardStepper,
    solve_steady_picard,
    advance_linear_cn_step,
    _energy_meter,
    thermal_status,
    is_fuse_status,
    evaluate_verdict,
)

# Safety guardrails: tighter in 32-bit browser WASM, expanded in native 64-bit desktop EXE
_NATIVE_64 = os.environ.get("PCB_THERMAL_NATIVE_64BIT") == "1"
MAX_SUBMODEL_RASTER_PIXELS = 16_000_000 if _NATIVE_64 else 4_000_000
MAX_SUBMODEL_CELLS = 400_000 if _NATIVE_64 else 120_000
MAX_SUBMODEL_TIMESTEPS = 1200 if _NATIVE_64 else 400

COUPLING_MODE_LABEL = "单向热边界 + 双向功耗反馈"
SHELL_BOUNDARY_LABEL = "单向外壳热边界（Air/Shell_in 温度取自全局粗模型）"


def _copy_board_physics(src_board, dst_board):
    """Copy stackup, materials, and boundary coefficients from src_board to dst_board."""
    dst_board.copper_thickness = list(src_board.copper_thickness)
    dst_board.ambient = float(src_board.ambient)
    dst_board.h_top = float(src_board.h_top)
    dst_board.h_bottom = float(src_board.h_bottom)
    dst_board.h_side = float(src_board.h_side)
    dst_board.via_plating = float(src_board.via_plating)
    dst_board.materials.k_copper = float(src_board.materials.k_copper)
    dst_board.materials.rho_copper = float(src_board.materials.rho_copper)
    dst_board.materials.cp_copper = float(src_board.materials.cp_copper)
    dst_board.materials.k_fr4_inplane = float(src_board.materials.k_fr4_inplane)
    dst_board.materials.k_fr4_through = float(src_board.materials.k_fr4_through)
    dst_board.materials.rho_fr4 = float(src_board.materials.rho_fr4)
    dst_board.materials.cp_fr4 = float(src_board.materials.cp_fr4)
    dst_board.dielectrics = None if src_board.dielectrics is None else [
        Dielectric(dl.thickness, dl.name, dl.k_through, dl.k_inplane, dl.rho, dl.cp)
        for dl in src_board.dielectrics
    ]


def _extract_source_bbox(sources, target_names=None):
    """Return [x0, y0, x1, y1] in mm enclosing the selected sources."""
    chosen = [s for s in sources if (target_names is None or s[0] in target_names)]
    if not chosen:
        chosen = list(sources)
    if not chosen:
        raise ValueError("子模型至少需要 1 个发热源")
    xs0 = [float(s[2]) - 0.5 * float(s[4]) for s in chosen]
    xs1 = [float(s[2]) + 0.5 * float(s[4]) for s in chosen]
    ys0 = [float(s[3]) - 0.5 * float(s[5]) for s in chosen]
    ys1 = [float(s[3]) + 0.5 * float(s[5]) for s in chosen]
    return min(xs0), min(ys0), max(xs1), max(ys1)


def plan_submodel_window(
    board_w_mm,
    board_h_mm,
    layers,
    nx_g,
    ny_g,
    sources,
    probes,
    margin_mm=20.0,
    fine_cell_mm=0.5,
    target_names=None,
    max_cells=MAX_SUBMODEL_CELLS,
    vias=(),
    pads=(),
    required_probes=(),
    plated_slots=(),
):
    """Plan a coarse-face-aligned submodel window with integer refinement ratios.

    The interior I domain is snapped exactly onto global coarse cell faces:
      [c_left * dx_g, c_right * dx_g] x [r_bot * dy_g, r_top * dy_g]
    On every artificial cut side, exactly 1 fine boundary cell strip B is added outside
    that plane so the I-B face lies strictly on the coarse grid line.
    """
    dx_g = board_w_mm / float(nx_g)
    dy_g = board_h_mm / float(ny_g)
    if target_names and set(target_names) - {row[0] for row in sources}:
        raise ValueError('子模型目标热源不存在')
    if not (np.isfinite(margin_mm) and margin_mm >= 0 and np.isfinite(fine_cell_mm) and fine_cell_mm > 0):
        raise ValueError('外扩距离或局部网格尺寸无效')
    chosen = [row for row in sources if not target_names or row[0] in target_names]
    required = [row for row in probes if row[0] in required_probes]
    if len(required) != len(set(required_probes)):
        raise ValueError('必须纳入的测点不存在')
    bx0, by0, bx1, by1 = _extract_source_bbox(chosen + required)

    # Boundary exclusion guard: ensure no target source touches the artificial cut layer B
    eff_margin = max(float(margin_mm), 2.0 * float(fine_cell_mm), 0.5 * max(dx_g, dy_g))

    req_x0 = max(0.0, bx0 - eff_margin)
    req_x1 = min(board_w_mm, bx1 + eff_margin)
    req_y0 = max(0.0, by0 - eff_margin)
    req_y1 = min(board_h_mm, by1 + eff_margin)

    c_left = max(0, int(math.floor(req_x0 / dx_g + 1e-9)))
    c_right = min(nx_g, int(math.ceil(req_x1 / dx_g - 1e-9)))
    r_bot = max(0, int(math.floor(req_y0 / dy_g + 1e-9)))
    r_top = min(ny_g, int(math.ceil(req_y1 / dy_g - 1e-9)))

    # Ensure minimum 2 coarse cells in each direction
    if c_right - c_left < 2:
        if c_right < nx_g:
            c_right = min(nx_g, c_left + 2)
        else:
            c_left = max(0, c_right - 2)
    if r_top - r_bot < 2:
        if r_top < ny_g:
            r_top = min(ny_g, r_bot + 2)
        else:
            r_bot = max(0, r_top - 2)

    # Enforce strict clearance from cut faces for all target sources
    while c_left > 0 and bx0 < c_left * dx_g + 1e-6:
        c_left -= 1
    while c_right < nx_g and bx1 > c_right * dx_g - 1e-6:
        c_right += 1
    while r_bot > 0 and by0 < r_bot * dy_g + 1e-6:
        r_bot -= 1
    while r_top < ny_g and by1 > r_top * dy_g - 1e-6:
        r_top += 1

    mx = max(1, int(round(dx_g / max(float(fine_cell_mm), 0.05))))
    my = max(1, int(round(dy_g / max(float(fine_cell_mm), 0.05))))

    warnings = []
    # Auto-expand coarse window if any neighboring heat source straddles a cut boundary B
    auto_absorbed = []
    features = list(sources) + list(probes)
    for i, (_, x, y, w, h, _) in enumerate(pads):
        features.append([f'TIM{i}', 0, x, y, w, h])
    for i, via in enumerate(vias):
        diameter = via.diameter * 1000
        features.append([f'V{i}', 0, via.x * 1000, via.y * 1000, diameter, diameter])
    first_slot = len(features)
    for i, slot in enumerate(plated_slots):
        # The boundary strip can grow to one coarse cell if the budget
        # reduces mx/my later. Reserve that clearance for the entire sweep.
        lo, hi = slot.ring.min(axis=0)*1000, slot.ring.max(axis=0)*1000
        guard = np.array([dx_g*(1 - 1/mx), dy_g*(1 - 1/my)])
        features.append([f'PTH-slot-{i+1}', 0, *((lo+hi)/2), *(hi-lo+2*guard)])
    for _ in range(min(len(features) + 2, nx_g + ny_g + 1)):
        cut_l = c_left > 0
        cut_r = c_right < nx_g
        cut_b = r_bot > 0
        cut_t = r_top < ny_g
        dx_est = dx_g / float(mx)
        dy_est = dy_g / float(my)
        x_i0, x_i1 = c_left * dx_g, c_right * dx_g
        y_i0, y_i1 = r_bot * dy_g, r_top * dy_g
        sx_b0 = x_i0 - (dx_est if cut_l else 0.0)
        sx_b1 = x_i1 + (dx_est if cut_r else 0.0)
        sy_b0 = y_i0 - (dy_est if cut_b else 0.0)
        sy_b1 = y_i1 + (dy_est if cut_t else 0.0)
        gx_l = dx_est if cut_l else 0.0
        gx_r = dx_est if cut_r else 0.0
        gy_b = dy_est if cut_b else 0.0
        gy_t = dy_est if cut_t else 0.0
        changed = False
        for feature_id, s in enumerate(features):
            s0x, s1x = float(s[2]) - 0.5 * float(s[4]), float(s[2]) + 0.5 * float(s[4])
            s0y, s1y = float(s[3]) - 0.5 * float(s[5]), float(s[3]) + 0.5 * float(s[5])
            inside_i = (
                s0x >= x_i0 + gx_l - 1e-7
                and s1x <= x_i1 - gx_r + 1e-7
                and s0y >= y_i0 + gy_b - 1e-7
                and s1y <= y_i1 - gy_t + 1e-7
            )
            if inside_i:
                continue
            # Even tangency with the outer edge would leave one side of
            # a plated liner without a board-side cell.
            tol = -1e-7 if feature_id >= first_slot else 1e-7
            overlaps_b = not (
                s1x <= sx_b0 + tol
                or s0x >= sx_b1 - tol
                or s1y <= sy_b0 + tol
                or s0y >= sy_b1 - tol
            )
            if overlaps_b:
                # Expand cut edges to cleanly enclose this straddling source inside I
                if s0x < x_i0 + gx_l - 1e-7 and c_left > 0:
                    c_left = max(0, int(math.floor((s0x - dx_est) / dx_g + 1e-9)))
                    changed = True
                if s1x > x_i1 - gx_r + 1e-7 and c_right < nx_g:
                    c_right = min(nx_g, int(math.ceil((s1x + dx_est) / dx_g - 1e-9)))
                    changed = True
                if s0y < y_i0 + gy_b - 1e-7 and r_bot > 0:
                    r_bot = max(0, int(math.floor((s0y - dy_est) / dy_g + 1e-9)))
                    changed = True
                if s1y > y_i1 - gy_t + 1e-7 and r_top < ny_g:
                    r_top = min(ny_g, int(math.ceil((s1y + dy_est) / dy_g - 1e-9)))
                    changed = True
                if s[0] not in auto_absorbed:
                    auto_absorbed.append(s[0])
        if not changed:
            break
    if auto_absorbed:
        warnings.append(
            f"检测到热源、测点或导热结构（{', '.join(auto_absorbed[:10])}）跨截断边，已自动微调子模型边界将其完整纳入内部区 I。"
        )

    cut_left = c_left > 0
    cut_right = c_right < nx_g
    cut_bottom = r_bot > 0
    cut_top = r_top < ny_g

    pad_l = 1 if cut_left else 0
    pad_r = 1 if cut_right else 0
    pad_b = 1 if cut_bottom else 0
    pad_t = 1 if cut_top else 0

    while True:
        nx_f = (c_right - c_left) * mx + pad_l + pad_r
        ny_f = (r_top - r_bot) * my + pad_b + pad_t
        if layers * nx_f * ny_f <= max_cells or (mx == 1 and my == 1):
            break
        if mx >= my and mx > 1:
            mx -= 1
        elif my > 1:
            my -= 1
        warnings.append(
            f"子域总单元数超出 WASM 上限 ({max_cells})，已自动将细化倍率降至 {mx}×{my}"
        )

    nx_f = (c_right - c_left) * mx + pad_l + pad_r
    ny_f = (r_top - r_bot) * my + pad_b + pad_t
    if layers * nx_f * ny_f > max_cells:
        raise ValueError(
            f"子域网格规模 {layers}×{nx_f}×{ny_f}={layers*nx_f*ny_f} 超过浏览器内存安全上限 {max_cells}，请减小外扩距离或调大粗/细网格"
        )

    dx_f = dx_g / float(mx)
    dy_f = dy_g / float(my)

    x_I_min = c_left * dx_g
    x_I_max = c_right * dx_g
    y_I_min = r_bot * dy_g
    y_I_max = r_top * dy_g

    sub_x0 = x_I_min - pad_l * dx_f
    sub_x1 = x_I_max + pad_r * dx_f
    sub_y0 = y_I_min - pad_b * dy_f
    sub_y1 = y_I_max + pad_t * dy_f

    # Determine which sources and probes lie strictly inside the interior I (never on cut B!)
    # Guard distance from any cut face: at least 1 fine cell inside I
    gx_l = dx_f if cut_left else 0.0
    gx_r = dx_f if cut_right else 0.0
    gy_b = dy_f if cut_bottom else 0.0
    gy_t = dy_f if cut_top else 0.0

    in_source_indices = []
    for idx, s in enumerate(sources):
        sx0, sx1 = float(s[2]) - 0.5 * float(s[4]), float(s[2]) + 0.5 * float(s[4])
        sy0, sy1 = float(s[3]) - 0.5 * float(s[5]), float(s[3]) + 0.5 * float(s[5])
        inside_I = (
            sx0 >= x_I_min + gx_l - 1e-7
            and sx1 <= x_I_max - gx_r + 1e-7
            and sy0 >= y_I_min + gy_b - 1e-7
            and sy1 <= y_I_max - gy_t + 1e-7
        )
        if inside_I:
            in_source_indices.append(idx)
        else:
            # Verify no source straddles the cut boundary B
            overlaps_sub = not (sx1 <= sub_x0 + 1e-7 or sx0 >= sub_x1 - 1e-7 or sy1 <= sub_y0 + 1e-7 or sy0 >= sub_y1 - 1e-7)
            if overlaps_sub:
                raise ValueError(
                    f"热源 {s[0]} 压在子模型截断边界层 B 上，请增大外扩距离或调整目标器件范围"
                )

    if not in_source_indices:
        raise ValueError("子模型内部区域未包含任何完整热源，请增大外扩距离")

    in_probe_indices = []
    for idx, pr in enumerate(probes or []):
        px0, px1 = float(pr[2]) - 0.5 * float(pr[4]), float(pr[2]) + 0.5 * float(pr[4])
        py0, py1 = float(pr[3]) - 0.5 * float(pr[5]), float(pr[3]) + 0.5 * float(pr[5])
        inside_I = (
            px0 >= x_I_min + gx_l - 1e-7
            and px1 <= x_I_max - gx_r + 1e-7
            and py0 >= y_I_min + gy_b - 1e-7
            and py1 <= y_I_max - gy_t + 1e-7
        )
        if inside_I:
            in_probe_indices.append(idx)
        else:
            overlaps_B = not (px1 <= sub_x0 + 1e-7 or px0 >= sub_x1 - 1e-7 or py1 <= sub_y0 + 1e-7 or py0 >= sub_y1 - 1e-7)
            if overlaps_B:
                warnings.append(f"测温点 {pr[0]} 靠近或跨越截断边界，未纳入子模型内部统计")

    area_ratio = ((x_I_max - x_I_min) * (y_I_max - y_I_min)) / max(board_w_mm * board_h_mm, 1e-9)
    cut_edges = dict(left=cut_left, right=cut_right, bottom=cut_bottom, top=cut_top)
    cut_edges_count = int(cut_left) + int(cut_right) + int(cut_bottom) + int(cut_top)

    return dict(
        c_left=c_left,
        c_right=c_right,
        r_bot=r_bot,
        r_top=r_top,
        mx=mx,
        my=my,
        dx_g=dx_g,
        dy_g=dy_g,
        dx_f=dx_f,
        dy_f=dy_f,
        nx_f=nx_f,
        ny_f=ny_f,
        pad_l=pad_l,
        pad_r=pad_r,
        pad_b=pad_b,
        pad_t=pad_t,
        x_I_min=x_I_min,
        x_I_max=x_I_max,
        y_I_min=y_I_min,
        y_I_max=y_I_max,
        sub_x0=sub_x0,
        sub_x1=sub_x1,
        sub_y0=sub_y0,
        sub_y1=sub_y1,
        sub_w=sub_x1 - sub_x0,
        sub_h=sub_y1 - sub_y0,
        cut_edges=cut_edges,
        cut_edges_count=cut_edges_count,
        window_area_ratio=round(area_ratio, 4),
        in_source_indices=in_source_indices,
        in_probe_indices=in_probe_indices,
        warnings=warnings,
    )


def _build_submodel_gerber_copper(gerber_layers, edge_outline, board_box_mm, win_info, fine_cell_mm, notes,
                                  main_topology=None):
    """Re-rasterize raw Gerber layers directly on the local submodel window.

    Uses verified Gerber Y-up coordinate mapping:
      Window(x_left = board_x0 + sub_x0, y_top = board_y0 + sub_y1, width = sub_w, height = sub_h)
    """
    bx0, by0, _, _ = board_box_mm
    sub_w = win_info['sub_w']
    sub_h = win_info['sub_h']
    win = gerber.Window(bx0 + win_info['sub_x0'], by0 + win_info['sub_y1'], sub_w, sub_h)

    supersample = 4
    thin = [t for t in (lay.thinnest_feature_mm() for lay in gerber_layers) if t]
    pix_mm = min(supersample * min(thin) / 4.0, fine_cell_mm / 10.0) if thin else fine_cell_mm / 10.0
    pix_mm = max(pix_mm, 0.01)

    rows, cols = gerber.pixel_counts(win, pix_mm)
    while rows * cols * len(gerber_layers) > MAX_SUBMODEL_RASTER_PIXELS:
        pix_mm *= 1.25
        rows, cols = gerber.pixel_counts(win, pix_mm)
    if rows * cols * len(gerber_layers) > MAX_SUBMODEL_RASTER_PIXELS:
        raise ValueError("子域 Gerber 栅格像素数超出内存安全上限")

    inside = None
    if edge_outline is not None and abs(edge_outline.area_mm2 - (board_box_mm[2] - bx0) * (board_box_mm[3] - by0)) > 1e-3:
        inside = copper._inside_mask(edge_outline.polygons, win, pix_mm, rows, cols)

    from pcbthermal.raster_topology import inherited_cut_mask

    def draw(k):
        cov = gerber.rasterize(gerber_layers[k], win, pix_mm, supersample)
        if inside is not None:
            cov[~inside] = 0
        if main_topology is not None:
            # Gerber fixes the upper edge and rounds the number of rows up.
            bottom_mm = win_info['sub_y1'] - cov.shape[0] * pix_mm
            inherited_cut_mask(main_topology, cov, win_info['sub_x0'], bottom_mm, pix_mm, k)
        return copper.pack_coverage(cov)

    packed = copper._raster_layers(gerber_layers, win, pix_mm, supersample, draw, topology=main_topology)
    n = len(gerber_layers)
    roles = ["top"] + ["inner"] * max(n - 2, 0) + (["bottom"] if n > 1 else [])
    entries = [
        {
            "name": gerber_layers[k].name or f"copper {k + 1}",
            "role": roles[k],
            "index": k,
            "mask": packed[k],
            "thickness_um": 35.0,
        }
        for k in range(n)
    ]
    return ImportedCopper(float(pix_mm), True, entries, copper.DEFAULT_MAPPING), float(pix_mm), (rows, cols)


def _clip_rect(x, y, a, c, x0, y0, x1, y1):
    """Intersect rectangle (center x, y, width a, height c) with [x0, x1] x [y0, y1]."""
    rx0 = max(x - 0.5 * a, x0)
    rx1 = min(x + 0.5 * a, x1)
    ry0 = max(y - 0.5 * c, y0)
    ry1 = min(y + 0.5 * c, y1)
    if rx1 - rx0 <= 1e-6 or ry1 - ry0 <= 1e-6:
        return None
    return (0.5 * (rx0 + rx1) - x0, 0.5 * (ry0 + ry1) - y0, rx1 - rx0, ry1 - ry0)


def _face_workers(raster_shape, estimate):
    """Respect the desktop CPU policy and reserve scratch for simultaneous sparse batches."""
    if not _NATIVE_64 or math.prod(raster_shape) < 4 * copper.WINDOW_BATCH_PIXELS:
        return 1
    from pcbthermal.cpu_policy import cpu_profile
    limit = min(4, cpu_profile()['threads'])
    if limit < 2:
        return 1
    # Extra workers are optional. The ordinary budget already includes one
    # face solve and the full network. Keep headroom for sparse fill-in.
    base = memory.process_rss_bytes() + estimate
    for count in range(limit, 1, -1):
        if memory.check_desktop_budget('submodel_faces', base + (count - 1) * 128 * 1024**2)[0]:
            return count
    return 1


def _window_budget(sub_p, d, dense_layers, nx_f, ny_f, retained, leaves=None):
    steps = int(d.get('steps', 12))
    mode = d.get('runMode', 'pulse')
    count = steps if mode == 'pulse' else min(steps, 12)
    total = sum(len(_stage_dts_for_segment(seg['duration'], count, seg['is_first'], mode)) * count
                for seg in _build_segment_schedule(d, []))
    strip = 2 * (nx_f + ny_f) * dense_layers
    extra = retained + 8 * (total + 1) * strip
    if leaves is not None:
        # Budget for the actual leaf system; retain the fine pitch for via footprints.
        extra += 8 * nx_f * ny_f * (2 + 3 * sub_p.board.layers) + 1024 * leaves
    return check_budget(sub_p, d, dense_layers, nx_f, ny_f, extra=extra, cells_override=leaves) - retained


def _build_submodel_network(
    d,
    master_prob,
    win_info,
    gerber_layers=None,
    edge_outline=None,
    board_box_mm=None,
    notes=None,
    retained=0,
    main_topology=None,
):
    """Construct the local fine FVM Network and shifted sub-problem."""
    notes = notes if notes is not None else []
    mb = master_prob.board
    L = mb.layers
    sub_x0 = win_info['sub_x0']
    sub_y0 = win_info['sub_y0']
    sub_x1 = win_info['sub_x1']
    sub_y1 = win_info['sub_y1']
    sub_w = win_info['sub_w']
    sub_h = win_info['sub_h']
    nx_f = win_info['nx_f']
    ny_f = win_info['ny_f']
    dx_f = win_info['dx_f']
    dy_f = win_info['dy_f']

    sub_p = Problem.new(sub_w, sub_h, L, mb.total_thickness() * 1000.0)
    _copy_board_physics(mb, sub_p.board)
    if mb.mesh_rings or mb.has_outline():
        rings = mb.mesh_rings or (mb.outline,)
        shift = np.array([sub_x0, sub_y0]) * 1e-3
        sub_p.board.mesh_rings = tuple(ring - shift for ring in rings)
        if mb.plated_slots:
            from pcbthermal.slotwall import window_slots
            sub_p.board.plated_slots = window_slots(
                mb.plated_slots, shift, (sub_p.board.width, sub_p.board.height))

    # Copper geometry: raw Gerber re-rasterization OR shifted drawn zones / full copper
    sub_pix_mm = 0.0
    sub_raster_shape = (0, 0)
    if gerber_layers:
        imp_cu, sub_pix_mm, sub_raster_shape = _build_submodel_gerber_copper(
            gerber_layers, edge_outline, board_box_mm, win_info, min(dx_f, dy_f), notes,
            main_topology=main_topology,
        )
        sub_p.imported = imp_cu
    elif master_prob.zones:
        for z in master_prob.zones:
            pts_mm = np.asarray(z.polygon, dtype=float) * 1000.0
            shifted = pts_mm - np.array([sub_x0, sub_y0], dtype=float)
            x0z, y0z = float(shifted[:, 0].min()), float(shifted[:, 1].min())
            x1z, y1z = float(shifted[:, 0].max()), float(shifted[:, 1].max())
            if x1z <= 0.0 or x0z >= sub_w or y1z <= 0.0 or y0z >= sub_h:
                continue
            # Fast exact rect clip for axis-aligned rectangles (e.g. full copper planes)
            if len(pts_mm) == 4 and (
                np.all(np.isclose(shifted[:, 0], x0z) | np.isclose(shifted[:, 0], x1z))
                and np.all(np.isclose(shifted[:, 1], y0z) | np.isclose(shifted[:, 1], y1z))
            ):
                sub_p.add_zone(
                    z.layer + 1,
                    rect=(max(0.0, x0z), max(0.0, y0z), min(sub_w, x1z), min(sub_h, y1z)),
                    fill=z.fill,
                )
            else:
                sub_p.add_zone(z.layer + 1, polygon=shifted.tolist(), fill=z.fill)
    else:
        sub_p.add_full_copper()

    n_vias_sub = 0
    for via in master_prob.vias:
        lx = via.x * 1000 - sub_x0
        ly = via.y * 1000 - sub_y0
        radius = via.diameter * 500
        if not (0 <= lx <= sub_w and 0 <= ly <= sub_h):
            continue
        cuts = win_info['cut_edges']
        if any(cuts[side] and gap < radius for side, gap in
               [('left', lx), ('right', sub_w - lx), ('bottom', ly), ('top', sub_h - ly)]):
            raise ValueError('过孔跨越子域外边界，请增大窗口')
        sub_p.add_via(lx, ly, diameter=2 * radius, filled=via.filled, name=via.name,
                      fill_k=via.fill_k, fill=via.fill)
        n_vias_sub += 1

    # Add shifted in-submodel heaters (sources)
    sub_sources = []
    for idx in win_info['in_source_indices']:
        name, layer, x, y, a, c, pw = d['sources'][idx]
        lx = float(x) - sub_x0
        ly = float(y) - sub_y0
        sub_sources.append([name, int(layer), lx, ly, float(a), float(c), float(pw)])
        sub_p.add_heater(int(layer), 1.0, rect=(lx - a / 2.0, ly - c / 2.0, lx + a / 2.0, ly + c / 2.0), name=name)

    # Shifted in-submodel probes
    sub_probes = []
    for idx in win_info['in_probe_indices']:
        name, layer, x, y, a, c = d['probes'][idx]
        sub_probes.append([name, int(layer), float(x) - sub_x0, float(y) - sub_y0, float(a), float(c)])

    # Clip static pads + static heatsink blocks onto submodel
    sub_static_pads = []
    static_pads = list(d.get('pads', []))
    for blk in d.get('heatsinkBlocks', []):
        if not blk.get('dynamic') and blk.get('pads'):
            static_pads.extend(blk['pads'])
    for l, x, y, a, c, extra in static_pads:
        clipped = _clip_rect(float(x), float(y), float(a), float(c), sub_x0, sub_y0, sub_x1, sub_y1)
        if clipped is not None:
            cx, cy, ca, cc = clipped
            sub_static_pads.append([int(l), cx, cy, ca, cc, float(extra)])
            sub_p.add_heatsink(int(l), float(extra), rect=(cx - ca / 2.0, cy - cc / 2.0, cx + ca / 2.0, cy + cc / 2.0))

    # Classify dynamic heatsink blocks (fully contained vs cross-boundary)
    sub_dyn_blocks = []
    cross_hs_names = set()
    env_mode = (d.get('environment') or {}).get('mode', 'bare')
    for bi, blk in enumerate(d.get('heatsinkBlocks', [])):
        if not blk.get('dynamic') or not blk.get('pads'):
            continue
        bname = str(blk.get('name') or f'HS{bi + 1}')
        clipped_pads = []
        fully_inside_I = True
        for pad in blk['pads']:
            l, x, y, a, c, h_tim = int(pad[0]), float(pad[1]), float(pad[2]), float(pad[3]), float(pad[4]), float(pad[5])
            if not (
                x - a / 2 >= win_info['x_I_min'] - 1e-6
                and x + a / 2 <= win_info['x_I_max'] + 1e-6
                and y - c / 2 >= win_info['y_I_min'] - 1e-6
                and y + c / 2 <= win_info['y_I_max'] + 1e-6
            ):
                fully_inside_I = False
            cl = _clip_rect(x, y, a, c, sub_x0, sub_y0, sub_x1, sub_y1)
            if cl is not None:
                clipped_pads.append([l, cl[0], cl[1], cl[2], cl[3], h_tim])
        if clipped_pads:
            blk_copy = dict(blk)
            blk_copy['name'] = bname
            blk_copy['pads'] = clipped_pads
            sub_dyn_blocks.append(blk_copy)
            if not fully_inside_I:
                cross_hs_names.add('HS_' + bname)

    # Filter Cauer packages to in-submodel sources only
    sub_src_names = {s[0] for s in sub_sources}
    sub_packages = {k: v for k, v in (d.get('packages') or {}).items() if k in sub_src_names}

    # Build sub-payload dict compatible with physics_nonlinear & thermal_ports
    sub_d = dict(d)
    sub_d['width'] = sub_w
    sub_d['height'] = sub_h
    sub_d['sources'] = sub_sources
    if d.get('sourcePads'):
        sub_d['sourcePads'] = {k:v for k,v in d['sourcePads'].items() if k in sub_src_names}
    sub_d['probes'] = sub_probes
    sub_d['pads'] = sub_static_pads
    sub_d['heatsinkBlocks'] = sub_dyn_blocks
    sub_d['packages'] = sub_packages
    if d.get('packagePaths'):
        sub_d['packagePaths'] = {k:v for k,v in d['packagePaths'].items() if k in sub_src_names}
    sub_d['files'] = []  # Already built on net_f

    mark_envelopes(sub_p, d, local=True)
    cfg = d.get('submodel') or {}
    native_reason = ''
    if _NATIVE_64 and cfg.get('smart_mesh') is True and cfg.get('mesh_backend') != 'l4':
        from adaptive.window_solve import prepare as prepare_window

        def budget(layers, leaves):
            return _window_budget(sub_p, d, layers, nx_f, ny_f, retained, leaves)

        native, native_reason = prepare_window(
            sub_p, sub_d, win_info, mb, budget, MAX_SUBMODEL_CELLS,
            lambda estimate: _face_workers(sub_raster_shape, estimate + retained))
        if native is not None:
            return dict(native, prob=sub_p, d=sub_d, cross_hs_names=cross_hs_names, env_mode=env_mode,
                        n_vias=n_vias_sub, pixel_mm=sub_pix_mm, raster_shape=sub_raster_shape)
        notes.append('原生四叉树未启用，转用原细窗流程：' + native_reason)

    # Build local Network on exact (nx_f, ny_f)
    check_budget(sub_p, d, sub_p.board.layers, nx_f, ny_f, extra=retained)
    _, dense_layers, _, _ = fvm.unknowns(sub_p, min(dx_f, dy_f), grid=(nx_f, ny_f))
    estimate = _window_budget(sub_p, d, dense_layers, nx_f, ny_f, retained)
    workers = _face_workers(sub_raster_shape, estimate + retained)
    with copper.face_workers(workers):
        net_f = fvm.Network(sub_p, nx_f, ny_f)
    if net_f.nl > dense_layers:
        estimate = _window_budget(sub_p, d, net_f.nl, nx_f, ny_f, retained)
    if net_f.nl * nx_f * ny_f > MAX_SUBMODEL_CELLS:
        raise ValueError('包含介质节点后局部矩阵超限，请调粗细网格或缩小窗口')

    is_real_edge_cell = net_f._edge_lengths() > 0

    # Build unit Q_board and probe weight matrix W_board for local fine grid
    Q_unit_sub = net_f.Qw_matrix.toarray()
    if mb.has_outline() or mb.mesh_rings:
        act_mask_flat = np.broadcast_to(net_f.active[None, :, :], (net_f.nl, ny_f, nx_f)).ravel()
        for col_i in range(Q_unit_sub.shape[1]):
            Q_unit_sub[:, col_i] *= act_mask_flat
            s_col = float(Q_unit_sub[:, col_i].sum())
            if s_col > 1e-15:
                Q_unit_sub[:, col_i] /= s_col
    copper_only = bool(d.get('copperOnly', False))
    if copper_only and gerber_layers and net_f.copper is not None:
        for i, row in enumerate(sub_sources):
            _, l, lx, ly, a, c, _ = row
            key = int(l) - 1
            if key in net_f.copper.layers:
                rmask = net_f.copper.raster(key)
                ov = contact(rmask, net_f.copper.pix * 1000.0, sub_w, sub_h, nx_f, ny_f, lx, ly, a, c) * net_f.active * (net_f.fill[key] > 0)
                if ov.sum() > 0 and (ov.sum() / max(a * c, 1e-9)) > 0.01:
                    Q_unit_sub[:, i] = 0.0
                    j0 = key * nx_f * ny_f
                    Q_unit_sub[j0 : j0 + nx_f * ny_f, i] = ov.ravel() / ov.sum()

    apply_pads(net_f, sub_sources, d, Q_unit_sub)
    W_sub_board = sp.lil_matrix((len(sub_probes), net_f.K.shape[0]))
    for i, row in enumerate(sub_probes):
        _, l, lx, ly, a, c = row
        poly = np.array([[lx - a / 2, ly - c / 2], [lx + a / 2, ly - c / 2], [lx + a / 2, ly + c / 2], [lx - a / 2, ly + c / 2]]) * 1e-3
        mat = part_weights(poly, net_f.mesh_polygon, nx_f, ny_f, dx_f * 1e-3, dy_f * 1e-3,
                           cover=net_f.cover) * net_f.active
        if mat.sum() > 0:
            j0 = (int(l) - 1) * nx_f * ny_f
            W_sub_board[i, j0 : j0 + nx_f * ny_f] = mat.ravel() / mat.sum()
    W_sub_board = W_sub_board.tocsr()

    return dict(
        estimated_bytes=estimate,
        prob=sub_p,
        net=net_f,
        d=sub_d,
        Q_unit_board=Q_unit_sub,
        W_board=W_sub_board,
        is_real_edge_cell=is_real_edge_cell, native_reason=native_reason,
        cross_hs_names=cross_hs_names,
        env_mode=env_mode,
        n_vias=n_vias_sub,
        pixel_mm=sub_pix_mm,
        raster_shape=sub_raster_shape,
        face_workers=workers,
    )


def _extend_submodel_system(net_f, sub_d, Q_unit_board, cross_hs_names):
    """Build local extended system (K, C, Q_unit, aux_map) and partition unknowns into (I, B).

    Unknown partition:
      B_cut: active artificial cut-boundary cells on all board node layers
      B_shared: global shared nodes ('Air', 'Shell_in', 'Shell_out', cross-boundary 'HS_*')
      I: active interior board nodes + in-submodel Cauer package nodes + fully-contained HS_* nodes
    """
    info_tmp = dict(w=sub_d['width'], h=sub_d['height'], notes=[])
    K_sys, C_sys, Q_sys, amb_g, aux_idx, _ = extend(net_f, sub_d, Q_unit_board.copy(), info_tmp)
    aux_map = {name: idx for name, idx in zip(info_tmp['aux_names'], aux_idx)}
    return K_sys.tocsr(), C_sys, Q_sys, amb_g, aux_map


def _partition_submodel_indices(net_f, win_info, aux_map, cross_hs_names, n_total):
    """Return sorted index arrays (idx_I, idx_B_cut, idx_B_shared, B_shared_names, cut_B_mask_2d)."""
    nl, ny_f, nx_f = net_f.nl, net_f.ny, net_f.nx
    ce = win_info['cut_edges']
    cut_B_2d = np.zeros((ny_f, nx_f), dtype=bool)
    if ce['left']:
        cut_B_2d[:, 0] = True
    if ce['right']:
        cut_B_2d[:, -1] = True
    if ce['bottom']:
        cut_B_2d[0, :] = True
    if ce['top']:
        cut_B_2d[-1, :] = True

    if hasattr(net_f, 'mesh'):
        from adaptive.window_cut import cut_indices
        n_board_nodes = net_f.C.size
        idx_B_cut = cut_indices(net_f, win_info)
        interior = np.ones(n_board_nodes, bool)
        interior[:net_f.window_drop.size] = ~net_f.window_drop.ravel()
        interior[idx_B_cut] = False
        idx_I_board = np.flatnonzero(interior)
    else:
        active_3d = np.broadcast_to(net_f.active[None, :, :], (nl, ny_f, nx_f)).copy()
        if net_f.drop is not None:
            active_3d &= ~net_f.drop

        n_board_nodes = nl * ny_f * nx_f
        cut_B_3d = np.broadcast_to(cut_B_2d[None, :, :], (nl, ny_f, nx_f)) & active_3d
        interior_board_3d = (~cut_B_3d) & active_3d

        idx_B_cut = np.flatnonzero(cut_B_3d.ravel())
        idx_I_board = np.flatnonzero(interior_board_3d.ravel())

    # Global shared nodes -> Dirichlet B (zero thermal capacitance double-counting!)
    shared_names_set = {'Air', 'Shell_in', 'Shell_out'} | set(cross_hs_names)
    B_shared_list = []
    B_shared_names = []
    for name, gidx in aux_map.items():
        if name in shared_names_set:
            B_shared_list.append(gidx)
            B_shared_names.append(name)
    idx_B_shared = np.array(B_shared_list, dtype=int)
    shared_set_idx = set(B_shared_list)

    # Remaining extra nodes (Cauer Tj/case nodes + fully-contained dynamic HS_*) stay in I
    idx_I_extra = np.array([k for k in range(n_board_nodes, n_total) if k not in shared_set_idx], dtype=int)
    idx_I = np.concatenate([idx_I_board, idx_I_extra])
    idx_B = np.concatenate([idx_B_cut, idx_B_shared])
    return idx_I, idx_B, idx_B_cut, idx_B_shared, B_shared_names, cut_B_2d


def _copper_sheet_shares(net):
    """Return per-layer-cell copper sheet conductance fraction S_cu / S_total in [0, 1]."""
    b = net.problem.board
    L = b.layers
    nl, ny, nx = net.nl, net.ny, net.nx
    shares = np.zeros((nl, ny, nx), dtype=float)
    tc = np.asarray(b.copper_thickness, dtype=float)[:, None, None]
    slab = b.slab_thicknesses()[:, None, None]
    k_lam, _ = b.layer_laminate()
    f = net.fill[:L]
    s_cu = f * b.materials.k_copper * tc
    s_diel = k_lam[:, None, None] * np.maximum(slab - f * tc, 0.0)
    denom = s_cu + s_diel
    shares[:L] = np.divide(s_cu, denom, out=np.zeros_like(s_cu), where=denom > 0)
    # Laminate ladder layers (L..nl-1) are 100% dielectric -> share = 0.0
    return shares


def _cut_links(net, T, bounds, sides):
    """Horizontal faces plus all signed off-diagonal via terms crossing I to B.

    Vertical point links stay in one column. A via uses the same footprint
    on both layers, so its net can cancel even when individual terms are large.
    """
    i0, i1, j0, j1 = bounds
    cache = getattr(net, '_cut_via_cache', None)
    if cache is None:
        cache = net._cut_via_cache = {}
    if bounds not in cache:
        from pcbthermal import viawell
        crossing = []
        for block in net.via_blocks:
            i, j = block[:2]
            keep = (i >= i0) & (i < i1) & (j >= j0) & (j < j1)
            if keep.any() and not keep.all():
                crossing.append(block)
        links = None
        if crossing:
            inside = np.zeros_like(T, dtype=bool)
            inside[:, i0:i1, j0:j1] = True
            r, c, v = map(np.concatenate, viawell.matrix_entries(crossing, np.arange(T.size).reshape(T.shape)))
            mask = inside.ravel()[r] & ~inside.ravel()[c]
            links = (r[mask], c[mask], v[mask])
        cache[bounds] = links
    links = cache[bounds]
    net_W = gross_W = 0.
    if links is not None:
        r, c, v = links
        q = v * (T.ravel()[c] - T.ravel()[r])
        net_W, gross_W = float(q.sum()), float(np.abs(q).sum())
    return dict(total_W=float(sum(sides.values())) + net_W, via_W=net_W, via_abs_terms_W=gross_W)


def compute_q_cut_global(net_g, theta_board_g, win_info, gx_g=None, gy_g=None, cu_shares_g=None):
    """Compute exact global coarse I-B interface conductive heat flux (positive = leaving I).

    Strictly aligned with the snapped coarse grid faces:
      left:   between c_left - 1 (outside) and c_left (inside), rows r_bot..r_top-1
      right:  between c_right - 1 (inside) and c_right (outside), rows r_bot..r_top-1
      bottom: between r_bot - 1 (outside) and r_bot (inside), cols c_left..c_right-1
      top:    between r_top - 1 (inside) and r_top (outside), cols c_left..c_right-1
    """
    if gx_g is None or gy_g is None:
        gx_g, gy_g = net_g._lateral_links()
    if cu_shares_g is None:
        cu_shares_g = _copper_sheet_shares(net_g)

    nl, ny, nx = net_g.nl, net_g.ny, net_g.nx
    L = net_g.problem.board.layers
    T = theta_board_g.reshape(nl, ny, nx)

    cl, cr = win_info['c_left'], win_info['c_right']
    rb, rt = win_info['r_bot'], win_info['r_top']
    ce = win_info['cut_edges']

    sides = dict(left=0.0, right=0.0, bottom=0.0, top=0.0)
    cu_layers_W = 0.0
    lam_layers_W = 0.0
    cu_sheet_W = 0.0
    diel_sheet_W = 0.0

    def accum(q_arr, sh_arr, side_key):
        nonlocal cu_layers_W, lam_layers_W, cu_sheet_W, diel_sheet_W
        sides[side_key] = float(q_arr.sum())
        cu_layers_W += float(q_arr[:L].sum())
        if nl > L:
            lam_layers_W += float(q_arr[L:].sum())
        cu_sheet_W += float((q_arr * sh_arr).sum())
        diel_sheet_W += float((q_arr * (1.0 - sh_arr)).sum())

    if ce['left']:
        q = gx_g[:, rb:rt, cl - 1] * (T[:, rb:rt, cl] - T[:, rb:rt, cl - 1])
        sh = 0.5 * (cu_shares_g[:, rb:rt, cl] + cu_shares_g[:, rb:rt, cl - 1])
        accum(q, sh, 'left')
    if ce['right']:
        q = gx_g[:, rb:rt, cr - 1] * (T[:, rb:rt, cr - 1] - T[:, rb:rt, cr])
        sh = 0.5 * (cu_shares_g[:, rb:rt, cr - 1] + cu_shares_g[:, rb:rt, cr])
        accum(q, sh, 'right')
    if ce['bottom']:
        q = gy_g[:, rb - 1, cl:cr] * (T[:, rb, cl:cr] - T[:, rb - 1, cl:cr])
        sh = 0.5 * (cu_shares_g[:, rb, cl:cr] + cu_shares_g[:, rb - 1, cl:cr])
        accum(q, sh, 'bottom')
    if ce['top']:
        q = gy_g[:, rt - 1, cl:cr] * (T[:, rt - 1, cl:cr] - T[:, rt, cl:cr])
        sh = 0.5 * (cu_shares_g[:, rt - 1, cl:cr] + cu_shares_g[:, rt, cl:cr])
        accum(q, sh, 'top')

    return dict(
        **_cut_links(net_g, T, (rb, rt, cl, cr), sides),
        sides=sides,
        by_node_layer=dict(copper_layers_W=cu_layers_W, laminate_layers_W=lam_layers_W),
        by_medium=dict(copper_W=cu_sheet_W, dielectric_W=diel_sheet_W),
    )


def compute_q_cut_local(net_f, theta_board_f, win_info, gx_f=None, gy_f=None, cu_shares_f=None):
    """Compute exact local fine I-B interface conductive heat flux (positive = leaving I).

    Strictly uses the exact same I-B interface plane as compute_q_cut_global (no B-row mixing!).
    """
    if gx_f is None or gy_f is None:
        gx_f, gy_f = net_f._lateral_links()
    if cu_shares_f is None:
        cu_shares_f = _copper_sheet_shares(net_f)

    nl, ny_f, nx_f = net_f.nl, net_f.ny, net_f.nx
    L = net_f.problem.board.layers
    T = theta_board_f.reshape(nl, ny_f, nx_f)
    ce = win_info['cut_edges']
    j0 = win_info['pad_l']
    j1 = nx_f - win_info['pad_r']
    i0 = win_info['pad_b']
    i1 = ny_f - win_info['pad_t']

    sides = dict(left=0.0, right=0.0, bottom=0.0, top=0.0)
    cu_layers_W = 0.0
    lam_layers_W = 0.0
    cu_sheet_W = 0.0
    diel_sheet_W = 0.0

    def accum(q_arr, sh_arr, side_key):
        nonlocal cu_layers_W, lam_layers_W, cu_sheet_W, diel_sheet_W
        sides[side_key] = float(q_arr.sum())
        cu_layers_W += float(q_arr[:L].sum())
        if nl > L:
            lam_layers_W += float(q_arr[L:].sum())
        cu_sheet_W += float((q_arr * sh_arr).sum())
        diel_sheet_W += float((q_arr * (1.0 - sh_arr)).sum())

    if ce['left']:
        q = gx_f[:, i0:i1, 0] * (T[:, i0:i1, 1] - T[:, i0:i1, 0])
        sh = 0.5 * (cu_shares_f[:, i0:i1, 1] + cu_shares_f[:, i0:i1, 0])
        accum(q, sh, 'left')
    if ce['right']:
        q = gx_f[:, i0:i1, nx_f - 2] * (T[:, i0:i1, nx_f - 2] - T[:, i0:i1, nx_f - 1])
        sh = 0.5 * (cu_shares_f[:, i0:i1, nx_f - 2] + cu_shares_f[:, i0:i1, nx_f - 1])
        accum(q, sh, 'right')
    if ce['bottom']:
        q = gy_f[:, 0, j0:j1] * (T[:, 1, j0:j1] - T[:, 0, j0:j1])
        sh = 0.5 * (cu_shares_f[:, 1, j0:j1] + cu_shares_f[:, 0, j0:j1])
        accum(q, sh, 'bottom')
    if ce['top']:
        q = gy_f[:, ny_f - 2, j0:j1] * (T[:, ny_f - 2, j0:j1] - T[:, ny_f - 1, j0:j1])
        sh = 0.5 * (cu_shares_f[:, ny_f - 2, j0:j1] + cu_shares_f[:, ny_f - 1, j0:j1])
        accum(q, sh, 'top')

    return dict(
        **_cut_links(net_f, T, (i0, i1, j0, j1), sides),
        sides=sides,
        by_node_layer=dict(copper_layers_W=cu_layers_W, laminate_layers_W=lam_layers_W),
        by_medium=dict(copper_W=cu_sheet_W, dielectric_W=diel_sheet_W),
    )


def _side_mismatch(local, coarse):
    """Differences before opposite cuts can cancel in the net heat balance."""
    return {s: local['sides'][s]-coarse['sides'][s] for s in ('left', 'right', 'bottom', 'top')}


def compare_q_cut(q_local, q_global, power_in_sub_W):
    """Compare local vs global Q_cut across total net flux, 4 individual sides, and copper/dielectric."""
    ref_scale = max(abs(q_global['total_W']), 0.05 * max(power_in_sub_W, 1e-6), 1e-6)
    net_diff = q_local['total_W'] - q_global['total_W']
    sides_diff = _side_mismatch(q_local, q_global)
    max_side_abs = max(abs(v) for v in sides_diff.values())
    sum_abs_sides = sum(abs(v) for v in sides_diff.values())
    med_diff = {
        k: q_local['by_medium'][k] - q_global['by_medium'][k]
        for k in ('copper_W', 'dielectric_W')
    }
    return dict(
        via_W=[q.get('via_W', 0.) for q in (q_local, q_global)],
        via_abs_terms_W=[q.get('via_abs_terms_W', 0.) for q in (q_local, q_global)],
        local_total_W=round(q_local['total_W'], 5),
        global_total_W=round(q_global['total_W'], 5),
        net_diff_W=round(net_diff, 5),
        net_rel_pct=round(100.0 * abs(net_diff) / ref_scale, 3),
        local_sides={k: round(v, 5) for k, v in q_local['sides'].items()},
        global_sides={k: round(v, 5) for k, v in q_global['sides'].items()},
        sides_diff_W={k: round(v, 5) for k, v in sides_diff.items()},
        max_side_abs_diff_W=round(max_side_abs, 5),
        sum_abs_side_diff_W=round(sum_abs_sides, 5),
        sum_abs_side_rel_pct=round(100.0 * sum_abs_sides / ref_scale, 3),
        local_by_medium={k: round(v, 5) for k, v in q_local['by_medium'].items()},
        global_by_medium={k: round(v, 5) for k, v in q_global['by_medium'].items()},
        medium_diff_W={k: round(v, 5) for k, v in med_diff.items()},
    )


def _check_copper_seam_warning(net_g, win_info, notes):
    """Detect sharp copper fill discontinuity right across the cut interface."""
    cl, cr = win_info['c_left'], win_info['c_right']
    rb, rt = win_info['r_bot'], win_info['r_top']
    ce = win_info['cut_edges']
    f = net_g.fill
    max_jump = 0.0
    if ce['left']:
        max_jump = max(max_jump, float(np.max(np.abs(f[:, rb:rt, cl] - f[:, rb:rt, cl - 1]))))
    if ce['right']:
        max_jump = max(max_jump, float(np.max(np.abs(f[:, rb:rt, cr - 1] - f[:, rb:rt, cr]))))
    if ce['bottom']:
        max_jump = max(max_jump, float(np.max(np.abs(f[:, rb, cl:cr] - f[:, rb - 1, cl:cr]))))
    if ce['top']:
        max_jump = max(max_jump, float(np.max(np.abs(f[:, rt - 1, cl:cr] - f[:, rt, cl:cr]))))
    if max_jump > 0.55:
        notes.append(
            f"截断边界存在明显铜皮跳变（相邻粗单元铜覆盖率差 {max_jump*100:.0f}%），建议适当加大外扩距离以降低插值误差。"
        )
    return max_jump


def _build_bilinear_stencil(xs_mm, ys_mm, dx_g, dy_g, nx_g, ny_g, active_g):
    """Precompute bilinear interpolation indices & weights from coarse cell centers onto target points.

    Coarse cell centers sit at ((c + 0.5)*dx_g, (r + 0.5)*dy_g).
    Active-cell renormalization ensures inactive off-board cells never pollute boundary temperatures.
    """
    u = xs_mm / dx_g - 0.5
    v = ys_mm / dy_g - 0.5
    c0 = np.clip(np.floor(u).astype(int), 0, max(nx_g - 1, 0))
    r0 = np.clip(np.floor(v).astype(int), 0, max(ny_g - 1, 0))
    c1 = np.clip(c0 + 1, 0, max(nx_g - 1, 0))
    r1 = np.clip(r0 + 1, 0, max(ny_g - 1, 0))
    tx = np.clip(u - c0, 0.0, 1.0)
    ty = np.clip(v - r0, 0.0, 1.0)

    w00 = (1.0 - tx) * (1.0 - ty) * active_g[r0, c0]
    w10 = tx * (1.0 - ty) * active_g[r0, c1]
    w01 = (1.0 - tx) * ty * active_g[r1, c0]
    w11 = tx * ty * active_g[r1, c1]
    wsum = w00 + w10 + w01 + w11
    # Fallback to nearest active corner if all 4 weights zero (should not happen on active board)
    safe = np.where(wsum > 1e-12, wsum, 1.0)
    return (r0, c0, r1, c1, w00 / safe, w10 / safe, w01 / safe, w11 / safe)


def _eval_bilinear_on_3d(field_g_3d, stencil, layer_map_info):
    """Evaluate bilinear stencil across layers (handling extra laminate layers cleanly)."""
    r0, c0, r1, c1, w00, w10, w01, w11 = stencil
    L = layer_map_info['L']
    out = np.zeros((layer_map_info['nl_f'], len(r0)), dtype=float)
    drop = layer_map_info['drop']
    for r, c, w in ((r0, c0, w00), (r0, c1, w10), (r1, c0, w01), (r1, c1, w11)):
        corner = field_g_3d[:, r, c]
        out[:L] += w * corner[:L]
        for layer, (a, b, t, top, bottom, frac) in layer_map_info['lam_interp'].items():
            val = (1 - t) * corner[a] + t * corner[b]
            # A global gap may be refined at only some stencil corners.
            if drop is not None and (a >= L or b >= L):
                missing = drop[a, r, c] | drop[b, r, c]
                val = np.where(missing, (1 - frac) * corner[top] + frac * corner[bottom], val)
            out[layer] += w * val
    return out


def _gap_chains(net):
    """Follow the layer allocation order in pcbthermal.laminate."""
    L = net.problem.board.layers
    nxt = L
    for plan in getattr(net.ladder, 'plans', ()):
        end = net.ladder.bottom_layer if L == 1 else plan.gap + 1
        yield plan.gap, [plan.gap, *range(nxt, nxt + plan.n - 1), end]
        nxt += plan.n - 1


def _build_layer_map_info(net_f, net_g=None):
    """Interpolate vertically within each gap, including a single-sided board's back face."""
    L = net_f.problem.board.layers
    coarse = dict(_gap_chains(net_g)) if net_g is not None else {}
    lam_interp = {}
    for gap, fine in _gap_chains(net_f):
        chain = coarse.get(gap, [gap, min(gap + 1, L - 1)])
        n = len(fine) - 1
        for j, layer in enumerate(fine[1:], 1):
            if layer < L:
                continue
            k, rem = divmod(j * (len(chain) - 1), n)
            lam_interp[layer] = (chain[k], chain[k + bool(rem)], rem / n, chain[0], chain[-1], j / n)
    if len(lam_interp) != net_f.nl - L:
        raise ValueError('Inconsistent laminate layer count in local window')
    return dict(L=L, nl_f=net_f.nl, lam_interp=lam_interp, drop=getattr(net_g, 'drop', None))


class SlimBoundaryStripRecorder:
    """Memory-bounded recorder that stores ONLY the 2-cell cut-boundary strips + shared aux + Q_cut.

    Prevents Pyodide 32-bit WASM OOM by never keeping full-board fields for every internal timestep.
    """

    def __init__(self, net_g, win_info, idx_B_cut, net_f, aux_map_g, shared_names):
        self.nl_g, self.ny_g, self.nx_g = net_g.nl, net_g.ny, net_g.nx
        self.nl_f, self.ny_f, self.nx_f = net_f.nl, net_f.ny, net_f.nx
        self.win_info = win_info
        self.aux_map_g = aux_map_g
        self.shared_names = list(shared_names)
        self.layer_map = _build_layer_map_info(net_f, net_g)

        # Coordinates of every B_cut node in global mm
        n_cell_f = self.ny_f * self.nx_f
        self.b_layers = idx_B_cut // n_cell_f
        rem = idx_B_cut % n_cell_f
        b_rows = rem // self.nx_f
        b_cols = rem % self.nx_f

        # Unique 2D (row, col) boundary points -> compute stencil once, gather per-node fast!
        unique_rc, inv_idx = np.unique(np.stack([b_rows, b_cols], axis=1), axis=0, return_inverse=True)
        self.inv_idx = inv_idx
        xs_mm = win_info['sub_x0'] + (unique_rc[:, 1] + 0.5) * win_info['dx_f']
        ys_mm = win_info['sub_y0'] + (unique_rc[:, 0] + 0.5) * win_info['dy_f']
        self.stencil_B = _build_bilinear_stencil(
            xs_mm, ys_mm, win_info['dx_g'], win_info['dy_g'], self.nx_g, self.ny_g, net_g.active
        )

        # Also prepare initial-condition stencil for ALL fine cells (used ONCE at t=0!)
        fi, fj = np.meshgrid(np.arange(self.ny_f), np.arange(self.nx_f), indexing='ij')
        ix_mm = win_info['sub_x0'] + (fj.ravel() + 0.5) * win_info['dx_f']
        iy_mm = win_info['sub_y0'] + (fi.ravel() + 0.5) * win_info['dy_f']
        self.stencil_all = _build_bilinear_stencil(
            ix_mm, iy_mm, win_info['dx_g'], win_info['dy_g'], self.nx_g, self.ny_g, net_g.active
        )

        # Stored compactly per segment (each segment is between hard power breakpoints)
        self.segments = []
        self.theta_init_fine = None

    def extract_theta_B_vector(self, theta_global_full):
        """Extract exact local B vector [theta_B_cut; theta_B_shared] from a global state vector."""
        size_g = self.nl_g * self.ny_g * self.nx_g
        field_g = theta_global_full[:size_g].reshape(self.nl_g, self.ny_g, self.nx_g)
        vals_2d = _eval_bilinear_on_3d(field_g, self.stencil_B, self.layer_map)
        b_cut_vals = vals_2d[self.b_layers, self.inv_idx]
        if self.shared_names:
            b_shared_vals = np.array(
                [float(theta_global_full[self.aux_map_g[nm]]) if nm in self.aux_map_g else 0.0 for nm in self.shared_names],
                dtype=float,
            )
            return np.concatenate([b_cut_vals, b_shared_vals])
        return b_cut_vals

    def extract_init_fine(self, theta_global_full):
        """Interpolate global t=0 temperature field onto all local fine board nodes."""
        size_g = self.nl_g * self.ny_g * self.nx_g
        field_g = theta_global_full[:size_g].reshape(self.nl_g, self.ny_g, self.nx_g)
        vals = _eval_bilinear_on_3d(field_g, self.stencil_all, self.layer_map)
        return vals.reshape(self.nl_f, self.ny_f, self.nx_f)

    def start_segment(self, t0, theta_global_full, q_cut_g):
        if self.theta_init_fine is None:
            self.theta_init_fine = self.extract_init_fine(theta_global_full)
        seg = dict(
            times=[float(t0)],
            theta_B=[self.extract_theta_B_vector(theta_global_full)],
            q_cut=[q_cut_g],
        )
        self.segments.append(seg)

    def append_step(self, t_val, theta_global_full, q_cut_g):
        seg = self.segments[-1]
        seg['times'].append(float(t_val))
        seg['theta_B'].append(self.extract_theta_B_vector(theta_global_full))
        seg['q_cut'].append(q_cut_g)

    def sample_theta_B(self, seg_idx, t_val):
        """Linearly interpolate theta_B strictly inside segment seg_idx (never crossing breakpoints)."""
        seg = self.segments[seg_idx]
        ts = seg['times']
        if t_val <= ts[0] + 1e-12:
            return seg['theta_B'][0]
        if t_val >= ts[-1] - 1e-12:
            return seg['theta_B'][-1]
        hi = int(np.searchsorted(ts, t_val, side='right'))
        hi = max(1, min(hi, len(ts) - 1))
        lo = hi - 1
        frac = (t_val - ts[lo]) / max(ts[hi] - ts[lo], 1e-15)
        return (1.0 - frac) * seg['theta_B'][lo] + frac * seg['theta_B'][hi]

    def memory_bytes(self):
        total = 0
        if self.theta_init_fine is not None:
            total += self.theta_init_fine.nbytes
        for seg in self.segments:
            for arr in seg['theta_B']:
                total += arr.nbytes
        return total


def _eval_waveform_at(t_grid, p_vals, t_val):
    """Piecewise linear lookup of forced power waveform within a segment."""
    if len(t_grid) == 1 or t_val <= t_grid[0]:
        return float(p_vals[0])
    if t_val >= t_grid[-1]:
        return float(p_vals[-1])
    hi = int(np.searchsorted(t_grid, t_val, side='right'))
    hi = max(1, min(hi, len(t_grid) - 1))
    lo = hi - 1
    f = (t_val - t_grid[lo]) / max(t_grid[hi] - t_grid[lo], 1e-15)
    return float((1.0 - f) * p_vals[lo] + f * p_vals[hi])


def _prepare_global_network(d, cache=None):
    """Build global coarse problem, Network, Q_unit_board, W_board, and parsed Gerber objects."""
    if d.get('mode') != 'load':
        raise ValueError('子模型仅支持同时发热模式')
    return prepare(d, _network_factory=cache.network if cache is not None else None)


def _build_segment_schedule(d, notes):
    """Return linear watts and nonlinear drive for each local time segment."""
    run_mode = d.get('runMode', 'pulse')
    base_p = np.array([float(s[6]) for s in d['sources']], dtype=float)
    if run_mode == 'steady':
        return []
    if run_mode == 'pulse':
        segs = []
        heat = float(d.get('heat', 2.0))
        cool = float(d.get('cool', 0.0))
        if heat > 0:
            segs.append(dict(duration=heat, pvec=base_p.copy(), scale=1.0, is_first=True, label='heat'))
        if cool > 0:
            segs.append(dict(duration=cool, pvec=np.zeros_like(base_p), scale=0.0, is_first=True, label='cool'))
        return segs
    sched = _scheduled_loads(d, notes)
    segs = []
    for i in range(len(sched) - 1):
        t0, pvec, drive = sched[i]
        t1 = sched[i + 1][0]
        segs.append(dict(duration=float(t1 - t0), pvec=pvec.copy(), scale=drive, is_first=(i == 0), label=f'seg{i}'))
    return segs


def _stage_dts_for_segment(duration, n_steps, is_first, run_mode):
    """Exact same geometric time-step refinement schedule as engine.py."""
    count = (
        max(2, int(math.ceil(math.log2(duration / 0.01 + 1.0))))
        if is_first or run_mode == 'pulse'
        else max(1, min(3, int(math.ceil(math.log2(duration / 0.05 + 1.0)))))
    )
    out = []
    for stage in range(count):
        dt = duration * (2 ** stage) / (((2 ** count) - 1) * n_steps)
        out.append((stage, dt, n_steps))
    return out


def _picard_log(iterations, delta_t, delta_p, tol_t, tol_p, error_W, power_W):
    # Absolute floor for an unpowered window heated through its boundary.
    balance_ok = abs(error_W) <= max(1e-8, 0.001 * abs(power_W))
    return dict(iterations=iterations, max_dT_K=delta_t, rel_dP_pct=100 * delta_p,
                balance_error_W=float(error_W), balance_ok=bool(balance_ok),
                converged=bool(delta_t <= tol_t and delta_p <= tol_p and balance_ok))


def _fmt_sub_time(sec):
    v = float(sec)
    if abs(v) < 1e-9:
        return '0 s'
    if abs(v) < 1.0:
        return f'{round(v * 1000.0, 2):g} ms'
    if abs(v) < 10.0:
        return f'{round(v, 2):g} s'
    return f'{round(v, 1):g} s'


def _build_submodel_snap_targets(d, g_ctx, windows):
    run_mode = d.get('runMode', 'pulse')
    if run_mode == 'steady' or d.get('fields') is False or d.get('checkOnly'):
        return None, None, {}
    raw_step = d.get('snapshotStep')
    if raw_step is None:
        return None, None, {}
    try:
        req_step = float(raw_step)
    except Exception:
        return None, None, {}
    if not np.isfinite(req_step) or req_step <= 0:
        return None, None, {}
    segs = _build_segment_schedule(d, [])
    total_dur = sum(float(seg['duration']) for seg in segs)
    if total_dur <= 0:
        return None, None, {}
    key_marks = {}
    if run_mode == 'pulse':
        heat = float(d.get('heat', 0.0))
        cool = float(d.get('cool', 0.0))
        if heat > 0:
            key_marks[heat] = '加热结束'
        if cool > 0:
            key_marks[total_dur] = '冷却结束'
    else:
        key_marks[total_dur] = '工况结束'

    net_g = g_ctx['net']
    L = int(net_g.problem.board.layers)
    bytes_per_frame = L * net_g.ny * net_g.nx * 4
    for w in windows:
        ny_i = max(1, int(w.info['ny_f']) - int(w.info['pad_b']) - int(w.info['pad_t']))
        nx_i = max(1, int(w.info['nx_f']) - int(w.info['pad_l']) - int(w.info['pad_r']))
        bytes_per_frame += L * ny_i * nx_i * 4

    max_frames = max(4, min(60, int(d.get('snapshotMaxFrames', 60))))
    max_bytes = 48 * 1024 * 1024
    mem_cap = max(4, int(max_bytes // max(1, bytes_per_frame)) - 1)
    cap = max(4, min(max_frames, mem_cap))

    from snapshot_times import bounded_times
    dedup, truncated = bounded_times(total_dur, req_step, key_marks, cap)
    eff_step = total_dur / max(1, cap - 1) if truncated else req_step

    est_mb = round(((1 + len(dedup)) * bytes_per_frame) / (1024.0 * 1024.0), 2)
    meta = dict(
        requested_step_s=round(req_step, 6),
        effective_step_s=round(eff_step, 6),
        count=len(dedup),
        truncated=truncated,
        est_mb=est_mb,
    )
    return dedup, meta, key_marks


class CoarseObserver:
    """Stream only strip temperatures and selected snapshots from the full solver."""

    def __init__(self, net, window, recorder, steady_override, waveforms, initial, snap_targets=None):
        self.net = net
        self.window = window
        self.indices = window['in_source_indices']
        self.recorder = recorder
        self.steady_override = steady_override
        self.waveforms = waveforms or {}
        self.initial = initial
        self.snap_targets = list(snap_targets) if snap_targets else None
        self.snap_cursor = 0
        self.prev_t = 0.0
        self.prev_state = None
        self.result = dict(step_powers=[], snap_frames=[])
        self.segment = -1
        self.flux_data = ()

    def flux(self, state):
        return compute_q_cut_global(self.net, state[:self.net.K.shape[0]], self.window, *self.flux_data)

    def steady(self, state, aux_map, powers, log):
        picard = None
        if log:
            error = log['balance_pct'] * powers.sum() / 100
            picard = dict(iterations=log['iterations'], max_dT_K=log['max_dT_K'],
                          rel_dP_pct=log['rel_dP_pct'], converged=log['converged'],
                          balance_error_W=float(error), balance_ok=bool(error <= max(1e-8, 0.001 * powers.sum())),
                          peak_C=log['peak_C'], thermal_status=log['status'] if log['status'] in
                          ('limit_exceeded', 'thermal_runaway_risk', 'extreme_temp_fuse') else None)
        self.result.update(steady_full=state, end_full=state, aux_map=aux_map, picard=picard,
                           steady_powers=powers, steady_aux={k: float(state[i]) for k, i in aux_map.items()},
                           theta_B_steady=self.recorder.extract_theta_B_vector(state),
                           q_cut_steady=self.flux(state), eff_h_steady=log['eff_h'] if log else {})

    def start(self, time, state):
        self.segment += 1
        self.prev_t = float(time)
        self.prev_state = state.copy()
        self.recorder.start_segment(time, state, self.flux(state))
        if self.snap_targets and self.segment == 0:
            while self.snap_cursor < len(self.snap_targets) and self.snap_targets[self.snap_cursor] <= time + 1e-9:
                self.result['snap_frames'].append((float(self.snap_targets[self.snap_cursor]), state.copy()))
                self.snap_cursor += 1

    def forced(self, time):
        if self.segment in self.waveforms:
            grid, values = self.waveforms[self.segment]
            return self.indices, [_eval_waveform_at(grid, col, time) for col in values.T]

    def step(self, time, state, powers):
        self.recorder.append_step(time, state, self.flux(state))
        if powers is not None:
            self.result['step_powers'].append(powers[self.indices].copy())
        if self.snap_targets:
            t_curr = float(time)
            t_prev = self.prev_t
            while self.snap_cursor < len(self.snap_targets) and self.snap_targets[self.snap_cursor] <= t_curr + 1e-9:
                t_cap = float(self.snap_targets[self.snap_cursor])
                if self.prev_state is None or abs(t_cap - t_curr) <= 1e-9:
                    cap_vec = state.copy()
                elif abs(t_cap - t_prev) <= 1e-9:
                    cap_vec = self.prev_state.copy()
                else:
                    alpha = max(0.0, min(1.0, (t_cap - t_prev) / max(1e-12, t_curr - t_prev)))
                    cap_vec = self.prev_state + alpha * (state - self.prev_state)
                self.result['snap_frames'].append((t_cap, cap_vec))
                self.snap_cursor += 1
            self.prev_t = t_curr
            self.prev_state = state.copy()

    def finish(self, time, state):
        self.recorder.segments[-1]['times'][-1] = time
        self.result['end_full'] = state
        if self.segment == 0:
            self.result['heat_end_full'] = state
        if self.snap_targets:
            while self.snap_cursor < len(self.snap_targets) and self.snap_targets[self.snap_cursor] <= time + 1e-6:
                self.result['snap_frames'].append((float(self.snap_targets[self.snap_cursor]), state.copy()))
                self.snap_cursor += 1
            self.prev_t = float(time)
            self.prev_state = state.copy()


class _DomainPeak:
    """Reduce accepted states without retaining fields or rounding before the limit check."""

    def __init__(self, net, active, ambient, aux, replaced=()):
        if hasattr(net, 'mesh'):
            x, y = net.mesh.origin.T
            active = active[y, x]
        self.islands = getattr(net, 'islands', None)
        self.active = active
        self.ambient = float(ambient)
        self.layers = net.problem.board.layers
        self.tj = [i for name, i in aux.items() if name.startswith('Tj_') and name not in replaced]
        self.board = self.peak = -np.inf
        self.time = 0.

    def record(self, time, state):
        field = state[:self.layers * self.active.size].reshape(self.layers, *self.active.shape)
        board = self.ambient + float(np.max(field, where=self.active, initial=-np.inf))
        if self.islands is not None:
            size, stop = self.islands.avg.shape
            board = max(board, self.ambient + float(state[size:stop].max()))
        if board > self.board:
            self.board, self.time = board, float(time)
        self.peak = max(self.peak, board)
        if self.tj:
            self.peak = max(self.peak, self.ambient + float(np.max(state[self.tj])))


class _JointObserver(CoarseObserver):
    def __init__(self, children, d, *args):
        self.children = children
        indices = [i for child in children for i in child.indices]
        super().__init__(children[0].net, dict(in_source_indices=indices), None, *args)
        self.outside = self.net.active.copy()
        for child in children:
            w = child.window
            self.outside[w['r_bot']:w['r_top'], w['c_left']:w['c_right']] = False
        self.replaced = {'Tj_' + d['sources'][i][0] for i in indices}
        self.ambient = d['ambient']
        self.variable_copper = (active_config(d).get('copperK') or {}).get('enabled')
        self.flux_observers = [child for child in children if isinstance(child, CoarseObserver)]

    def _prepare_flux(self):
        # All windows sample the same coarse state. Changing film or power
        # alone does not change in-plane conductances.
        if self.flux_observers and (self.variable_copper or not self.flux_observers[0].flux_data):
            data = (*self.net._lateral_links(), _copper_sheet_shares(self.net))
            for child in self.flux_observers:
                child.flux_data = data

    def steady(self, state, aux_map, powers, log):
        peak = _DomainPeak(self.net, self.outside, self.ambient, aux_map, self.replaced)
        peak.record(0., state)
        self.steady_peak = peak.peak
        self.transient_peak = _DomainPeak(self.net, self.outside, self.ambient, aux_map, self.replaced)
        self._prepare_flux()
        for child in self.children:
            child.steady(state, aux_map, powers, log)

    def accepted(self, time, state):
        self.transient_peak.record(time, state)

    def start(self, *args):
        self.segment += 1
        self._prepare_flux()
        for child in self.children:
            child.start(*args)

    def step(self, *args):
        self._prepare_flux()
        for child in self.children:
            child.step(*args)

    def finish(self, *args):
        for child in self.children:
            child.finish(*args)


@contextmanager
def _linear_factors():
    """One independent symbolic analysis per domain, never share numeric solves across dt."""
    previous = None

    def factor(matrix):
        nonlocal previous
        lu = fvm.lu_factor(matrix, reuse=previous)
        # SuperLU has no reusable symbolic phase. Do not keep it alive
        # across stages while the next matrix and its factors are built.
        previous = lu if isinstance(lu, fvm._PardisoFactor) else None
        return lu

    try:
        yield factor
    finally:
        fvm._close_factor(previous)


def _check_window_steps(d):
    steps = int(d.get('steps', 12))
    mode = d.get('runMode', 'pulse')
    count = steps if mode == 'pulse' else min(steps, 12)
    total = sum(len(_stage_dts_for_segment(seg['duration'], count, seg['is_first'], mode)) * count
                for seg in _build_segment_schedule(d, []))
    if total > MAX_SUBMODEL_TIMESTEPS:
        raise ValueError(f'瞬态总时间步数 {total} 超过上限 {MAX_SUBMODEL_TIMESTEPS}')


def _run_global_coarse_pass(d, g_ctx, windows, forced_steady_powers=None,
                            forced_seg_waveforms=None, theta_init_global=None, snap_targets=None):
    _check_window_steps(d)
    mode = d.get('runMode', 'pulse')
    net = g_ctx['net']
    children = []
    for w in windows:
        factory = SlimBoundaryStripRecorder
        if 'native_mesh' in w.sub:
            from adaptive.window_cut import window_recorder
            factory = window_recorder
        w.recorder = factory(net, w.info, w.cut, w.sub['net'], w.aux, w.shared)
        children.append(CoarseObserver(net, w.info, w.recorder, None, None, theta_init_global, snap_targets))
    observer = _JointObserver(children, d, forced_steady_powers, forced_seg_waveforms, theta_init_global)
    with _linear_factors() as observer.linear_factor:
        solved = solve_prepared(dict(d, focus=0, checkOnly=True, auditOnly=False), g_ctx, observer)
    out = {}
    out.update(steady_peak=observer.steady_peak, steady_probes=solved['steady'][0], t=[], probes_t=[], aux_t=[],
               solved_ports=solved['ports'])
    out['table_feedback'] = (solved.get('nonlinear_log') or {}).get('table_feedback', {})
    if mode != 'steady':
        out.update(t=solved['t'], probes_t=[row[0] for row in solved['z']],
                   transient_board_peak_C=observer.transient_peak.board,
                   transient_peak=observer.transient_peak.peak,
                   transient_board_peak_s=observer.transient_peak.time,
                   aux_t=[dict(zip(solved['aux_names'], row[0])) for row in solved['aux']],
                   transient=(solved['nonlinear_log'] or {}).get('transient'))
    for w, child in zip(windows, children):
        w.coarse = dict(child.result, **out)


def _run_local_submodel_pass(
    d,
    sub_ctx,
    master_board,
    win_info,
    recorder,
    global_res,
    base_state_f,
    snap_targets=None,
    *,
    linear_factor, direct_factor,
):
    """Solve local fine submodel via exact Dirichlet block elimination (steady + transient CN)."""
    net_f = sub_ctx['net']
    sub_d = sub_ctx['d']
    Q_unit_f = sub_ctx['Q_unit_board']
    W_board_f = sub_ctx['W_board']
    size_f = net_f.K.shape[0]
    amb = float(d['ambient'])
    nl_cfg = d.get('nonlinear') or {}
    is_nl = has_nonlinear(d)
    variable_copper = (active_config(d).get('copperK') or {}).get('enabled')
    run_mode = d.get('runMode', 'pulse')
    b_f = net_f.problem.board

    native = 'native_mesh' in sub_ctx
    if not native and (nl_cfg.get('enabled') or nl_cfg.get('deductTimOcclusion')):
        T0_layers = np.full(net_f.C.shape, amb, dtype=float)
        apply_nonlinear_state(net_f, base_state_f, T0_layers, sub_d, master_board=master_board)

    def assemble_blocks():
        K_sys, C_sys, Q_sys, amb_g, aux_map = _extend_submodel_system(
            net_f, sub_d, Q_unit_f, sub_ctx['cross_hs_names']
        )
        n_tot = len(C_sys)
        idx_I, idx_B, idx_B_cut, idx_B_shared, shared_names, _ = _partition_submodel_indices(
            net_f, win_info, aux_map, sub_ctx['cross_hs_names'], n_tot
        )
        K_II = K_sys[idx_I][:, idx_I].tocsc()
        K_IB = K_sys[idx_I][:, idx_B].tocsr()
        C_I = C_sys[idx_I]
        W_sys = sp.hstack([W_board_f, sp.csr_matrix((W_board_f.shape[0], n_tot - size_f))], format='csr')
        return K_sys, K_II, K_IB, C_I, Q_sys, amb_g, aux_map, idx_I, idx_B, shared_names, W_sys

    K_sys, K_II, K_IB, C_I, Q_sys, amb_g, aux_map, idx_I, idx_B, shared_names, W_sys = assemble_blocks()
    n_tot = K_sys.shape[0]

    mesh_stats = dict(sub_ctx.get('native_mesh', {}))
    op = P = None
    if native:
        from adaptive.window_solve import WindowOperator
        from adaptive.window_cut import compute_q_cut
        n = len(idx_I)
        reference = net_f.window_reference + int(np.count_nonzero(idx_I >= size_f))
        mesh_stats.update(leaves=n, reference=reference)
        op = WindowOperator(net_f, idx_I, idx_B, K_sys, amb_g, K_II, K_IB, linear_factor, mesh_stats)
    else:
        P = submodel_mesh.projection(sub_ctx, idx_I, mesh_stats)
        if sub_ctx.get('native_reason'):
            mesh_stats['native_reason'] = sub_ctx['native_reason']
    if P is not None:
        # A projected consistent mass matrix may have positive off-diagonals.
        # Use SPD direct solves, not the native graph-Laplacian-only PCG path.
        def linear_factor(matrix):
            return submodel_mesh.ProjectedFactor(P, matrix, direct_factor)

    base_p_sub = np.array([float(s[6]) for s in sub_d['sources']], dtype=float)
    theta_B_steady = global_res['theta_B_steady']

    # 1. Steady solve with exact block elimination: K_II * theta_I = Q_I - K_IB * theta_B
    local_film = None
    picard = None
    if is_nl:
        tol_T = float(nl_cfg.get('tolT', 0.02))
        tol_P = float(nl_cfg.get('tolP', 0.001))
        p_models = nl_cfg.get('powerModels') or {}
        theta_full = np.zeros(n_tot, dtype=float)
        theta_full[idx_B] = theta_B_steady
        shell_in_steady_C = (
            float(global_res['steady_aux']['Shell_in']) + amb
            if 'Shell_in' in global_res['steady_aux']
            else None
        )

        last_matrix = last_factor = None

        def solve_interior(matrix, rhs):
            nonlocal last_matrix, last_factor
            if last_matrix is not matrix and (last_matrix is None or (last_matrix != matrix).nnz):
                last_factor = linear_factor(matrix)
                last_matrix = matrix
            return last_factor.solve(rhs)

        def _local_picard_step(cur_theta_I, _it):
            nonlocal K_sys, K_II, K_IB, C_I, Q_sys, amb_g, aux_map, idx_I, idx_B, shared_names, W_sys, local_film
            cur_full = np.zeros(n_tot, dtype=float)
            cur_full[idx_I] = cur_theta_I
            cur_full[idx_B] = theta_B_steady
            T_vec_C = cur_full + amb
            if native:
                K_II, K_IB, amb_g, local_film = op.blocks(cur_full)
            else:
                T_layers_C = T_vec_C[:size_f].reshape(net_f.nl, net_f.ny, net_f.nx)
                local_film = apply_nonlinear_state(
                    net_f, base_state_f, T_layers_C, sub_d, master_board=master_board,
                    shell_in_C=shell_in_steady_C, air_C=amb + global_res['steady_aux'].get('Air', 0.0)
                )
            powers_sub, temps, warnings = eval_component_powers(sub_d['sources'], p_models, T_vec_C, Q_unit_f, aux_map, amb)
            # Reassemble the live operator. Reuse only an identical matrix.
            if not native:
                K_sys, K_II, K_IB, C_I, Q_sys, amb_g, aux_map, idx_I, idx_B, shared_names, W_sys = assemble_blocks()
            Q_I = (Q_sys @ powers_sub)[idx_I]
            rhs = Q_I - K_IB @ theta_B_steady
            if native:
                theta_I_new, _ = op.solve(K_II, rhs, theta_B_steady, initial=cur_theta_I)
            else:
                theta_I_new = solve_interior(K_II, rhs)
            return dict(theta_new=theta_I_new, powers=powers_sub, Q_I=Q_I, fb_temps=temps, power_warnings=warnings)

        def _local_picard_conv(relaxed_theta_I, _powers, dT, dP, step_info):
            nonlocal picard
            meter = _energy_meter(amb_g, idx_I, idx_B, K_IB, size_f)
            budget = meter(step_info['Q_I'], relaxed_theta_I, theta_B_steady)
            picard = _picard_log(pic_it_ref[0], dT, dP, tol_T, tol_P, budget['error_W'], budget['input_W'])
            return picard['converged']

        pic_it_ref = [0]

        def _local_picard_step_tracked(cur_theta_I, it):
            pic_it_ref[0] = it
            return _local_picard_step(cur_theta_I, it)

        pic_res = solve_steady_picard(
            theta_full[idx_I], base_p_sub, nl_cfg, amb,
            _local_picard_step_tracked, _local_picard_conv,
        )
        steady_full = np.zeros(n_tot, dtype=float)
        steady_full[idx_I] = pic_res['theta']
        steady_full[idx_B] = theta_B_steady
        steady_powers_sub = pic_res['powers']
        if picard is None:
            Q_I_last = (Q_sys @ steady_powers_sub)[idx_I]
            meter = _energy_meter(amb_g, idx_I, idx_B, K_IB, size_f)
            budget = meter(Q_I_last, steady_full[idx_I], theta_B_steady)
            picard = _picard_log(
                pic_res['iterations'], pic_res['max_dT_K'], pic_res['rel_dP'],
                tol_T, tol_P, budget['error_W'], budget['input_W'],
            )
        picard['peak_C'] = pic_res['peak_C']
        picard['power_warnings'] = pic_res['info']['power_warnings']
        picard['table_feedback'] = table_feedback(sub_d['sources'], p_models, pic_res['info']['fb_temps'],
                                                  steady_powers_sub, aux_map)
        picard['thermal_status'] = pic_res['status']
        if is_fuse_status(pic_res['status']) or pic_res['status'] == 'non_finite':
            picard['converged'] = False
        else:
            picard['converged'] = pic_res['converged']
    else:
        Q_I = (Q_sys @ base_p_sub)[idx_I]
        rhs = Q_I - K_IB @ theta_B_steady
        if native:
            theta_I, _ = op.solve(K_II, rhs, theta_B_steady)
        else:
            theta_I = linear_factor(K_II).solve(rhs)
        steady_full = np.zeros(n_tot, dtype=float)
        steady_full[idx_I] = theta_I
        steady_full[idx_B] = theta_B_steady
        steady_powers_sub = base_p_sub.copy()

    # Exact steady interior residual & Q_cut
    Q_I_final = (Q_sys @ steady_powers_sub)[idx_I]
    residual = K_II @ steady_full[idx_I] + K_IB @ steady_full[idx_B] - Q_I_final
    if native:
        residual[:len(op.board)] -= op.correction(steady_full[idx_I], theta_B_steady)
    if P is not None:
        mesh_stats['steady_fine_defect_W'] = float(np.max(abs(residual)))
        residual = P.T @ residual
    steady_residual_W = float(np.max(np.abs(residual)))
    if not native:
        gx_f, gy_f = net_f._lateral_links()
        cu_shares_f = _copper_sheet_shares(net_f)

    def flux(state):
        if native:
            return compute_q_cut(net_f, state[:size_f], win_info)
        return compute_q_cut_local(net_f, state[:size_f], win_info, gx_f, gy_f, cu_shares_f)

    q_cut_steady_local = flux(steady_full)
    measure = _energy_meter(amb_g, idx_I, idx_B, K_IB, size_f)
    steady_budget = measure(Q_I_final, steady_full[idx_I], steady_full[idx_B])
    steady_energy_balance_W = abs(steady_budget['error_W'])

    out = dict(
        mesh_stats=mesh_stats,
        picard=picard if is_nl else None,
        eff_h_steady=local_film if is_nl else None,
        energy=dict(steady=steady_budget, worst_step=None),
        cut_history=[],
        steady_full=steady_full,
        steady_probes=(W_sys @ steady_full).tolist(),
        steady_aux={nm: float(steady_full[idx]) for nm, idx in aux_map.items()},
        steady_powers_sub=steady_powers_sub,
        steady_residual_W=steady_residual_W,
        steady_energy_balance_W=steady_energy_balance_W,
        q_cut_steady=q_cut_steady_local,
        aux_map=aux_map,
        t=[],
        probes_t=[],
        aux_t=[],
        seg_waveforms={},
        end_full=steady_full,
        q_cut_end=q_cut_steady_local,
        max_transient_balance_W=0.0,
    )

    active = np.zeros_like(net_f.active)
    interior = np.s_[win_info['pad_b']:net_f.ny-win_info['pad_t'],
                     win_info['pad_l']:net_f.nx-win_info['pad_r']]
    active[interior] = net_f.active[interior]
    steady_peak = _DomainPeak(net_f, active, amb, aux_map)
    steady_peak.record(0., steady_full)
    out['steady_peak'] = steady_peak.peak

    flows = None
    if sub_d.get('packagePaths'):
        out['path_ports'] = [dict(name=name,role='source') for name in sub_d['packagePaths']]
        flows = PathFlows(net_f, amb, out['path_ports'])
        if run_mode == 'steady':
            flows.sample(steady_full)

    if run_mode == 'steady':
        return out

    # 2. Transient CN solve with exact block elimination & non-zero initial condition interpolation!
    steps = int(d.get('steps', 12))
    segs = _build_segment_schedule(sub_d, [])

    # Initialize theta_I(0) from global initial field (Rule #1: NEVER assume 0!)
    x_full = np.zeros(n_tot, dtype=float)
    if recorder.theta_init_fine is not None:
        x_full[:size_f] = recorder.theta_init_fine.ravel()
    # Initialize in-submodel Cauer / HS_local nodes at t=0 from global t=0 aux if available
    if global_res['aux_t']:
        g_aux0 = global_res['aux_t'][0]
        for nm, lidx in aux_map.items():
            if nm in g_aux0:
                x_full[lidx] = float(g_aux0[nm])
    x_full[idx_B] = recorder.sample_theta_B(0, 0.0)

    transient_peak = _DomainPeak(net_f, active, amb, aux_map)
    transient_peak.record(0., x_full)

    def accepted(_stepper, _before, state, start, dt, *_):
        transient_peak.record(start + dt, state)

    t_now = 0.0
    t_hist = [0.0]
    p_hist = [(W_sys @ x_full).tolist()]
    a_hist = [{nm: float(x_full[idx]) for nm, idx in aux_map.items()}]
    if flows is not None:
        flows.sample(x_full, 0.)
    seg_waveforms = {}
    snap_frames = []
    snap_cursor = 0
    if snap_targets:
        while snap_cursor < len(snap_targets) and snap_targets[snap_cursor] <= 1e-9:
            snap_frames.append((0.0, x_full.copy()))
            snap_cursor += 1
    max_cn_bal_W = 0.0
    worst_error = -1.0
    stepper = None
    if is_nl:
        stepper = PicardStepper(net_f, base_state_f, sub_d, Q_unit_f, aux_map, idx_I, idx_B, master_board,
                                on_accept=accepted, window_operator=op)
        if not native and (P is not None or stepper.fixed_matrix):
            stepper.interior_solve = solve_interior
            stepper.interior_projection = P
        out['transient'] = stepper.log

    try:
        for seg_i, seg in enumerate(segs):
            dur = seg['duration']
            if dur <= 0:
                continue
            seg_steps = steps if run_mode == 'pulse' else max(4, min(steps, 12))
            stages = _stage_dts_for_segment(dur, seg_steps, seg['is_first'], run_mode)
            seg_t0 = t_now

            wf_t = [t_now]
            wf_P = [seg['pvec'].copy()]

            for stage, dt, n_sub in stages:
                lu_II = None
                A_II = None
                B_II = None
                Q_I_step = None
                if not is_nl:
                    powers_sub = seg['pvec']
                    Q_I_step = (Q_sys @ powers_sub)[idx_I]
                    D_I = sp.diags(C_I / dt)
                    A_II = (D_I + 0.5 * K_II).tocsc()
                    if not native:
                        B_II = (D_I - 0.5 * K_II).tocsr()
                        lu_II = linear_factor(A_II)

                try:
                    for i in range(n_sub):
                        t_prev = t_now
                        t_next = t_now + dt
                        x_prev = x_full.copy() if snap_targets else None
                        startup = stage == 0 and i == 0
                        if is_nl:
                            x_full, powers_sub, budget = stepper.advance(
                                x_full, t_now, dt, seg['scale'], startup,
                                boundary_at=lambda t: recorder.sample_theta_B(seg_i, t))
                            if len(wf_P) == 1:
                                wf_P[0] = powers_sub.copy()
                            if variable_copper and not native:
                                gx_f, gy_f = net_f._lateral_links()
                            bal_err = stepper.log['max_residual_W']
                        else:
                            theta_B_prev = recorder.sample_theta_B(seg_i, t_prev)
                            theta_B_next = recorder.sample_theta_B(seg_i, t_next)
                            theta_B_mid = recorder.sample_theta_B(seg_i, 0.5 * (t_prev + t_next)) if startup else None
                            theta_I_prev = x_full[idx_I].copy()
                            if native:
                                theta_I_next, audit_I, bal_err = op.linear_step(
                                    A_II, theta_I_prev, Q_I_step, startup, theta_B_prev, theta_B_mid, theta_B_next)
                            else:
                                theta_I_next, audit_I, bal_err = advance_linear_cn_step(
                                    lu_II, C_I, theta_I_prev, Q_I_step, dt, startup=startup,
                                    B_mat=B_II, K_IB=K_IB, b_prev=theta_B_prev,
                                    b_mid=theta_B_mid, b_next=theta_B_next, A_mat=A_II,
                                )
                            if P is not None:
                                mesh_stats['max_transient_fine_defect_W'] = max(
                                    mesh_stats.get('max_transient_fine_defect_W', 0.), bal_err)
                                bal_err = lu_II.residual
                            audit_B = theta_B_mid if startup else theta_B_prev
                            budget = measure(Q_I_step, 0.5 * (audit_I + theta_I_next),
                                             0.5 * (audit_B + theta_B_next),
                                             C_I @ (theta_I_next - theta_I_prev) / dt)
                            if startup:
                                x_full[idx_I] = audit_I
                                transient_peak.record(t_prev + 0.5 * dt, x_full)
                            x_full[idx_I] = theta_I_next
                            x_full[idx_B] = theta_B_next
                            transient_peak.record(t_next, x_full)
                        if abs(budget['error_W']) > worst_error:
                            worst_error = abs(budget['error_W'])
                            out['energy']['worst_step'] = dict(t_s=t_next, **budget)
                        max_cn_bal_W = max(max_cn_bal_W, bal_err)
                        t_now = t_next
                        if snap_targets:
                            while snap_cursor < len(snap_targets) and snap_targets[snap_cursor] <= t_next + 1e-9:
                                t_cap = float(snap_targets[snap_cursor])
                                if x_prev is None or abs(t_cap - t_next) <= 1e-9:
                                    cap_vec = x_full.copy()
                                elif abs(t_cap - t_prev) <= 1e-9:
                                    cap_vec = x_prev.copy()
                                else:
                                    alpha = max(0.0, min(1.0, (t_cap - t_prev) / max(1e-12, t_next - t_prev)))
                                    cap_vec = x_prev + alpha * (x_full - x_prev)
                                snap_frames.append((t_cap, cap_vec))
                                snap_cursor += 1

                        q_local = flux(x_full)
                        q_global = recorder.segments[seg_i]['q_cut'][len(wf_t)]
                        out['cut_history'].append(dict(t_s=t_now, local_W=q_local['total_W'],
                                                       global_W=q_global['total_W'],
                                                       delta_W=q_local['total_W'] - q_global['total_W'],
                                                       sides_diff_W=_side_mismatch(q_local, q_global)))
                        wf_t.append(t_now)
                        wf_P.append(powers_sub.copy())
                        t_hist.append(t_now)
                        if flows is not None:
                            flows.sample(x_full, t_now)
                        p_hist.append((W_sys @ x_full).tolist())
                        a_hist.append({nm: float(x_full[idx]) for nm, idx in aux_map.items()})
                finally:
                    lu_II = None
                    A_II = None
                    B_II = None

            t_now = seg_t0 + dur
            t_hist[-1] = t_now
            wf_t[-1] = t_now
            if snap_targets:
                while snap_cursor < len(snap_targets) and snap_targets[snap_cursor] <= t_now + 1e-6:
                    snap_frames.append((float(snap_targets[snap_cursor]), x_full.copy()))
                    snap_cursor += 1
            seg_waveforms[seg_i] = (np.asarray(wf_t, dtype=float), np.asarray(wf_P, dtype=float))
            if run_mode == 'pulse' and seg_i == 0:
                out['heat_end_full'] = x_full.copy()
                out['q_cut_heat_end'] = q_local

        if is_nl and stepper.log['steps']:
            worst_error = stepper.log['max_balance_W']
            out['energy']['worst_step'] = stepper.log['worst_step']
    finally:
        if stepper is not None:
            stepper.close()
    q_cut_end_local = flux(x_full)
    out.update(
        transient_peak=transient_peak.peak,
        transient_board_peak_C=transient_peak.board,
        transient_board_peak_s=transient_peak.time,
        t=t_hist,
        probes_t=p_hist,
        aux_t=a_hist,
        seg_waveforms=seg_waveforms,
        snap_frames=snap_frames,
        end_full=x_full,
        q_cut_end=q_cut_end_local,
        max_transient_balance_W=max(0.0, worst_error),
        max_linear_residual_W=max_cn_bal_W,
    )
    return out


def _trace_memory(solve):
    from functools import wraps

    @wraps(solve)
    def traced(*args, **kwargs):
        # Native RSS includes solver workspaces. Tracing every allocation
        # during Gerber processing can dominate the actual field solve.
        owned = not tracemalloc.is_tracing() and (not _NATIVE_64 or memory.peak_rss_bytes() is None)
        if owned:
            tracemalloc.start()
        try:
            return solve(*args, **kwargs)
        finally:
            if owned:
                tracemalloc.stop()

    return traced


def _plan(d, g_ctx, margin_mm, fine_cell_mm, target_names):
    b_g = g_ctx['prob'].board
    return plan_submodel_window(
        g_ctx['w'],
        g_ctx['h'],
        b_g.layers,
        g_ctx['nx'],
        g_ctx['ny'],
        d['sources'],
        d.get('probes') or [],
        margin_mm=margin_mm,
        fine_cell_mm=fine_cell_mm,
        target_names=target_names,
        vias=g_ctx['prob'].vias,
        plated_slots=b_g.plated_slots,
        pads=list(d.get('pads', [])) + [pad for blk in d.get('heatsinkBlocks', [])
                                        for pad in blk.get('pads', []) if not blk.get('dynamic')
                                        or max(pad[3:5]) <= 2 * margin_mm],
        required_probes=(d.get('submodel') or {}).get('required_probes', []),
    )


def _plans(d, ctx, margin, cell, targets):
    if not (d.get('submodel') or {}).get('multi_window'):
        return [_plan(d, ctx, margin, cell, targets)]
    groups = []
    for row in d['sources']:
        if targets and row[0] not in targets:
            continue
        names = {row[0]}
        while True:
            a = _plan(d, ctx, margin, cell, names)
            for k, (other, b) in enumerate(groups):
                if (a['c_right'] < b['c_left'] or b['c_right'] < a['c_left'] or
                        a['r_top'] < b['r_bot'] or b['r_top'] < a['r_bot']):
                    continue
                names.update(other)
                groups.pop(k)
                break
            else:
                groups.append((names, a))
                break
    if not groups or (targets and set(targets) - {row[0] for row in d['sources']}):
        raise ValueError('Unknown or empty source selection')
    return [info for _, info in groups]


def _setup_window(d, g_ctx, win_info, notes, retained, cache):
    from types import SimpleNamespace
    net_g = g_ctx['net']
    notes.extend(win_info['warnings'])
    copper_seam_jump = _check_copper_seam_warning(net_g, win_info, notes)

    window_key = tuple(win_info[k] for k in ('sub_x0', 'sub_y0', 'sub_w', 'sub_h', 'nx_f', 'ny_f')) + (
        tuple(win_info['in_source_indices']), tuple(win_info['in_probe_indices']))
    if (d.get('submodel') or {}).get('smart_mesh'):
        # The reference film and k(T) law both depend on ambient temperature.
        window_key += (float(d['ambient']),)
    sub_ctx = cache.window(window_key, win_info, d, notes)
    if sub_ctx is None:
        start_notes = len(notes)
        main_topology = g_ctx.get('raster_topology')
        if main_topology is None and g_ctx.get('gerber_layers'):
            from pcbthermal.raster_topology import RasterTopology
            main_topology = RasterTopology(
                g_ctx['prob'],
                dict(gerber_layers=g_ctx['gerber_layers'], board_box_mm=g_ctx['board_box_mm'],
                     non_plated=g_ctx.get('non_plated', [])),
            )
            g_ctx['raster_topology'] = main_topology

        # Build local fine submodel once (reused across outer power feedback iterations!)
        sub_ctx = _build_submodel_network(
            d,
            g_ctx['prob'],
            win_info,
            gerber_layers=g_ctx['gerber_layers'],
            edge_outline=g_ctx['edge_outline'],
            board_box_mm=g_ctx['board_box_mm'],
            retained=retained,
            notes=notes,
            main_topology=main_topology,
        )
        cache.put_window(window_key, sub_ctx, notes[start_notes:])
    else:
        # A different pulse duration can require a larger boundary history.
        net = sub_ctx['net']
        leaves = len(net.mesh.size) if hasattr(net, 'mesh') else None
        if hasattr(net, 'islands'):
            leaves += (len(net.islands.extra)+net.nl-1)//net.nl
        sub_ctx['estimated_bytes'] = _window_budget(net.problem, d, net.nl, net.nx, net.ny, retained, leaves)
    net_f = sub_ctx['net']

    base_state_f = None if 'native_mesh' in sub_ctx else _build_base_state(net_f, sub_ctx['d'])

    # Pre-probe aux_map & partition to initialize slim boundary recorder
    _, C_f_init, _, _, aux_map_f_init = _extend_submodel_system(
        net_f, sub_ctx['d'], sub_ctx['Q_unit_board'], sub_ctx['cross_hs_names']
    )
    info_g_tmp = dict(w=g_ctx['w'], h=g_ctx['h'], notes=[])
    _, C_g_tmp, _, _, aux_g_tmp, _ = extend(net_g, d, g_ctx['Q_unit_board'].copy(), info_g_tmp)
    aux_map_g_init = {nm: idx for nm, idx in zip(info_g_tmp['aux_names'], aux_g_tmp)}
    _, _, idx_B_cut, _, shared_names, _ = _partition_submodel_indices(
        net_f, win_info, aux_map_f_init, sub_ctx['cross_hs_names'], len(C_f_init)
    )

    return SimpleNamespace(info=win_info, sub=sub_ctx, base=base_state_f, cut=idx_B_cut,
                           aux=aux_map_g_init, shared=shared_names, jump=copper_seam_jump)


def _resolve_window_strategy(cfg):
    raw = str((cfg or {}).get('window_strategy') or '').strip().lower()
    if raw in ('adaptive', 'fixed', 'full_board'):
        return raw
    return 'adaptive' if (cfg or {}).get('adaptive') else 'fixed'


def _check_window_controls(cfg, margin_mm):
    if not all(np.isfinite(float(x)) and float(x) >= 0 for x in
               (margin_mm, cfg.get('flux_tol_pct', 5), cfg.get('seam_tol_K', 1))):
        raise ValueError('Invalid window margin or consistency tolerances')


def _window_bounds_signature(infos):
    return tuple(
        (int(info['c_left']), int(info['c_right']), int(info['r_bot']), int(info['r_top']))
        for info in infos
    )


@_trace_memory
def run_submodel(d, margin_mm=20., fine_cell_mm=.5, target_names=None, bidirectional_power=True,
                 outer_max_iter=6, outer_relax=.6, outer_tol_pct=.25, theta_init_global=None):
    import progress
    if d.get('ecu') or (d.get('environment') or {}).get('mode') == 'ecu':
        submodel_cache.clear()
        raise ValueError('ECU 外壳需使用整板求解或智能四叉树，不能截断外壳热路')
    with progress.task_scope('submodel', '局部子模型 · 求解中'), copper.parallel_rasters() as raster:
        try:
            result = _run_submodel_impl(
                d, margin_mm=margin_mm, fine_cell_mm=fine_cell_mm, target_names=target_names,
                bidirectional_power=bidirectional_power, outer_max_iter=outer_max_iter,
                outer_relax=outer_relax, outer_tol_pct=outer_tol_pct, theta_init_global=theta_init_global,
            )
        except BaseException:
            submodel_cache.clear()
            raise
        for row in [result, *result.get('_additional_windows', [])]:
            row['perf']['raster'] = raster
        return result


def _run_submodel_impl(d, margin_mm=20., fine_cell_mm=.5, target_names=None, bidirectional_power=True,
                       outer_max_iter=6, outer_relax=.6, outer_tol_pct=.25, theta_init_global=None):
    started = _time.perf_counter()
    cpu_started = _time.process_time() if _NATIVE_64 else None
    phases = {'coarse': {}, 'local': {}}
    cfg = d.get('submodel') or {}
    _check_window_controls(cfg, margin_mm)
    strategy = _resolve_window_strategy(cfg)
    cache = submodel_cache.begin(d, _NATIVE_64 and cfg.get('reuse_cache') is True)
    ctx = _prepare_global_network(d, cache)
    if strategy == 'full_board':
        margin_mm = max(float(ctx['w']), float(ctx['h']))
        count = 1
    elif strategy == 'adaptive':
        count = min(5, max(1, int(cfg.get('max_margin_trials', 3))))
    else:
        count = 1

    trials = []
    seen_bounds = set()
    results = None
    stop_reason = 'fixed_complete' if strategy == 'fixed' else ('full_board_complete' if strategy == 'full_board' else 'converged')

    for attempt in range(count):
        infos = _plans(d, ctx, margin_mm, fine_cell_mm, target_names)
        bounds_sig = _window_bounds_signature(infos)
        if attempt > 0 and bounds_sig in seen_bounds:
            trials.append(dict(
                round=attempt + 1,
                margin_mm=round(float(margin_mm), 3),
                bounds=[list(b) for b in bounds_sig],
                skipped=True,
                reason='window_unchanged',
                quality=[],
            ))
            stop_reason = 'window_unchanged'
            break
        seen_bounds.add(bounds_sig)
        if attempt > 0:
            results = None
            gc.collect()

        results = _solve_windows(d, ctx, margin_mm, fine_cell_mm, target_names, bidirectional_power,
                                 outer_max_iter, outer_relax, outer_tol_pct, theta_init_global,
                                 preplanned_infos=infos, phases=phases, cache=cache)
        trials.append(dict(
            round=attempt + 1,
            margin_mm=round(float(margin_mm), 3),
            bounds=[list(b) for b in bounds_sig],
            skipped=False,
            quality=[r['quality'] for r in results],
            sources=[list(r['sources']) for r in results],
            input_W=[float(r['energy']['steady']['input_W']) for r in results],
            error_W=[float(r['energy']['steady']['error_W']) for r in results],
        ))

        issues = {x for r in results for x in r['quality']['reasons']}
        outer_statuses = {r['outer_feedback']['status'] for r in results}
        statuses = outer_statuses | issues if strategy == 'adaptive' else outer_statuses
        if any(is_fuse_status(s) for s in statuses):
            stop_reason = 'extreme_temp_fuse' if 'extreme_temp_fuse' in statuses else 'thermal_runaway_risk'
            break

        if strategy == 'full_board':
            stop_reason = 'full_board_complete'
            break
        if strategy == 'fixed':
            stop_reason = 'fixed_complete'
            break

        seam_issues = {'cut_flux', 'seam_temperature'}
        blocking_issues = issues - seam_issues - {'source_resolution'}
        if blocking_issues:
            stop_reason = 'not_converged' if blocking_issues & {'picard', 'transient'} else 'review_stopped'
            break
        if not issues.intersection(seam_issues):
            stop_reason = 'converged'
            break
        all_full = all(
            info['cut_edges_count'] == 0 for info in infos
        )
        if all_full:
            stop_reason = 'window_full_board'
            break
        if attempt + 1 == count:
            stop_reason = 'max_trials_reached'
            break
        margin_mm = max(float(margin_mm) * 1.6, float(margin_mm) + float(d['cell']))

    refinement_status = (
        'fused_stopped' if is_fuse_status(stop_reason)
        else ('full_board' if strategy == 'full_board'
              else ('fixed_single' if strategy == 'fixed' else stop_reason))
    )
    elapsed = _time.perf_counter() - started
    cpu_s = _time.process_time() - cpu_started if cpu_started is not None else None
    for r in results:
        perf = r.setdefault('perf', {})
        perf['elapsed_ms'] = round(1000 * elapsed, 2)
        perf['phases'] = phases
        perf['cache'] = cache.stats
        if cpu_s is not None and elapsed > 0:
            perf['mean_active_cores'] = round(cpu_s / elapsed, 2)
            perf['mkl_thread_limit'] = fvm.current_mkl_threads() if fvm.USE_PARDISO else None
        r['margin_trials'] = trials
        r['window_strategy'] = strategy
        r['stop_reason'] = stop_reason
        r['refinement_status'] = refinement_status
    if len(results) > 1:
        results[0]['_additional_windows'] = results[1:]
    return results[0]


def _solve_windows(
    d, g_ctx,
    margin_mm=20.0,
    fine_cell_mm=0.5,
    target_names=None,
    bidirectional_power=True,
    outer_max_iter=6,
    outer_relax=0.6,
    outer_tol_pct=0.25,
    theta_init_global=None,
    preplanned_infos=None,
    phases=None,
    cache=None,
):
    """Run Adaptive Thermal Submodeling end-to-end and return full engineering diagnostics.

    Honest coupling contract:
    - One-way thermal boundary (Dirichlet theta_B from global coarse model, plus global
      Air / Shell_in / cross-boundary HS_* temperatures).
    - Optional bidirectional power feedback (full time-series waveform P_local_k(t) fed
      back to global coarse model with relaxation and divergence guard when nonlinear P(T)
      is active).
    """
    if cache is None:
        cache = submodel_cache.begin(d, False)
    if phases is None:
        phases = {'coarse': {}, 'local': {}}
    peak_local_bytes = 0
    peak_os_bytes = memory.peak_rss_bytes()

    notes = []
    notes.extend(g_ctx['notes'])
    net_g = g_ctx['net']
    b_g = net_g.problem.board

    infos = preplanned_infos if preplanned_infos is not None else _plans(d, g_ctx, margin_mm, fine_cell_mm, target_names)
    windows = []
    retained = 0
    for info in infos:
        if windows:
            check_budget(g_ctx['prob'], d, net_g.nl, net_g.nx, net_g.ny, extra=retained)
        windows.append(_setup_window(d, g_ctx, info, notes, retained, cache))
        retained += windows[-1].sub['estimated_bytes']
    indices = [i for info in infos for i in info['in_source_indices']]

    is_nl = has_nonlinear(d)
    has_p_models = is_nl and any(
        m.get('enabled', True) for m in ((d.get('nonlinear') or {}).get('powerModels') or {}).values()
    )
    do_outer = bool(bidirectional_power and has_p_models)

    forced_steady_p = None
    forced_seg_wf = None
    outer_log = []
    outer_status = 'one_way'
    prev_rel_dp = float('inf')
    grow_count = 0
    omega = float(outer_relax)

    n_outer = max(1, int(outer_max_iter)) if do_outer else 1
    global_res = None
    local_res = None
    recorder = None

    snap_targets, snap_meta, snap_key_marks = _build_submodel_snap_targets(d, g_ctx, windows)
    if snap_meta and snap_meta.get('truncated'):
        notes.append(
            f"子模型云图帧数按内存上限自动稀疏至 {snap_meta['count']} 帧（等效步进 {_fmt_sub_time(snap_meta['effective_step_s'])}，约 {snap_meta['est_mb']} MB）。"
        )

    for outer_it in range(1, n_outer + 1):
        coarse, local = phases['coarse'], phases['local']
        start = _time.perf_counter()
        with fvm.record_direct_factors(coarse):
            _run_global_coarse_pass(d, g_ctx, windows, forced_steady_p, forced_seg_wf, theta_init_global, snap_targets)
        coarse['seconds'] = coarse.get('seconds', 0.) + (_time.perf_counter() - start)
        start = _time.perf_counter()
        for w in windows:
            mode = (d.get('submodel') or {}).get('cpu_solver', 'auto')
            with fvm.record_direct_factors(local), _linear_factors() as fresh, \
                    submodel_cpu.create_session(mode, local) as select:
                def direct(a):
                    return cache.factor(a, fresh, d.get('runMode') == 'steady')

                w.local = _run_local_submodel_pass(
                    d, w.sub, b_g, w.info, w.recorder, w.coarse, w.base, snap_targets,
                    linear_factor=lambda a: select(a, direct), direct_factor=direct)

            w.local['snapshot_meta'] = snap_meta
            w.local['snap_key_marks'] = snap_key_marks
        local['seconds'] = local.get('seconds', 0.) + (_time.perf_counter() - start)
        global_res = dict(windows[0].coarse)
        local_res = dict(windows[0].local)
        if do_outer and len(windows) > 1:
            local_res['steady_powers_sub'] = np.concatenate([w.local['steady_powers_sub'] for w in windows])
            local_res['picard'] = max((w.local['picard'] for w in windows),
                                      key=lambda p: (is_fuse_status(p['thermal_status']),
                                                     not p['converged'], p['max_dT_K']))
            local_res['seg_waveforms'] = {
                k: (grid, np.column_stack([w.local['seg_waveforms'][k][1] for w in windows]))
                for k, (grid, _) in local_res['seg_waveforms'].items()}
            if local_res['seg_waveforms']:
                global_res['step_powers'] = np.column_stack([w.coarse['step_powers'] for w in windows])

        _, peak_mem = tracemalloc.get_traced_memory()
        peak_local_bytes = max(peak_local_bytes, peak_mem)
        rss_now = memory.peak_rss_bytes()
        if rss_now is not None:
            peak_os_bytes = max(peak_os_bytes or 0.0, rss_now)

        if is_nl:
            fuse_hit = next(
                (r['picard']['thermal_status'] for r in [global_res, *(w.local for w in windows)]
                 if is_fuse_status(r['picard']['thermal_status'])),
                None,
            )
            if fuse_hit:
                outer_status = fuse_hit
                break
        if not do_outer:
            outer_status = 'one_way'
            break

        # Compare new local powers (both steady AND full transient waveforms P_local_k(t))
        prev_steady_sub = (
            np.array([forced_steady_p[i] for i in indices], dtype=float)
            if forced_steady_p is not None
            else np.array([global_res['steady_powers'][i] for i in indices], dtype=float)
        )
        new_steady_sub = local_res['steady_powers_sub']
        rel_dp_steady = float(np.max(np.abs(new_steady_sub - prev_steady_sub)) / max(float(np.max(np.abs(new_steady_sub))), 1e-6))

        rel_dp_trans = 0.0
        if local_res['seg_waveforms']:
            # Compare the actual applied inputs, including the first unforced coarse pass.
            local_steps = np.vstack([values[1:] for _, values in local_res['seg_waveforms'].values()])
            global_steps = np.asarray(global_res['step_powers'])
            scale = np.maximum(np.max(np.abs(local_steps), axis=0), 1e-6)
            rel_dp_trans = float(np.max(np.abs(local_steps - global_steps) / scale))

        rel_dp_pct = 100.0 * max(rel_dp_steady, rel_dp_trans)
        outer_log.append(
            dict(
                iter=outer_it,
                rel_dP_pct=round(rel_dp_pct, 4),
                transient_dP_pct=100 * rel_dp_trans,
                steady_dP_pct=100 * rel_dp_steady,
                global_picard=global_res['picard'],
                local_picard=local_res['picard'],
                omega=round(omega, 3),
                local_steady_powers_W=[round(float(x), 4) for x in new_steady_sub],
            )
        )

        if not all(result['picard']['converged'] for result in (global_res, local_res)):
            outer_status = 'inner_not_converged'
            notes.append('全局或局部稳态 Picard 未达容差，停止功耗反馈。')
            break
        if rel_dp_pct <= float(outer_tol_pct):
            outer_status = 'converged'
            break

        # Divergence / oscillation guard (Rule #3)
        if rel_dp_pct > prev_rel_dp * 1.15 and outer_it > 1:
            grow_count += 1
            omega = max(0.2, omega * 0.65)
            if grow_count >= 3:
                outer_status = 'divergence_guard_stopped'
                notes.append(
                    f"双向功耗反馈外层迭代出现振荡（第 {outer_it} 轮 ΔP={rel_dp_pct:.2f}%），已启用松弛保护并停止。"
                )
                break
        else:
            grow_count = 0
        prev_rel_dp = rel_dp_pct

        # Relax full steady power vector AND full transient waveforms P_local_k(t)
        next_steady = global_res['steady_powers'].copy()
        for loc_k, glob_k in enumerate(indices):
            next_steady[glob_k] = (1.0 - omega) * prev_steady_sub[loc_k] + omega * new_steady_sub[loc_k]
        forced_steady_p = next_steady

        if local_res['seg_waveforms']:
            next_wf = {}
            for seg_i, (wt, wP) in local_res['seg_waveforms'].items():
                if forced_seg_wf is not None and seg_i in forced_seg_wf and forced_seg_wf[seg_i][1].shape == wP.shape:
                    blended = (1.0 - omega) * forced_seg_wf[seg_i][1] + omega * wP
                else:
                    blended = wP.copy()
                # Values at indices 1..N were applied over whole intervals.
                # Align them with the coarse solver's midpoint sampling.
                midpoints = wt.copy()
                midpoints[1:] = 0.5 * (wt[:-1] + wt[1:])
                next_wf[seg_i] = (midpoints, blended)
            forced_seg_wf = next_wf
    else:
        if do_outer and outer_status not in ('converged', 'divergence_guard_stopped'):
            outer_status = 'max_iter_reached'

    rss_final = memory.peak_rss_bytes()
    if rss_final is not None:
        peak_os_bytes = max(peak_os_bytes or 0.0, rss_final)

    # The global domain already excludes the union of ALL fine interiors.
    domains = [windows[0].coarse, *(w.local for w in windows)]
    steady = d.get('runMode', 'pulse') == 'steady'
    peak = max(row['steady_peak' if steady else 'transient_peak'] for row in domains)
    if is_fuse_status(outer_status) and (steady or do_outer):
        peak = max(peak, max(row['picard']['peak_C'] for row in domains
                             if is_fuse_status(row['picard']['thermal_status'])))
    if not steady:
        hottest = max(domains, key=lambda row: (row['transient_board_peak_C'], -row['transient_board_peak_s']))
    for w in windows:
        w.coarse['combined_peak'] = peak
        if not steady:
            w.coarse['combined_board_peak'] = hottest['transient_board_peak_C']
            w.coarse['combined_board_time'] = hottest['transient_board_peak_s']

    return [_describe_window(d, g_ctx, w, notes.copy(), peak_local_bytes, peak_os_bytes, do_outer,
                             outer_status, outer_log) for w in windows]


def _seam_quality(info, active_I, steady_I, end_I, recorder, global_res):
    """Count each active I corner once spatially but on both incident cuts."""
    dx, dy = info['dx_f'], info['dy_f']
    x0, y0 = info['sub_x0'], info['sub_y0']
    if not np.isfinite([dx, dy, x0, y0]).all() or min(dx, dy) <= 0:
        raise ValueError('Invalid seam geometry')
    i0, j0 = info['pad_b'], info['pad_l']
    h, w = active_I.shape
    seam = np.zeros_like(active_I, dtype=bool)
    if j0: seam[:, 0] = True
    if info['pad_r']: seam[:, -1] = True
    if i0: seam[0] = True
    if info['pad_t']: seam[-1] = True
    seam &= active_I
    rows, cols = np.nonzero(seam)
    sides = dict(left=(cols == 0) & bool(j0), right=(cols == w-1) & bool(info['pad_r']),
                 bottom=(rows == 0) & bool(i0), top=(rows == h-1) & bool(info['pad_t']))
    lengths = {s: float(mask.sum() * (dy if s in ('left', 'right') else dx))
               for s, mask in sides.items()}
    result = dict(seam_max_K=0., seam_location=None, seam_samples=int(rows.size),
                  seam_lengths_mm=lengths)
    if not rows.size:
        return result
    for key, fine in [('steady_full', steady_I), ('end_full', end_I)]:
        if hasattr(recorder, 'seam_values'):
            coarse = recorder.seam_values(global_res[key], rows+i0, cols+j0, fine.shape[0])
        else:
            field = recorder.extract_init_fine(global_res[key])[:fine.shape[0], i0:i0+h, j0:j0+w]
            coarse = field[:, seam]
        with np.errstate(invalid='ignore', over='ignore'):
            diff = fine[:, seam] - coarse
        if not np.isfinite(diff).all():
            raise ValueError(f'Non-finite seam temperature difference in {key}')
        layer, k = divmod(int(np.abs(diff).argmax()), int(rows.size))
        delta = float(diff[layer, k])
        if result['seam_location'] is not None and abs(delta) <= result['seam_max_K']:
            continue
        i, j = int(rows[k]), int(cols[k])
        result['seam_max_K'] = abs(delta)
        result['seam_location'] = dict(
            phase=key, layer=layer+1, x_mm=float(x0 + (j0+j+.5)*dx), y_mm=float(y0 + (i0+i+.5)*dy),
            sides=[s for s, mask in sides.items() if mask[k]], local_rise_K=float(fine[layer, i, j]),
            coarse_rise_K=float(coarse[layer, k]), delta_K=delta)
    return result


def _describe_window(d, g_ctx, w, notes, peak_local_bytes, peak_os_bytes, do_outer, outer_status, outer_log):
    sub_ctx, win_info, recorder, copper_seam_jump = w.sub, w.info, w.recorder, w.jump
    local_res, global_res = w.local, w.coarse
    net_f, b_g = sub_ctx['net'], g_ctx['prob'].board
    # Build Q_cut diagnostics (steady + end-of-transient, 4 sides + copper/dielectric)
    p_in_sub = float(np.sum(local_res['steady_powers_sub']))
    q_cut_steady_cmp = compare_q_cut(local_res['q_cut_steady'], global_res['q_cut_steady'], p_in_sub)
    q_cut_end_cmp = None
    if recorder.segments:
        q_cut_end_g = recorder.segments[-1]['q_cut'][-1]
        q_cut_end_cmp = compare_q_cut(local_res['q_cut_end'], q_cut_end_g, p_in_sub)

    # Extract peak temperatures inside interior I (excluding artificial B strip)
    amb = float(d['ambient'])
    nl_f, ny_f, nx_f = net_f.nl, net_f.ny, net_f.nx
    i0, i1 = win_info['pad_b'], ny_f - win_info['pad_t']
    j0, j1 = win_info['pad_l'], nx_f - win_info['pad_r']
    L = b_g.layers

    def interior(vec):
        if hasattr(net_f, 'mesh'):
            # Peaks use physical leaf temperatures. All seam samples are
            # unit leaves. Reconstruct slopes only for requested plot frames.
            return net_f.layer_values(vec)[:, net_f.owner[i0:i1, j0:j1]]
        return vec[:nl_f*ny_f*nx_f].reshape(nl_f, ny_f, nx_f)[:L, i0:i1, j0:j1]

    steady_board_f = interior(local_res['steady_full'])
    end_board_f = interior(local_res['end_full']) if local_res['t'] else steady_board_f
    act_I = net_f.active[i0:i1, j0:j1]
    max_steady_board_rise = float(steady_board_f[:, act_I].max()) if act_I.any() else 0.0
    max_end_board_rise = float(end_board_f[:, act_I].max()) if act_I.any() else 0.0

    if hasattr(net_f, 'islands'):
        first, stop = net_f.islands.avg.shape
        terminals = np.r_[net_f.islands.extra, first:stop]
        max_steady_board_rise = max(max_steady_board_rise, float(local_res['steady_full'][terminals].max()))
        max_end_board_rise = max(max_end_board_rise, float(local_res['end_full'][terminals].max()))

    # In-submodel source pad temperatures (weighted by unit source footprint)
    sub_src_names = [s[0] for s in sub_ctx['d']['sources']]
    sub_prb_names = [p[0] for p in sub_ctx['d']['probes']]
    Q_u = sub_ctx['Q_unit_board']
    source_pad_steady_rise = {
        sub_src_names[k]: float(Q_u[:, k] @ local_res['steady_full'][: Q_u.shape[0]])
        for k in range(len(sub_src_names))
    }
    source_pad_end_rise = {
        sub_src_names[k]: float(Q_u[:, k] @ local_res['end_full'][: Q_u.shape[0]])
        for k in range(len(sub_src_names))
    }

    seam_quality = _seam_quality(win_info, act_I, steady_board_f, end_board_f, recorder, global_res)
    delta_K = seam_quality['seam_max_K']
    differences = [abs(local_res['q_cut_steady']['total_W'] - global_res['q_cut_steady']['total_W'])]
    differences.extend(abs(row['delta_W']) for row in local_res['cut_history'])
    side_errors = [_side_mismatch(local_res['q_cut_steady'], global_res['q_cut_steady'])]
    side_errors.extend(row['sides_diff_W'] for row in local_res['cut_history'])
    worst_side = max(max(map(abs, row.values())) for row in side_errors)
    worst_sum = max(sum(map(abs, row.values())) for row in side_errors)
    scale = 100. / max(abs(p_in_sub), 1e-6)
    mismatch = scale * max(differences)
    side_pct = scale * worst_sum
    cfg = d.get('submodel') or {}
    issues = []
    if max(mismatch, side_pct) > float(cfg.get('flux_tol_pct', 5.)): issues.append('cut_flux')
    if delta_K > float(cfg.get('seam_tol_K', 1.)): issues.append('seam_temperature')
    if do_outer and outer_status != 'converged': issues.append('power_feedback')
    if any(min(row[4:6]) < 3 * max(win_info['dx_f'], win_info['dy_f'])
           for row in sub_ctx['d']['sources']):
        issues.append('source_resolution')
    for result in (global_res, local_res):
        for key in ('picard', 'transient'):
            log = result.get(key) or {}
            st_val = log.get('thermal_status') or log.get('status')
            if not log.get('converged', True):
                issues.append(key)
            elif is_fuse_status(st_val):
                issues.append(st_val)
    if has_nonlinear(d) and thermal_status(global_res['combined_peak'], d['nonlinear']) == 'limit_exceeded':
        issues.append('limit_exceeded')
    if max(abs(local_res['steady_energy_balance_W']), abs(local_res['max_transient_balance_W'] or 0)) > max(1e-7, abs(p_in_sub)*.001):
        issues.append('energy')
    return dict(
        quality=dict(rating='review' if issues else 'pass', reasons=sorted(set(issues)),
                     **seam_quality, max_cut_delta_W=max(differences), cut_pct_of_steady_power=mismatch,
                     max_side_delta_W=worst_side, max_sum_abs_side_delta_W=worst_sum,
                     side_pct_of_steady_power=side_pct),
        coupling_mode=COUPLING_MODE_LABEL if do_outer else "单向热边界（无外层功耗反馈）",
        shell_boundary_note=SHELL_BOUNDARY_LABEL if sub_ctx['env_mode'] != 'bare' else "裸板对流边界",
        window=win_info,
        mesh=dict(
            global_nx=g_ctx['nx'],
            global_ny=g_ctx['ny'],
            global_cells=b_g.layers * g_ctx['nx'] * g_ctx['ny'],
            local_matrix_nodes=len(local_res['steady_full']),
            estimated_bytes=sub_ctx['estimated_bytes'],
            local_nx=nx_f,
            local_ny=ny_f,
            local_cells=L * nx_f * ny_f,
            dx_f_mm=round(win_info['dx_f'], 4),
            dy_f_mm=round(win_info['dy_f'], 4),
            vias_in_submodel=sub_ctx['n_vias'],
            raster_pixel_mm=round(sub_ctx['pixel_mm'], 4),
            raster_shape=list(sub_ctx['raster_shape']),
        ),
        sources=sub_src_names,
        probes=sub_prb_names,
        source_pad_steady_rise_K=source_pad_steady_rise,
        source_pad_end_rise_K=source_pad_end_rise,
        probe_steady_rise_K={nm: float(v) for nm, v in zip(sub_prb_names, local_res['steady_probes'])},
        probe_end_rise_K={
            nm: float(v)
            for nm, v in zip(sub_prb_names, local_res['probes_t'][-1] if local_res['probes_t'] else local_res['steady_probes'])
        },
        aux_steady_rise_K=local_res['steady_aux'],
        aux_end_rise_K=local_res['aux_t'][-1] if local_res['aux_t'] else local_res['steady_aux'],
        global_aux_steady_rise_K=global_res['steady_aux'],
        global_aux_end_rise_K=global_res['aux_t'][-1] if global_res['aux_t'] else global_res['steady_aux'],
        max_steady_board_C=round(amb + max_steady_board_rise, 4),
        max_end_board_C=round(amb + max_end_board_rise, 4),
        max_steady_board_rise_K=round(max_steady_board_rise, 4),
        max_end_board_rise_K=round(max_end_board_rise, 4),
        energy=local_res['energy'],
        q_cut_history=local_res['cut_history'],
        global_transient=global_res.get('transient'),
        local_transient=local_res.get('transient'),
        local_eff_h=local_res['eff_h_steady'],
        global_picard=global_res['picard'],
        local_picard=local_res['picard'],
        max_linear_residual_W=local_res.get('max_linear_residual_W'),
        steady_residual_W=local_res['steady_residual_W'],
        steady_energy_balance_W=local_res['steady_energy_balance_W'],
        max_transient_balance_W=local_res['max_transient_balance_W'],
        q_cut_steady=q_cut_steady_cmp,
        q_cut_end=q_cut_end_cmp,
        q_cut_heat_end=(compare_q_cut(local_res['q_cut_heat_end'], recorder.segments[0]['q_cut'][-1], p_in_sub)
                        if 'q_cut_heat_end' in local_res else None),
        copper_seam_max_jump=round(copper_seam_jump, 4),
        outer_feedback=dict(
            enabled=do_outer,
            status=outer_status,
            iterations=len(outer_log),
            history=outer_log,
        ),
        perf=dict(
            mesh=local_res['mesh_stats'],
            face_worker_limit=sub_ctx['face_workers'],
            peak_python_mb=round(peak_local_bytes / (1024.0 * 1024.0), 3) if tracemalloc.is_tracing() else None,
            peak_os_mb=round(peak_os_bytes / (1024.0 * 1024.0), 3) if peak_os_bytes is not None else None,
            memory_scope='native_process_peak' if peak_os_bytes is not None else 'wasm_python_tracemalloc',
            boundary_history_kb=round(recorder.memory_bytes() / 1024.0, 2),
        ),
        notes=notes,
        # Keep raw arrays available for unit/regression comparison in Python
        _local_res=local_res,
        _global_res=global_res,
        _sub_ctx=sub_ctx,
        _global_ctx=g_ctx,
    )


def run_submodel_ui(d):
    """Browser UI entrypoint for Adaptive Thermal Submodeling.

    Packs BOTH global coarse fields and local fine interior fields back-to-back into
    engine.LAST_FIELD_BYTES as float32 and returns JSON fully compatible with the
    existing 2D/3D/Charts/KPI/Export workbench plus full Phase 2A engineering diagnostics.
    """
    if d.get('ecu') or (d.get('environment') or {}).get('mode') == 'ecu':
        submodel_cache.clear()
        raise ValueError('ECU 外壳需使用整板求解或智能四叉树，不能截断外壳热路')
    import engine as _eng
    import progress

    _eng.LAST_FIELD_BYTES = None
    sub_cfg = d.get('submodel') or {}
    if (d.get('electrical') or {}).get('enabled'):
        from electrical.coupling import run_electrical
        return run_electrical(d, fine=True)
    with progress.task_scope('submodel', '局部子模型 · 求解中'):
        if sub_cfg.get('smart_mesh') and d.get('hybrid_primary') is True:
            from adaptive.mixed_primary import dispatch
            return dispatch(d, lambda: _run_submodel_ui_pure(d, sub_cfg))
        return _run_submodel_ui_pure(d, sub_cfg)


def _run_submodel_ui_pure(d, sub_cfg):
    import engine as _eng
    margin_mm = float(sub_cfg.get('margin_mm', 15.0))
    fine_cell_mm = float(sub_cfg.get('fine_cell_mm', 0.5))
    bidirectional_power = bool(sub_cfg.get('bidirectional_power', True))
    raw_targets = sub_cfg.get('target_names') or None
    target_names = [str(x) for x in raw_targets if x] if isinstance(raw_targets, (list, tuple)) else None
    if target_names is not None and len(target_names) == 0:
        target_names = None

    if _NATIVE_64 and 'reuse_cache' not in sub_cfg:
        d = dict(d, submodel=dict(sub_cfg, reuse_cache=True))
    choice = None
    if (sub_cfg.get('smart_mesh') is True and sys.platform != 'emscripten'
            and np.dtype(np.intp).itemsize == 8):
        from adaptive.thermal_board import attempt
        _check_window_controls(sub_cfg, margin_mm)
        strategy = _resolve_window_strategy(sub_cfg)
        choice = dict(strategy=strategy, selected='window')

        def plan(ctx):
            _check_window_steps(d)
            margin = max(ctx['w'], ctx['h']) if strategy == 'full_board' else margin_mm
            return _plan(d, ctx, margin, fine_cell_mm, target_names)

        with copper.parallel_rasters():
            result = attempt(d, plan, choice, MAX_SUBMODEL_CELLS)
        if result is not None:
            return result
        if d.get('pause_after_mesh') is True:
            import progress
            message = choice['reason']+'。细窗流程不支持整板网格暂停检查。'
            choice.update(reason=message, pause_unavailable=True)
            progress.emit_now(message=message)
            progress.publish_mesh(dict(mesh='fallback', reason=message))
    raw = run_submodel(
        d,
        margin_mm=margin_mm,
        fine_cell_mm=fine_cell_mm,
        target_names=target_names,
        bidirectional_power=bidirectional_power,
    )
    others = raw.pop('_additional_windows', [])
    problem = raw['_global_ctx']['prob']
    main = _pack_window(d, raw)
    if d.get('pure_thermal_backend') == 'cudss_tree':
        main['pure_thermal_backend'] = dict(requested='cudss', mesh='quadtree', eligible=False,
                                           reason='local_window_owns_solver')
    if choice is not None:
        main['window_decision'] = choice
        if choice.get('pause_unavailable'):
            main['notes'].append(choice['reason'])

    def finish():
        if sub_cfg.get('smart_mesh') is True and sys.platform != 'emscripten':
            from adaptive.auto_hybrid import attach
            attach(d, main, problem)
        return main

    if not others:
        return finish()
    frames = [_eng.LAST_FIELD_BYTES] if _eng.LAST_FIELD_BYTES else []
    offset = len(frames[0]) // 4 if frames else 0
    main['submodel_windows'] = [raw]
    metas = [main['submodel_fields_meta']] if frames else []
    for other in others:
        part = _pack_window(d, other, include_global=False)
        main['submodel_windows'].append(other)
        if frames:
            meta = part['submodel_fields_meta']
            meta['offset_floats'] = offset
            frames.append(_eng.LAST_FIELD_BYTES)
            offset += len(frames[-1]) // 4
            metas.append(meta)
        for i in other['window']['in_source_indices']:
            main['power_W'][i] = part['power_W'][i]
            if 'pad_paths' in part['ports'][i]:
                main['ports'][i] = part['ports'][i]
        for key, series, names, selected in (
                ('steady', 'z', [p[0] for p in d['probes']], other['probes']),
                ('aux_steady', 'aux', main['aux_names'], other['aux_steady_rise_K'])):
            for i, name in enumerate(names):
                if name in selected:
                    j = part['aux_names'].index(name) if series == 'aux' else i
                    main[key][0][i] = part[key][0][j]
                    for dst, src in zip(main[series], part[series]):
                        dst[0][i] = src[0][j]
        main['nodes'] += part['nodes']
        main['balance'] = max(main['balance'], part['balance'])
        if part['transient_balance_W'] is not None:
            main['transient_balance_W'] = max(main['transient_balance_W'], part['transient_balance_W'])
        main['notes'].extend(x for x in part['notes'] if x not in main['notes'])
        log = main['nonlinear_log']
        if log:
            extra = part['nonlinear_log']
            for key in ('peak_C', 'iterations', 'max_dT_K', 'rel_dP_pct', 'balance_pct'):
                log[key] = max(log[key], extra[key])
            log['converged'] &= extra['converged']
            if extra['status'] != 'converged' and not is_fuse_status(log['status']):
                log['status'] = extra['status']
            log['final_powers_W'] = main['power_W']
            for i in other['window']['in_source_indices']:
                name = d['sources'][i][0]
                if name in extra.get('table_feedback', {}):
                    log.setdefault('table_feedback', {})[name] = extra['table_feedback'][name]
                    peaks = log.setdefault('table_peaks', {})
                    peaks.pop(name, None)
                    if name in extra.get('table_peaks', {}):
                        peaks[name] = extra['table_peaks'][name]
        if part.get('verdict') == 'undetermined' or (part.get('verdict') == 'exceeded' and main.get('verdict') == 'pass'):
            main['verdict'] = part['verdict']
            main['verdict_label'] = part['verdict_label']
    if frames:
        main['window_fields_meta'] = metas
        _eng.LAST_FIELD_BYTES = b''.join(frames)
    return finish()


def _pack_window(d, raw, include_global=True):
    import engine as _eng
    local_res = raw.pop('_local_res')
    global_res = raw.pop('_global_res')
    sub_ctx = raw.pop('_sub_ctx')
    g_ctx = raw.pop('_global_ctx')

    net_g = g_ctx['net']
    net_f = sub_ctx['net']
    b_g = net_g.problem.board
    L = b_g.layers
    ny_g, nx_g = net_g.ny, net_g.nx
    nl_g = net_g.nl
    size_g = nl_g * ny_g * nx_g

    nl_f, ny_f, nx_f = net_f.nl, net_f.ny, net_f.nx
    size_f = nl_f * ny_f * nx_f
    win_info = raw['window']
    i0, i1 = int(win_info['pad_b']), int(ny_f - win_info['pad_t'])
    j0, j1 = int(win_info['pad_l']), int(nx_f - win_info['pad_r'])
    ny_I, nx_I = i1 - i0, j1 - j0

    run_mode = d.get('runMode', 'pulse')
    amb = float(d['ambient'])

    def _g_field(vec):
        return np.asarray(vec[:size_g], dtype=np.float32).reshape(nl_g, ny_g, nx_g)[:L][None, ...]

    def _f_field(vec):
        if hasattr(net_f, 'mesh'):
            # Peaks use physical leaf temperatures. All seam samples are
            # unit leaves. Reconstruct slopes only for requested plot frames.
            return net_f.layer_values(vec)[:, net_f.owner[i0:i1, j0:j1]][None, ...].astype(np.float32)
        return np.asarray(vec[:size_f], dtype=np.float32).reshape(nl_f, ny_f, nx_f)[:L, i0:i1, j0:j1][None, ...]

    send_fields = d.get('fields') is not False and not d.get('checkOnly')
    flux_moments, moment_labels, moment_times_s = [], [], []
    default_moment_idx = 0
    snap_meta = local_res.get('snapshot_meta')
    if send_fields:
        g_moments = [_g_field(global_res['steady_full'])]
        f_moments = [_f_field(local_res['steady_full'])]
        flux_moments = [[_eng._compute_boundary_flux(net_g, global_res['steady_full'], b_g, amb, global_res['aux_map'])]]
        moment_labels = ['持续发热稳态']
        moment_times_s = [None]

        g_snaps = global_res.get('snap_frames') or []
        f_snaps = local_res.get('snap_frames') or []
        if run_mode != 'steady' and g_snaps and len(g_snaps) == len(f_snaps):
            key_marks = local_res.get('snap_key_marks') or {}
            from snapshot_times import frame_label
            heat_s = float(d.get('heat', 0.0))
            best_idx = 1
            best_peak = -1.0
            heat_end_idx = None
            for (tg, gv), (_, fv) in zip(g_snaps, f_snaps):
                idx = len(g_moments)
                g_arr = _g_field(gv)
                f_arr = _f_field(fv)
                g_moments.append(g_arr)
                f_moments.append(f_arr)
                flux_moments.append([_eng._compute_boundary_flux(net_g, gv, b_g, amb, global_res['aux_map'])])
                moment_labels.append(frame_label(tg, key_marks))
                moment_times_s.append(float(tg))
                cur_mx = max(float(np.max(g_arr)) if g_arr.size else 0.0, float(np.max(f_arr)) if f_arr.size else 0.0)
                if cur_mx > best_peak:
                    best_peak = cur_mx
                    best_idx = idx
                if run_mode == 'pulse' and tg == heat_s:
                    heat_end_idx = idx
            default_moment_idx = heat_end_idx if heat_end_idx is not None else best_idx
        elif run_mode != 'steady':
            if run_mode == 'pulse' and float(d.get('cool', 0.0)) > 0.0 and 'heat_end_full' in global_res and 'heat_end_full' in local_res:
                g_moments.append(_g_field(global_res['heat_end_full']))
                f_moments.append(_f_field(local_res['heat_end_full']))
                flux_moments.append([_eng._compute_boundary_flux(net_g, global_res['heat_end_full'], b_g, amb, global_res['aux_map'])])
                moment_labels.append('加热结束')
                moment_times_s.append(float(d.get('heat', 0.0)))
                g_moments.append(_g_field(global_res['end_full']))
                f_moments.append(_f_field(local_res['end_full']))
                flux_moments.append([_eng._compute_boundary_flux(net_g, global_res['end_full'], b_g, amb, global_res['aux_map'])])
                moment_labels.append('冷却结束')
                moment_times_s.append(float(d.get('heat', 0.0)) + float(d.get('cool', 0.0)))
                default_moment_idx = 1
            else:
                lbl = '加热结束' if run_mode == 'pulse' else '工况结束'
                g_moments.append(_g_field(global_res['end_full']))
                f_moments.append(_f_field(local_res['end_full']))
                flux_moments.append([_eng._compute_boundary_flux(net_g, global_res['end_full'], b_g, amb, global_res['aux_map'])])
                moment_labels.append(lbl)
                moment_times_s.append(float(local_res['t'][-1]) if local_res.get('t') else float(d.get('heat', 0.0)))
                default_moment_idx = 1

        g_stack = np.stack(g_moments, axis=0).astype(np.float32)  # (M, 1, L, ny_g, nx_g)
        f_stack = np.stack(f_moments, axis=0).astype(np.float32)  # (M, 1, L, ny_I, nx_I)
        g_flat = g_stack.ravel()
        f_flat = f_stack.ravel()
        _eng.LAST_FIELD_BYTES = g_flat.tobytes() + f_flat.tobytes() if include_global else f_flat.tobytes()

    # Merge probe & aux outputs: local fine inside submodel, global coarse outside
    all_probes = d.get('probes') or []
    sub_probe_idx = {p[0]: k for k, p in enumerate(sub_ctx['d'].get('probes') or [])}
    steady_probes_merged = []
    for k, prb in enumerate(all_probes):
        if prb[0] in sub_probe_idx:
            steady_probes_merged.append(float(local_res['steady_probes'][sub_probe_idx[prb[0]]]))
        else:
            steady_probes_merged.append(float(global_res['steady_probes'][k]))

    # Unified aux names: keep global order + any local-only names
    aux_names = list(global_res['steady_aux'].keys())
    for nm in local_res['steady_aux'].keys():
        if nm not in aux_names:
            aux_names.append(nm)

    aux_steady_merged = [
        float(local_res['steady_aux'].get(nm, global_res['steady_aux'].get(nm, 0.0)))
        for nm in aux_names
    ]

    t_list = local_res['t'] or global_res['t']
    z_merged = []
    aux_merged = []
    n_t = len(t_list)
    for ti in range(n_t):
        if local_res['t'] and ti < len(local_res['probes_t']) and ti < len(global_res['probes_t']):
            prow = []
            for k, prb in enumerate(all_probes):
                if prb[0] in sub_probe_idx:
                    prow.append(float(local_res['probes_t'][ti][sub_probe_idx[prb[0]]]))
                else:
                    prow.append(float(global_res['probes_t'][ti][k]))
            z_merged.append([prow])
            loc_a = local_res['aux_t'][ti]
            glb_a = global_res['aux_t'][ti]
            aux_merged.append([[float(loc_a.get(nm, glb_a.get(nm, 0.0))) for nm in aux_names]])
        else:
            z_merged.append([steady_probes_merged])
            aux_merged.append([aux_steady_merged])

    # Merge converged powers: local fine inside submodel, global coarse outside
    final_powers = [float(v) for v in global_res['steady_powers']]
    for loc_k, glob_k in enumerate(win_info['in_source_indices']):
        if loc_k < len(local_res['steady_powers_sub']):
            final_powers[glob_k] = float(local_res['steady_powers_sub'][loc_k])

    is_nl = has_nonlinear(d)
    nl_log = None
    if is_nl:
        outer = raw['outer_feedback']
        logs = (raw['global_picard'], raw['local_picard'])
        converged = all(log['converged'] for log in logs) and (
            not outer['enabled'] or outer['status'] == 'converged'
        )
        if not converged:
            raw['notes'].append('稳态 Picard 或外层功耗反馈未达容差，请检查分项日志。')
        peak = global_res['combined_peak']
        if run_mode != 'steady' and not outer['enabled']:
            converged = True  # Uncoupled transient steps check convergence separately.
        status = thermal_status(peak, d['nonlinear'])
        if is_fuse_status(outer['status']) and (run_mode == 'steady' or outer['enabled']):
            status = outer['status']
            raw['notes'].append(f'触发熔断保护（{status}），已停止外层迭代。')
        elif is_fuse_status(status):
            raw['notes'].append(f'全局或局部峰值 {peak:.2f} °C 触发极端高温熔断条件。')
        elif status == 'limit_exceeded':
            raw['notes'].append(f'全局或局部峰值 {peak:.2f} °C 超过设定温度限值（已按“超限”判定，未中断细化）。')
        budget = raw['energy']['steady']
        nl_log = dict(
            enabled=True,
            converged=converged,
            status=status or ('converged' if converged else 'not_converged'),
            peak_C=peak,
            iterations=max(log['iterations'] for log in logs),
            max_dT_K=max(log['max_dT_K'] for log in logs),
            rel_dP_pct=max(log['rel_dP_pct'] for log in logs),
            balance_pct=100 * abs(budget['error_W']) / max(abs(budget['input_W']), 1e-6),
            eff_h=global_res.get('eff_h_steady') or {},
            final_powers_W=[float(v) for v in final_powers],
        )
        lookups = {**global_res.get('table_feedback', {}), **local_res['picard'].get('table_feedback', {})}
        if lookups:
            nl_log['table_feedback'] = lookups
            if run_mode != 'steady':
                coarse = (global_res.get('transient') or {}).get('table_peaks', {})
                fine = (local_res.get('transient') or {}).get('table_peaks', {})
                local_names = local_res['picard'].get('table_feedback', {})
                nl_log['table_peaks'] = {**{k:v for k,v in coarse.items() if k not in local_names}, **fine}
            for block in (local_res['picard'], global_res.get('transient'), local_res.get('transient')):
                for warning in (block or {}).get('power_warnings', ()):
                    if warning not in raw['notes']:
                        raw['notes'].append(warning)

    t_lim = float((d.get('nonlinear') or {}).get('tLimitC', 175.0))
    has_tj = any(nm.startswith('Tj_') for nm in aux_names)
    peak_ref = global_res['combined_peak']
    if run_mode != 'steady':
        raw['transient_board_peak_C'] = global_res['combined_board_peak']
        raw['transient_board_peak_s'] = global_res['combined_board_time']
    if nl_log is not None and nl_log.get('peak_C') is not None:
        peak_ref = max(peak_ref, float(nl_log['peak_C']))
    verdict_conv = True if nl_log is None else bool(nl_log.get('converged'))
    verdict_fuse = bool(nl_log is not None and is_fuse_status(nl_log.get('status')))
    verdict_meta = evaluate_verdict(
        peak_ref,
        t_lim,
        converged=verdict_conv,
        stop_reason=raw.get('stop_reason', 'completed'),
        has_cauer_tj=has_tj,
        fuse=verdict_fuse,
    )

    ports = [dict(port) for port in global_res['solved_ports']]
    for local in local_res.get('path_ports', []):
        for port in ports:
            if port['role']=='source' and port['name']==local['name']:
                port['pad_paths'] = local['pad_paths']
    result = dict(
        w=g_ctx['w'],
        h=g_ctx['h'],
        nx=nx_g,
        ny=ny_g,
        layers=L,
        nodes=raw['mesh']['local_matrix_nodes'],
        ports=ports,
        runMode=run_mode,
        time_kind='steady' if run_mode == 'steady' else 'transient',
        t=t_list,
        z=z_merged,
        steady=[steady_probes_merged],
        aux=aux_merged,
        aux_steady=[aux_steady_merged],
        aux_names=aux_names,
        moment_labels=moment_labels,
        moment_times_s=moment_times_s,
        default_moment_idx=int(default_moment_idx),
        snapshot_meta=snap_meta,
        boundary_flux=flux_moments,
        balance=float(raw['steady_energy_balance_W']),
        transient_balance_W=float(raw['max_transient_balance_W']) if local_res['t'] else None,
        power_W=[float(v) for v in final_powers],
        nonlinearMode=bool(is_nl),
        nonlinear_log=nl_log,
        notes=raw['notes'],
        submodel=raw,
        window_strategy=raw.get('window_strategy'),
        refinement_status=raw.get('refinement_status'),
        perf=raw.get('perf'),
        **verdict_meta,
    )
    if not send_fields:
        return result
    result.update(
        fields_meta=dict(
            moments=int(g_stack.shape[0]),
            cases=1,
            layers=int(L),
            ny=int(ny_g),
            nx=int(nx_g),
            offset_floats=0,
            dtype='float32',
        ),
        submodel_fields_meta=dict(
            moments=int(f_stack.shape[0]),
            cases=1,
            layers=int(L),
            ny=int(ny_I),
            nx=int(nx_I),
            offset_floats=int(g_flat.size),
            x0_mm=float(win_info['x_I_min']),
            y0_mm=float(win_info['y_I_min']),
            w_mm=float(win_info['x_I_max'] - win_info['x_I_min']),
            h_mm=float(win_info['y_I_max'] - win_info['y_I_min']),
            dx_mm=round(float(win_info['dx_f']), 4),
            dy_mm=round(float(win_info['dy_f']), 4),
            dtype='float32',
        ),
    )
    return result
