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
import math
import os
import time as _time
import tracemalloc
import numpy as np
import scipy.sparse as sp

from engine import board as build_global_board, _build_base_state, _parse_multistage_events, _build_periodic_schedule
from intake import combined_drills
from port_area import contact
from thermal_ports import extend, Bordered, positive
from pcbthermal import fvm, gerber, copper
from pcbthermal.geometry import (
    part_weights,
    exact_coverage,
    coverage_fraction,
    points_in_polygon,
    edge_length_on_board,
    signed_distance_to_outline,
)
from pcbthermal.model import Problem, Dielectric, ImportedCopper
from physics_nonlinear import (
    apply_nonlinear_state,
    build_tim_occlusion_masks,
    eval_component_powers,
    has_nonlinear,
    copper_k_at_temp,
    h_natural_horizontal,
    h_natural_vertical,
    h_radiation,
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
    dst_board.dielectrics = [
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
):
    """Plan a coarse-face-aligned submodel window with integer refinement ratios.

    The interior I domain is snapped exactly onto global coarse cell faces:
      [c_left * dx_g, c_right * dx_g] x [r_bot * dy_g, r_top * dy_g]
    On every artificial cut side, exactly 1 fine boundary cell strip B is added outside
    that plane so the I-B face lies strictly on the coarse grid line.
    """
    dx_g = board_w_mm / float(nx_g)
    dy_g = board_h_mm / float(ny_g)
    bx0, by0, bx1, by1 = _extract_source_bbox(sources, target_names)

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
    for _ in range(len(sources) + 2):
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
        for s in sources:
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
            overlaps_b = not (
                s1x <= sx_b0 + 1e-7
                or s0x >= sx_b1 - 1e-7
                or s1y <= sy_b0 + 1e-7
                or s0y >= sy_b1 - 1e-7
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
            f"检测到相邻热源（{', '.join(auto_absorbed)}）跨截断边，已自动微调子模型边界将其完整纳入内部区 I。"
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


def _sample_master_cover_and_real_edge(master_board, sub_x0_m, sub_y0_m, nx_f, ny_f, dx_f_m, dy_f_m, cut_edges, samples=8):
    """Compute exact per-cell board cover and real-PCB edge length on the fine sub-grid.

    Directly queries master_board.outline (handles concave notches/L-shapes cleanly without
    Sutherland-Hodgman artifacts) and guarantees zero real-edge length on artificial cut faces.
    """
    outline = np.asarray(master_board.outline, dtype=float)
    # 1. Exact cell cover via samples x samples sub-grid inside each fine cell
    s_off = (np.arange(samples) + 0.5) / float(samples)
    xs = sub_x0_m + (np.arange(nx_f)[:, None] + s_off[None, :]).ravel() * dx_f_m
    ys = sub_y0_m + (np.arange(ny_f)[:, None] + s_off[None, :]).ravel() * dy_f_m
    gx, gy = np.meshgrid(xs, ys)
    inside = points_in_polygon(gx, gy, outline)
    cover_f = inside.reshape(ny_f, samples, nx_f, samples).mean(axis=(1, 3))
    active_f = cover_f > 0.0

    # 2. Real PCB edge length per fine cell from master outline segments (strictly real border only!)
    # Shift outline to sub-local coordinates and evaluate edge_length_on_board
    shifted_outline = outline - np.array([sub_x0_m, sub_y0_m], dtype=float)
    real_edge_len = edge_length_on_board(shifted_outline, nx_f, ny_f, dx_f_m, dy_f_m, active_f)
    # Zero out artificial cut-boundary cells (outside master segments must never clamp spurious h_side onto cut faces!)
    if cut_edges['left']:
        real_edge_len[:, 0] = 0.0
    if cut_edges['right']:
        real_edge_len[:, -1] = 0.0
    if cut_edges['bottom']:
        real_edge_len[0, :] = 0.0
    if cut_edges['top']:
        real_edge_len[-1, :] = 0.0
    # Compute signed distance to real master outline for cut-edge film resistance
    cx = (np.arange(nx_f) + 0.5) * dx_f_m
    cy = (np.arange(ny_f) + 0.5) * dy_f_m
    GX, GY = np.meshgrid(cx, cy)
    dist_real = np.maximum(
        signed_distance_to_outline(shifted_outline, GX.ravel(), GY.ravel()).reshape(ny_f, nx_f),
        0.0,
    )
    return cover_f, active_f, real_edge_len, dist_real


def _build_submodel_gerber_copper(gerber_layers, edge_outline, board_box_mm, win_info, fine_cell_mm, notes):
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
    while rows * cols > MAX_SUBMODEL_RASTER_PIXELS:
        pix_mm *= 1.25
        rows, cols = gerber.pixel_counts(win, pix_mm)
    if rows * cols > MAX_SUBMODEL_RASTER_PIXELS:
        raise ValueError("子域 Gerber 栅格像素数超出内存安全上限")

    inside = None
    if edge_outline is not None and abs(edge_outline.area_mm2 - (board_box_mm[2] - bx0) * (board_box_mm[3] - by0)) > 1e-3:
        inside = copper._inside_mask(edge_outline.polygons, win, pix_mm, rows, cols)

    packed = []
    for lay in gerber_layers:
        cov = gerber.rasterize(lay, win, pix_mm, supersample)
        if inside is not None:
            cov[~inside] = 0
        packed.append(copper.pack_coverage(cov))
        del cov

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


def _build_submodel_network(
    d,
    master_prob,
    win_info,
    gerber_layers=None,
    edge_outline=None,
    board_box_mm=None,
    notes=None,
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

    # Copper geometry: raw Gerber re-rasterization OR shifted drawn zones / full copper
    sub_pix_mm = 0.0
    sub_raster_shape = (0, 0)
    if gerber_layers:
        imp_cu, sub_pix_mm, sub_raster_shape = _build_submodel_gerber_copper(
            gerber_layers, edge_outline, board_box_mm, win_info, min(dx_f, dy_f), notes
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

    # Via filtering using (radius + guard) intersection (Rule #5: never slice vias by center only!)
    guard_mm = 0.5 * max(dx_f, dy_f)
    n_vias_sub = 0
    for v in master_prob.vias:
        vx = v.x * 1000.0
        vy = v.y * 1000.0
        vd = v.diameter * 1000.0
        r = 0.5 * vd
        if (sub_x0 - r - guard_mm <= vx <= sub_x1 + r + guard_mm) and (
            sub_y0 - r - guard_mm <= vy <= sub_y1 + r + guard_mm
        ):
            lx = min(max(vx - sub_x0, 1e-4), sub_w - 1e-4)
            ly = min(max(vy - sub_y0, 1e-4), sub_h - 1e-4)
            sub_p.add_via(lx, ly, diameter=vd)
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

    # Build local Network on exact (nx_f, ny_f)
    net_f = fvm.Network(sub_p, nx_f, ny_f)

    # Non-rectangular / concave / hole board outline handling via exact master-board geometry (Rule #5)
    is_real_edge_cell = np.zeros((ny_f, nx_f), dtype=bool)
    if mb.has_outline():
        cover_f, active_f, real_edge_len, dist_real = _sample_master_cover_and_real_edge(
            mb, sub_x0 * 1e-3, sub_y0 * 1e-3, nx_f, ny_f, dx_f * 1e-3, dy_f * 1e-3, win_info['cut_edges']
        )
        # Re-scale per-cell arrays cleanly with exact master cover & real-edge h_side only
        old_cover = np.where(net_f.cover > 0, net_f.cover, 1.0)
        ratio_c = np.where(active_f, cover_f / old_cover, 0.0)
        net_f.cover = cover_f
        net_f.active = active_f
        net_f.S = net_f.S * ratio_c[None]
        net_f.C = net_f.C * ratio_c[None]
        net_f.gz = net_f.gz * ratio_c[None]
        net_f.g_top = net_f.g_top * ratio_c[None]
        net_f.g_bottom = net_f.g_bottom * ratio_c[None]
        net_f.g_heatsink = net_f.g_heatsink * ratio_c[None]
        # Replace g_side strictly with real PCB outline edge lengths (ZERO on artificial cut edges!)
        net_f.g_side[:] = 0.0
        slab = sub_p.board.slab_thicknesses()
        if mb.h_side > 0:
            sp_phys = net_f._physical_sheet()
            H_side = mb.h_side * slab[:, None, None]
            with np.errstate(divide='ignore', invalid='ignore'):
                fac = np.where(sp_phys[:L] > 0, 1.0 + H_side * dist_real[None] / sp_phys[:L], 1.0)
            fac = np.maximum(fac, 0.25)
            net_f.g_side[:L] = np.where(real_edge_len[None] > 0, H_side * real_edge_len[None] / fac, 0.0)
        is_real_edge_cell = (real_edge_len > 1e-9) & active_f
        net_f.g_pin = np.zeros_like(net_f.g_amb)
        net_f.g_pin[:, ~active_f] = 1.0
        if net_f.drop is not None:
            net_f.g_pin[L:] = np.maximum(net_f.g_pin[L:], (net_f.drop[L:] | ~active_f[None]).astype(float))
        net_f.g_amb = net_f.g_top + net_f.g_bottom + net_f.g_heatsink + net_f.g_side + net_f.g_block + net_f.g_pin
        net_f._lateral = None
        net_f.K = net_f._assemble()
    else:
        ce = win_info['cut_edges']
        if not ce['left']:
            is_real_edge_cell[:, 0] = True
        if not ce['right']:
            is_real_edge_cell[:, -1] = True
        if not ce['bottom']:
            is_real_edge_cell[0, :] = True
        if not ce['top']:
            is_real_edge_cell[-1, :] = True

    # Build unit Q_board and probe weight matrix W_board for local fine grid
    Q_unit_sub = net_f.Qw_matrix.toarray()
    if mb.has_outline():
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

    W_sub_board = sp.lil_matrix((len(sub_probes), net_f.K.shape[0]))
    for i, row in enumerate(sub_probes):
        _, l, lx, ly, a, c = row
        poly = np.array([[lx - a / 2, ly - c / 2], [lx + a / 2, ly - c / 2], [lx + a / 2, ly + c / 2], [lx - a / 2, ly + c / 2]]) * 1e-3
        mat = exact_coverage(poly, nx_f, ny_f, dx_f * 1e-3, dy_f * 1e-3) * net_f.cover * net_f.active
        if mat.sum() > 0:
            j0 = (int(l) - 1) * nx_f * ny_f
            W_sub_board[i, j0 : j0 + nx_f * ny_f] = mat.ravel() / mat.sum()
    W_sub_board = W_sub_board.tocsr()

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
    sub_d['probes'] = sub_probes
    sub_d['pads'] = sub_static_pads
    sub_d['heatsinkBlocks'] = sub_dyn_blocks
    sub_d['packages'] = sub_packages
    sub_d['files'] = []  # Already built on net_f

    return dict(
        prob=sub_p,
        net=net_f,
        d=sub_d,
        Q_unit_board=Q_unit_sub,
        W_board=W_sub_board,
        is_real_edge_cell=is_real_edge_cell,
        cross_hs_names=cross_hs_names,
        env_mode=env_mode,
        n_vias=n_vias_sub,
        pixel_mm=sub_pix_mm,
        raster_shape=sub_raster_shape,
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
        total_W=float(sum(sides.values())),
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
        total_W=float(sum(sides.values())),
        sides=sides,
        by_node_layer=dict(copper_layers_W=cu_layers_W, laminate_layers_W=lam_layers_W),
        by_medium=dict(copper_W=cu_sheet_W, dielectric_W=diel_sheet_W),
    )


def compare_q_cut(q_local, q_global, power_in_sub_W):
    """Compare local vs global Q_cut across total net flux, 4 individual sides, and copper/dielectric."""
    ref_scale = max(abs(q_global['total_W']), 0.05 * max(power_in_sub_W, 1e-6), 1e-6)
    net_diff = q_local['total_W'] - q_global['total_W']
    sides_diff = {s: q_local['sides'][s] - q_global['sides'][s] for s in ('left', 'right', 'bottom', 'top')}
    max_side_abs = max(abs(v) for v in sides_diff.values())
    sum_abs_sides = sum(abs(v) for v in sides_diff.values())
    med_diff = {
        k: q_local['by_medium'][k] - q_global['by_medium'][k]
        for k in ('copper_W', 'dielectric_W')
    }
    return dict(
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
    # field_g_3d has shape (nl_g, ny_g, nx_g)
    val_g = (
        field_g_3d[:, r0, c0] * w00[None, :]
        + field_g_3d[:, r0, c1] * w10[None, :]
        + field_g_3d[:, r1, c0] * w01[None, :]
        + field_g_3d[:, r1, c1] * w11[None, :]
    )
    # Map global layers -> local layers (copper 1:1; laminate layers interpolated between bracketing copper layers)
    nl_f = layer_map_info['nl_f']
    L = layer_map_info['L']
    out = np.zeros((nl_f, len(r0)), dtype=float)
    out[:L] = val_g[:L]
    for l_idx in range(L, nl_f):
        g_top, g_bot, frac = layer_map_info['lam_interp'][l_idx]
        out[l_idx] = (1.0 - frac) * val_g[g_top] + frac * val_g[g_bot]
    return out


def _build_layer_map_info(net_f):
    """Build vertical interpolation weights for any local interior laminate layers."""
    L = net_f.problem.board.layers
    nl_f = net_f.nl
    lam_interp = {}
    if nl_f > L and net_f.ladder is not None:
        # Map each laminate layer index to its bracketing copper layers (g, g+1) and vertical fraction
        gap_layers = {}
        for g_idx, layer_list in enumerate(getattr(net_f.ladder, 'gap_layers', []) or []):
            m = len(layer_list)
            for k, l_idx in enumerate(layer_list):
                gap_layers[l_idx] = (g_idx, min(g_idx + 1, L - 1), float(k + 1) / float(m + 1))
        for l_idx in range(L, nl_f):
            lam_interp[l_idx] = gap_layers.get(l_idx, (0, L - 1, 0.5))
    else:
        for l_idx in range(L, nl_f):
            lam_interp[l_idx] = (0, L - 1, 0.5)
    return dict(L=L, nl_f=nl_f, lam_interp=lam_interp)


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
        self.layer_map = _build_layer_map_info(net_f)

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

    def start_segment(self, t0, theta_global_full, q_cut_g, eff_h_global):
        if self.theta_init_fine is None:
            self.theta_init_fine = self.extract_init_fine(theta_global_full)
        seg = dict(
            times=[float(t0)],
            theta_B=[self.extract_theta_B_vector(theta_global_full)],
            q_cut=[q_cut_g],
            eff_h=[eff_h_global],
        )
        self.segments.append(seg)

    def append_step(self, t_val, theta_global_full, q_cut_g, eff_h_global):
        seg = self.segments[-1]
        seg['times'].append(float(t_val))
        seg['theta_B'].append(self.extract_theta_B_vector(theta_global_full))
        seg['q_cut'].append(q_cut_g)
        seg['eff_h'].append(eff_h_global)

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

    def sample_eff_h(self, seg_idx, t_val):
        seg = self.segments[seg_idx]
        ts = seg['times']
        idx = int(np.clip(np.searchsorted(ts, t_val, side='left'), 0, len(ts) - 1))
        return seg['eff_h'][idx]

    def memory_bytes(self):
        total = 0
        if self.theta_init_fine is not None:
            total += self.theta_init_fine.nbytes
        for seg in self.segments:
            for arr in seg['theta_B']:
                total += arr.nbytes
        return total


def _apply_submodel_nonlinear_consistent(net_f, base_state_f, T_layers_f_C, sub_d, master_board, eff_h_global=None, shell_in_C=None):
    """Apply nonlinear state to the local fine network reusing physics_nonlinear.py identically.

    Crucially:
    1. Copper k_Cu(T) calls physics_nonlinear.copper_k_at_temp directly on local fine T_layers_f_C.
    2. Natural convection and Stefan-Boltzmann radiation reuse physics_nonlinear.h_natural_*
       and physics_nonlinear.h_radiation with WHOLE-BOARD characteristic length (area_m2, perim_m)
       and matching linearization so global and local convection/radiation formulas are 100% identical!
    """
    b_f = net_f.problem.board
    L = b_f.layers
    ny_f, nx_f = net_f.ny, net_f.nx
    nl_cfg = sub_d.get('nonlinear') or {}
    amb = float(sub_d['ambient'])
    env_mode = (sub_d.get('environment') or {}).get('mode', 'bare')

    # 1. Copper k_Cu(T) — exact same formula as physics_nonlinear.apply_nonlinear_state
    cu_cfg = nl_cfg.get('copperK') or {}
    if cu_cfg.get('enabled'):
        k_ref = float(cu_cfg.get('kRef', 398.0))
        a_k = float(cu_cfg.get('aK', -0.13))
        t_ref = float(cu_cfg.get('tRef', 25.0))
        level = int(cu_cfg.get('level', 1))
        if level == 2:
            k_grid = copper_k_at_temp(T_layers_f_C, k_ref, a_k, t_ref)
        else:
            layer_means = np.array([
                float(T_layers_f_C[k][net_f.active].mean()) if net_f.active.any() else amb
                for k in range(L)
            ])
            k_grid = copper_k_at_temp(layer_means, k_ref, a_k, t_ref)[:, None, None] * np.ones((1, ny_f, nx_f))
        f = net_f.fill[:L]
        tc = base_state_f['tc']
        diel_t = base_state_f['diel_t']
        k_lam = base_state_f['k_lam']
        net_f.S[:L] = (f * k_grid * tc + k_lam[:, None, None] * diel_t) * net_f.cover[None]
        if base_state_f['face_context'] is not None:
            k0 = float(base_state_f['k_cu_base'])
            ratio = np.array([float(k_grid[k][net_f.active].mean()) / k0 if net_f.active.any() else 1.0 for k in range(L)])
            _, cu_sheet_old, bare_sheet = base_state_f['face_context']
            cu_only = cu_sheet_old - bare_sheet
            net_f._face_context = (net_f.S[:L].copy(), bare_sheet + cu_only * ratio, bare_sheet)
        net_f._lateral = None
    else:
        net_f.S[:L] = base_state_f['S_base']
        net_f._face_context = base_state_f['face_context']
        net_f._lateral = None

    # 2. Convection & radiation — strictly reuse physics_nonlinear.py linearization with whole-board L_char
    conv_mode = nl_cfg.get('convectionInputMode', 'combined')
    auto_nat = bool(nl_cfg.get('autoNaturalConv', False))
    rad_cfg = nl_cfg.get('radiation') or {}
    rad_on = bool(rad_cfg.get('enabled', False)) and (conv_mode == 'conv_only')
    emissivity = float(rad_cfg.get('emissivity', 0.9))
    orient = nl_cfg.get('orientation', 'horizontal')
    deduct_tim = bool(nl_cfg.get('deductTimOcclusion', True))

    if eff_h_global is not None and (auto_nat or rad_on):
        # Use whole-board global mean film coefficients from physics_nonlinear.apply_nonlinear_state
        # so sub-window boundary faces never suffer artificial L_char shrinkage bias!
        h_top_conv = float(eff_h_global['h_top_eff']) - float(eff_h_global.get('h_rad_top', 0.0))
        h_bot_conv = float(eff_h_global['h_bot_eff']) - float(eff_h_global.get('h_rad_bot', 0.0))
        h_rad_top = float(eff_h_global.get('h_rad_top', 0.0))
        h_rad_bot = float(eff_h_global.get('h_rad_bot', 0.0))
        h_side_tot = float(eff_h_global['h_side_eff'])
    else:
        T_top_mean = float(T_layers_f_C[0][net_f.active].mean()) if net_f.active.any() else amb
        T_bot_mean = float(T_layers_f_C[L - 1][net_f.active].mean()) if net_f.active.any() else amb
        T_side_mean = 0.5 * (T_top_mean + T_bot_mean)
        T_rad_ref = float(shell_in_C) if (env_mode != 'bare' and shell_in_C is not None) else amb
        area_m2 = master_board.width * master_board.height
        perim_m = 2.0 * (master_board.width + master_board.height)
        if auto_nat:
            if orient == 'vertical':
                h_top_conv = h_natural_vertical(T_top_mean, amb, master_board.height)
                h_bot_conv = h_natural_vertical(T_bot_mean, amb, master_board.height)
            else:
                h_top_conv = h_natural_horizontal(T_top_mean, amb, area_m2, perim_m, face='top')
                h_bot_conv = h_natural_horizontal(T_bot_mean, amb, area_m2, perim_m, face='bottom')
            h_side_conv = h_natural_vertical(T_side_mean, amb, max(master_board.total_thickness(), 0.005))
        else:
            h_top_conv = float(b_f.h_top)
            h_bot_conv = float(b_f.h_bottom)
            h_side_conv = float(b_f.h_side)
        h_rad_top = h_radiation(T_top_mean, T_rad_ref, emissivity) if rad_on else 0.0
        h_rad_bot = h_radiation(T_bot_mean, T_rad_ref, emissivity) if rad_on else 0.0
        h_rad_side = h_radiation(T_side_mean, T_rad_ref, emissivity) if rad_on else 0.0
        h_side_tot = h_side_conv + h_rad_side

    cell_area = net_f.cover * (net_f.dx * net_f.dy) * net_f.active
    top_open = (1.0 - base_state_f['top_occ']) if deduct_tim else np.ones((ny_f, nx_f))
    bot_open = (1.0 - base_state_f['bot_occ']) if deduct_tim else np.ones((ny_f, nx_f))

    net_f.g_top[:] = 0.0
    net_f.g_bottom[:] = 0.0
    g_rad_shell = np.zeros_like(net_f.g_top)
    if env_mode == 'bare':
        net_f.g_top[0] = (h_top_conv + h_rad_top) * cell_area * top_open
        net_f.g_bottom[L - 1] = (h_bot_conv + h_rad_bot) * cell_area * bot_open
    else:
        net_f.g_top[0] = h_top_conv * cell_area * top_open
        net_f.g_bottom[L - 1] = h_bot_conv * cell_area * bot_open
        if rad_on:
            g_rad_shell[0] = h_rad_top * cell_area * top_open
            g_rad_shell[L - 1] = h_rad_bot * cell_area * bot_open

    h_side_base = float(base_state_f['h_side_base'])
    if h_side_base > 1e-12:
        net_f.g_side = base_state_f['g_side_base'] * (h_side_tot / h_side_base)

    net_f.g_rad_shell = g_rad_shell
    net_f.g_amb = net_f.g_top + net_f.g_bottom + net_f.g_heatsink + net_f.g_side + net_f.g_block + g_rad_shell + net_f.g_pin
    net_f.K = net_f._assemble()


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


def _prepare_global_network(d):
    """Build global coarse problem, Network, Q_unit_board, W_board, and parsed Gerber objects."""
    meta = {}
    gerber_layers = None
    edge_outline = None
    board_box_mm = None
    if d.get('files'):
        gerber_layers = [gerber.parse_layer(a['text'], a['name']) for a in d['files']]
        edge_outline = gerber.read_outline(d['edge']['text']) if d.get('edge') else None
    p_g, notes = build_global_board(d, meta)
    if d.get('files'):
        boxes = [lay.bbox() for lay in gerber_layers if lay.bbox() is not None]
        if edge_outline is not None:
            board_box_mm = edge_outline.bbox
        else:
            board_box_mm = (
                min(b[0] for b in boxes),
                min(b[1] for b in boxes),
                max(b[2] for b in boxes),
                max(b[3] for b in boxes),
            )
    b = p_g.board
    w, h = b.width * 1000.0, b.height * 1000.0
    cell = float(d['cell'])
    _, L, nx_g, ny_g = fvm.unknowns(p_g, cell)

    # Add heaters and static pads
    for name, layer, x, y, a, c, pw in d['sources']:
        p_g.add_heater(int(layer), 1.0, rect=(x - a / 2, y - c / 2, x + a / 2, y + c / 2), name=name)
    static_pads = list(d.get('pads', []))
    for blk in d.get('heatsinkBlocks', []):
        if not blk.get('dynamic') and blk.get('pads'):
            static_pads.extend(blk['pads'])
    for l, x, y, a, c, extra in static_pads:
        p_g.add_heatsink(int(l), float(extra), rect=(x - a / 2, y - c / 2, x + a / 2, y + c / 2))

    net_g = fvm.Network(p_g, nx_g, ny_g)
    dx_g, dy_g = w / nx_g, h / ny_g

    Q_unit_g = net_g.Qw_matrix.toarray()
    copper_only = bool(d.get('copperOnly', False))
    if copper_only and d.get('files') and net_g.copper is not None:
        for i, row in enumerate(d['sources']):
            _, l, x, y, a, c, _ = row
            key = int(l) - 1
            if key in net_g.copper.layers:
                rmask = net_g.copper.raster(key)
                ov = contact(rmask, net_g.copper.pix * 1000.0, w, h, nx_g, ny_g, x, y, a, c) * net_g.active * (net_g.fill[key] > 0)
                if ov.sum() > 0 and (ov.sum() / max(a * c, 1e-9)) > 0.01:
                    Q_unit_g[:, i] = 0.0
                    j0 = key * nx_g * ny_g
                    Q_unit_g[j0 : j0 + nx_g * ny_g, i] = ov.ravel() / ov.sum()

    W_board_g = sp.lil_matrix((len(d.get('probes') or []), net_g.K.shape[0]))
    for i, row in enumerate(d.get('probes') or []):
        _, l, x, y, a, c = row
        poly = np.array([[x - a / 2, y - c / 2], [x + a / 2, y - c / 2], [x + a / 2, y + c / 2], [x - a / 2, y + c / 2]]) * 1e-3
        if b.outline is None:
            mat = exact_coverage(poly, nx_g, ny_g, dx_g * 1e-3, dy_g * 1e-3) * net_g.active
        else:
            mat = part_weights(poly, b.outline, nx_g, ny_g, dx_g * 1e-3, dy_g * 1e-3, cover=net_g.cover) * net_g.active
        if mat.sum() > 0:
            j0 = (int(l) - 1) * nx_g * ny_g
            W_board_g[i, j0 : j0 + nx_g * ny_g] = mat.ravel() / mat.sum()
    W_board_g = W_board_g.tocsr()

    return dict(
        prob=p_g,
        net=net_g,
        Q_unit_board=Q_unit_g,
        W_board=W_board_g,
        gerber_layers=gerber_layers,
        edge_outline=edge_outline,
        board_box_mm=board_box_mm,
        notes=notes,
        w=w,
        h=h,
        nx=nx_g,
        ny=ny_g,
    )


def _build_segment_schedule(d, notes):
    """Return list of (duration_s, power_scale_vec_or_pvec, is_pulse_cool) for the active runMode."""
    run_mode = d.get('runMode', 'pulse')
    base_p = np.array([float(s[6]) for s in d['sources']], dtype=float)
    if run_mode == 'steady':
        return []
    if run_mode == 'pulse':
        segs = []
        heat = float(d.get('heat', 2.0))
        cool = float(d.get('cool', 0.0))
        if heat > 0:
            segs.append(dict(duration=heat, pvec=base_p.copy(), scale=np.ones_like(base_p), is_first=True, label='heat'))
        if cool > 0:
            segs.append(dict(duration=cool, pvec=np.zeros_like(base_p), scale=np.zeros_like(base_p), is_first=True, label='cool'))
        return segs
    if run_mode == 'multistage':
        sched = _parse_multistage_events(d)
    else:
        sched, _ = _build_periodic_schedule(d, notes)
    safe_base = np.maximum(base_p, 1e-9)
    segs = []
    for i in range(len(sched) - 1):
        t0, pvec = sched[i]
        t1, _ = sched[i + 1]
        segs.append(dict(duration=float(t1 - t0), pvec=pvec.copy(), scale=pvec / safe_base, is_first=(i == 0), label=f'seg{i}'))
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


def _run_global_coarse_pass(
    d,
    g_ctx,
    win_info,
    recorder,
    base_state_g,
    forced_steady_powers=None,
    forced_seg_waveforms=None,
    theta_init_global=None,
):
    """Run global coarse steady + transient pass while streaming ONLY slim boundary strips into recorder."""
    net_g = g_ctx['net']
    b = net_g.problem.board
    size_g = net_g.K.shape[0]
    amb = float(d['ambient'])
    nl_cfg = d.get('nonlinear') or {}
    is_nl = has_nonlinear(d)
    run_mode = d.get('runMode', 'pulse')

    if nl_cfg.get('enabled') or nl_cfg.get('deductTimOcclusion'):
        T0_layers = np.full((b.layers, net_g.ny, net_g.nx), amb, dtype=float)
        apply_nonlinear_state(net_g, base_state_g, T0_layers, d)

    def build_sys(pvec):
        info_tmp = dict(w=g_ctx['w'], h=g_ctx['h'], notes=[])
        K_sys, C_sys, Q_sys, amb_g, aux_idx, bdr = extend(net_g, d, g_ctx['Q_unit_board'].copy(), info_tmp)
        Q_col = Q_sys @ pvec.reshape(-1, 1)
        W_sys = sp.hstack([g_ctx['W_board'], sp.csr_matrix((g_ctx['W_board'].shape[0], len(C_sys) - size_g))], format='csr')
        aux_map = {nm: idx for nm, idx in zip(info_tmp['aux_names'], aux_idx)}
        return K_sys, C_sys, Q_col, amb_g, aux_idx, bdr, W_sys, Q_sys, aux_map

    def factor(A, bdr):
        return Bordered(A, bdr) if bdr else fvm.lu_factor(A)

    base_p = np.array([float(s[6]) for s in d['sources']], dtype=float)
    init_p = forced_steady_powers.copy() if forced_steady_powers is not None else base_p.copy()
    K, C, Q, ambient_g, aux, border, W, Q_ext_unit, aux_map = build_sys(init_p)

    # 1. Steady solve
    eff_h_steady = dict(h_top_eff=float(b.h_top), h_bot_eff=float(b.h_bottom), h_side_eff=float(b.h_side), h_rad_top=0.0, h_rad_bot=0.0)
    if is_nl:
        tol_T = float(nl_cfg.get('tolT', 0.02))
        tol_P = float(nl_cfg.get('tolP', 0.001))
        max_iter = int(nl_cfg.get('maxIter', 50))
        relax = float(nl_cfg.get('relax', 0.5))
        p_models = nl_cfg.get('powerModels') or {}
        theta = np.zeros((len(C), 1), dtype=float)
        prev_p = init_p.copy()
        for it in range(1, max_iter + 1):
            T_vec_C = theta[:, 0] + amb
            T_layers_C = T_vec_C[:size_g].reshape(net_g.nl, net_g.ny, net_g.nx)[:b.layers]
            shell_in_C = float(T_vec_C[aux_map['Shell_in']]) if 'Shell_in' in aux_map else None
            eff_h_steady = apply_nonlinear_state(net_g, base_state_g, T_layers_C, d, shell_in_C=shell_in_C)
            powers, _, _ = eval_component_powers(d['sources'], p_models, T_vec_C, g_ctx['Q_unit_board'], aux_map, amb)
            # Enforce forced powers from local submodel for in-submodel sources (Rule #2!)
            if forced_steady_powers is not None:
                for idx in win_info['in_source_indices']:
                    powers[idx] = forced_steady_powers[idx]
            K, C, Q, ambient_g, aux, border, W, Q_ext_unit, aux_map = build_sys(powers)
            theta_new = factor(K, border).solve(Q)
            dT = float(np.max(np.abs(theta_new - theta)))
            dP = float(np.max(np.abs(powers - prev_p)) / max(float(np.max(np.abs(powers))), 1e-6))
            theta = relax * theta_new + (1.0 - relax) * theta
            prev_p = powers
            if dT <= tol_T and dP <= tol_P:
                break
        steady = theta
        steady_powers = prev_p
    else:
        steady = factor(K, border).solve(Q)
        steady_powers = init_p

    gx_g, gy_g = net_g._lateral_links()
    cu_shares_g = _copper_sheet_shares(net_g)
    q_cut_steady_g = compute_q_cut_global(net_g, steady[:size_g, 0], win_info, gx_g, gy_g, cu_shares_g)
    theta_B_steady = recorder.extract_theta_B_vector(steady[:, 0])

    out = dict(
        steady_full=steady[:, 0],
        steady_probes=(W @ steady)[:, 0].tolist(),
        steady_aux={nm: float(steady[idx, 0]) for nm, idx in aux_map.items()},
        steady_powers=steady_powers,
        theta_B_steady=theta_B_steady,
        q_cut_steady=q_cut_steady_g,
        eff_h_steady=eff_h_steady,
        aux_map=aux_map,
        t=[],
        probes_t=[],
        aux_t=[],
        end_full=steady[:, 0],
    )

    if run_mode == 'steady':
        return out

    # 2. Transient solve with slim boundary strip streaming
    steps = int(d.get('steps', 12))
    segs = _build_segment_schedule(d, [])
    total_steps = sum(len(_stage_dts_for_segment(sg['duration'], steps, sg['is_first'], run_mode)) * steps for sg in segs)
    if total_steps > MAX_SUBMODEL_TIMESTEPS:
        raise ValueError(f"瞬态总时间步数 {total_steps} 超过 WASM 上限 {MAX_SUBMODEL_TIMESTEPS}，请减小每段步数")

    x = np.zeros((len(C), 1), dtype=float)
    if theta_init_global is not None:
        arr0 = np.asarray(theta_init_global, dtype=float).ravel()
        n_copy = min(len(arr0), len(C))
        x[:n_copy, 0] = arr0[:n_copy]
    t_now = 0.0
    t_hist = [0.0]
    p_hist = [(W @ x)[:, 0].tolist()]
    a_hist = [{nm: float(x[idx, 0]) for nm, idx in aux_map.items()}]
    eff_h_cur = eff_h_steady

    for seg_i, seg in enumerate(segs):
        dur = seg['duration']
        if dur <= 0:
            continue
        seg_steps = steps if run_mode == 'pulse' else max(4, min(steps, 12))
        stages = _stage_dts_for_segment(dur, seg_steps, seg['is_first'], run_mode)

        # Record segment start (hard breakpoint!)
        q_cut_start = compute_q_cut_global(net_g, x[:size_g, 0], win_info, gx_g, gy_g, cu_shares_g)
        recorder.start_segment(t_now, x[:, 0], q_cut_start, eff_h_cur)
        seg_t0 = t_now

        for stage, dt, n_sub in stages:
            if is_nl:
                T_vec_C = x[:, 0] + amb
                T_layers_C = T_vec_C[:size_g].reshape(net_g.nl, net_g.ny, net_g.nx)[:b.layers]
                shell_in_C = float(T_vec_C[aux_map['Shell_in']]) if 'Shell_in' in aux_map else None
                eff_h_cur = apply_nonlinear_state(net_g, base_state_g, T_layers_C, d, shell_in_C=shell_in_C)
                gx_g, gy_g = net_g._lateral_links()
                p_models = nl_cfg.get('powerModels') or {}
                powers, _, _ = eval_component_powers(d['sources'], p_models, T_vec_C, g_ctx['Q_unit_board'], aux_map, amb)
                powers = powers * seg['scale']
                if forced_seg_waveforms is not None and seg_i in forced_seg_waveforms:
                    t_mid_stage = t_now + 0.5 * n_sub * dt
                    wf_t, wf_P = forced_seg_waveforms[seg_i]
                    for loc_k, glob_k in enumerate(win_info['in_source_indices']):
                        powers[glob_k] = _eval_waveform_at(wf_t, wf_P[:, loc_k], t_mid_stage)
                K, C, src_col, ambient_g, aux, border, W, Q_ext_unit, aux_map = build_sys(powers)
            else:
                src_col = Q_ext_unit @ seg['pvec'].reshape(-1, 1)

            D = sp.diags(C / dt)
            lu = factor((D + 0.5 * K).tocsc(), border)
            B_mat = (D - 0.5 * K).tocsr()

            for i in range(n_sub):
                if is_nl:
                    if i > 0:
                        T_vec_step = x[:, 0] + amb
                        p_models = nl_cfg.get('powerModels') or {}
                        step_powers, _, _ = eval_component_powers(
                            d['sources'], p_models, T_vec_step, g_ctx['Q_unit_board'], aux_map, amb
                        )
                        step_powers = step_powers * seg['scale']
                    else:
                        step_powers = powers.copy()
                    if forced_seg_waveforms is not None and seg_i in forced_seg_waveforms:
                        # Inject exact time-varying forced P_local_k(t) waveform at step midpoint!
                        t_mid = t_now + 0.5 * dt
                        wf_t, wf_P = forced_seg_waveforms[seg_i]
                        for loc_k, glob_k in enumerate(win_info['in_source_indices']):
                            step_powers[glob_k] = _eval_waveform_at(wf_t, wf_P[:, loc_k], t_mid)
                    src_step = Q_ext_unit @ step_powers.reshape(-1, 1)
                else:
                    src_step = src_col

                if stage == 0 and i == 0:
                    mid = lu.solve((C / dt)[:, None] * x + 0.5 * src_step)
                    x = lu.solve((C / dt)[:, None] * mid + 0.5 * src_step)
                else:
                    x = lu.solve(B_mat @ x + src_step)
                t_now += dt
                q_cut_step = compute_q_cut_global(net_g, x[:size_g, 0], win_info, gx_g, gy_g, cu_shares_g)
                recorder.append_step(t_now, x[:, 0], q_cut_step, eff_h_cur)
                t_hist.append(t_now)
                p_hist.append((W @ x)[:, 0].tolist())
                a_hist.append({nm: float(x[idx, 0]) for nm, idx in aux_map.items()})
            del lu
        t_now = seg_t0 + dur
        t_hist[-1] = t_now
        recorder.segments[-1]['times'][-1] = t_now
        if run_mode == 'pulse' and seg_i == 0:
            out['heat_end_full'] = x[:, 0].copy()

    out.update(t=t_hist, probes_t=p_hist, aux_t=a_hist, end_full=x[:, 0])
    return out


def _run_local_submodel_pass(
    d,
    sub_ctx,
    master_board,
    win_info,
    recorder,
    global_res,
    base_state_f,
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
    run_mode = d.get('runMode', 'pulse')
    b_f = net_f.problem.board

    if nl_cfg.get('enabled') or nl_cfg.get('deductTimOcclusion'):
        T0_layers = np.full((b_f.layers, net_f.ny, net_f.nx), amb, dtype=float)
        _apply_submodel_nonlinear_consistent(net_f, base_state_f, T0_layers, sub_d, master_board, eff_h_global=global_res['eff_h_steady'])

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

    base_p_sub = np.array([float(s[6]) for s in sub_d['sources']], dtype=float)
    theta_B_steady = global_res['theta_B_steady']

    # 1. Steady solve with exact block elimination: K_II * theta_I = Q_I - K_IB * theta_B
    if is_nl:
        tol_T = float(nl_cfg.get('tolT', 0.02))
        tol_P = float(nl_cfg.get('tolP', 0.001))
        max_iter = int(nl_cfg.get('maxIter', 50))
        relax = float(nl_cfg.get('relax', 0.5))
        p_models = nl_cfg.get('powerModels') or {}
        theta_full = np.zeros(n_tot, dtype=float)
        theta_full[idx_B] = theta_B_steady
        prev_p = base_p_sub.copy()
        shell_in_steady_C = (
            float(global_res['steady_aux']['Shell_in']) + amb
            if 'Shell_in' in global_res['steady_aux']
            else None
        )
        for it in range(1, max_iter + 1):
            T_vec_C = theta_full + amb
            T_layers_C = T_vec_C[:size_f].reshape(net_f.nl, net_f.ny, net_f.nx)[:b_f.layers]
            _apply_submodel_nonlinear_consistent(
                net_f, base_state_f, T_layers_C, sub_d, master_board,
                eff_h_global=global_res['eff_h_steady'], shell_in_C=shell_in_steady_C
            )
            powers_sub, _, _ = eval_component_powers(sub_d['sources'], p_models, T_vec_C, Q_unit_f, aux_map, amb)
            # Re-assemble and re-factorize K_II on every Picard iteration (Rule #1!)
            K_sys, K_II, K_IB, C_I, Q_sys, amb_g, aux_map, idx_I, idx_B, shared_names, W_sys = assemble_blocks()
            Q_I = (Q_sys @ powers_sub)[idx_I]
            rhs = Q_I - K_IB @ theta_B_steady
            theta_I_new = fvm.lu_factor(K_II).solve(rhs)
            dT = float(np.max(np.abs(theta_I_new - theta_full[idx_I])))
            dP = float(np.max(np.abs(powers_sub - prev_p)) / max(float(np.max(np.abs(powers_sub))), 1e-6))
            theta_full[idx_I] = relax * theta_I_new + (1.0 - relax) * theta_full[idx_I]
            theta_full[idx_B] = theta_B_steady
            prev_p = powers_sub
            if dT <= tol_T and dP <= tol_P:
                break
        steady_full = theta_full
        steady_powers_sub = prev_p
    else:
        Q_I = (Q_sys @ base_p_sub)[idx_I]
        rhs = Q_I - K_IB @ theta_B_steady
        theta_I = fvm.lu_factor(K_II).solve(rhs)
        steady_full = np.zeros(n_tot, dtype=float)
        steady_full[idx_I] = theta_I
        steady_full[idx_B] = theta_B_steady
        steady_powers_sub = base_p_sub.copy()

    # Exact steady interior residual & Q_cut
    Q_I_final = (Q_sys @ steady_powers_sub)[idx_I]
    steady_residual_W = float(np.max(np.abs(K_II @ steady_full[idx_I] + K_IB @ steady_full[idx_B] - Q_I_final)))
    gx_f, gy_f = net_f._lateral_links()
    cu_shares_f = _copper_sheet_shares(net_f)
    q_cut_steady_local = compute_q_cut_local(net_f, steady_full[:size_f], win_info, gx_f, gy_f, cu_shares_f)
    # Verify global energy balance over I: Q_in_I - Q_amb_I - Q_shared_I - Q_cut_local_total == 0
    # Sum of row equations over I equals: 1^T (K_II theta_I + K_IB theta_B - Q_I) = 0
    steady_energy_balance_W = float(abs(np.sum(K_II @ steady_full[idx_I] + K_IB @ steady_full[idx_B] - Q_I_final)))

    out = dict(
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
        max_transient_balance_W=steady_energy_balance_W,
    )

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

    t_now = 0.0
    t_hist = [0.0]
    p_hist = [(W_sys @ x_full).tolist()]
    a_hist = [{nm: float(x_full[idx]) for nm, idx in aux_map.items()}]
    seg_waveforms = {}
    max_cn_bal_W = 0.0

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
            if is_nl:
                T_vec_C = x_full + amb
                T_layers_C = T_vec_C[:size_f].reshape(net_f.nl, net_f.ny, net_f.nx)[:b_f.layers]
                eff_h_g = recorder.sample_eff_h(seg_i, t_now + 0.5 * n_sub * dt)
                shell_in_C = (float(x_full[aux_map['Shell_in']]) + amb) if 'Shell_in' in aux_map else None
                _apply_submodel_nonlinear_consistent(
                    net_f, base_state_f, T_layers_C, sub_d, master_board,
                    eff_h_global=eff_h_g, shell_in_C=shell_in_C
                )
                gx_f, gy_f = net_f._lateral_links()
                p_models = nl_cfg.get('powerModels') or {}
                powers_sub, _, _ = eval_component_powers(sub_d['sources'], p_models, T_vec_C, Q_unit_f, aux_map, amb)
                powers_sub = powers_sub * seg['scale']
                # Re-assemble and re-factorize CN matrix (Rule #1!)
                K_sys, K_II, K_IB, C_I, Q_sys, amb_g, aux_map, idx_I, idx_B, shared_names, W_sys = assemble_blocks()
                Q_I_step = (Q_sys @ powers_sub)[idx_I]
                if len(wf_P) == 1 and stage == 0:
                    wf_P[0] = powers_sub.copy()
            else:
                powers_sub = seg['pvec']
                Q_I_step = (Q_sys @ powers_sub)[idx_I]

            # Exact CN internal matrices: A_II = diag(C_I/dt) + 0.5*K_II (C_IB == 0 verified!)
            D_I = sp.diags(C_I / dt)
            A_II = (D_I + 0.5 * K_II).tocsc()
            B_II = (D_I - 0.5 * K_II).tocsr()
            lu_II = fvm.lu_factor(A_II)

            for i in range(n_sub):
                t_prev = t_now
                t_next = t_now + dt
                theta_B_prev = recorder.sample_theta_B(seg_i, t_prev)
                theta_B_next = recorder.sample_theta_B(seg_i, t_next)
                theta_I_prev = x_full[idx_I].copy()

                if is_nl and i > 0:
                    # Update P(T) smoothly inside stage so P_local_k(t) captures transient heating drift
                    T_vec_C = x_full + amb
                    p_models = nl_cfg.get('powerModels') or {}
                    powers_sub, _, _ = eval_component_powers(sub_d['sources'], p_models, T_vec_C, Q_unit_f, aux_map, amb)
                    powers_sub = powers_sub * seg['scale']
                    Q_I_step = (Q_sys @ powers_sub)[idx_I]

                if stage == 0 and i == 0:
                    # Two half-step Backward Euler (Rannacher) using exact same A_II = C_I/dt + 0.5*K_II
                    theta_B_mid = recorder.sample_theta_B(seg_i, 0.5 * (t_prev + t_next))
                    rhs_mid = (C_I / dt) * theta_I_prev + 0.5 * Q_I_step - 0.5 * (K_IB @ theta_B_mid)
                    theta_I_mid = lu_II.solve(rhs_mid)
                    rhs_end = (C_I / dt) * theta_I_mid + 0.5 * Q_I_step - 0.5 * (K_IB @ theta_B_next)
                    theta_I_next = lu_II.solve(rhs_end)
                    # Residual check on second half-step
                    bal_err = float(np.max(np.abs(A_II @ theta_I_next - rhs_end)))
                else:
                    rhs = B_II @ theta_I_prev + Q_I_step - 0.5 * (K_IB @ (theta_B_prev + theta_B_next))
                    theta_I_next = lu_II.solve(rhs)
                    bal_err = float(np.max(np.abs(A_II @ theta_I_next - rhs)))

                max_cn_bal_W = max(max_cn_bal_W, bal_err)
                x_full[idx_I] = theta_I_next
                x_full[idx_B] = theta_B_next
                t_now = t_next

                wf_t.append(t_now)
                wf_P.append(powers_sub.copy())
                t_hist.append(t_now)
                p_hist.append((W_sys @ x_full).tolist())
                a_hist.append({nm: float(x_full[idx]) for nm, idx in aux_map.items()})
            del lu_II

        t_now = seg_t0 + dur
        t_hist[-1] = t_now
        wf_t[-1] = t_now
        seg_waveforms[seg_i] = (np.asarray(wf_t, dtype=float), np.asarray(wf_P, dtype=float))
        if run_mode == 'pulse' and seg_i == 0:
            out['heat_end_full'] = x_full.copy()

    q_cut_end_local = compute_q_cut_local(net_f, x_full[:size_f], win_info, gx_f, gy_f, cu_shares_f)
    out.update(
        t=t_hist,
        probes_t=p_hist,
        aux_t=a_hist,
        seg_waveforms=seg_waveforms,
        end_full=x_full,
        q_cut_end=q_cut_end_local,
        max_transient_balance_W=max_cn_bal_W,
    )
    return out


def run_submodel(
    d,
    margin_mm=20.0,
    fine_cell_mm=0.5,
    target_names=None,
    bidirectional_power=True,
    outer_max_iter=6,
    outer_relax=0.6,
    outer_tol_pct=0.25,
    theta_init_global=None,
):
    """Run Adaptive Thermal Submodeling end-to-end and return full engineering diagnostics.

    Honest coupling contract:
    - One-way thermal boundary (Dirichlet theta_B from global coarse model, plus global
      Air / Shell_in / cross-boundary HS_* temperatures).
    - Optional bidirectional power feedback (full time-series waveform P_local_k(t) fed
      back to global coarse model with relaxation and divergence guard when nonlinear P(T)
      is active).
    """
    t_start = _time.perf_counter()
    was_tracing = tracemalloc.is_tracing()
    if not was_tracing:
        tracemalloc.start()
    mem_before, _ = tracemalloc.get_traced_memory()
    peak_local_bytes = 0

    notes = []
    g_ctx = _prepare_global_network(d)
    notes.extend(g_ctx['notes'])
    net_g = g_ctx['net']
    b_g = net_g.problem.board

    win_info = plan_submodel_window(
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
    )
    notes.extend(win_info['warnings'])
    copper_seam_jump = _check_copper_seam_warning(net_g, win_info, notes)

    # Build local fine submodel once (reused across outer power feedback iterations!)
    sub_ctx = _build_submodel_network(
        d,
        g_ctx['prob'],
        win_info,
        gerber_layers=g_ctx['gerber_layers'],
        edge_outline=g_ctx['edge_outline'],
        board_box_mm=g_ctx['board_box_mm'],
        notes=notes,
    )
    net_f = sub_ctx['net']

    base_state_g = _build_base_state(net_g, d)
    base_state_f = _build_base_state(net_f, sub_ctx['d'])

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

    for outer_it in range(1, n_outer + 1):
        recorder = SlimBoundaryStripRecorder(net_g, win_info, idx_B_cut, net_f, aux_map_g_init, shared_names)
        global_res = _run_global_coarse_pass(
            d,
            g_ctx,
            win_info,
            recorder,
            base_state_g,
            forced_steady_powers=forced_steady_p,
            forced_seg_waveforms=forced_seg_wf,
            theta_init_global=theta_init_global,
        )
        local_res = _run_local_submodel_pass(
            d,
            sub_ctx,
            b_g,
            win_info,
            recorder,
            global_res,
            base_state_f,
        )

        cur_mem, peak_mem = tracemalloc.get_traced_memory()
        peak_local_bytes = max(peak_local_bytes, peak_mem)

        if not do_outer:
            outer_status = 'one_way'
            break

        # Compare new local powers (both steady AND full transient waveforms P_local_k(t))
        prev_steady_sub = (
            np.array([forced_steady_p[i] for i in win_info['in_source_indices']], dtype=float)
            if forced_steady_p is not None
            else np.array([global_res['steady_powers'][i] for i in win_info['in_source_indices']], dtype=float)
        )
        new_steady_sub = local_res['steady_powers_sub']
        rel_dp_steady = float(np.max(np.abs(new_steady_sub - prev_steady_sub)) / max(float(np.max(np.abs(new_steady_sub))), 1e-6))

        rel_dp_trans = 0.0
        if local_res['seg_waveforms'] and forced_seg_wf is not None:
            for seg_i, (wt, wP) in local_res['seg_waveforms'].items():
                if seg_i in forced_seg_wf:
                    _, prev_wP = forced_seg_wf[seg_i]
                    if prev_wP.shape == wP.shape:
                        r = float(np.max(np.abs(wP - prev_wP)) / max(float(np.max(np.abs(wP))), 1e-6))
                        rel_dp_trans = max(rel_dp_trans, r)
        elif local_res['seg_waveforms'] and forced_seg_wf is None:
            rel_dp_trans = rel_dp_steady

        rel_dp_pct = 100.0 * max(rel_dp_steady, rel_dp_trans)
        outer_log.append(
            dict(
                iter=outer_it,
                rel_dP_pct=round(rel_dp_pct, 4),
                omega=round(omega, 3),
                local_steady_powers_W=[round(float(x), 4) for x in new_steady_sub],
            )
        )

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
        for loc_k, glob_k in enumerate(win_info['in_source_indices']):
            next_steady[glob_k] = (1.0 - omega) * prev_steady_sub[loc_k] + omega * new_steady_sub[loc_k]
        forced_steady_p = next_steady

        if local_res['seg_waveforms']:
            next_wf = {}
            for seg_i, (wt, wP) in local_res['seg_waveforms'].items():
                if forced_seg_wf is not None and seg_i in forced_seg_wf and forced_seg_wf[seg_i][1].shape == wP.shape:
                    blended = (1.0 - omega) * forced_seg_wf[seg_i][1] + omega * wP
                else:
                    blended = wP.copy()
                next_wf[seg_i] = (wt.copy(), blended)
            forced_seg_wf = next_wf
    else:
        if do_outer and outer_status not in ('converged', 'divergence_guard_stopped'):
            outer_status = 'max_iter_reached'

    elapsed_ms = (_time.perf_counter() - t_start) * 1000.0
    if not was_tracing:
        tracemalloc.stop()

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

    steady_board_f = local_res['steady_full'][: nl_f * ny_f * nx_f].reshape(nl_f, ny_f, nx_f)[:L, i0:i1, j0:j1]
    end_board_f = local_res['end_full'][: nl_f * ny_f * nx_f].reshape(nl_f, ny_f, nx_f)[:L, i0:i1, j0:j1]
    act_I = net_f.active[i0:i1, j0:j1]
    max_steady_board_rise = float(steady_board_f[:, act_I].max()) if act_I.any() else 0.0
    max_end_board_rise = float(end_board_f[:, act_I].max()) if act_I.any() else 0.0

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

    return dict(
        coupling_mode=COUPLING_MODE_LABEL if do_outer else "单向热边界（线性/无 P(T) 反馈）",
        shell_boundary_note=SHELL_BOUNDARY_LABEL if sub_ctx['env_mode'] != 'bare' else "裸板对流边界",
        window=win_info,
        mesh=dict(
            global_nx=g_ctx['nx'],
            global_ny=g_ctx['ny'],
            global_cells=b_g.layers * g_ctx['nx'] * g_ctx['ny'],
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
        steady_residual_W=local_res['steady_residual_W'],
        steady_energy_balance_W=local_res['steady_energy_balance_W'],
        max_transient_balance_W=local_res['max_transient_balance_W'],
        q_cut_steady=q_cut_steady_cmp,
        q_cut_end=q_cut_end_cmp,
        copper_seam_max_jump=round(copper_seam_jump, 4),
        outer_feedback=dict(
            enabled=do_outer,
            status=outer_status,
            iterations=len(outer_log),
            history=outer_log,
        ),
        perf=dict(
            elapsed_ms=round(elapsed_ms, 2),
            peak_python_mb=round(peak_local_bytes / (1024.0 * 1024.0), 3),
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
    import engine as _eng

    _eng.LAST_FIELD_BYTES = None
    sub_cfg = d.get('submodel') or {}
    margin_mm = float(sub_cfg.get('margin_mm', 15.0))
    fine_cell_mm = float(sub_cfg.get('fine_cell_mm', 0.5))
    bidirectional_power = bool(sub_cfg.get('bidirectional_power', True))
    raw_targets = sub_cfg.get('target_names') or None
    target_names = [str(x) for x in raw_targets if x] if isinstance(raw_targets, (list, tuple)) else None
    if target_names is not None and len(target_names) == 0:
        target_names = None

    raw = run_submodel(
        d,
        margin_mm=margin_mm,
        fine_cell_mm=fine_cell_mm,
        target_names=target_names,
        bidirectional_power=bidirectional_power,
    )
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
        return np.asarray(vec[:size_f], dtype=np.float32).reshape(nl_f, ny_f, nx_f)[:L, i0:i1, j0:j1][None, ...]

    g_moments = [_g_field(global_res['steady_full'])]
    f_moments = [_f_field(local_res['steady_full'])]
    flux_moments = [[_eng._compute_boundary_flux(net_g, global_res['steady_full'][:size_g], b_g, amb)]]
    moment_labels = ['持续发热稳态']

    if run_mode != 'steady':
        if run_mode == 'pulse' and float(d.get('cool', 0.0)) > 0.0 and 'heat_end_full' in global_res and 'heat_end_full' in local_res:
            g_moments.append(_g_field(global_res['heat_end_full']))
            f_moments.append(_f_field(local_res['heat_end_full']))
            flux_moments.append([_eng._compute_boundary_flux(net_g, global_res['heat_end_full'][:size_g], b_g, amb)])
            moment_labels.append('加热结束')
            g_moments.append(_g_field(global_res['end_full']))
            f_moments.append(_f_field(local_res['end_full']))
            flux_moments.append([_eng._compute_boundary_flux(net_g, global_res['end_full'][:size_g], b_g, amb)])
            moment_labels.append('冷却结束')
        else:
            lbl = '加热结束' if run_mode == 'pulse' else '工况结束'
            g_moments.append(_g_field(global_res['end_full']))
            f_moments.append(_f_field(local_res['end_full']))
            flux_moments.append([_eng._compute_boundary_flux(net_g, global_res['end_full'][:size_g], b_g, amb)])
            moment_labels.append(lbl)

    g_stack = np.stack(g_moments, axis=0).astype(np.float32)  # (M, 1, L, ny_g, nx_g)
    f_stack = np.stack(f_moments, axis=0).astype(np.float32)  # (M, 1, L, ny_I, nx_I)
    g_flat = g_stack.ravel()
    f_flat = f_stack.ravel()
    _eng.LAST_FIELD_BYTES = np.concatenate([g_flat, f_flat]).tobytes()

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

    t_list = local_res['t'] if local_res['t'] else (global_res['t'] if global_res['t'] else [0.0])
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
        last_dp = outer['history'][-1]['rel_dP_pct'] if outer['history'] else 0.0
        nl_log = dict(
            enabled=True,
            status='converged' if outer['status'] in ('converged', 'one_way') else outer['status'],
            iterations=max(1, outer['iterations']),
            max_dT_K=0.0,
            rel_dP_pct=round(float(last_dp), 3),
            balance_pct=round(
                100.0 * abs(float(raw['steady_energy_balance_W'])) / max(sum(final_powers), 1e-6),
                4,
            ),
            eff_h=global_res.get('eff_h_steady') or {},
            final_powers_W=[round(v, 4) for v in final_powers],
        )

    return dict(
        w=g_ctx['w'],
        h=g_ctx['h'],
        nx=nx_g,
        ny=ny_g,
        layers=L,
        nodes=int(raw['mesh']['local_cells']),
        t=t_list,
        z=z_merged,
        steady=[steady_probes_merged],
        aux=aux_merged,
        aux_steady=[aux_steady_merged],
        aux_names=aux_names,
        moment_labels=moment_labels,
        boundary_flux=flux_moments,
        balance=float(raw['steady_energy_balance_W']),
        transient_balance_W=float(raw['max_transient_balance_W']),
        power_W=[round(v, 4) for v in final_powers],
        nonlinearMode=bool(is_nl),
        nonlinear_log=nl_log,
        notes=raw['notes'],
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
        submodel=raw,
    )
