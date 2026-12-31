"""Automatic electrothermal bottleneck diagnostics using pure NumPy + SciPy.

Detects four physical bottleneck classes (allowing multi-cause co-existence):
  1. copper_necking    : narrow conductive cross-section orthogonal to real (Jx, Jy) + SciPy EDT
  2. via_bottleneck    : insufficient via count, excessive barrel J / I, or sharing imbalance
  3. current_crowding  : inner-corner turning, pad-entry, or via-entry current concentration
  4. thermal_bottleneck: high temperature rise despite modest local Joule loss / poor spreading
"""
import math
import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree


CATEGORY_LABELS = {
    'copper_necking': '铜线缩颈',
    'via_bottleneck': '过孔瓶颈',
    'current_crowding': '电流拥挤',
    'thermal_bottleneck': '散热瓶颈',
}


def _measure_normal_section(layer_mask, jmag_layer, row, col, jx, jy, pitch_mm, max_half_mm=120.0):
    """March orthogonally to local (Jx, Jy) inside layer_mask to measure true conductive width."""
    ny, nx = layer_mask.shape
    mag = math.hypot(jx, jy)
    if mag <= 1e-12:
        return None
    # Unit normal vector in pixel coordinates (x = col, y = row)
    ux = -jy / mag
    uy = jx / mag
    step_px = 0.5
    max_steps = max(2, int(max_half_mm / max(pitch_mm * step_px, 1e-6)))

    samples = []
    min_r, max_r = float(row), float(row)
    min_c, max_c = float(col), float(col)

    def march(sign):
        dist_steps = 0
        for s in range(1, max_steps + 1):
            rr = int(round(row + sign * s * step_px * uy))
            cc = int(round(col + sign * s * step_px * ux))
            if rr < 0 or rr >= ny or cc < 0 or cc >= nx or not layer_mask[rr, cc]:
                break
            dist_steps = s
            samples.append(float(jmag_layer[rr, cc]))
        return dist_steps

    pos_steps = march(1.0)
    neg_steps = march(-1.0)
    center_j = float(jmag_layer[row, col])
    samples.append(center_j)

    # Track physical endpoints of the orthogonal cut
    r_pos = row + pos_steps * step_px * uy
    c_pos = col + pos_steps * step_px * ux
    r_neg = row - neg_steps * step_px * uy
    c_neg = col - neg_steps * step_px * ux
    min_r, max_r = min(r_pos, r_neg), max(r_pos, r_neg)
    min_c, max_c = min(c_pos, c_neg), max(c_pos, c_neg)

    # Total width includes 1 pixel half-margin at both boundaries
    width_mm = ((pos_steps + neg_steps) * step_px + 1.0) * pitch_mm
    sec_arr = np.asarray(samples, dtype=float)
    sec_mean = float(np.mean(sec_arr)) if sec_arr.size else center_j
    sec_peak = float(np.max(sec_arr)) if sec_arr.size else center_j
    crowding = sec_peak / max(sec_mean, 1e-9)
    return dict(
        width_mm=float(width_mm),
        mean_J=sec_mean,
        peak_J=sec_peak,
        crowding_ratio=float(crowding),
        row_span=(min_r, max_r),
        col_span=(min_c, max_c),
    )


def _local_turn_angle_deg(layer_mask, jx_layer, jy_layer, jmag_layer, row, col, radius_px):
    """Estimate maximum streamline bending angle (degrees) in a local window around (row, col)."""
    ny, nx = layer_mask.shape
    r0 = max(0, row - radius_px)
    r1 = min(ny, row + radius_px + 1)
    c0 = max(0, col - radius_px)
    c1 = min(nx, col + radius_px + 1)
    sub_mask = layer_mask[r0:r1, c0:c1]
    sub_mag = jmag_layer[r0:r1, c0:c1]
    peak_local = float(np.max(sub_mag)) if sub_mag.size else 0.0
    if peak_local <= 1e-9:
        return 0.0
    valid = sub_mask & (sub_mag >= 0.25 * peak_local)
    if int(valid.sum()) < 3:
        return 0.0
    ux = jx_layer[r0:r1, c0:c1][valid] / sub_mag[valid]
    uy = jy_layer[r0:r1, c0:c1][valid] / sub_mag[valid]
    # Compare against center flow direction AND spread across the neighborhood
    j0 = float(jmag_layer[row, col])
    if j0 > 1e-9:
        u0x = float(jx_layer[row, col]) / j0
        u0y = float(jy_layer[row, col]) / j0
        dots = np.clip(ux * u0x + uy * u0y, -1.0, 1.0)
        angles = np.degrees(np.arccos(dots))
        return float(np.percentile(angles, 95))
    return 0.0


def _sample_layer_baseline_width(layer_mask, jx_layer, jy_layer, jmag_layer, active_mask, edt_mm, pitch_mm):
    """Estimate nominal main-trace width on a layer using current-orthogonal sections + EDT."""
    rows, cols = np.nonzero(active_mask)
    if rows.size == 0:
        return 0.0
    # Subsample up to 48 evenly-spaced active pixels for O(1) speed
    step = max(1, rows.size // 48)
    widths = []
    for r, c in zip(rows[::step], cols[::step]):
        sec = _measure_normal_section(
            layer_mask, jmag_layer, int(r), int(c),
            float(jx_layer[r, c]), float(jy_layer[r, c]), pitch_mm,
        )
        if sec is not None and sec['width_mm'] > 0:
            widths.append(sec['width_mm'])
    if widths:
        # 70th percentile avoids letting a localized narrow neck pull down the baseline
        return float(np.percentile(widths, 70))
    edt_vals = 2.0 * edt_mm[active_mask]
    return float(np.percentile(edt_vals, 75)) if edt_vals.size else 0.0


def _severity_from_score(score):
    if score >= 70.0:
        return 'critical'
    if score >= 40.0:
        return 'warning'
    return 'info'


def _cluster_vias(via_rows, cluster_radius_mm=4.0):
    """Group active vias within cluster_radius_mm into parallel transition arrays."""
    active = [v for v in via_rows if float(v.get('peak_A', 0.0)) > 1e-4]
    if not active:
        return []
    coords = np.array([[float(v['x_mm']), float(v['y_mm'])] for v in active], dtype=float)
    n = len(active)
    parent = list(range(n))

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    if n > 1:
        tree = cKDTree(coords)
        for a, b in tree.query_pairs(cluster_radius_mm):
            ra, rb = find(a), find(b)
            if ra != rb:
                parent[rb] = ra

    groups = {}
    for idx, row in enumerate(active):
        groups.setdefault(find(idx), []).append(row)
    return list(groups.values())


def diagnose_circuit(circuit, sol, jx_node, jy_node, jmag_node, via_rows, current, temperatures,
                     thermal_ctx=None):
    """Run full 4-class electrothermal bottleneck diagnosis on a solved Circuit."""
    mask = circuit.mask

    # Expand node quantities onto the 3D pixel grid
    jx_grid = np.zeros(mask.shape, dtype=np.float32)
    jy_grid = np.zeros(mask.shape, dtype=np.float32)
    jmag_grid = np.zeros(mask.shape, dtype=np.float32)
    loss_grid = np.zeros(mask.shape, dtype=np.float32)
    temp_grid = np.full(mask.shape, np.nan, dtype=np.float32)
    port_grid = np.zeros(mask.shape, dtype=bool)

    node_counts = np.bincount(circuit.pixel_node)
    heat_per_px = sol['heat'][circuit.pixel_node] / np.maximum(1, node_counts[circuit.pixel_node])
    temp_arr = np.broadcast_to(temperatures, (circuit.size,))

    jx_grid[mask] = jx_node[circuit.pixel_node]
    jy_grid[mask] = jy_node[circuit.pixel_node]
    jmag_grid[mask] = jmag_node[circuit.pixel_node]
    loss_grid[mask] = heat_per_px
    temp_grid[mask] = temp_arr[circuit.pixel_node]
    port_grid[mask] = circuit.owners[circuit.pixel_node] >= 0

    return diagnose_grid(circuit.topology, circuit.thickness, mask, jx_grid, jy_grid, jmag_grid,
                         loss_grid, temp_grid, port_grid, via_rows, current, float(sol.get('power_W', 0.0)),
                         thermal_ctx=thermal_ctx)


def diagnose_grid(topo, thickness, mask, jx_grid, jy_grid, jmag_grid, loss_grid, temp_grid,
                  port_grid, via_rows, current, total_copper_W, thermal_ctx=None):
    """Apply the same bottleneck checks to a rasterized FVM or P1/Q1 solution."""
    board = topo.problem.board
    pitch = float(topo.pitch)
    layers, ny, nx = mask.shape
    effective_mOhm = (total_copper_W / (current ** 2) * 1000.0) if current else 0.0
    peak_J = float(np.max(jmag_grid[mask])) if np.any(mask) else 0.0
    active_all = mask & (jmag_grid >= max(0.05 * peak_J, 1e-4))
    median_J = float(np.median(jmag_grid[active_all])) if np.any(active_all) else 0.0

    # Precompute EDT per layer (SciPy only, zero scikit-image)
    edt_layers = np.zeros(mask.shape, dtype=np.float32)
    layer_baselines = {}
    for k in range(layers):
        if np.any(mask[k]):
            edt_layers[k] = ndimage.distance_transform_edt(mask[k]) * pitch
            if np.any(active_all[k]):
                layer_baselines[k] = _sample_layer_baseline_width(
                    mask[k], jx_grid[k], jy_grid[k], jmag_grid[k],
                    active_all[k], edt_layers[k], pitch,
                )

    global_baseline_w = float(np.median(list(layer_baselines.values()))) if layer_baselines else 0.0
    via_coords = np.array([[float(v['x_mm']), float(v['y_mm'])] for v in via_rows], dtype=float) if via_rows else np.zeros((0, 2))
    via_index_list = [int(v['via_index']) for v in via_rows]
    via_diameters_mm = [float(topo.problem.vias[int(v['via_index'])].diameter) * 1000.0 for v in via_rows]

    findings = []
    counts_by_cat = dict.fromkeys(CATEGORY_LABELS, 0)
    sev_counts = {'critical': 0, 'warning': 0, 'info': 0}

    def record(item):
        counts_by_cat[item['category']] += 1
        sev_counts[item['severity']] += 1
        findings.append(item)
        findings.sort(key=lambda f: (-float(f['score']), f['category']))
        del findings[12:]

    port_dilated = np.zeros_like(port_grid)
    for k in range(layers):
        if np.any(port_grid[k]):
            port_dilated[k] = ndimage.binary_dilation(port_grid[k], iterations=max(1, int(round(0.4 / pitch))))

    # ------------------------------------------------------------------
    # 1 & 3. Copper Necking + Current Crowding per layer
    # ------------------------------------------------------------------
    struct8 = np.ones((3, 3), dtype=int)
    turn_rad_px = max(2, min(8, int(round(1.0 / pitch))))

    for k in range(layers):
        if not np.any(active_all[k]):
            continue
        layer_j = jmag_grid[k]
        layer_peak_J = float(np.max(layer_j[mask[k]]))
        layer_med_J = float(np.median(layer_j[active_all[k]]))
        baseline_w = layer_baselines.get(k, global_baseline_w)
        cu_th_mm = float(thickness[k])

        if layer_peak_J < 5.0 and (median_J <= 0.0 or layer_peak_J < 1.45 * median_J):
            continue

        # Identify elevated-J zones strictly above the main trace median so necks isolate cleanly
        ref_med = max(layer_med_J, median_J, 1e-6)
        j_thresh = min(0.80 * layer_peak_J, max(1.45 * ref_med, 0.45 * layer_peak_J))
        hot_mask = mask[k] & (layer_j >= j_thresh)
        if not np.any(hot_mask):
            continue

        # Slight morphological closing merges split pixels in the same corner/neck
        merged = ndimage.binary_dilation(hot_mask, iterations=1) & mask[k]
        labeled, n_comp = ndimage.label(merged, structure=struct8)

        # Count every eligible connected component. Limit the scan to its
        # bounding box so we never retain one full board mask per component.
        for cid, region in enumerate(ndimage.find_objects(labeled, n_comp), 1):
            if region is None:
                continue
            c_rows, c_cols = np.nonzero((labeled[region] == cid) & hot_mask[region])
            if not len(c_rows):
                continue
            c_rows += region[0].start
            c_cols += region[1].start
            local_W = float(np.sum(loss_grid[k, c_rows, c_cols]))
            cluster_j = layer_j[c_rows, c_cols]
            p = int(np.argmax(cluster_j))
            c_peak_J = float(cluster_j[p])
            r0, c0 = int(c_rows[p]), int(c_cols[p])
            x0 = float(topo.x[c0])
            y0 = float(topo.y[r0])

            sec = _measure_normal_section(
                mask[k], layer_j, r0, c0,
                float(jx_grid[k, r0, c0]), float(jy_grid[k, r0, c0]), pitch,
            )
            if sec is None:
                continue

            # Evaluate normal section at cluster centroid AND at the core pixel with highest J inside the narrowest section
            rc, cc = int(round(float(np.mean(c_rows)))), int(round(float(np.mean(c_cols))))
            eff_w = sec['width_mm']
            crowding_ratio = sec['crowding_ratio']
            sec_mean_J = sec['mean_J']
            if mask[k, rc, cc] and float(layer_j[rc, cc]) > 0.25 * c_peak_J:
                sec_c = _measure_normal_section(
                    mask[k], layer_j, rc, cc,
                    float(jx_grid[k, rc, cc]), float(jy_grid[k, rc, cc]), pitch,
                )
                if sec_c is not None:
                    eff_w = min(eff_w, sec_c['width_mm'])
                    crowding_ratio = max(crowding_ratio, sec_c['crowding_ratio'])

            # Inscribed width via SciPy EDT inside cluster (median-90 avoids single-pixel corner bias)
            edt_cluster = edt_layers[k][c_rows, c_cols]
            inscribed_w = float(2.0 * np.percentile(edt_cluster, 85)) if edt_cluster.size else 0.0
            # Sample normal width along up to 3 evenly spaced pixels in cluster to catch true bridge throat
            if c_rows.size >= 4:
                for pick_i in (c_rows.size // 4, c_rows.size // 2, (3 * c_rows.size) // 4):
                    pr, pc = int(c_rows[pick_i]), int(c_cols[pick_i])
                    sec_p = _measure_normal_section(
                        mask[k], layer_j, pr, pc,
                        float(jx_grid[k, pr, pc]), float(jy_grid[k, pr, pc]), pitch,
                    )
                    if sec_p is not None and sec_p['width_mm'] > 0:
                        eff_w = min(eff_w, sec_p['width_mm'])

            width_ratio = (eff_w / baseline_w) if baseline_w > 1e-6 else 1.0
            j_conc = c_peak_J / max(ref_med, 1e-6)
            loss_share = (100.0 * local_W / total_copper_W) if total_copper_W > 1e-12 else 0.0
            turn_deg = _local_turn_angle_deg(mask[k], jx_grid[k], jy_grid[k], layer_j, r0, c0, turn_rad_px)
            near_port = bool(port_dilated[k, r0, c0])

            near_vias = []
            if len(via_coords):
                dists = np.hypot(via_coords[:, 0] - x0, via_coords[:, 1] - y0)
                for idx_v, dist_mm in enumerate(dists):
                    if dist_mm <= max(1.6, 1.8 * via_diameters_mm[idx_v]):
                        near_vias.append(via_index_list[idx_v])

            # Bounding box in mm
            x_min = float(topo.x[int(np.min(c_cols))]) - 0.5 * pitch
            x_max = float(topo.x[int(np.max(c_cols))]) + 0.5 * pitch
            y_min = float(topo.y[int(np.min(c_rows))]) - 0.5 * pitch
            y_max = float(topo.y[int(np.max(c_rows))]) + 0.5 * pitch
            # Ensure visible minimum box size on 2D canvas
            if x_max - x_min < 1.2:
                cx_m = 0.5 * (x_min + x_max)
                x_min, x_max = cx_m - 0.6, cx_m + 0.6
            if y_max - y_min < 1.2:
                cy_m = 0.5 * (y_min + y_max)
                y_min, y_max = cy_m - 0.6, cy_m + 0.6

            cluster_T = float(np.nanmax(temp_grid[k][c_rows, c_cols])) if np.any(np.isfinite(temp_grid[k][c_rows, c_cols])) else None
            eff_area_mm2 = eff_w * cu_th_mm

            # --- Decision A: Copper Necking (co-existence with corner crowding allowed!) ---
            is_geometric_neck = (baseline_w > 1e-6 and width_ratio <= 0.72 and j_conc >= 1.35 and not near_port)
            is_narrow_high_j = (eff_w <= 1.8 and c_peak_J >= 35.0 and not near_port and len(near_vias) == 0)
            if is_geometric_neck or is_narrow_high_j:
                target_w = max(eff_w * 1.5, min(baseline_w if baseline_w > eff_w else eff_w * 2.0, eff_w * 2.0))
                gain_frac = max(0.0, 1.0 - eff_w / max(target_w, eff_w + 1e-6))
                est_dP = local_W * gain_frac
                est_dR = (est_dP / (current ** 2) * 1000.0) if current else 0.0
                est_dV = est_dR * current
                score = min(100.0, 22.0 + 28.0 * max(0.0, 1.0 - width_ratio) + 0.55 * min(c_peak_J, 120.0) + 0.8 * min(loss_share, 40.0))
                record(dict(
                    category='copper_necking',
                    category_label=CATEGORY_LABELS['copper_necking'],
                    severity=_severity_from_score(score),
                    score=round(score, 1),
                    layer=int(k + 1),
                    x_mm=round(x0, 2),
                    y_mm=round(y0, 2),
                    bbox_mm=[round(x_min, 2), round(y_min, 2), round(x_max, 2), round(y_max, 2)],
                    via_indices=near_vias,
                    title=f'L{k + 1} 铜皮缩颈（有效宽 {eff_w:.2f} mm，峰值 J={c_peak_J:.1f} A/mm²）',
                    reason=(
                        f'沿电流法向截面的有效导电宽度缩窄至 {eff_w:.2f} mm（基准主线约 {baseline_w:.2f} mm，'
                        f'缩窄比 {width_ratio:.2f}，有效截面积 {eff_area_mm2:.3f} mm²），'
                        f'电流密度集中至中位值的 {j_conc:.1f} 倍，贡献约 {loss_share:.1f}% 铜损。'
                    ),
                    suggestion=(
                        f'建议将 L{k + 1} ({x0:.1f}, {y0:.1f}) mm 处铜宽从 {eff_w:.2f} mm 加宽至 {target_w:.2f} mm'
                        + ('（或加厚铜箔 / 并联相邻层铺铜分流）' if baseline_w <= eff_w * 1.1 else '')
                        + '。'
                    ),
                    estimated_gain=(
                        f'预计该区局部铜损降低约 {gain_frac * 100:.0f}%（-{est_dP:.3f} W），'
                        f'等效电阻约降 {est_dR:.3f} mΩ（压降 -{est_dV:.1f} mV）。'
                    ),
                    metrics=dict(
                        effective_width_mm=round(eff_w, 3),
                        inscribed_width_mm=round(inscribed_w, 3),
                        baseline_width_mm=round(baseline_w, 3),
                        width_ratio=round(width_ratio, 3),
                        effective_area_mm2=round(eff_area_mm2, 4),
                        peak_J_A_mm2=round(c_peak_J, 2),
                        median_J_A_mm2=round(ref_med, 2),
                        J_concentration=round(j_conc, 2),
                        local_copper_W=round(local_W, 4),
                        loss_share_pct=round(loss_share, 2),
                        peak_C=None if cluster_T is None else round(cluster_T, 2),
                    ),
                ))

            # --- Decision B: Current Crowding ---
            is_crowding = (
                crowding_ratio >= 1.50
                and c_peak_J >= max(1.45 * ref_med, 12.0)
                and (turn_deg >= 18.0 or len(near_vias) > 0 or near_port or width_ratio > 0.72)
            )
            if is_crowding:
                if near_vias:
                    sub_kind = '过孔入口电流拥挤'
                    action_txt = f'建议在过孔 {",".join("#" + str(v) for v in near_vias[:4])} 周边加宽反焊盘外铜环、增加并排过孔或错排布置以分散入口电流。'
                elif near_port:
                    sub_kind = '焊盘/端口入口拥挤'
                    action_txt = '建议加大焊盘入口铜桥宽度并采用泪滴/斜角过渡，降低端口边缘电流尖峰。'
                elif turn_deg >= 18.0:
                    sub_kind = '拐角/内弯电流拥挤'
                    action_txt = f'该处电流流向偏转约 {turn_deg:.0f}°，建议将内直角改为 45° 倒角或圆弧过渡并补齐外侧铺铜。'
                else:
                    sub_kind = '局部边缘电流拥挤'
                    action_txt = '建议平滑铜皮缺口与边缘阶跃过渡，使法向截面电流分布更均匀。'

                target_J = sec_mean_J * 1.15
                j_drop_pct = max(0.0, (1.0 - target_J / max(c_peak_J, 1e-6)) * 100.0)
                score = min(100.0, 20.0 + 20.0 * min(crowding_ratio - 1.0, 2.5) + 0.45 * min(c_peak_J, 120.0) + (8.0 if turn_deg >= 30.0 else 0.0))
                record(dict(
                    category='current_crowding',
                    category_label=CATEGORY_LABELS['current_crowding'],
                    severity=_severity_from_score(score),
                    score=round(score, 1),
                    layer=int(k + 1),
                    x_mm=round(x0, 2),
                    y_mm=round(y0, 2),
                    bbox_mm=[round(x_min, 2), round(y_min, 2), round(x_max, 2), round(y_max, 2)],
                    via_indices=near_vias,
                    title=f'L{k + 1} {sub_kind}（拥挤系数 {crowding_ratio:.2f}×，峰值 J={c_peak_J:.1f} A/mm²）',
                    reason=(
                        f'法向截面峰值/均值电流密度比达到 {crowding_ratio:.2f}×（峰值 {c_peak_J:.1f} vs 截面均值 {sec_mean_J:.1f} A/mm²），'
                        f'局部流向偏转约 {turn_deg:.0f}°，表明电流集中在局部边缘而非均匀流过 {eff_w:.2f} mm 全宽。'
                    ),
                    suggestion=action_txt,
                    estimated_gain=f'匀流优化后预计局部峰值电流密度可下降约 {j_drop_pct:.0f}%（降至 ~{target_J:.1f} A/mm²），显著缓解局部热点。',
                    metrics=dict(
                        crowding_ratio=round(crowding_ratio, 3),
                        turn_angle_deg=round(turn_deg, 1),
                        section_mean_J_A_mm2=round(sec_mean_J, 2),
                        peak_J_A_mm2=round(c_peak_J, 2),
                        effective_width_mm=round(eff_w, 3),
                        local_copper_W=round(local_W, 4),
                        loss_share_pct=round(loss_share, 2),
                        sub_type=sub_kind,
                        peak_C=None if cluster_T is None else round(cluster_T, 2),
                    ),
                ))

    # ------------------------------------------------------------------
    # 2. Via Bottleneck (per clustered via array & individual hotspot vias)
    # ------------------------------------------------------------------
    via_groups_summary = []
    total_via_W = sum(float(v.get('copper_W', 0.0)) for v in via_rows)
    via_loss_share_pct = (100.0 * total_via_W / total_copper_W) if total_copper_W > 1e-12 else 0.0
    plating_um = float(board.via_plating) * 1e6

    for grp in _cluster_vias(via_rows, cluster_radius_mm=4.5):
        grp_sorted = sorted(grp, key=lambda r: -float(r['peak_A']))
        v_count = len(grp_sorted)
        peak_current_via = grp_sorted[0]
        peak_density_via = max(grp_sorted, key=lambda r: float(r['peak_A_mm2']))
        peak_current_id = int(peak_current_via['via_index'])
        peak_density_id = int(peak_density_via['via_index'])
        peak_A = float(peak_current_via['peak_A'])
        peak_J_v = float(peak_density_via['peak_A_mm2'])
        total_A = sum(float(r['peak_A']) for r in grp_sorted)
        mean_A = total_A / max(1, v_count)
        imbalance = peak_A / max(mean_A, 1e-9)
        grp_W = sum(float(r['copper_W']) for r in grp_sorted)
        grp_share_pct = (100.0 * grp_W / total_copper_W) if total_copper_W > 1e-12 else 0.0
        xs = [float(r['x_mm']) for r in grp_sorted]
        ys = [float(r['y_mm']) for r in grp_sorted]
        cx = float(np.mean(xs))
        cy = float(np.mean(ys))
        pad = 1.2
        bbox = [min(xs) - pad, min(ys) - pad, max(xs) + pad, max(ys) + pad]
        v_ids = [int(r['via_index']) for r in grp_sorted]
        drill_mm = float(topo.problem.vias[peak_density_id].diameter) * 1000.0
        peak_v_C = max((float(t) for r in grp_sorted
                        for t in (r.get('barrel_peak_C') or r.get('layer_C') or [])), default=None)

        grp_info = dict(
            via_indices=v_ids,
            via_count=v_count,
            x_mm=round(cx, 2),
            y_mm=round(cy, 2),
            total_A=round(total_A, 3),
            peak_via_current_index=peak_current_id,
            peak_via_density_index=peak_density_id,
            peak_via_A=round(peak_A, 3),
            mean_via_A=round(mean_A, 3),
            sharing_imbalance=round(imbalance, 3),
            peak_via_J_A_mm2=round(peak_J_v, 2),
            copper_W=round(grp_W, 4),
            loss_share_pct=round(grp_share_pct, 2),
            peak_C=None if peak_v_C is None else round(peak_v_C, 2),
        )
        via_groups_summary.append(grp_info)

        high_j = peak_J_v >= 40.0
        high_i = peak_A >= 5.0
        imbalanced = v_count >= 2 and imbalance >= 1.35 and peak_A >= 1.0
        high_loss = grp_share_pct >= 12.0 and grp_W >= 0.05

        if high_j or high_i or imbalanced or high_loss:
            reasons = []
            if high_j:
                reasons.append(f'过孔 #{peak_density_id} 孔壁电流密度达 {peak_J_v:.1f} A/mm²（钻孔 {drill_mm:.2f} mm / 镀铜 {plating_um:.0f} µm）')
            if high_i:
                reasons.append(f'过孔 #{peak_current_id} 峰值电流达 {peak_A:.2f} A（组内共 {v_count} 孔，总计 {total_A:.2f} A）')
            if imbalanced:
                reasons.append(f'并联分流不均，过孔 #{peak_current_id} 电流为均值的 {imbalance:.2f} 倍')
            if high_loss:
                reasons.append(f'该过孔组消耗 {grp_W:.3f} W（占全网铜损 {grp_share_pct:.1f}%）')

            # Compute how many additional parallel vias bring barrel J <= 35 A/mm² and I <= 5 A
            need_for_j = math.ceil(v_count * (peak_J_v / 35.0)) - v_count if peak_J_v > 35.0 else 0
            need_for_i = math.ceil(total_A / 5.0) - v_count if peak_A > 5.0 else 0
            add_vias = max(1, min(32, max(need_for_j, need_for_i)))
            new_n = v_count + add_vias
            est_dP = grp_W * (1.0 - v_count / float(new_n))
            est_dR = (est_dP / (current ** 2) * 1000.0) if current else 0.0
            est_new_J = peak_J_v * (v_count / float(new_n))

            score = min(
                100.0,
                20.0
                + (35.0 if peak_J_v >= 80.0 else 20.0 if peak_J_v >= 40.0 else 0.0)
                + (20.0 if peak_A >= 10.0 else 10.0 if peak_A >= 5.0 else 0.0)
                + (18.0 if imbalance >= 1.6 else 10.0 if imbalanced else 0.0)
                + 0.7 * min(grp_share_pct, 35.0),
            )
            sug_parts = [f'建议在 ({cx:.1f}, {cy:.1f}) mm 换层区并联增打 +{add_vias} 个同规格过孔（共 {new_n} 孔）或加大钻孔/镀铜厚度']
            if imbalanced:
                sug_parts.append('并将过孔沿电流前缘对齐均匀排布以改善分流')
            record(dict(
                category='via_bottleneck',
                category_label=CATEGORY_LABELS['via_bottleneck'],
                severity=_severity_from_score(score),
                score=round(score, 1),
                layer=None,
                x_mm=round(cx, 2),
                y_mm=round(cy, 2),
                bbox_mm=[round(b, 2) for b in bbox],
                via_indices=v_ids,
                title=(f'过孔组瓶颈（{v_count} 孔，最大电流 #{peak_current_id}={peak_A:.2f} A，'
                       f'最大 J #{peak_density_id}={peak_J_v:.0f} A/mm²）'),
                reason='；'.join(reasons) + '。',
                suggestion='，'.join(sug_parts) + '。',
                estimated_gain=(
                    f'增孔后预计该组过孔损耗降低约 {(1.0 - v_count / float(new_n)) * 100:.0f}%（-{est_dP:.3f} W，'
                    f'等效电阻 -{est_dR:.3f} mΩ），孔壁峰值 J 降至约 {est_new_J:.1f} A/mm²。'
                ),
                metrics=dict(
                    via_count=v_count,
                    peak_via_index=peak_current_id,
                    peak_via_current_index=peak_current_id,
                    peak_via_density_index=peak_density_id,
                    total_A=round(total_A, 3),
                    peak_via_A=round(peak_A, 3),
                    mean_via_A=round(mean_A, 3),
                    sharing_imbalance=round(imbalance, 3),
                    peak_via_J_A_mm2=round(peak_J_v, 2),
                    drill_mm=round(drill_mm, 3),
                    plating_um=round(plating_um, 1),
                    via_copper_W=round(grp_W, 4),
                    loss_share_pct=round(grp_share_pct, 2),
                    recommended_add_vias=int(add_vias),
                    peak_C=None if peak_v_C is None else round(peak_v_C, 2),
                ),
            ))

    # ------------------------------------------------------------------
    # 4. Thermal Spreading / Dissipation Bottleneck (Coupled Mode)
    # ------------------------------------------------------------------
    if thermal_ctx is not None:
        net = thermal_ctx['net']
        state = thermal_ctx['state']
        ambient = float(thermal_ctx['ambient'])
        limit_C = float(thermal_ctx['limit_C'])
        sources = thermal_ctx.get('sources') or []
        board_size = getattr(net, 'board_size', net.problem.board.layers * net.ny * net.nx)
        board_T = state[:board_size] + ambient
        peak_board_C = float(np.max(board_T))
        max_rise_K = peak_board_C - ambient

        if max_rise_K >= 12.0 or peak_board_C >= 0.85 * limit_C:
            # Find global board hotspot
            h_idx = int(np.argmax(board_T))
            if hasattr(net, 'mesh'):
                pos = net.location(h_idx)
                hk, hx, hy = pos['layer']-1, pos['x_mm'], pos['y_mm']
            else:
                hk, hr, hc = np.unravel_index(h_idx, (net.problem.board.layers, net.ny, net.nx))
                hx = float((hc + 0.5) * net.dx * 1000.0)
                hy = float((hr + 0.5) * net.dy * 1000.0)
            h_rise = peak_board_C - ambient

            # Inspect local electrical load & copper coverage around hotspot (±4 mm)
            rad_mm = 4.0
            in_x = np.abs(topo.x - hx) <= rad_mm
            in_y = np.abs(topo.y - hy) <= rad_mm
            local_box = np.ix_(in_y, in_x)
            if np.any(in_x) and np.any(in_y):
                local_mask = mask[hk][local_box]
                local_j_vals = jmag_grid[hk][local_box][local_mask]
                local_peak_J = float(np.max(local_j_vals)) if local_j_vals.size else 0.0
                local_cu_W = float(np.sum(loss_grid[:, :, :][np.ix_(np.arange(layers), in_y, in_x)]))
                # Total copper coverage on all layers in ±6 mm spreading zone
                sp_x = np.abs(topo.x - hx) <= 6.0
                sp_y = np.abs(topo.y - hy) <= 6.0
                total_cells_sp = max(1, int(layers * np.sum(sp_x) * np.sum(sp_y)))
                cu_fill_pct = 100.0 * float(np.sum(mask[np.ix_(np.arange(layers), sp_y, sp_x)])) / total_cells_sp
            else:
                local_peak_J = 0.0
                local_cu_W = 0.0
                cu_fill_pct = 0.0

            nearby_sources = []
            for src in sources:
                try:
                    sname, _sl, sx, sy, sw, sh, spw = src[:7]
                    if math.hypot(float(sx) - hx, float(sy) - hy) <= max(6.0, 0.6 * max(float(sw), float(sh))):
                        nearby_sources.append((str(sname), float(spw)))
                except Exception:
                    pass

            cu_share_hot = (100.0 * local_cu_W / total_copper_W) if total_copper_W > 1e-12 else 0.0
            # Trigger thermal bottleneck if:
            #  (a) local J is NOT elevated relative to network median (< 1.35×), OR
            #  (b) nearby external heat sources dominate, OR
            #  (c) surrounding copper spreading area is sparse (< 35%) with high ΔT (>= 20 K)
            modest_local_cu = (local_peak_J < 1.35 * max(median_J, 1.0)) or (cu_share_hot < 18.0 and len(nearby_sources) > 0)
            poor_spreading = (cu_fill_pct < 35.0 and h_rise >= 20.0)
            if modest_local_cu or poor_spreading or len(nearby_sources) > 0:
                reasons = [f'L{hk + 1} ({hx:.1f}, {hy:.1f}) mm 处板温达 {peak_board_C:.1f} °C（温升 +{h_rise:.1f} K）']
                if nearby_sources:
                    src_txt = '、'.join(f'{n}({p:.1f}W)' for n, p in nearby_sources[:3])
                    reasons.append(f'受邻近功率器件热源 {src_txt} 叠加影响显著')
                if modest_local_cu:
                    reasons.append(f'局部铜皮电流密度仅 {local_peak_J:.1f} A/mm²（铜耗占比 {cu_share_hot:.1f}%），并非单纯由铜耗过载引起')
                if cu_fill_pct < 40.0:
                    reasons.append(f'周边 ±6 mm 铜皮散热扩散覆盖率偏低（约 {cu_fill_pct:.0f}%）')

                r_eff_kw = h_rise / max(total_copper_W + sum(p for _, p in nearby_sources), 1e-6)
                score = min(
                    100.0,
                    25.0
                    + (35.0 if peak_board_C >= limit_C else 20.0 if peak_board_C >= 0.85 * limit_C else 0.0)
                    + (18.0 if cu_fill_pct < 30.0 else 8.0 if cu_fill_pct < 45.0 else 0.0)
                    + (12.0 if nearby_sources else 0.0),
                )
                record(dict(
                    category='thermal_bottleneck',
                    category_label=CATEGORY_LABELS['thermal_bottleneck'],
                    severity=_severity_from_score(score),
                    score=round(score, 1),
                    layer=int(hk + 1),
                    x_mm=round(hx, 2),
                    y_mm=round(hy, 2),
                    bbox_mm=[round(hx - 3.0, 2), round(hy - 3.0, 2), round(hx + 3.0, 2), round(hy + 3.0, 2)],
                    via_indices=[],
                    title=f'L{hk + 1} 散热扩散瓶颈（热点 {peak_board_C:.1f} °C / +{h_rise:.1f} K）',
                    reason='；'.join(reasons) + '。',
                    suggestion=(
                        f'建议在 L{hk + 1} ({hx:.1f}, {hy:.1f}) mm 热点区下方增加散热过孔阵、扩大内层/底层铺铜扩散面积'
                        + ('，或对该区域器件加装导热垫/散热片。' if nearby_sources else '，单纯加宽局部铜线难以显著降温。')
                    ),
                    estimated_gain=(
                        f'当前区域等效温升热阻约 {r_eff_kw:.1f} K/W；扩展双面铺铜与散热过孔后通常可降低热点温升 15%~30%（约 -{h_rise * 0.22:.1f} K）。'
                    ),
                    metrics=dict(
                        peak_C=round(peak_board_C, 2),
                        rise_K=round(h_rise, 2),
                        limit_C=round(limit_C, 2),
                        local_J_A_mm2=round(local_peak_J, 2),
                        local_copper_W=round(local_cu_W, 4),
                        copper_loss_share_pct=round(cu_share_hot, 2),
                        copper_fill_pct=round(cu_fill_pct, 1),
                        nearby_sources=[n for n, _ in nearby_sources],
                        effective_Rth_K_W=round(r_eff_kw, 2),
                    ),
                ))

    total = sum(sev_counts.values())

    # Assign stable IDs & cross-link co-existing causes within 4.5 mm
    for idx, f in enumerate(findings):
        f['id'] = f'D{idx + 1}'
        f['co_causes'] = []
    for i, a in enumerate(findings):
        for j, b in enumerate(findings):
            if i == j or a['category'] == b['category']:
                continue
            if math.hypot(a['x_mm'] - b['x_mm'], a['y_mm'] - b['y_mm']) <= 4.5:
                if b['category_label'] not in a['co_causes']:
                    a['co_causes'].append(b['category_label'])

    return dict(
        summary=dict(
            total=total,
            displayed=len(findings),
            critical=sev_counts['critical'],
            warning=sev_counts['warning'],
            info=sev_counts['info'],
            counts_by_category=counts_by_cat,
            median_J_A_mm2=round(median_J, 2),
            peak_J_A_mm2=round(peak_J, 2),
            baseline_width_mm=round(global_baseline_w, 3),
            total_copper_W=round(total_copper_W, 4),
            effective_mOhm=round(effective_mOhm, 4),
            via_loss_share_pct=round(via_loss_share_pct, 2),
        ),
        findings=findings,
        via_groups=via_groups_summary,
    )
