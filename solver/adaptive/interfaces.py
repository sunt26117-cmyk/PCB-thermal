"""Shared subfaces, through-plane links and exposed sides, in SI units."""
from dataclasses import dataclass
import numpy as np
import shapely
from pcbthermal import laminate, viawell
from .projection import copper_area, layer_islands


@dataclass
class Interfaces:
    foil: np.ndarray       # (layer, face), includes series Cu-to-resin contacts
    substrate: np.ndarray
    vertical: np.ndarray   # (gap, leaf), dielectric only
    vias: tuple            # start, end, G after eliminating the barrel nodes
    slab: np.ndarray
    sheet: np.ndarray
    capacity: np.ndarray
    layer_pairs: np.ndarray
    sides: np.ndarray      # (leaf, normal axis, sign)
    foil_copper: np.ndarray = None  # direct continuous Cu-Cu conductance; strictly 0.0 across gaps/slots
    copper_width: np.ndarray = None
    cut_rays_cache: tuple = None
    exact_width_faces: tuple = None


def _exposed(mesh):
    i, j, axis = mesh.faces.T
    delta = mesh.origin[j, axis] - mesh.origin[i, axis]
    occupied = np.zeros((len(mesh.size), 2, 2), bool)
    occupied[i, axis, (delta > 0).astype(int)] = True
    occupied[j, axis, (delta < 0).astype(int)] = True
    cell, axis, side = np.nonzero(~occupied)
    return np.column_stack((cell, axis, 2*side - 1))


class _FootprintGrid:
    """Read only the lattice pixels requested by the existing via well model."""

    def __init__(self, mesh, sheet):
        self.shape = mesh.shape
        self.sheet = sheet
        self.sizes = np.unique(mesh.size)
        self.lookup = {(y, x, size): i for i, ((x, y), size) in
                       enumerate(zip(mesh.origin, mesh.size))}

    def leaf(self, row, col):
        for size in self.sizes:
            key = (row // size * size, col // size * size, size)
            if key in self.lookup:
                return self.lookup[key]
        return None

    def __getitem__(self, key):
        cell = self.leaf(*key[-2:])
        if len(key) == 2:
            return float(cell is not None)
        return self.sheet[key[0], cell]


def _via_links(problem, mesh, sheet):
    start, end, conductance = [], [], []
    board = problem.board
    if board.layers > 1 and problem.vias:
        grid = _FootprintGrid(mesh, sheet)
        blocks, _ = viawell.build(problem, board.gap_thicknesses(), grid, grid,
                                  *mesh.pitch, *mesh.shape[::-1], 0., point_map=False)
        n = len(mesh.size)
        for rows, cols, weights, matrix in blocks:
            # Distribute each reduced layer pair as parallel positive links.
            # This preserves the well conductance for equal footprint temperatures
            # and avoids dense within-layer terms in the graph Laplacian.
            cells = [grid.leaf(r, c) for r, c in zip(rows, cols)]
            for a, b in zip(*np.nonzero(np.triu(matrix, 1))):
                start.extend(a*n + cell for cell in cells)
                end.extend(b*n + cell for cell in cells)
                conductance.extend(weights * matrix[a, b])
    return (np.asarray(start, dtype=np.intp), np.asarray(end, dtype=np.intp),
            np.asarray(conductance, dtype=float))


def _copper_intervals(polygons, axis, tangent):
    """Union of metal intervals on a normal ray, including overlapping zones."""
    intervals = []
    for polygon in polygons:
        x, y = polygon[:, axis], polygon[:, 1-axis]
        u, v = np.roll(x, 1), np.roll(y, 1)
        hit = (y > tangent) != (v > tangent)
        if hit.any():
            crossing = x[hit] + (tangent-y[hit]) * (u[hit]-x[hit]) / (v[hit]-y[hit])
            intervals.extend(np.sort(crossing).reshape(-1, 2))
    merged = []
    for start, stop in sorted(intervals, key=lambda pair: pair[0]):
        if merged and start <= merged[-1][1]:
            merged[-1][1] = max(stop, merged[-1][1])
        else:
            merged.append([start, stop])
    return merged


def cut_rays(problem, mesh):
    """Yield copper lengths in each half of four parallel rays across shared and 2:1 hanging faces.

    Includes every resin gap in series, even a gap narrower than a finest lattice cell,
    and reports a boolean continuity flag per ray so direct copper conductance is
    strictly 0.0 whenever any FR-4 gap separates the two leaf centres.
    """
    i, j, normal = mesh.faces.T
    centers = mesh.centers
    for layer, cells in mesh.cut_copper.items():
        polygons = [z.polygon for z in problem.zones if z.layer == layer and z.fill]
        if not polygons:
            continue
        touched = np.zeros(len(mesh.size), bool)
        touched[cells] = True
        for axis in (0, 1):
            faces = np.flatnonzero((normal == axis) & (touched[i] | touched[j]))
            if not faces.size:
                continue
            # j is always the finer (or equal) leaf, so (origin[j, tangent], size[j])
            # uniquely identifies the tangential span of each shared or hanging subface.
            tangent = 1 - axis
            t_origins = mesh.origin[j[faces], tangent].astype(np.int64)
            t_sizes = mesh.size[j[faces]].astype(np.int64)
            keys = (t_origins << 20) | t_sizes
            order = np.argsort(keys, kind='stable')
            sorted_keys = keys[order]
            groups = np.flatnonzero(np.diff(sorted_keys)) + 1
            for group in np.split(order, groups):
                if not group.size:
                    continue
                ids = faces[group]
                si, sj = i[ids], j[ids]
                t_orig = float(t_origins[group[0]])
                t_size = float(t_sizes[group[0]])
                width = t_size * float(mesh.pitch[tangent])
                ci, cj = centers[si, axis], centers[sj, axis]
                di = 0.5 * mesh.size[si] * float(mesh.pitch[axis])
                dj = 0.5 * mesh.size[sj] * float(mesh.pitch[axis])
                length = di + dj
                x_face = np.maximum(mesh.origin[si, axis], mesh.origin[sj, axis]) * float(mesh.pitch[axis])
                i_lo, i_hi = np.minimum(ci, x_face), np.maximum(ci, x_face)
                j_lo, j_hi = np.minimum(cj, x_face), np.maximum(cj, x_face)
                seg_lo, seg_hi = np.minimum(ci, cj), np.maximum(ci, cj)
                first = np.zeros((4, len(ids)), dtype=float)
                second = np.zeros_like(first)
                continuous = np.zeros((4, len(ids)), dtype=bool)
                for ray, offset in enumerate((0.125, 0.375, 0.625, 0.875)):
                    y = (t_orig + offset * t_size) * float(mesh.pitch[tangent])
                    for a, b in _copper_intervals(polygons, axis, y):
                        first[ray] += np.maximum(0.0, np.minimum(i_hi, b) - np.maximum(i_lo, a))
                        second[ray] += np.maximum(0.0, np.minimum(j_hi, b) - np.maximum(j_lo, a))
                        continuous[ray] |= (a <= seg_lo + 1e-15) & (b >= seg_hi - 1e-15)
                yield layer, ids, width, length, first, second, continuous


def _line_intervals_1d(geom, tangent):
    """Extract sorted disjoint (a, b) intervals along tangent axis, ignoring 0D points."""
    if geom is None or geom.is_empty:
        return []
    gtype = geom.geom_type
    out = []
    if gtype == 'LineString':
        coords = np.asarray(geom.coords, dtype=float)[:, tangent]
        a, b = float(coords.min()), float(coords.max())
        if b > a:
            out.append((a, b))
    elif hasattr(geom, 'geoms'):
        for sub in geom.geoms:
            out.extend(_line_intervals_1d(sub, tangent))
    if len(out) <= 1:
        return out
    out.sort()
    merged = [out[0]]
    for a, b in out[1:]:
        if a <= merged[-1][1] + 1e-15:
            if b > merged[-1][1]:
                merged[-1] = (merged[-1][0], b)
        else:
            merged.append((a, b))
    return merged


def _intersect_intervals_1d(a_list, b_list):
    """Total overlap length of two sorted disjoint 1D interval lists."""
    ia = ib = 0
    total = 0.0
    while ia < len(a_list) and ib < len(b_list):
        lo = max(a_list[ia][0], b_list[ib][0])
        hi = min(a_list[ia][1], b_list[ib][1])
        if hi > lo:
            total += hi - lo
        if a_list[ia][1] < b_list[ib][1]:
            ia += 1
        else:
            ib += 1
    return total


def _intersect_interval_lists(a_list, b_list):
    """Sorted disjoint interval list intersection of two interval lists."""
    ia = ib = 0
    out = []
    while ia < len(a_list) and ib < len(b_list):
        lo = max(a_list[ia][0], b_list[ib][0])
        hi = min(a_list[ia][1], b_list[ib][1])
        if hi > lo:
            out.append((lo, hi))
        if a_list[ia][1] < b_list[ib][1]:
            ia += 1
        else:
            ib += 1
    return out


def _make_tan_line(axis, normal_coord, lo_t, hi_t):
    if axis == 0:
        return shapely.LineString([(normal_coord, lo_t), (normal_coord, hi_t)])
    return shapely.LineString([(lo_t, normal_coord), (hi_t, normal_coord)])


def shared_copper_width(problem, mesh, raster_topology=None):
    """Preprocess and cache exact 1D same-island crossing copper width per (layer, face)."""
    if raster_topology is None:
        raster_topology = getattr(mesh, 'raster_topology', None)
    key = (id(problem), len(problem.zones), id(raster_topology))
    cached = getattr(mesh, '_copper_width_cache', None)
    if cached is not None and cached[0] == key:
        return cached[1], cached[2]
    board = problem.board
    i, j, normal = mesh.faces.T
    n_faces = len(i)
    pitch = mesh.pitch
    width = pitch[1 - normal] * mesh.size[j]
    cw = np.where(mesh.copper[:, i] & mesh.copper[:, j], width[None, :], 0.0).astype(float)
    exact_entries = []
    islands_map = layer_islands(problem, mesh)
    if islands_map and n_faces:
        centers = mesh.centers
        has_partial = mesh.cover is not None
        partial_leaf = (mesh.cover < 1.0) if has_partial else None
        for layer, (islands_arr, tree) in islands_map.items():
            touched = np.zeros(len(mesh.size), dtype=bool)
            cut = mesh.cut_copper.get(layer)
            if cut is not None and len(cut):
                touched[cut] = True
            if has_partial:
                touched |= partial_leaf
            cand = np.flatnonzero(touched[i] | touched[j])
            if not cand.size:
                continue
            cw[layer, cand] = 0.0
            if tree is None or not len(islands_arr):
                continue
            si, sj, ax = i[cand], j[cand], normal[cand]
            tan = 1 - ax
            x_face = np.where(ax == 0, np.maximum(mesh.origin[si, 0], mesh.origin[sj, 0]) * pitch[0],
                              np.maximum(mesh.origin[si, 1], mesh.origin[sj, 1]) * pitch[1])
            lo_t = np.where(ax == 0, mesh.origin[sj, 1] * pitch[1], mesh.origin[sj, 0] * pitch[0])
            hi_t = lo_t + width[cand]
            segs = [
                _make_tan_line(int(a), float(xf), float(lt), float(ht))
                for a, xf, lt, ht in zip(ax.tolist(), x_face.tolist(), lo_t.tolist(), hi_t.tolist())
            ]
            qf, qisl = tree.query(segs, predicate='intersects')
            if not qf.size:
                continue
            by_face = {}
            for fl, isl in zip(qf.tolist(), qisl.tolist()):
                by_face.setdefault(fl, []).append(isl)
            ex_ids, ex_wcu, ex_wt, ex_di, ex_dj = [], [], [], [], []
            for fl, isl_list in by_face.items():
                f_id = int(cand[fl])
                a = int(ax[fl])
                t = 1 - a
                xf = float(x_face[fl])
                lt, ht = float(lo_t[fl]), float(hi_t[fl])
                ci = float(centers[si[fl], a])
                cj = float(centers[sj[fl], a])
                di_f = 0.5 * float(mesh.size[si[fl]]) * float(pitch[a])
                dj_f = 0.5 * float(mesh.size[sj[fl]]) * float(pitch[a])
                delta = 1e-9 * min(di_f, dj_f)
                s_minus = _make_tan_line(a, xf - delta, lt, ht)
                s_plus = _make_tan_line(a, xf + delta, lt, ht)
                s_ci = _make_tan_line(a, ci, lt, ht)
                s_cj = _make_tan_line(a, cj, lt, ht)
                w_cross = 0.0
                pure_straight = True
                for isl in isl_list:
                    poly = islands_arr[isl]
                    iv_m = _line_intervals_1d(poly.intersection(s_minus), t)
                    iv_p = _line_intervals_1d(poly.intersection(s_plus), t)
                    iv_mp = _intersect_interval_lists(iv_m, iv_p)
                    w_mp = sum(b - lo for lo, b in iv_mp)
                    w_cross += w_mp
                    if pure_straight:
                        iv_ci = _line_intervals_1d(poly.intersection(s_ci), t)
                        iv_cj = _line_intervals_1d(poly.intersection(s_cj), t)
                        tol = 1e-12 * max(ht - lt, 1e-12)
                        if (abs(_intersect_intervals_1d(iv_ci, iv_m) - w_mp) > tol or
                                abs(_intersect_intervals_1d(iv_cj, iv_p) - w_mp) > tol or
                                abs(sum(b - lo for lo, b in iv_m) - w_mp) > tol or
                                abs(sum(b - lo for lo, b in iv_p) - w_mp) > tol or
                                abs(sum(b - lo for lo, b in iv_ci) - w_mp) > tol or
                                abs(sum(b - lo for lo, b in iv_cj) - w_mp) > tol):
                            pure_straight = False
                if w_cross <= 1e-15 * max(ht - lt, 1e-12):
                    w_cross = 0.0
                cw[layer, f_id] = w_cross
                if pure_straight:
                    ex_ids.append(f_id)
                    ex_wcu.append(w_cross)
                    ex_wt.append(ht - lt)
                    ex_di.append(di_f)
                    ex_dj.append(dj_f)
            if ex_ids:
                exact_entries.append((
                    layer,
                    np.asarray(ex_ids, dtype=np.intp),
                    np.asarray(ex_wcu, dtype=float),
                    np.asarray(ex_wt, dtype=float),
                    np.asarray(ex_di, dtype=float),
                    np.asarray(ex_dj, dtype=float),
                ))
    if raster_topology is not None and n_faces:
        # Raster copper uses the topology-corrected face intervals: blocked
        # and different-island intervals contribute zero, while the remaining
        # intervals keep their exact overlap length.  The 1D straight-through
        # effective conductance is the same parallel copper/resin model used
        # for straight vector faces; slanted fine copper is refined in 2B.
        rw = raster_topology.face_crossing_widths(mesh)
        a = normal
        half = pitch[a] / 2.0
        di_all = half * mesh.size[i]
        dj_all = half * mesh.size[j]
        width_all = pitch[1 - a] * mesh.size[j]
        all_ids = np.arange(n_faces, dtype=np.intp)
        for layer in raster_topology.source_layers:
            cw[layer, :] = rw[layer]
            exact_entries.append((
                int(layer), all_ids,
                np.asarray(rw[layer], dtype=float),
                np.asarray(width_all, dtype=float),
                np.asarray(di_all, dtype=float),
                np.asarray(dj_all, dtype=float),
            ))
    if mesh.face_aperture is not None:
        cw = cw * mesh.face_aperture[None, :]
        cw[:, mesh.face_aperture <= 0.0] = 0.0
    exact_tuple = tuple(exact_entries)
    mesh._copper_width_cache = (key, cw, exact_tuple)
    return cw, exact_tuple


def apply_exact_width(mesh, exact_entries, foil, foil_copper, thickness, k, copper_k):
    """Apply exact 1D straight-crossing copper/resin parallel conductance without Shapely calls."""
    if not exact_entries:
        return
    i, j, _ = mesh.faces.T
    for layer, ids, w_cu, w_tot, di, dj in exact_entries:
        w_res = np.maximum(0.0, w_tot - w_cu)
        g_cu = thickness[layer] * w_cu / (di / copper_k[layer, i[ids]] + dj / copper_k[layer, j[ids]])
        g_res = thickness[layer] * w_res / ((di + dj) / k[layer])
        foil[layer, ids] = g_cu + g_res
        if foil_copper is not None:
            foil_copper[layer, ids] = np.where(w_cu > 0.0, g_cu, 0.0)


def apply_cut_rays(mesh, rays, foil, thickness, k, copper_k, foil_copper=None):
    """Put metal and resin in series per ray, then sum in parallel."""
    i, j, _ = mesh.faces.T
    for entry in rays:
        if len(entry) == 7:
            layer, ids, width, length, first, second, continuous = entry
        else:
            layer, ids, width, length, first, second = entry
            continuous = np.maximum(0.0, length - (first + second)) <= 0.0
        resin = np.maximum(0.0, length - (first + second))
        resistance = (first / copper_k[layer, i[ids]] + second / copper_k[layer, j[ids]]
                      + resin / k[layer])
        g_ray = thickness[layer] * width / (4.0 * resistance)
        foil[layer, ids] = g_ray.sum(axis=0)
        if foil_copper is not None:
            foil_copper[layer, ids] = np.where(continuous, g_ray, 0.0).sum(axis=0)


def interfaces(problem, mesh, metal_area=None):
    board = problem.board
    mat = board.materials
    slab = board.slab_thicknesses()
    thickness = np.asarray(board.copper_thickness)
    k, rho_cp = board.layer_laminate()
    gap = board.gap_thicknesses()
    kz = board.gap_properties()[0]
    lam = laminate.nodes(board)
    if lam is not None and metal_area is not None:
        lam = laminate.nodes(board, laminate.n_for_gap(slab[0]-thickness[0], *laminate.parameters()))
    if lam is not None:
        slab = np.r_[lam.copper_slab, lam.slabs]
        thickness = np.pad(thickness, (0, lam.count))
        k = np.r_[k, np.full(lam.count, lam.k_inplane)]
        rho_cp = np.r_[rho_cp, np.full(lam.count, lam.rho_cp)]
        gap = np.full(lam.count, lam.gap)
        kz = np.full(lam.count, lam.k_through)
    if np.any(slab < thickness) or np.any(gap <= 0):
        raise ValueError('Invalid stack-up thickness')
    cu = np.pad(mesh.copper, ((0, len(slab)-board.layers), (0, 0)))
    metal = cu * thickness[:, None]
    dielectric = slab[:, None] - metal
    capacity = mesh.area * (metal * mat.rho_copper * mat.cp_copper + dielectric * rho_cp[:, None])
    has_raster = getattr(mesh, 'raster_topology', None) is not None
    if metal_area is None and (mesh.cut_copper or has_raster):
        exact_cu = copper_area(problem, mesh)
        cu_t = thickness[:board.layers, None]
        capacity[:board.layers] = (
            exact_cu * cu_t * mat.rho_copper * mat.cp_copper
            + (mesh.area[None, :] * slab[:board.layers, None] - exact_cu * cu_t) * rho_cp[:board.layers, None]
        )
    sheet = metal * mat.k_copper + dielectric * k[:, None]

    i, j, axis = mesh.faces.T
    half = mesh.pitch[axis] / 2
    di, dj = half * mesh.size[i], half * mesh.size[j]
    width = mesh.pitch[1-axis] * mesh.size[j]
    # Each leaf is uniform at the resolved mask scale. Resistances in each
    # channel add normally, the two channels conduct in parallel.
    foil_k = np.where(cu, mat.k_copper, k[:, None])
    foil = thickness[:, None] * width / (di/foil_k[:, i] + dj/foil_k[:, j])
    foil_copper = np.where(cu[:, i] & cu[:, j], foil, 0.0)
    cw, exact_span = shared_copper_width(problem, mesh, getattr(mesh, 'raster_topology', None))
    rays = tuple(cut_rays(problem, mesh)) if mesh.cut_copper else ()
    cu_k_full = np.broadcast_to(mat.k_copper, cu.shape)
    if rays:
        apply_cut_rays(mesh, rays, foil, thickness, k, cu_k_full, foil_copper=foil_copper)
    if exact_span:
        apply_exact_width(mesh, exact_span, foil, foil_copper, thickness, k, cu_k_full)
    foil_copper[:board.layers] = np.where(cw > 0.0, foil_copper[:board.layers], 0.0)
    substrate = (k * (slab-thickness))[:, None] * width / (di+dj)
    vertical = (kz/gap)[:, None] * mesh.area
    vias = _via_links(problem, mesh, sheet)
    pairs = [(a, a+1) for a in range(len(gap))]
    if metal_area is not None and lam is not None:
        capacity[0] += ((metal_area[0]-cu[0]*mesh.area)*thickness[0]
                        * (mat.rho_copper*mat.cp_copper-rho_cp[0]))
        vertical[0] = kz[0]*mesh.area/(gap[0]+(1-metal_area[0]/mesh.area)*thickness[0]/2)
    elif metal_area is not None:
        # Split each thick gap on the shared XY forest. Keep board layers first
        # so electrical, heater and Cauer indices stay independent of the stack.
        fill = metal_area / mesh.area
        capacity = (slab[:, None]*mesh.area*rho_cp[:, None]
                    + thickness[:, None]*metal_area*(mat.rho_copper*mat.cp_copper-rho_cp[:, None]))
        bare = (1-fill)*thickness[:, None]/2
        pairs, conductances, interiors = [], [], []
        _, kxy, specific = board.gap_properties()
        for a, d in enumerate(gap):
            count = laminate.n_for_gap(d, *laminate.parameters())
            if not board.h_side and np.all(fill[a:a+2] >= laminate.BARE):
                count = 1
            step = d/count
            move = (d-step)/2
            slab[a:a+2] -= move
            capacity[a:a+2] -= specific[a]*move*mesh.area
            substrate[a:a+2] -= kxy[a]*move*width/(di+dj)
            sheet[a:a+2] -= kxy[a]*move
            prev = a
            for sub in range(count):
                last = sub == count-1
                nxt = a+1 if last else board.layers+len(interiors)
                if not last:
                    interiors.append((step, kxy[a], specific[a]))
                distance = step + (bare[a] if sub == 0 else 0.) + (bare[a+1] if last else 0.)
                pairs.append((prev, nxt))
                conductances.append(kz[a]*mesh.area/distance)
                prev = nxt
        vertical = np.stack(conductances)
        if interiors:
            th, conductivity, density = np.asarray(interiors).T
            extra = (th*conductivity)[:, None]
            slab = np.r_[slab, th]
            capacity = np.vstack((capacity, (th*density)[:, None]*mesh.area))
            sheet = np.vstack((sheet, np.broadcast_to(extra, (len(th), len(mesh.size)))))
            substrate = np.vstack((substrate, extra*width/(di+dj)))
            foil = np.pad(foil, ((0, len(th)), (0, 0)))
            foil_copper = np.pad(foil_copper, ((0, len(th)), (0, 0)))
    if mesh.face_aperture is not None:
        foil = foil * mesh.face_aperture[None, :]
        foil_copper = foil_copper * mesh.face_aperture[None, :]
        substrate = substrate * mesh.face_aperture[None, :]
    return Interfaces(foil, substrate, vertical, vias, slab, sheet, capacity,
                      np.asarray(pairs, dtype=np.intp).reshape(-1, 2), _exposed(mesh),
                      foil_copper=foil_copper, copper_width=cw,
                      cut_rays_cache=rays, exact_width_faces=exact_span)
