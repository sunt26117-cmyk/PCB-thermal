"""Shared subfaces, through-plane links and exposed sides, in SI units."""
from dataclasses import dataclass
import numpy as np
import shapely
from pcbthermal import laminate, viawell
from .projection import copper_area, layer_islands, problem_fingerprint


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
    fill: np.ndarray = None          # copper fraction per leaf, rows bottom-up
    via_records: dict = None
    gray_corners: tuple = ()  # thermal correction at verified native corner endpoints
    raster_contacts: tuple = ()  # one copper half-cell in series with one bare half-cell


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


def _touches_patch(fine, via, pitch, scale):
    """Cover the barrel footprint and the longest actual rim ray on either raster."""
    ray = max(viawell.rim_sampling(p)[1]*p for p in (pitch*1e-3, pitch*1e-3/scale))
    diameter = via.diameter*1000
    reach = max(diameter+2*pitch, diameter/2+ray*1000)
    centre = np.array([via.x, via.y])*1000
    lo = np.maximum(np.floor((centre-reach)/pitch).astype(int), 0)
    hi = np.floor((centre+reach)/pitch).astype(int)+1
    return fine[lo[1]:hi[1], lo[0]:hi[0]].any()


def _patch_wells(problem, mesh, grid, records):
    """Assemble each barrel once, at its local resolution.

    A barrel touching a finer leaf or the artwork seam uses the fine lattice
    for the entire well. Carry the original via indices into the diagnostics.
    """
    from copy import copy
    scale = mesh.patch_scale
    fine = mesh.source_edge_mask.copy()
    x, y = (mesh.origin[mesh.size < scale] // scale).T
    fine[y, x] = True
    parent_grid = copy(grid)
    parent_grid.shape = fine.shape
    parent_grid.leaf = lambda row, col: grid.leaf(row*scale, col*scale)
    coarse, local = [], []
    p = mesh.contact_parent.pitch
    for i, via in enumerate(problem.vias):
        (local if _touches_patch(fine, via, p, scale) else coarse).append(i)
    mesh.patch_status.update(fine_vias=len(local), exterior_vias=len(coarse))
    for group, view, step in ((coarse, parent_grid, scale), (local, grid, 1)):
        if not group:
            continue
        sub = copy(problem)
        sub.vias = [problem.vias[i] for i in group]
        if step > 1:
            sub.imported = mesh.contact_parent.problem.imported
        part = {} if records is not None else None
        blocks, _ = viawell.build(sub, problem.board.gap_thicknesses(), view, view,
                                  *(mesh.pitch*step), *view.shape[::-1], 0.,
                                  point_map=False, records=part)
        if part is not None:
            for key, ((rows, cols, weights), gap, well, shares) in part.items():
                records[group[key]] = ((rows*step, cols*step, weights), gap, well, shares)
        for rows, cols, weights, matrix in blocks:
            yield rows*step, cols*step, weights, matrix


def _via_links(problem, mesh, sheet, records=None):
    start, end, conductance = [], [], []
    board = problem.board
    if board.layers > 1 and problem.vias:
        grid = _FootprintGrid(mesh, sheet)
        if hasattr(mesh, 'patch_scale'):
            blocks = list(_patch_wells(problem, mesh, grid, records))
        else:
            blocks, _ = viawell.build(problem, board.gap_thicknesses(), grid, grid,
                                      *mesh.pitch, *mesh.shape[::-1], 0., point_map=False, records=records)
        n = len(mesh.size)
        if records is not None:
            for key, ((rows, cols, weights), gap, well, shares) in records.items():
                leaves = np.array([grid.leaf(r, c) for r, c in zip(rows, cols)], dtype=np.intp)
                records[key] = ((leaves, None, weights), gap, well, shares)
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
    key = (problem_fingerprint(problem), getattr(raster_topology, 'signature', None))
    cached = getattr(mesh, '_copper_width_cache', None)
    if cached is not None and cached[0] == key:
        return cached[1], cached[2]
    board = problem.board
    i, j, normal = mesh.faces.T
    n_faces = len(i)
    pitch = mesh.pitch
    half_all = pitch[normal] / 2.0
    di_all = half_all * mesh.size[i]
    dj_all = half_all * mesh.size[j]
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
            by_face = {}
            for fl, isl in zip(qf.tolist(), qisl.tolist()):
                by_face.setdefault(fl, []).append(isl)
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
                w_cross = 0.0
                for isl in isl_list:
                    poly = islands_arr[isl]
                    iv_m = _line_intervals_1d(poly.intersection(s_minus), t)
                    iv_p = _line_intervals_1d(poly.intersection(s_plus), t)
                    iv_mp = _intersect_interval_lists(iv_m, iv_p)
                    w_mp = sum(b - lo for lo, b in iv_mp)
                    w_cross += w_mp
                if w_cross <= 1e-15 * max(ht - lt, 1e-12):
                    w_cross = 0.0
                cw[layer, f_id] = min(w_cross, ht - lt)
            # Faces with continuous copper get the exact face-interval width.
            # Faces with w_cu == 0 are gaps that keep their cut_rays series
            # copper/resin conductance; overwriting them with a resin-only
            # face would lose the copper half-cell resistances.
            selected = cand[cw[layer, cand] > 0.0]
            if selected.size:
                exact_entries.append((
                    layer,
                    np.asarray(selected, dtype=np.intp),
                    np.asarray(cw[layer, selected], dtype=float),
                    np.asarray(width[selected], dtype=float),
                    np.asarray(di_all[selected], dtype=float),
                    np.asarray(dj_all[selected], dtype=float),
                ))
    if raster_topology is not None and n_faces:
        # Raster copper uses the topology-corrected face intervals: blocked
        # and different-island intervals contribute zero, while the remaining
        # intervals keep their exact overlap length.  The 1D straight-through
        # effective conductance is the same parallel copper/resin model used
        # for straight vector faces; slanted fine copper is refined in 2B.
        rw = raster_topology.face_crossing_widths(mesh)
        from stage_archive import current
        archive = current()
        if archive is not None:
            archive.mesh(raster_topology, mesh, rw)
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


def _contact_views(mesh):
    """Partition contact corrections by native artwork, keeping face IDs."""
    if not hasattr(mesh, 'contact_parent'):
        yield mesh
        return
    from copy import copy
    from scipy.ndimage import binary_dilation
    scale = mesh.patch_scale
    x, y = (mesh.origin // scale).T
    exterior = (mesh.size >= scale) & ~mesh.source_edge_mask[y, x]
    parent = copy(mesh)
    parent.raster_topology = mesh.contact_parent
    parent.origin = mesh.origin // scale
    parent.pitch = mesh.pitch*scale
    parent.size = np.where(exterior, mesh.size//scale, 0)
    parent.patch_scale = 4
    parent.source_edge_mask = mesh.parent_edge_mask
    if parent.source_edge_mask is not None:
        parent.corner_exclude = binary_dilation(mesh.source_edge_mask, np.ones((3, 3), bool))[y, x]
    yield parent
    fine = copy(mesh)
    # Fine view also owns transitions across the resolution seam.
    fine.contact_exterior = exterior
    yield fine


def _raster_contacts(mesh, substrate, thickness, resin):
    """Resolve single Cu/resin transitions on equal, raster-aligned cells.

    A stripe is eligible only when each path from the face to a centre
    stays in one material. Blocked or ambiguous paths retain the bare
    channel. A hanging face is outside the scope of this correction.
    """
    rt = mesh.raster_topology
    if rt is None or not len(mesh.faces):
        return
    pitch = rt.pitch * .001
    i, j, axes = mesh.faces.T
    xy = (mesh.origin * mesh.pitch - [0., rt.y_origin*.001])/pitch
    side = mesh.size * mesh.pitch[0]/pitch
    aligned = (np.abs(xy - np.rint(xy)) < 1e-7).all(axis=1)
    aligned &= np.abs(mesh.size * mesh.pitch[1]/pitch - side) < 1e-7
    if mesh.cover is not None:
        aligned &= mesh.cover == 1.
    allowed = (mesh.size[i] == mesh.size[j]) & aligned[i] & aligned[j]
    if hasattr(mesh, 'contact_exterior'):
        allowed &= ~(mesh.contact_exterior[i] & mesh.contact_exterior[j])
    if mesh.face_aperture is not None:
        allowed &= mesh.face_aperture == 1.
    xy = np.rint(xy).astype(np.intp)
    # The two local refinement levels resolve up to four native pixels
    # per side. Coarser leaves and non-registered grids keep their old rule.
    for axis in (0, 1):
        for n in (1, 2, 4):
            candidates = np.flatnonzero(allowed & (axes == axis) & (abs(side[i]-n) < 1e-7))
            for start in range(0, len(candidates), 32768):
                ids = candidates[start:start+32768]
                forward = xy[i[ids], axis] < xy[j[ids], axis]
                low = np.where(forward, i[ids], j[ids])
                high = np.where(forward, j[ids], i[ids])
                x, y = xy[high, axis], xy[high, 1-axis]
                ny, nx = (rt.ny, rt.nx) if axis == 0 else (rt.nx, rt.ny)
                reach = max(1, n//2)
                ok = (x >= reach) & (x+reach <= nx) & (y >= 0) & (y+n <= ny)
                x, y, ids = x[ok], y[ok], ids[ok]
                if not len(ids):
                    continue
                for layer in rt.source_layers:
                    labels = rt.labels[layer] if axis == 0 else rt.labels[layer].T
                    blocked = rt.blocked_x[layer] if axis == 0 else rt.blocked_y[layer].T
                    ambiguous = rt.unresolved_mask[layer] if axis == 0 else rt.unresolved_mask[layer].T
                    cuts = rt.cut_pixels[layer] if axis == 0 else rt.cut_pixels[layer].T
                    counts = np.zeros((2, len(x)), dtype=np.uint8)
                    for t in range(n):
                        row = y+t
                        left, right = labels[row, x-1], labels[row, x]
                        valid = (left > 0) ^ (right > 0)
                        valid &= ~blocked[row, x-1]
                        for d in range(reach):
                            a, b = x-1-d, x+d
                            valid &= ~(ambiguous[row, a] | ambiguous[row, b] | cuts[row, a] | cuts[row, b])
                            if d:
                                valid &= (labels[row, a] == left) & (labels[row, b] == right)
                                valid &= ~(blocked[row, a] | blocked[row, b-1])
                        counts[0] += valid & (left > 0)
                        counts[1] += valid & (right > 0)
                    aspect = mesh.pitch[1-axis]/mesh.pitch[axis]
                    for count, nodes in zip(counts, (low, high)):
                        hit = count > 0
                        if np.any(hit):
                            faces = ids[hit]
                            bare = substrate[layer, faces]/aspect + thickness[layer]*resin[layer]
                            yield layer, faces, nodes[ok][hit], count[hit]*(aspect/n), bare


def add_contact_conductance(out, contacts, thickness, resin, copper_k, reference=None):
    """Increment the existing bare stripe by its series contact correction.

    Let B be the sheet of a bare cell and D = t_Cu*(k_Cu-k_resin).
    Half-cell sheets B+D and B in series give 2*B*(B+D)/(2*B+D).
    Subtracting the bare sheet leaves B*D/(2*B+D). No direct copper
    channel is created. The retained laminate has already been reduced.
    """
    for layer, ids, nodes, ratio, bare in contacts:
        k = copper_k[layer, nodes] if copper_k.shape[1] > 1 else copper_k[layer, 0]
        diff = thickness[layer]*(k-resin[layer])
        extra = bare*diff/(2*bare+diff)
        if reference is not None:
            old = thickness[layer]*(reference-resin[layer])
            extra -= bare*old/(2*bare+old)
        out[layer, ids] += ratio*extra


def _gray_corners(mesh, substrate, thickness, resin):
    """Identify antialias tips backed by a connected corner or straight copper bank.

    A corner has two perpendicular neighbours on the same island and two
    bare neighbours. A straight edge updates only the normal resistance.
    Require four native, open faces at the tip. Reject competing islands and all topology repairs
    in the stencil, including a notch whose banks reconnect elsewhere.
    """
    selected = getattr(mesh, 'source_edge_mask', None)
    if selected is None:
        return
    rt = mesh.raster_topology
    i, j, _ = mesh.faces.T
    native = mesh.size == 1
    if mesh.cover is not None:
        native &= mesh.cover == 1.
    full = native[i] & native[j]
    if mesh.face_aperture is not None:
        full &= mesh.face_aperture == 1.
    faces = np.flatnonzero(full)
    if not faces.size:
        return
    n = len(native)
    counts = np.bincount(i[faces], minlength=n) + np.bincount(j[faces], minlength=n)
    x, y = mesh.origin.T
    scale = getattr(mesh, 'patch_scale', 4)
    centres = np.flatnonzero((counts == 4) & (x > 0) & (y > 0) &
                             (x < rt.nx-1) & (y < rt.ny-1) & selected[y//scale, x//scale])
    if hasattr(mesh, 'corner_exclude'):
        centres = centres[~mesh.corner_exclude[centres]]
    if not len(centres):
        return
    for k in rt.source_layers:
        raw, labels = rt.raw[k], rt.labels[k]
        gray = raw[y[centres], x[centres]]
        nodes = centres[(gray > 0) & (gray < 128)]
        if not len(nodes):
            continue
        r, c = y[nodes], x[nodes]
        left, right = labels[r, c-1], labels[r, c+1]
        down, up = labels[r-1, c], labels[r+1, c]
        dc = (right > 0).astype(np.intp) - (left > 0)
        dr = (up > 0).astype(np.intp) - (down > 0)
        island = labels[r+dr, c+dc]
        corner = (dc != 0) & (dr != 0)
        valid = (island > 0) & (labels[r, c] == 0) & (raw[r+dr, c+dc] == 255)
        valid &= ((left == 0) | (right == 0)) & ((down == 0) | (up == 0))
        # A degree-one tip requires a continuous bank over three adjacent
        # samples and bare resin opposite it. A single point cannot qualify.
        # A diagonal would move the second sample two cells at a board edge.
        tx, ty = np.where(corner, 0, -dr), np.where(corner, 0, dc)
        bank = (labels[r+dr+ty, c+dc+tx] == island) & (labels[r+dr-ty, c+dc-tx] == island)
        valid &= np.where(corner, (labels[r+dr, c] == island) & (labels[r, c+dc] == island)
                          & (raw[r-dr, c] == 0) & (raw[r, c-dc] == 0),
                          bank & (raw[r-dr, c-dc] == 0))
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                a, b = r+dy, c+dx
                if dy and dx:
                    # An extra diagonal is allowed only if it is directly
                    # connected through a backed side in this very stencil.
                    attached = (dy == dr) | (dx == dc)
                    valid &= (labels[a, b] == 0) | (attached & (labels[a, b] == island))
                valid &= ~(rt.cut_pixels[k, a, b] | rt.unresolved_mask[k, a, b])
                if dx < 1:
                    valid &= ~rt.blocked_x[k, a, b]
                if dy < 1:
                    valid &= ~rt.blocked_y[k, a, b]
        if not valid.any():
            continue
        # Bit 0 selects X-normal faces, bit 1 selects Y-normal faces.
        normal = np.zeros(n, np.uint8)
        normal[nodes[valid]] = (dc[valid] != 0).astype(np.uint8) + 2*(dr[valid] != 0)
        axis = mesh.faces[faces, 2]
        pick_i = (normal[i[faces]] >> axis) & 1
        pick_j = (normal[j[faces]] >> axis) & 1
        hit = (pick_i | pick_j).astype(bool)
        ids = faces[hit]
        first = pick_i[hit].astype(bool)
        tips = np.where(first, i[ids], j[ids])
        other = np.where(first, j[ids], i[ids])
        fraction = raw[y[tips], x[tips]].astype(float)/255.
        coated = labels[y[other], x[other]] > 0
        bare = substrate[k, ids] + thickness[k]*resin[k]
        yield k, ids, tips, other, fraction, coated, bare


def add_corner_conductance(out, corners, thickness, resin, copper_k, reference=None):
    """Update a local series resistance only, never the Cu-Cu channel.

    With retained bare sheet B, the last partial pixel has sheet B+F,
    F = f*t*(k_tip-k_resin). The adjacent sheet S is solid or bare.
    Subtract the existing 2*B*S/(B+S) from 2*(B+F)*S/(B+F+S).
    This gives the positive increment below. Selected faces are updated
    in pairs through the symmetric matrix, with no gray-gray links.
    """
    for k, ids, tips, other, f, coated, bare in corners:
        def increment(kt, ko):
            partial = f*thickness[k]*(kt-resin[k])
            sheet = bare + coated*thickness[k]*(ko-resin[k])
            total = bare+sheet
            return 2*partial*sheet*sheet/(total*(total+partial))
        if copper_k.shape[1] == 1:
            change = increment(copper_k[k, 0], copper_k[k, 0])
        else:
            change = increment(copper_k[k, tips], copper_k[k, other])
        if reference is not None:
            change -= increment(reference, reference)
        out[k, ids] += change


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
    fill = cu.astype(float, copy=True)
    if metal_area is None and (mesh.cut_copper or has_raster):
        exact_cu = copper_area(problem, mesh)
        fill[:board.layers] = np.clip(exact_cu / mesh.area, 0.0, 1.0)
        cu_t = thickness[:board.layers, None]
        capacity[:board.layers] = (
            exact_cu * cu_t * mat.rho_copper * mat.cp_copper
            + (mesh.area[None, :] * slab[:board.layers, None] - exact_cu * cu_t) * rho_cp[:board.layers, None]
        )
    elif metal_area is not None:
        fill[:board.layers] = np.clip(
            np.asarray(metal_area, dtype=float)[:board.layers] / mesh.area, 0.0, 1.0)
    # The sheet conductance (and therefore the via wells, the edge film and
    # the top/bottom face film) uses the resolved copper fraction, not the
    # Boolean occupancy of a leaf.
    sheet = metal * mat.k_copper + dielectric * k[:, None]
    sheet[:board.layers] = (
        thickness[:board.layers, None] * fill[:board.layers] * mat.k_copper
        + (slab[:board.layers, None] - thickness[:board.layers, None] * fill[:board.layers]) * k[:board.layers, None]
    )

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
    via_records = {}
    vias = _via_links(problem, mesh, sheet, via_records)
    pairs = [(a, a+1) for a in range(len(gap))]
    merged = getattr(mesh, 'merge_fills', None)
    if merged is not None:
        # Child paths are in parallel. Averaging their thickness first
        # biases the through-plane conductance at partial copper edges.
        parents, child_fill = merged
        child_area = mesh.area[parents]*.25
        child_bare = (1-child_fill)*thickness[:board.layers, None, None]*.5
    if metal_area is not None and lam is not None:
        capacity[0] += ((metal_area[0]-cu[0]*mesh.area)*thickness[0]
                        * (mat.rho_copper*mat.cp_copper-rho_cp[0]))
        vertical[0] = kz[0]*mesh.area/(gap[0]+(1-metal_area[0]/mesh.area)*thickness[0]/2)
        if merged is not None:
            vertical[0, parents] = kz[0]*child_area*np.sum(1./(gap[0]+child_bare[0]), axis=1)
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
            if (not board.h_side and np.all(fill[a:a+2] >= laminate.BARE)
                    and (merged is None or np.all(child_fill[a:a+2] >= laminate.BARE))):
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
                if merged is not None and (sub == 0 or last):
                    dz = step + (child_bare[a] if sub == 0 else 0.) + (child_bare[a+1] if last else 0.)
                    conductances[-1][parents] = kz[a]*child_area*np.sum(1./dz, axis=1)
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
    views = tuple(_contact_views(mesh))
    contacts = tuple(item for view in views for item in
                     _raster_contacts(view, substrate, thickness, k)) if has_raster else ()
    add_contact_conductance(foil, contacts, thickness, k, cu_k_full)
    corners = tuple(item for view in views for item in _gray_corners(view, substrate, thickness, k))
    add_corner_conductance(foil, corners, thickness, k, cu_k_full)
    if getattr(mesh, 'source_edge_detail', None) is not None:
        stats = mesh.source_edge_detail
        count = sum(len(np.unique(item[2])) for item in corners)
        stats['corner_pixels'] = sum(len(item[1])//2 for item in corners)-count
        stats['straight_pixels'] = count-stats['corner_pixels']
    if mesh.face_aperture is not None:
        foil = foil * mesh.face_aperture[None, :]
        foil_copper = foil_copper * mesh.face_aperture[None, :]
        substrate = substrate * mesh.face_aperture[None, :]
    if board.plated_slots:
        # Each XY column carries only its own share of the liner. No
        # cross-slot pair, and no additional round-via well or record.
        from pcbthermal.slotwall import footprints, thermal_terms
        planes, ids, conductance = thermal_terms(
            board, capacity, footprints(board, mesh=mesh), bottom=len(slab)-1)
        nodes = planes[:, None]*len(mesh.size) + ids
        vias = (np.append(vias[0], nodes[:-1]), np.append(vias[1], nodes[1:]),
                np.append(vias[2], conductance))
    return Interfaces(foil, substrate, vertical, vias, slab, sheet, capacity,
                      np.asarray(pairs, dtype=np.intp).reshape(-1, 2), _exposed(mesh),
                      foil_copper=foil_copper, copper_width=cw,
                      cut_rays_cache=rays, exact_width_faces=exact_span, fill=fill, via_records=via_records,
                      raster_contacts=contacts, gray_corners=corners)
