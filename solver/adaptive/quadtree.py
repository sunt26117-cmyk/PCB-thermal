"""Shared XY forest. All integer coordinates count finest pixels from the lower left."""
from dataclasses import dataclass

import numpy as np
from scipy.ndimage import binary_dilation
from scipy.spatial import cKDTree
from pcbthermal import copper, geometry


@dataclass
class Mesh:
    shape: tuple
    pitch: np.ndarray
    origin: np.ndarray
    size: np.ndarray
    copper: np.ndarray
    faces: np.ndarray  # coarse first, then fine (or equal), normal axis
    cut_copper: dict   # drawn layer -> indices of cells intersecting polygon edges
    cover: np.ndarray = None          # optional per-leaf board fraction in (0, 1]
    edge_length: np.ndarray = None    # optional per-leaf sidewall length in m
    face_aperture: np.ndarray = None  # optional per-face open fraction in (0, 1]

    @property
    def centers(self):
        return (self.origin + self.size[:, None] / 2) * self.pitch

    @property
    def area(self):
        full = self.size.astype(float)**2 * np.prod(self.pitch)
        return full if self.cover is None else full * self.cover


def _neighbors(leaves, root):
    # The smaller leaf finds a same-size or larger neighbour by ancestor lookup.
    lookup = {cell: i for i, cell in enumerate(leaves)}
    for i, (x, y, size) in enumerate(leaves):
        for axis, (u, v) in enumerate(((x, y), (y, x))):
            for edge in (u - 1, u + size):
                side = size
                while side <= root:
                    a, b = edge // side * side, v // side * side
                    key = (a, b, side) if axis == 0 else (b, a, side)
                    j = lookup.get(key)
                    if j is not None:
                        if side > size or j < i:
                            yield j, i, axis
                        break
                    side *= 2


def _children(x, y, size):
    half = size // 2
    for j in (y, y + half):
        for i in (x, x + half):
            yield i, j, half


def _balance(leaves, root, max_leaves):
    while True:
        faces = list(_neighbors(leaves, root))
        sizes = [cell[2] for cell in leaves]
        split = {j for j, i, _ in faces if sizes[j] > 2 * sizes[i]}
        if not split:
            return leaves, np.asarray(faces, dtype=np.intp).reshape(-1, 3)
        if max_leaves and len(leaves)+3*len(split) > max_leaves:
            raise ValueError('四叉树平衡加密超出内存预算')
        updated = {}
        for index, (cell, material) in enumerate(leaves.items()):
            if index in split:
                updated.update(dict.fromkeys(_children(*cell), material))
            else:
                updated[cell] = material
        leaves = updated


def _ring_edge_boxes(rings):
    """Precompute axis-aligned bounding boxes of all ring edges for fast tile skipping."""
    xlo, xhi, ylo, yhi = [], [], [], []
    ring_boxes = []
    for r in rings:
        p = np.asarray(r, dtype=float)
        if len(p) < 3:
            ring_boxes.append(None)
            continue
        q = np.roll(p, -1, axis=0)
        xlo.append(np.minimum(p[:, 0], q[:, 0]))
        xhi.append(np.maximum(p[:, 0], q[:, 0]))
        ylo.append(np.minimum(p[:, 1], q[:, 1]))
        yhi.append(np.maximum(p[:, 1], q[:, 1]))
        ring_boxes.append((p, p.min(axis=0), p.max(axis=0)))
    if not xlo:
        empty = np.empty(0, dtype=float)
        return (empty, empty, empty, empty), ring_boxes
    return (np.concatenate(xlo), np.concatenate(xhi),
            np.concatenate(ylo), np.concatenate(yhi)), ring_boxes


def build(problem, cell_mm, max_level=3, halo=2, refine=(), *, max_leaves=None, refine_radius=0., contact_boxes=()):
    """cell_mm is the maximum root pitch. refine contains extra (x,y) seeds in metres.

    Resolve imported copper at least at native pixel resolution. An input coverage
    byte >=128 means copper per the project's binary mask convention. Drawn
    polygons are rasterised at finest pixel centres; irregular board outlines,
    cutouts, routed slots and NPTH holes use exact union-safe multi-ring coverage,
    exact sidewall lengths and zero-conduction face apertures across air gaps.
    """
    if not isinstance(max_level, int) or not 0 <= max_level <= 10 or halo not in (1, 2):
        raise ValueError('Expected levels 0..10 and one or two halo rings')
    if not np.isfinite(cell_mm) or cell_mm <= 0:
        raise ValueError('Invalid cell_mm')
    board = problem.board
    root = 1 << max_level
    step = cell_mm * 1e-3 / root
    source = copper.resolve(None, problem)
    masks = {}
    if source is not None:
        step = min(step, source.pix)
        masks = {k: source.raster(k) for k in source.layers}
    extent = np.array([board.width, board.height])
    counts = np.ceil(extent / step - 1e-10).clip(min=1)
    if not np.isfinite(counts).all() or counts.max() > 2**30:
        raise ValueError('Mesh exceeds index range')
    nx, ny = map(int, counts)
    pitch = extent / counts
    rings = board.rings()
    edge_boxes, ring_boxes = _ring_edge_boxes(rings) if rings else (None, ())
    zones = [z for z in problem.zones if z.layer not in masks and z.fill]
    if any(z.fill != 1 for z in zones):
        raise ValueError('Fractional drawn copper requires a resolved mask')
    boxes = [(h.polygon.min(axis=0), h.polygon.max(axis=0)) for h in problem.heaters]
    boxes.extend(contact_boxes)
    for via in problem.vias:
        center = np.array([via.x, via.y])
        boxes.append((center - via.diameter / 2, center + via.diameter / 2))
    boxes.extend((np.asarray(p)-refine_radius, np.asarray(p)+refine_radius) for p in refine)
    bounds = np.asarray(boxes).reshape(-1, 2, 2)
    block = max(64, root)
    leaves = {}
    leaf_cover = {}
    leaf_edge = {}
    lost_edges = []
    cuts = {z.layer: set() for z in zones}

    def tile(x0, y0):
        # Include one extra pixel beyond the halo for edge detection across roots.
        pad = halo + 1
        left, bottom = max(0, x0-pad), max(0, y0-pad)
        right, top = min(nx, x0+block+pad), min(ny, y0+block+pad)
        tw, th = right - left, top - bottom
        offset = np.array([left, bottom]) * pitch
        upper = offset + np.array([tw, th]) * pitch

        tile_cover = None
        tile_edge = None
        if not rings:
            active = np.ones((th, tw), dtype=bool)
        else:
            ex0, ex1, ey0, ey1 = edge_boxes
            pad_x, pad_y = pitch[0], pitch[1]
            touches_edge = bool(np.any(
                (ex1 >= offset[0] - pad_x) & (ex0 <= upper[0] + pad_x) &
                (ey1 >= offset[1] - pad_y) & (ey0 <= upper[1] + pad_y)
            ))
            if not touches_edge:
                cx = np.array([0.5 * (offset[0] + upper[0])])
                cy = np.array([0.5 * (offset[1] + upper[1])])
                if not bool(geometry.points_in_rings(cx, cy, rings)[0]):
                    return
                active = np.ones((th, tw), dtype=bool)
            else:
                tile_cover = geometry.rings_coverage(rings, tw, th, pitch[0], pitch[1], origin=offset)
                active = tile_cover >= 0.01
                tile_edge = np.zeros((th, tw), dtype=float)
                for ri, entry in enumerate(ring_boxes):
                    if entry is None:
                        continue
                    r_poly, r_lo, r_hi = entry
                    if (r_hi[0] < offset[0] - pad_x or r_lo[0] > upper[0] + pad_x or
                            r_hi[1] < offset[1] - pad_y or r_lo[1] > upper[1] + pad_y):
                        continue
                    tile_edge += geometry.edge_length_per_cell(
                        r_poly - offset, tw, th, pitch[0], pitch[1], hole=(ri > 0)
                    )
                # Record perimeter that landed on dropped sliver cells inside this tile's owned domain.
                own_r0, own_r1 = y0 - bottom, min(ny, y0 + block) - bottom
                own_c0, own_c1 = x0 - left, min(nx, x0 + block) - left
                lost = (tile_edge[own_r0:own_r1, own_c0:own_c1] > 0.0) & ~active[own_r0:own_r1, own_c0:own_c1]
                if np.any(lost):
                    lr, lc = np.nonzero(lost)
                    for r_i, c_i in zip(lr, lc):
                        lost_edges.append((
                            (x0 + int(c_i) + 0.5) * pitch[0],
                            (y0 + int(r_i) + 0.5) * pitch[1],
                            float(tile_edge[own_r0 + int(r_i), own_c0 + int(c_i)]),
                        ))

        x, y = np.meshgrid((np.arange(left, right) + .5) * pitch[0],
                           (np.arange(bottom, top) + .5) * pitch[1])
        cu = np.zeros((board.layers, th, tw), bool)
        for k, mask in masks.items():
            row = ((board.height-y) / source.pix).astype(np.intp)
            col = (x / source.pix).astype(np.intp)
            ok = (row >= 0) & (row < mask.shape[0]) & (col >= 0) & (col < mask.shape[1])
            cu[k, ok] = mask[row[ok], col[ok]] >= 128
        seed = np.zeros_like(active)
        if tile_cover is not None:
            seed |= (tile_cover > 0.0) & (tile_cover < 1.0)
            seed |= tile_edge > 0.0
        for z in zones:
            if (z.polygon.min(axis=0) >= upper).any() or (z.polygon.max(axis=0) <= offset).any():
                continue
            cu[z.layer] |= geometry.points_in_polygon(x, y, z.polygon)
            # A narrow gap can fall between two occupied pixel centres.
            # Force these cells and their halo to the finest level even then.
            fraction = geometry.exact_coverage(z.polygon-offset, tw, th, *pitch)
            partial = (fraction > 0) & (fraction < 1)
            seed |= partial
            for row_i, col_i in zip(*np.nonzero(partial & active)):
                cuts[z.layer].add((left+col_i, bottom+row_i, 1))
        for field in (active, *cu):
            dy, dx = field[1:] != field[:-1], field[:, 1:] != field[:, :-1]
            seed[1:] |= dy
            seed[:-1] |= dy
            seed[:, 1:] |= dx
            seed[:, :-1] |= dx
        nearby = ((bounds[:, 0] <= upper) & (bounds[:, 1] >= offset)).all(axis=1)
        for lo, hi in bounds[nearby]:
            start, end = (np.asarray(lo)-pitch/2), (np.asarray(hi)+pitch/2)
            seed |= (x >= start[0]) & (x <= end[0]) & (y >= start[1]) & (y <= end[1])
        fine = binary_dilation(seed, np.ones((3, 3), bool), iterations=halo)

        def visit(i, j, size):
            if i >= nx or j >= ny:
                return
            a, b = j-bottom, i-left
            if size > 1 and (i+size > nx or j+size > ny or fine[a:a+size, b:b+size].any()):
                for child in _children(i, j, size):
                    visit(*child)
            elif active[a, b]:
                leaves[i, j, size] = cu[:, a, b].copy()
                if tile_cover is not None and size == 1:
                    cv = float(tile_cover[a, b])
                    if cv < 1.0:
                        leaf_cover[(i, j, 1)] = cv
                    el = float(tile_edge[a, b])
                    if el > 0.0:
                        leaf_edge[(i, j, 1)] = el

        for j in range(y0, min(ny, y0+block), root):
            for i in range(x0, min(nx, x0+block), root):
                visit(i, j, root)

    for y in range(0, ny, block):
        for x in range(0, nx, block):
            tile(x, y)
            if max_leaves and len(leaves) > max_leaves:
                raise ValueError('四叉树加密超出内存预算')
    if not leaves:
        raise ValueError('Empty board at selected resolution')
    leaves, faces = _balance(leaves, root, max_leaves)
    cells = np.asarray(list(leaves), dtype=np.intp)
    index = {cell: i for i, cell in enumerate(leaves)}
    cut_copper = {}
    if any(cuts.values()):
        for layer, keys in cuts.items():
            if keys:
                cut_copper[layer] = np.array(sorted(index[cell] for cell in keys), dtype=np.intp)

    cover_arr = None
    edge_arr = None
    face_aperture = None
    if rings:
        n_leaves = len(leaves)
        cover_arr = np.ones(n_leaves, dtype=float)
        edge_arr = np.zeros(n_leaves, dtype=float)
        for key, cv in leaf_cover.items():
            idx_k = index.get(key)
            if idx_k is not None:
                cover_arr[idx_k] = cv
        for key, el in leaf_edge.items():
            idx_k = index.get(key)
            if idx_k is not None:
                edge_arr[idx_k] = el
        if lost_edges:
            centers = (cells[:, :2] + cells[:, 2:3] * 0.5) * pitch
            bnd = np.flatnonzero((cover_arr < 1.0) | (edge_arr > 0.0))
            if bnd.size == 0:
                bnd = np.arange(n_leaves, dtype=np.intp)
            tree = cKDTree(centers[bnd])
            pts = np.array([(lx, ly) for lx, ly, _ in lost_edges], dtype=float)
            d0, _ = tree.query(pts)
            tol = 1e-12 * max(float(pitch[0]), float(pitch[1]))
            for (lx, ly, length), dist in zip(lost_edges, np.atleast_1d(d0)):
                cand = tree.query_ball_point([lx, ly], r=float(dist) * (1.0 + 1e-6) + tol)
                if cand:
                    ids = bnd[np.asarray(cand, dtype=np.intp)]
                    dd = np.hypot(centers[ids, 0] - lx, centers[ids, 1] - ly)
                    best = dd <= dd.min() * (1.0 + 1e-9)
                    edge_arr[ids[best]] += length / int(best.sum())

        if len(faces):
            fi, fj, f_axis = faces.T
            ap = np.ones(len(faces), dtype=float)
            cand = (cover_arr[fi] < 1.0) | (cover_arr[fj] < 1.0) | (edge_arr[fi] > 0.0) | (edge_arr[fj] > 0.0)
            centers = (cells[:, :2] + cells[:, 2:3] * 0.5) * pitch
            # Also check any face whose center-to-center segment bbox overlaps an interior hole/slot.
            if len(ring_boxes) > 1:
                seg_xlo = np.minimum(centers[fi, 0], centers[fj, 0])
                seg_xhi = np.maximum(centers[fi, 0], centers[fj, 0])
                seg_ylo = np.minimum(centers[fi, 1], centers[fj, 1])
                seg_yhi = np.maximum(centers[fi, 1], centers[fj, 1])
                for entry in ring_boxes[1:]:
                    if entry is None:
                        continue
                    _, h_lo, h_hi = entry
                    cand |= (seg_xhi >= h_lo[0]) & (seg_xlo <= h_hi[0]) & (seg_yhi >= h_lo[1]) & (seg_ylo <= h_hi[1])

            if np.any(cand):
                for axis in (0, 1):
                    sel = np.flatnonzero(cand & (f_axis == axis))
                    if not sel.size:
                        continue
                    tangent = 1 - axis
                    si, sj = fi[sel], fj[sel]
                    coord_norm = np.maximum(cells[si, axis], cells[sj, axis]) * pitch[axis]
                    lo_t = cells[sj, tangent] * pitch[tangent]
                    hi_t = (cells[sj, tangent] + cells[sj, 2]) * pitch[tangent]
                    frac = geometry.segments_open_fraction(coord_norm, lo_t, hi_t, axis, rings, eps=1e-9 * pitch[axis])
                    lo_v = np.minimum(centers[si, axis], centers[sj, axis])
                    hi_v = np.maximum(centers[si, axis], centers[sj, axis])
                    c_fix = centers[sj, tangent]
                    blocked = geometry.axis_segments_blocked_by_rings(c_fix, lo_v, hi_v, axis, rings)
                    frac[blocked] = 0.0
                    ap[sel] = frac

            keep = ap > 0.0
            faces = faces[keep]
            face_aperture = ap[keep]
        else:
            face_aperture = np.empty(0, dtype=float)

    return Mesh((ny, nx), pitch, cells[:, :2], cells[:, 2],
                np.stack(list(leaves.values()), axis=1), faces, cut_copper,
                cover=cover_arr, edge_length=edge_arr, face_aperture=face_aperture)

