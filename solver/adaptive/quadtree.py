"""Shared XY forest. All integer coordinates count finest pixels from the lower left."""
from dataclasses import dataclass
import math

import numpy as np
from scipy.ndimage import binary_dilation
import shapely
from shapely import LineString, Point, STRtree, box as shapely_box
from shapely.ops import nearest_points, unary_union
from pcbthermal import copper, geometry, memory
from pcbthermal.raster_topology import RasterTopology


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
    extra_level: int = 0
    base_size: int = 1
    root_size: int = 1
    raster_topology: object = None
    residual_multi_island: int = 0
    omitted_faces: object = None

    @property
    def centers(self):
        return (self.origin + self.size[:, None] / 2) * self.pitch

    @property
    def area(self):
        full = self.size.astype(float)**2 * np.prod(self.pitch)
        return full if self.cover is None else full * self.cover


def _neighbors(leaves, root, nx=None, ny=None, *, balanced=False):
    # The smaller leaf finds a same-size or larger neighbour by ancestor lookup.
    lookup = {cell: i for i, cell in enumerate(leaves)}
    for i, (x, y, size) in enumerate(leaves):
        # The same-size neighbour's origin and its touching pixel have the
        # same ancestors on a dyadic lattice.
        for a, b, axis, pixel, limit in (
                (x - size, y, 0, x - 1, nx), (x + size, y, 0, x + size, nx),
                (x, y - size, 1, y - 1, ny), (x, y + size, 1, y + size, ny)):
            if limit is not None and not 0 <= pixel < limit:
                continue
            j = lookup.get((a, b, size))
            if j is not None:
                if j < i:
                    yield j, i, axis
                continue
            side = size * 2
            while side <= root:
                j = lookup.get((a // side * side, b // side * side, side))
                if j is not None:
                    yield j, i, axis
                    break
                if balanced:
                    break
                side *= 2


def _ordered_face(i, j, axis, size):
    si, sj = int(size[i]), int(size[j])
    if si > sj:
        return (i, j, axis)
    if sj > si:
        return (j, i, axis)
    return (i, j, axis) if i < j else (j, i, axis)


def _adjacent_faces_independent(mesh):
    """Enumerate touching leaf pairs from their boundary intervals, not _neighbors."""
    origin = np.asarray(mesh.origin, dtype=np.intp)
    size = np.asarray(mesh.size, dtype=np.intp)
    n = len(size)
    left, right, below, above = {}, {}, {}, {}
    for idx, (x, y, s) in enumerate(zip(origin[:, 0].tolist(), origin[:, 1].tolist(), size.tolist())):
        right.setdefault(x + s, []).append((y, y + s, idx))
        left.setdefault(x, []).append((y, y + s, idx))
        above.setdefault(y + s, []).append((x, x + s, idx))
        below.setdefault(y, []).append((x, x + s, idx))

    def pairs(a_list, b_list, axis):
        a = sorted(a_list, key=lambda row: row[0])
        b = sorted(b_list, key=lambda row: row[0])
        ia = ib = 0
        while ia < len(a) and ib < len(b):
            a0, a1, ai = a[ia]
            b0, b1, bi = b[ib]
            if max(a0, b0) < min(a1, b1):
                yield _ordered_face(ai, bi, axis, size)
            if a1 < b1:
                ia += 1
            elif b1 < a1:
                ib += 1
            else:
                ia += 1
                ib += 1

    expected = set()
    for x in set(left) & set(right):
        expected.update(pairs(left[x], right[x], 0))
    for y in set(below) & set(above):
        expected.update(pairs(below[y], above[y], 1))
    return expected


def _validate_rectangular_faces(shape, origin, size, faces):
    """Reconstruct shared edges independently of the tree and its neighbour walk."""
    ny, nx = shape
    n = len(size)
    owner = np.full(shape, -1, dtype=np.intp)
    for s in np.unique(size):
        ids = np.flatnonzero(size == s)
        x, y = origin[ids].T // s
        h, w = ny // s, nx // s
        blocks = owner[:h*s, :w*s].reshape(h, s, w, s)
        blocks[y, :, x, :] = ids[:, None, None]
    # Total area was checked on entry. Any duplicate or overlap must therefore
    # leave at least one uncovered pixel, including at non-dyadic board edges.
    if np.any(owner < 0):
        raise ValueError('Leaf overlap or hole in rectangular mesh')

    i, j, axis = faces.T
    if (np.any(i == j) or np.any(i < 0) or np.any(i >= n) or
            np.any(j < 0) or np.any(j >= n) or np.any((axis != 0) & (axis != 1))):
        raise ValueError('Invalid face entry')
    if np.any(size[i] < size[j]) or np.any(size[i] > 2 * size[j]):
        raise ValueError('2:1 balance violation or reversed face')
    if np.any((size[i] == size[j]) & (i > j)):
        raise ValueError('Equal-size face must put the lower index first')

    def pair_ids(a, b):
        return np.minimum(a, b) * n + np.maximum(a, b)

    for normal, grid in enumerate((owner, owner.T)):
        left, right = grid[:, :-1], grid[:, 1:]
        edge = left != right
        # Several pixel edges can describe one leaf face. Every such face
        # must occur exactly once on the right axis in the supplied table.
        expected = np.unique(pair_ids(left[edge], right[edge]))
        sel = axis == normal
        actual = np.sort(pair_ids(i[sel], j[sel]))
        if not np.array_equal(actual, expected):
            raise ValueError(f'Face completeness mismatch on axis {normal}')
    return True


def _validate_half_edges(shape, origin, size, faces):
    """Independently certify a sparse rectangular partition in O(leaves) space.

    On a dyadic 2:1 mesh each side consists of exactly two half-edges.
    Match each geometric contact, including both halves of a hanging face,
    and count claims separately so that duplicates cannot disappear in OR.
    A complete matching makes the covering multiplicity constant across
    every interior edge. The checked total area forces it to be one.
    """
    n = len(size)
    used = np.zeros(n, np.uint8)
    claims = 0
    for axis, limit in enumerate(shape[::-1]):
        for positive, at_edge in enumerate((origin[:, axis] == 0, origin[:, axis] + size == limit)):
            used[at_edge] |= 3 << (4*axis + 2*positive)
            claims += 2 * np.count_nonzero(at_edge)
    for start in range(0, len(faces), 65536):
        i, j, axis = faces[start:start + 65536].T
        if (np.any(i == j) or np.any(i < 0) or np.any(i >= n) or np.any(j < 0) or
                np.any(j >= n) or np.any((axis != 0) & (axis != 1))):
            raise ValueError('Invalid face entry')
        a, b = size[i], size[j]
        if np.any((a < b) | (a > 2*b) | ((a == b) & (i > j))):
            raise ValueError('2:1 balance violation or reversed face')
        normal = origin[j, axis] - origin[i, axis]
        offset = origin[j, 1-axis] - origin[i, 1-axis]
        if np.any(((normal != a) & (normal != -b)) | (offset < 0) | (offset + b > a)):
            raise ValueError('Nonadjacent face in rectangular mesh')
        # Bits 0..7 are the lower/upper halves of -X, +X, -Y, +Y.
        first = np.where(a == b, 3, 1 + (offset > 0))
        np.bitwise_or.at(used, i, (first << (4*axis + 2*(normal > 0))).astype(np.uint8))
        np.bitwise_or.at(used, j, (3 << (4*axis + 2*(normal < 0))).astype(np.uint8))
        claims += 3*len(i) + np.count_nonzero(a == b)
    if claims != 8*n or np.any(used != 255):
        raise ValueError('Duplicate or missing rectangular half-edge')
    return True


def validate_mesh_topology(mesh, *, full_rectangle=False):
    """Verify dyadic alignment, non-overlap, 2:1 balance, and complete shared faces."""
    ny, nx = mesh.shape
    origin = np.asarray(mesh.origin, dtype=np.intp)
    size = np.asarray(mesh.size, dtype=np.intp)
    faces = np.asarray(mesh.faces, dtype=np.intp).reshape(-1, 3)
    n = len(size)
    if n == 0:
        raise ValueError('Empty mesh')
    root = int(mesh.root_size) if mesh.root_size >= 1 else int(size.max())
    if np.any(size <= 0) or np.any(size > root) or np.any((size & (size - 1)) != 0):
        raise ValueError('Invalid leaf size (must be power of 2 in [1, root_size])')
    if (np.any(origin[:, 0] < 0) or np.any(origin[:, 1] < 0) or
            np.any(origin[:, 0] >= nx) or np.any(origin[:, 1] >= ny)):
        raise ValueError('Leaf origin out of bounds')
    if np.any(origin[:, 0] % size != 0) or np.any(origin[:, 1] % size != 0):
        raise ValueError('Leaf not dyadically aligned')
    if full_rectangle:
        pixels = int(nx) * int(ny)
        if (np.any(origin[:, 0] + size > nx) or np.any(origin[:, 1] + size > ny)
                or np.sum(size.astype(np.int64) ** 2) != pixels):
            raise ValueError('Leaf coverage mismatch in rectangular mesh')
        # Keep the interval sweep for cut cells or omitted faces.
        omitted = getattr(mesh, 'omitted_faces', None)
        if mesh.face_aperture is None and (omitted is None or not np.size(omitted)):
            if pixels <= 8*n and n*n <= np.iinfo(np.intp).max:
                return _validate_rectangular_faces(mesh.shape, origin, size, faces)
            return _validate_half_edges(mesh.shape, origin, size, faces)
    seen_cells = set()
    for x, y, s in zip(origin[:, 0].tolist(), origin[:, 1].tolist(), size.tolist()):
        key = (x, y, s)
        if key in seen_cells:
            raise ValueError(f'Duplicate leaf {key}')
        seen_cells.add(key)
    expected = _adjacent_faces_independent(mesh)
    for i, j, axis in expected:
        if size[i] > 2 * size[j]:
            raise ValueError(f'2:1 balance violation: sizes {size[i]} vs {size[j]}')
    omitted = getattr(mesh, 'omitted_faces', None)
    omitted_set = set()
    if omitted is not None:
        omitted_set = {tuple(int(v) for v in row) for row in np.asarray(omitted, dtype=np.intp).reshape(-1, 3)}
        if not omitted_set.issubset(expected):
            raise ValueError(f'Recorded omitted face(s) are not adjacent leaf pairs: {omitted_set - expected}')
    seen_pairs = set()
    actual = set()
    for fi, fj, f_axis in faces.tolist():
        if fi == fj or not (0 <= fi < n and 0 <= fj < n) or f_axis not in (0, 1):
            raise ValueError('Invalid face entry')
        if size[fi] < size[fj] or size[fi] > 2 * size[fj]:
            raise ValueError(f'2:1 balance violation: sizes {size[fi]} vs {size[fj]}')
        ordered = _ordered_face(fi, fj, f_axis, size)
        if ordered != (fi, fj, f_axis):
            raise ValueError(f'Face orientation must put the coarser (or lower-index equal) leaf first: {(fi, fj, f_axis)}')
        if ordered in seen_pairs:
            raise ValueError(f'Duplicate face between leaves {(fi, fj)}')
        seen_pairs.add(ordered)
        actual.add(ordered)
    if mesh.face_aperture is not None:
        if len(mesh.face_aperture) != len(faces):
            raise ValueError('face_aperture length does not match faces')
        if np.any(~np.isfinite(mesh.face_aperture)) or np.any(mesh.face_aperture < 0.0) or np.any(mesh.face_aperture > 1.0 + 1e-12):
            raise ValueError('Invalid face aperture')
    if omitted is not None:
        if actual & omitted_set:
            raise ValueError('A face is both present and recorded as omitted')
        required = expected - omitted_set
        if actual != required:
            raise ValueError(f'Face completeness mismatch: missing={required - actual}, extra={actual - required}')
    elif mesh.face_aperture is None:
        if actual != expected:
            raise ValueError(f'Face completeness mismatch: missing={expected - actual}, extra={actual - expected}')
    elif not actual.issubset(expected):
        raise ValueError(f'Unexpected face(s): {actual - expected}')
    # Verify non-overlap via ancestor lookup.
    for x, y, s in seen_cells:
        parent = s * 2
        while parent <= root:
            if (x // parent * parent, y // parent * parent, parent) in seen_cells:
                raise ValueError(f'Overlapping ancestor leaf for {(x, y, s)}')
            parent *= 2
    return True


def _children(x, y, size):
    half = size // 2
    for j in (y, y + half):
        for i in (x, x + half):
            yield i, j, half


def residual_tier_check(mesh, tier='power'):
    """Enforce the residual multi-island policy after local refinement ends."""
    count = int(getattr(mesh, 'residual_multi_island', 0) or 0)
    if count <= 0:
        return None
    msg = (f'{count} 个热叶单元在耗尽局部下潜后仍含多个铜岛；'
           '跨岛边界尚未解析')
    if str(tier).lower() == 'power':
        raise ValueError(msg + '：高功耗/主回路已阻断，请缩小单元或增加局部下潜')
    return msg + '：弱电网络已警告放行，请复核'


def _ring_segments(rings_list):
    """Extract boundary LineStrings and outward-from-solid unit normals."""
    segs = []
    normals = []
    endpoints = []
    for ring, is_hole in rings_list:
        p = np.asarray(ring, dtype=float)
        if len(p) < 3:
            continue
        # Remove closing duplicate vertex if present.
        if len(p) > 3 and np.allclose(p[0], p[-1], rtol=0.0, atol=1e-15):
            p = p[:-1]
        if len(p) < 3:
            continue
        area = geometry.polygon_area_signed(p)
        if abs(area) <= 1e-30:
            continue
        # Outer rings must be CCW (area > 0), holes CW (area < 0), so (dy, -dx)/L
        # always points outward from the solid region.
        if (not is_hole and area < 0.0) or (is_hole and area > 0.0):
            p = p[::-1]
        q = np.roll(p, -1, axis=0)
        d = q - p
        lengths = np.hypot(d[:, 0], d[:, 1])
        keep = lengths > 1e-15
        p, q, d, lengths = p[keep], q[keep], d[keep], lengths[keep]
        for a, b, vec, ln in zip(p, q, d, lengths):
            segs.append(LineString([a, b]))
            normals.append((vec[1] / ln, -vec[0] / ln))
            endpoints.append((float(a[0]), float(a[1]), float(b[0]), float(b[1])))
    return segs, np.asarray(normals, dtype=float).reshape(-1, 2), np.asarray(endpoints, dtype=float).reshape(-1, 4)


def _polygon_rings(geom):
    """Collect (ring_coords, is_hole) pairs from a Shapely Polygon/MultiPolygon/GeometryCollection."""
    out = []
    if geom is None or geom.is_empty:
        return out
    gtype = geom.geom_type
    if gtype == 'Polygon':
        out.append((np.asarray(geom.exterior.coords, dtype=float), False))
        for interior in geom.interiors:
            out.append((np.asarray(interior.coords, dtype=float), True))
    elif hasattr(geom, 'geoms'):
        for sub in geom.geoms:
            out.extend(_polygon_rings(sub))
    return out


def _narrow_gap_boxes(rings_list, domain_poly, step_base):
    """Find bboxes of narrow air slots/notches or FR-4 copper gaps strictly smaller than step_base."""
    boxes_l1 = []
    boxes_l2 = []
    if domain_poly is None or domain_poly.is_empty or not rings_list:
        return boxes_l1, boxes_l2
    segs, normals, endpoints = _ring_segments(rings_list)
    if len(segs) < 2:
        return boxes_l1, boxes_l2
    thresh1 = step_base * (1.0 - 1e-6)
    thresh2 = 0.5 * step_base * (1.0 - 1e-6)
    tree = STRtree(segs)
    qa, qb = tree.query(segs, predicate='dwithin', distance=thresh1)
    mask = qa < qb
    qa, qb = qa[mask], qb[mask]
    pad = 0.25 * step_base
    vtol = 1e-12
    if hasattr(shapely, 'prepare'):
        shapely.prepare(domain_poly)
    for a, b in zip(qa.tolist(), qb.tolist()):
        ea, eb = endpoints[a], endpoints[b]
        # Consecutive edges sharing a sharp concave vertex form a V-shaped
        # notch or copper wedge; handle them before the parallel-edge test.
        shared = []
        if math.hypot(ea[0] - eb[0], ea[1] - eb[1]) <= vtol:
            shared.append((0, 0))
        if math.hypot(ea[0] - eb[2], ea[1] - eb[3]) <= vtol:
            shared.append((0, 1))
        if math.hypot(ea[2] - eb[0], ea[3] - eb[1]) <= vtol:
            shared.append((1, 0))
        if math.hypot(ea[2] - eb[2], ea[3] - eb[3]) <= vtol:
            shared.append((1, 1))
        if shared:
            if normals[a, 0] * normals[b, 0] + normals[a, 1] * normals[b, 1] < -0.5:
                a0, a1 = np.array(ea[:2]), np.array(ea[2:])
                b0, b1 = np.array(eb[:2]), np.array(eb[2:])
                la = float(np.hypot(*(a1 - a0)))
                lb = float(np.hypot(*(b1 - b0)))
                s = min(step_base, 0.999 * la, 0.999 * lb)
                if s > 0.0:
                    ia, ib = shared[0]
                    va = a0 if ia == 0 else a1
                    vb = b0 if ib == 0 else b1
                    pa = va + (a1 - a0) / la * s if ia == 0 else va + (a0 - a1) / la * s
                    pb = vb + (b1 - b0) / lb * s if ib == 0 else vb + (b0 - b1) / lb * s
                    mid = Point(0.5 * (pa[0] + pb[0]), 0.5 * (pa[1] + pb[1]))
                    if not domain_poly.contains(mid):
                        opening = float(np.hypot(*(pa - pb)))
                        if 0.0 < opening < thresh1:
                            lo = np.minimum(np.minimum(va, pa), pb) - pad
                            hi = np.maximum(np.maximum(va, pa), pb) + pad
                            if opening < thresh2:
                                boxes_l2.append((lo, hi))
                            else:
                                boxes_l1.append((lo, hi))
            continue
        # Require opposing outward normals so circle chords and ordinary corners are ignored.
        if normals[a, 0] * normals[b, 0] + normals[a, 1] * normals[b, 1] >= -0.5:
            continue
        sa, sb = segs[a], segs[b]
        d = sa.distance(sb)
        if not (0.0 < d < thresh1):
            continue
        pa, pb = nearest_points(sa, sb)
        mid = Point(0.5 * (pa.x + pb.x), 0.5 * (pa.y + pb.y))
        if domain_poly.contains(mid):
            continue
        # Compute tight overlap strip bbox between the opposing segments.
        clip_a = sa.intersection(sb.buffer(step_base, cap_style=2))
        clip_b = sb.intersection(sa.buffer(step_base, cap_style=2))
        parts = [g for g in (clip_a, clip_b) if not g.is_empty]
        if parts:
            bounds = np.array([g.bounds for g in parts], dtype=float)
            lo = bounds[:, :2].min(axis=0) - pad
            hi = bounds[:, 2:].max(axis=0) + pad
        else:
            lo = np.array([min(pa.x, pb.x) - pad, min(pa.y, pb.y) - pad], dtype=float)
            hi = np.array([max(pa.x, pb.x) + pad, max(pa.y, pb.y) + pad], dtype=float)
        if d < thresh2:
            boxes_l2.append((lo, hi))
        else:
            boxes_l1.append((lo, hi))
    return boxes_l1, boxes_l2


def _detect_narrow_features(rings, zones, step_base, max_extra_level=2):
    """Detect narrow air slots/notches, narrow copper gaps, and diagonal corner contacts."""
    if max_extra_level <= 0:
        return 0, [], []
    boxes_l1, boxes_l2 = [], []
    if rings:
        domain = geometry.board_region(rings)
        ring_pairs = [(rings[0], False)] + [(r, True) for r in rings[1:]]
        b1, b2 = _narrow_gap_boxes(ring_pairs, domain, step_base)
        boxes_l1.extend(b1)
        boxes_l2.extend(b2)
    if zones:
        by_layer = {}
        for z in zones:
            by_layer.setdefault(z.layer, []).append(shapely.Polygon(z.polygon))
        for polys in by_layer.values():
            merged = unary_union(polys)
            ring_pairs = _polygon_rings(merged)
            b1, b2 = _narrow_gap_boxes(ring_pairs, merged, step_base)
            boxes_l1.extend(b1)
            boxes_l2.extend(b2)
            # Detect zero-distance vertex-to-vertex point contacts (diagonal corner touch).
            if merged.geom_type == 'MultiPolygon' and len(merged.geoms) > 1:
                comps = list(merged.geoms)
                ctree = STRtree(comps)
                ca, cb = ctree.query(comps, predicate='dwithin', distance=1e-12)
                for a, b in zip(ca.tolist(), cb.tolist()):
                    if a >= b:
                        continue
                    inter = comps[a].intersection(comps[b])
                    if not inter.is_empty:
                        x0, y0, x1, y1 = inter.bounds
                        half = 0.5 * step_base
                        boxes_l2.append((np.array([x0 - half, y0 - half]), np.array([x1 + half, y1 + half])))
    extra = 2 if boxes_l2 else (1 if boxes_l1 else 0)
    extra = min(extra, max_extra_level)
    if extra == 1 and boxes_l2:
        boxes_l1.extend(boxes_l2)
        boxes_l2 = []
    return extra, boxes_l1, boxes_l2


def _vector_boundary_targets(zones, step_base, width, height):
    """Base cells whose box touches a drawn copper boundary (one extra level)."""
    nx_b = max(1, int(math.ceil(width / step_base - 1e-10)))
    ny_b = max(1, int(math.ceil(height / step_base - 1e-10)))
    target = np.zeros((ny_b, nx_b), dtype=np.uint8)
    by_layer = {}
    for z in zones:
        by_layer.setdefault(z.layer, []).append(shapely.Polygon(z.polygon))
    for polys in by_layer.values():
        merged = unary_union(polys)
        segs, _, _ = _ring_segments(_polygon_rings(merged))
        if not segs:
            continue
        x0, y0, x1, y1 = merged.bounds
        c0 = max(0, int(math.floor(x0 / step_base)))
        c1 = min(nx_b, int(math.ceil(x1 / step_base)))
        r0 = max(0, int(math.floor(y0 / step_base)))
        r1 = min(ny_b, int(math.ceil(y1 / step_base)))
        if c1 <= c0 or r1 <= r0:
            continue
        xs = np.arange(c0, c1) * step_base
        ys = np.arange(r0, r1) * step_base
        gx, gy = np.meshgrid(xs, ys)
        boxes = shapely_box(gx.ravel(), gy.ravel(),
                            gx.ravel() + step_base, gy.ravel() + step_base)
        tree = STRtree(segs)
        hit, _ = tree.query(boxes, predicate='intersects')
        if hit.size:
            cells = np.unique(hit).astype(np.intp)
            rr = r0 + cells // (c1 - c0)
            cc = c0 + cells % (c1 - c0)
            target[rr, cc] = np.maximum(target[rr, cc], 1)
    return target


def _copper_pixels(samples):
    """Keep corrected binary masks as-is and threshold raw coverage bytes."""
    return samples if samples.dtype == bool else samples >= 128


def _eval_cu_at(points_xy, board, source, masks, zones):
    """Evaluate boolean copper occupancy (layers, M) at arbitrary SI (x, y) points."""
    m = len(points_xy)
    cu = np.zeros((board.layers, m), dtype=bool)
    if m == 0:
        return cu
    x, y = points_xy[:, 0], points_xy[:, 1]
    for k, mask in masks.items():
        row = ((board.height - y) / source.pix).astype(np.intp)
        col = (x / source.pix).astype(np.intp)
        ok = (row >= 0) & (row < mask.shape[0]) & (col >= 0) & (col < mask.shape[1])
        cu[k, ok] = _copper_pixels(mask[row[ok], col[ok]])
    for z in zones:
        p = z.polygon
        lo, hi = p.min(axis=0), p.max(axis=0)
        cand = (x >= lo[0]) & (x <= hi[0]) & (y >= lo[1]) & (y <= hi[1])
        if np.any(cand):
            cu[z.layer, cand] |= geometry.points_in_polygon(x[cand], y[cand], p)
    return cu


def _unbalanced_leaves(leaves, root, nx, ny):
    """Find coarse leaves touching a leaf at most one quarter their size."""
    split = set()
    for x, y, size in leaves:
        first = 4 * size
        if first > root:
            continue
        # A coarse edge is aligned to its size. At most one of the two
        # opposite edges of a fine leaf can align to a multiple of 4 * size.
        for axis, u, v, limit in ((0, x, y, nx), (1, y, x, ny)):
            if u % first == 0:
                boundary, pixel = u, u - 1
            elif (u + size) % first == 0:
                boundary = pixel = u + size
            else:
                continue
            if limit is not None and not 0 <= pixel < limit:
                continue
            side = first
            while side <= root and boundary % side == 0:
                a, b = pixel // side * side, v // side * side
                cell = (a, b, side) if axis == 0 else (b, a, side)
                if cell in leaves:
                    split.add(cell)
                    break
                side *= 2
    return split


def _balance(leaves, root, max_leaves, *, nx=None, ny=None, pitch=None, sub=1,
             rings=None, leaf_cover=None, leaf_edge=None, board=None,
             source=None, masks=None, zones=None):
    while True:
        sizes = {cell[2] for cell in leaves}
        largest = min(root, max(sizes, default=root))
        split = (_unbalanced_leaves(leaves, largest, nx, ny)
                 if 4 * min(sizes, default=root) <= largest else set())
        if not split:
            faces = list(_neighbors(leaves, largest, nx=nx, ny=ny, balanced=True))
            return leaves, np.asarray(faces, dtype=np.intp).reshape(-1, 3)
        if max_leaves and len(leaves) + 3 * len(split) > max_leaves:
            raise memory.MemoryGuardError('四叉树平衡加密超出内存预算')
        updated = {}
        for cell, material in leaves.items():
            if cell not in split:
                updated[cell] = material
                continue
            x, y, size = cell
            half = size // 2
            children = list(_children(x, y, size))
            if sub > 1 and size <= sub and pitch is not None:
                had_geom = bool(rings) and (
                    (leaf_cover is not None and cell in leaf_cover) or
                    (leaf_edge is not None and cell in leaf_edge)
                )
                if had_geom:
                    origin = np.array([x, y], dtype=float) * pitch
                    c_dx, c_dy = half * float(pitch[0]), half * float(pitch[1])
                    cov2 = geometry.rings_coverage(rings, 2, 2, c_dx, c_dy, origin=origin)
                    act2 = cov2 > 0.0
                    edg2 = geometry.rings_edge_lengths(rings, 2, 2, c_dx, c_dy, act2, origin=origin)
                    if leaf_cover is not None:
                        leaf_cover.pop(cell, None)
                    if leaf_edge is not None:
                        leaf_edge.pop(cell, None)
                    kept = []
                    for r in range(2):
                        for c in range(2):
                            if not act2[r, c]:
                                continue
                            ck = (x + c * half, y + r * half, half)
                            kept.append(ck)
                            cv = float(cov2[r, c])
                            if leaf_cover is not None and cv < 1.0:
                                leaf_cover[ck] = cv
                            el = float(edg2[r, c])
                            if leaf_edge is not None and el > 0.0:
                                leaf_edge[ck] = el
                    if kept:
                        if board is not None:
                            pts = np.array([[(cx + 0.5 * half) * pitch[0], (cy + 0.5 * half) * pitch[1]]
                                            for cx, cy, _ in kept], dtype=float)
                            cu_k = _eval_cu_at(pts, board, source, masks or {}, zones or ())
                            for m_i, ck in enumerate(kept):
                                updated[ck] = cu_k[:, m_i]
                        else:
                            for ck in kept:
                                updated[ck] = material.copy()
                else:
                    if board is not None and zones:
                        pts = np.array([[(cx + 0.5 * half) * pitch[0], (cy + 0.5 * half) * pitch[1]]
                                        for cx, cy, _ in children], dtype=float)
                        cu_k = _eval_cu_at(pts, board, source, masks or {}, zones)
                        for m_i, ck in enumerate(children):
                            updated[ck] = cu_k[:, m_i]
                    else:
                        for ck in children:
                            updated[ck] = material.copy()
            else:
                for ck in children:
                    updated[ck] = material.copy()
        leaves = updated


def _ring_edge_boxes(rings):
    """Precompute axis-aligned bounding boxes and LineStrings of all ring edges."""
    xlo, xhi, ylo, yhi = [], [], [], []
    ring_boxes = []
    segs = []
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
        for a, b in zip(p, q):
            if abs(a[0] - b[0]) > 1e-15 or abs(a[1] - b[1]) > 1e-15:
                segs.append(LineString([a, b]))
    if not xlo:
        empty = np.empty(0, dtype=float)
        return (empty, empty, empty, empty), ring_boxes, None
    return (np.concatenate(xlo), np.concatenate(xhi),
            np.concatenate(ylo), np.concatenate(yhi)), ring_boxes, (STRtree(segs) if segs else None)


def _mark_boxes(grid, boxes, x_coords, y_coords):
    for lo, hi in boxes:
        if lo[0] > x_coords[-1] or hi[0] < x_coords[0] or lo[1] > y_coords[-1] or hi[1] < y_coords[0]:
            continue
        ix = (x_coords >= lo[0]) & (x_coords <= hi[0])
        iy = (y_coords >= lo[1]) & (y_coords <= hi[1])
        if np.any(ix) and np.any(iy):
            grid[np.ix_(iy, ix)] = True


def _use_raster_pyramid(nx, ny, max_leaves):
    # Keep the tiled, sparse traversal for huge empty forests. A V24 raster
    # fits in 16 MB of target sizes (32 MB for roots wider than 128 pixels).
    pixels = nx * ny
    return pixels <= 1 << 24 and (not max_leaves or pixels <= 128 * max_leaves)


def _pool2(values, op):
    """Reduce each 2x2 block, including a final unpaired row or column."""
    out = values[::2, ::2].copy()
    for child in (values[::2, 1::2], values[1::2, ::2], values[1::2, 1::2]):
        dst = out[:child.shape[0], :child.shape[1]]
        op(dst, child, out=dst)
    return out


def _split_pyramid(target, root, max_leaves):
    """Per dyadic level, keep the original split mask and its 2:1 closure."""
    ny, nx = target.shape
    requested = count = nx * ny
    levels = [(None, None)]  # unit pixels cannot split
    side = 2
    while side <= root:
        target = _pool2(target, np.minimum)
        direct = target < side
        direct[ny // side:, :] = True
        direct[:, nx // side:] = True
        # A split cell requires its four face-neighbours to stay at least
        # that fine. Carry this demand to their parents before moving up.
        previous = levels[-1][1]
        balanced = direct if previous is None else (
            direct | _pool2(binary_dilation(previous), np.logical_or))
        levels.append((direct, balanced))
        # Every complete uncut parent replaces four children, even if it
        # will itself be replaced. Partial edge blocks are always split.
        requested -= 3 * (direct.size - np.count_nonzero(direct))
        count -= 3 * (balanced.size - np.count_nonzero(balanced))
        side *= 2
    if max_leaves and requested > max_leaves:
        raise memory.MemoryGuardError('四叉树加密超出内存预算')
    if max_leaves and count > max_leaves:
        raise memory.MemoryGuardError('四叉树平衡加密超出内存预算')
    return levels, count


def _raster_leaves(shape, levels, count, pitch, board, source, masks):
    """Emit complete blocks. Balance-only children inherit their parent's material."""
    ny, nx = shape
    cells = np.empty((count, 3), np.intp)
    copper_at = np.empty((board.layers, count), bool)
    offset = 0
    for level, (_, split) in enumerate(levels):
        side = 1 << level
        if level + 1 < len(levels):
            parent = levels[level + 1][1]
            active = parent.repeat(2, 0).repeat(2, 1)[:ny // side, :nx // side]
            if split is not None:
                active &= ~split[:active.shape[0], :active.shape[1]]
        elif split is not None:
            active = ~split
        else:
            active = np.ones(shape, bool)
        y, x = np.nonzero(active)
        del active
        end = offset + len(x)
        cells[offset:end, 0] = x * side
        cells[offset:end, 1] = y * side
        cells[offset:end, 2] = side
        # The sparse traversal samples the lower-left pixel of a requested
        # leaf once, then copies that sample through all subsequent splits.
        for start in range(offset, end, 65536):
            stop = min(end, start + 65536)
            anchor = cells[start:stop, :2].copy()
            for k in range(level + 1, len(levels)):
                direct = levels[k][0]
                inherit = ~direct[anchor[:, 1] >> k, anchor[:, 0] >> k]
                if not inherit.any():
                    break
                anchor[inherit] &= -(1 << k)
            copper_at[:, start:stop] = _eval_cu_at((anchor + .5)*pitch, board, source, masks, ())
        offset = end
    if offset != count:
        raise ValueError('Rectangular leaf count mismatch')
    return cells, copper_at


def _raster_faces(shape, root, cells, copper_at):
    """Match the sparse walk's exact tile, root, child and face order.

    Within a root, subtrees occupy contiguous Morton intervals. The leaf
    containing an adjacent pixel is the last interval starting at or before
    its key. This needs no full-board grid of integer leaf IDs.
    """
    ny, nx = shape
    block = max(64, root)
    across = (nx + block - 1) // block
    spread = np.zeros(root, dtype=np.int64)
    positions = np.arange(root, dtype=np.int64)
    for k in range(root.bit_length() - 1):
        spread |= (positions & (1 << k)) << k

    def key(x, y):
        tile = (y // block) * across + x // block
        local = (y % block // root) * (block // root) + x % block // root
        return (tile.astype(np.int64) * block**2 + local * root**2
                + spread[x % root] + 2 * spread[y % root])

    keys = key(cells[:, 0], cells[:, 1])
    order = keys.argsort()
    keys = keys[order]
    cells, copper_at = cells[order], copper_at[:, order]
    size = cells[:, 2]
    neighbors = np.full((len(cells), 4), -1, np.int32)
    for start in range(0, len(cells), 65536):
        x, y, side = cells[start:start + 65536].T
        for direction, (a, b, inside) in enumerate((
                (x-1, y, x > 0), (x+side, y, x+side < nx),
                (x, y-1, y > 0), (x, y+side, y+side < ny))):
            i = np.flatnonzero(inside)
            j = np.searchsorted(keys, key(a[i], b[i]), side='right') - 1
            if np.any(size[j] > 2 * side[i]):
                raise ValueError('2:1 balance violation in raster mesh')
            take = (size[j] > side[i]) | ((size[j] == side[i]) & (j < start + i))
            neighbors[start + i[take], direction] = j[take]
    faces = np.empty((np.count_nonzero(neighbors >= 0), 3), np.intp)
    offset = 0
    for start in range(0, len(cells), 65536):
        group = neighbors[start:start + 65536]
        i, direction = np.nonzero(group >= 0)
        end = offset + len(i)
        faces[offset:end, 0] = group[i, direction]
        faces[offset:end, 1] = start + i
        faces[offset:end, 2] = direction // 2
        offset = end
    return cells, copper_at, faces


def _build_at_level(problem, step_base, max_level, extra_level, halo, refine, max_leaves,
                    refine_radius, contact_boxes, source, masks, rings, edge_boxes, ring_tree,
                    zones, boxes_l1, boxes_l2, local_targets=None, raster_seed=None, via_targets=(),
                    quadrant_targets=None, protected_base=None, base_shape=None):
    board = problem.board
    extent = np.array([board.width, board.height], dtype=float)
    if base_shape is None:
        nx_base = max(1, int(math.ceil(board.width / step_base - 1e-10)))
        ny_base = max(1, int(math.ceil(board.height / step_base - 1e-10)))
    else:
        ny_base, nx_base = base_shape
    if not np.isfinite(nx_base) or not np.isfinite(ny_base):
        raise ValueError('Mesh exceeds index range')
    sub = 1 << extra_level
    nx, ny = nx_base * sub, ny_base * sub
    if max(nx, ny) > 2**30:
        raise ValueError('Mesh exceeds index range')
    root = 1 << (max_level + extra_level)
    pitch = extent / np.array([nx, ny], dtype=float)
    boxes = [(h.polygon.min(axis=0), h.polygon.max(axis=0)) for h in problem.heaters]
    boxes.extend(contact_boxes)
    for via in problem.vias:
        center = np.array([via.x, via.y])
        boxes.append((center - via.diameter / 2, center + via.diameter / 2))
    boxes.extend((np.asarray(p) - refine_radius, np.asarray(p) + refine_radius) for p in refine)
    bounds = np.asarray(boxes, dtype=float).reshape(-1, 2, 2)
    block = max(64, root)
    leaves = {}
    leaf_cover = {}
    leaf_edge = {}
    targets = None
    if masks and not rings and not zones and _use_raster_pyramid(nx, ny, max_leaves):
        targets = np.empty((ny, nx), np.uint8 if root <= 128 else np.uint16)
        # The pyramid emits leaves in the original 64-pixel traversal order
        # independently of the halo-padded work windows used for seeding.
        if not via_targets:
            block = max(256, root)
    if local_targets is not None and not np.any(local_targets):
        local_targets = None

    def tile(x0, y0):
        # Include one extra base cell beyond the halo for edge detection across roots.
        pad = (halo + 1) * sub
        left, bottom = max(0, x0 - pad), max(0, y0 - pad)
        right, top = min(nx, x0 + block + pad), min(ny, y0 + block + pad)
        tw, th = right - left, top - bottom
        offset = np.array([left, bottom], dtype=float) * pitch
        upper = offset + np.array([tw, th], dtype=float) * pitch

        tile_cover = None
        tile_edge = None
        if not rings:
            active = np.ones((th, tw), dtype=bool)
        else:
            ex0, ex1, ey0, ey1 = edge_boxes
            pad_x, pad_y = pitch[0] * sub, pitch[1] * sub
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
                # rings_coverage already removes numerical roundoff. Keep every
                # physical sliver with its own capacity and wall.
                active = tile_cover > 0.0
                tile_edge = geometry.rings_edge_lengths(
                    rings, tw, th, *pitch, active, origin=offset)

        xs = (np.arange(left, right) + 0.5) * pitch[0]
        ys = (np.arange(bottom, top) + 0.5) * pitch[1]
        cu = np.zeros((board.layers, th, tw), bool)
        if masks:
            row = ((board.height - ys) / source.pix).astype(np.intp)
            col = (xs / source.pix).astype(np.intp)
            for k, mask in masks.items():
                rows = (row >= 0) & (row < mask.shape[0])
                cols = (col >= 0) & (col < mask.shape[1])
                if rows.all() and cols.all():
                    cu[k] = _copper_pixels(mask[np.ix_(row, col)])
                else:
                    cu[k][np.ix_(rows, cols)] = _copper_pixels(mask[np.ix_(row[rows], col[cols])])
        seed = np.zeros_like(active)
        if tile_cover is not None:
            seed |= (tile_cover > 0.0) & (tile_cover < 1.0)
            seed |= tile_edge > 0.0
        if zones:
            x, y = np.meshgrid(xs, ys)
        for z in zones:
            if (z.polygon.min(axis=0) >= upper).any() or (z.polygon.max(axis=0) <= offset).any():
                continue
            cu[z.layer] |= geometry.points_in_polygon(x, y, z.polygon)
            # A narrow gap can fall between two occupied pixel centres.
            fraction = geometry.exact_coverage(z.polygon - offset, tw, th, *pitch)
            partial = (fraction > 0) & (fraction < 1)
            seed |= partial
        for field in (active, *cu):
            dy, dx = field[1:] != field[:-1], field[:, 1:] != field[:, :-1]
            seed[1:] |= dy
            seed[:-1] |= dy
            seed[:, 1:] |= dx
            seed[:, :-1] |= dx
        nearby = ((bounds[:, 0] <= upper) & (bounds[:, 1] >= offset)).all(axis=1)
        for lo, hi in bounds[nearby]:
            start, end = (np.asarray(lo) - pitch * (0.5 * sub)), (np.asarray(hi) + pitch * (0.5 * sub))
            seed |= ((xs >= start[0]) & (xs <= end[0])) & ((ys >= start[1]) & (ys <= end[1]))[:, None]
        if raster_seed is not None:
            b_left = left // sub
            b_bot = bottom // sub
            b_right = (right + sub - 1) // sub
            b_top = (top + sub - 1) // sub
            rb = raster_seed[b_bot:b_top, b_left:b_right]
            if rb.size:
                expanded = np.repeat(np.repeat(rb, sub, axis=0), sub, axis=1)[:th, :tw]
                if expanded.shape != (th, tw):
                    padded = np.zeros((th, tw), dtype=bool)
                    padded[:expanded.shape[0], :expanded.shape[1]] = expanded
                    expanded = padded
                seed |= expanded

        if sub == 1:
            fine = binary_dilation(seed, np.ones((3, 3), bool), iterations=halo)
            if protected_base is not None:
                fine |= protected_base[bottom:top, left:right]
            target_size = None
        else:
            # Dilate standard seeds at the base-cell stride, then dive locally at narrow features.
            b_left = left // sub
            b_bot = bottom // sub
            b_right = (right + sub - 1) // sub
            b_top = (top + sub - 1) // sub
            bw, bh = b_right - b_left, b_top - b_bot
            seed_base = np.zeros((bh, bw), dtype=bool)
            sr, sc = np.nonzero(seed)
            if sr.size:
                seed_base[(bottom + sr) // sub - b_bot, (left + sc) // sub - b_left] = True
            fine_base_coarse = binary_dilation(seed_base, np.ones((3, 3), bool), iterations=halo)
            row_idx = (np.arange(bottom, top) // sub) - b_bot
            col_idx = (np.arange(left, right) // sub) - b_left
            fine_base = fine_base_coarse[np.ix_(row_idx, col_idx)]
            target_size = np.full((th, tw), root, dtype=np.int32)
            target_size[fine_base] = sub
            if quadrant_targets is not None and sub == 4:
                q = quadrant_targets[2*b_bot:2*b_top, 2*b_left:2*b_right]
                q = q.repeat(2, 0).repeat(2, 1)[:th, :tw]
                target_size[fine_base & (q == -2)] = min(root, 2*sub)
            if protected_base is not None:
                # The one-cell ring is already included. Ordinary halo and
                # optional coarsening must not change its extent or ceiling.
                marked = protected_base[b_bot:b_top, b_left:b_right]
                target_size[marked[np.ix_(row_idx, col_idx)]] = sub
            if boxes_l1:
                m1 = np.zeros((th, tw), dtype=bool)
                _mark_boxes(m1, boxes_l1, xs, ys)
                if np.any(m1):
                    m1 = binary_dilation(m1, np.ones((3, 3), bool), iterations=max(1, sub // 2))
                    target_size[m1] = np.minimum(target_size[m1], max(1, sub // 2))
            if boxes_l2:
                m2 = np.zeros((th, tw), dtype=bool)
                _mark_boxes(m2, boxes_l2, xs, ys)
                if np.any(m2):
                    m2 = binary_dilation(m2, np.ones((3, 3), bool), iterations=1)
                    target_size[m2] = 1
            if local_targets is not None:
                levels = local_targets[b_bot:b_top, b_left:b_right]
                if levels.size:
                    expanded = np.repeat(np.repeat(levels, sub, axis=0), sub, axis=1)[:th, :tw]
                    # The tile can be shorter at a non-power-of-two board edge.
                    if expanded.shape != (th, tw):
                        padded = np.zeros((th, tw), dtype=np.uint8)
                        padded[:expanded.shape[0], :expanded.shape[1]] = expanded
                        expanded = padded
                    if quadrant_targets is not None and sub == 4:
                        expanded = np.where(q >= 0, q, expanded)
                        chosen = q >= 0
                    else:
                        chosen = expanded > 0
                    if np.any(chosen):
                        clamped = np.minimum(expanded, extra_level)
                        sizes = np.maximum(1, sub >> clamped)
                        target_size[chosen] = np.minimum(target_size[chosen], sizes[chosen])
            # Intersect each finest pixel rectangle with the requested disk.
            # Only change split targets, never copper, contacts or electrical ports.
            for vx, vy, radius in via_targets:
                if (vx + radius < left * pitch[0] or vx - radius > right * pitch[0]
                        or vy + radius < bottom * pitch[1] or vy - radius > top * pitch[1]):
                    continue
                dx = np.maximum(np.abs(xs - vx) - pitch[0] / 2, 0.)
                dy = np.maximum(np.abs(ys - vy) - pitch[1] / 2, 0.)
                target_size[dy[:, None]**2 + dx**2 <= radius**2] = 1
            fine = None

        if targets is not None:
            # Use exactly the same physical targets as the cut-cell traversal.
            # Drop the halo only after it has influenced the tile's interior.
            core = targets[y0:y0+block, x0:x0+block]
            a, b = y0 - bottom, x0 - left
            region = np.s_[a:a+core.shape[0], b:b+core.shape[1]]
            core[:] = np.where(fine[region], 1, root) if sub == 1 else target_size[region]
            return

        def visit(i, j, size):
            if i >= nx or j >= ny:
                return
            a, b = j - bottom, i - left
            if sub == 1:
                should_split = size > 1 and (
                    i + size > nx or j + size > ny or fine[a:a + size, b:b + size].any())
            else:
                a1, b1 = min(th, a + size), min(tw, b + size)
                should_split = size > 1 and (
                    i + size > nx or j + size > ny or int(target_size[a:a1, b:b1].min()) < size)
            if should_split:
                for child in _children(i, j, size):
                    visit(*child)
            elif tile_cover is not None:
                a1, b1 = min(th, a + size), min(tw, b + size)
                if size == 1:
                    cv = float(tile_cover[a, b])
                    if cv <= 0.0:
                        return
                    leaves[i, j, 1] = cu[:, a, b].copy()
                    if cv < 1.0:
                        leaf_cover[(i, j, 1)] = cv
                    el = float(tile_edge[a, b])
                    if el > 0.0:
                        leaf_edge[(i, j, 1)] = el
                else:
                    cv = float(tile_cover[a:a1, b:b1].mean())
                    if cv <= 0.0:
                        return
                    leaves[i, j, size] = cu[:, a + size // 2, b + size // 2].copy()
                    if cv < 1.0:
                        leaf_cover[(i, j, size)] = cv
                    el = float(tile_edge[a:a1, b:b1].sum())
                    if el > 0.0:
                        leaf_edge[(i, j, size)] = el
            elif active[a, b]:
                leaves[i, j, size] = cu[:, a, b].copy()

        for j in range(y0, min(ny, y0 + block), root):
            for i in range(x0, min(nx, x0 + block), root):
                visit(i, j, root)

    for y in range(0, ny, block):
        for x in range(0, nx, block):
            tile(x, y)
            if max_leaves and len(leaves) > max_leaves:
                raise memory.MemoryGuardError('四叉树加密超出内存预算')
    if targets is not None:
        levels, count = _split_pyramid(targets, root, max_leaves)
        del targets
        cells, material = _raster_leaves((ny, nx), levels, count, pitch, board, source, masks)
        del levels
        cells, material, faces = _raster_faces((ny, nx), root, cells, material)
        return Mesh((ny, nx), pitch, cells[:, :2], cells[:, 2], material, faces, {},
                    extra_level=extra_level, base_size=sub, root_size=root)
    if not leaves:
        raise ValueError('Empty board at selected resolution')

    leaves, faces = _balance(
        leaves, root, max_leaves, nx=nx, ny=ny, pitch=pitch, sub=sub,
        rings=rings, leaf_cover=leaf_cover, leaf_edge=leaf_edge,
        board=board, source=source, masks=masks, zones=zones,
    )
    cells = np.asarray(list(leaves), dtype=np.intp)
    n_leaves = len(leaves)
    centers = (cells[:, :2] + cells[:, 2:3] * 0.5) * pitch
    lo_all = cells[:, :2] * pitch
    hi_all = (cells[:, :2] + cells[:, 2:3]) * pitch

    # Compute cut_copper after balancing using exact segment-vs-leaf-box checks.
    cut_copper = {}
    if zones:
        by_layer = {}
        for z in zones:
            by_layer.setdefault(z.layer, []).append(z.polygon)
        for layer, polys in by_layer.items():
            seg_list = []
            for p in polys:
                arr = np.asarray(p, dtype=float)
                if len(arr) >= 3:
                    nxt = np.roll(arr, -1, axis=0)
                    for a, b in zip(arr, nxt):
                        if abs(a[0] - b[0]) > 1e-15 or abs(a[1] - b[1]) > 1e-15:
                            seg_list.append(LineString([a, b]))
            if not seg_list:
                continue
            z_lo = np.min([p.min(axis=0) for p in polys], axis=0)
            z_hi = np.max([p.max(axis=0) for p in polys], axis=0)
            cand = np.flatnonzero(
                (hi_all[:, 0] >= z_lo[0]) & (lo_all[:, 0] <= z_hi[0]) &
                (hi_all[:, 1] >= z_lo[1]) & (lo_all[:, 1] <= z_hi[1])
            )
            if not cand.size:
                continue
            leaf_boxes = shapely_box(
                lo_all[cand, 0], lo_all[cand, 1], hi_all[cand, 0], hi_all[cand, 1]
            )
            ztree = STRtree(seg_list)
            hit_leaf, _ = ztree.query(leaf_boxes, predicate='intersects')
            if hit_leaf.size:
                cut_copper[layer] = np.sort(cand[np.unique(hit_leaf)]).astype(np.intp)

    cover_arr = None
    edge_arr = None
    face_aperture = None
    omitted_faces = None
    if rings:
        omitted_faces = np.empty((0, 3), dtype=np.intp)
        index = {cell: i for i, cell in enumerate(leaves)}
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

        if len(faces):
            fi, fj, f_axis = faces.T
            ap = np.ones(len(faces), dtype=float)
            region = geometry.board_region(rings)
            components = geometry._region_components(region)
            region_multi = region if len(components) > 1 else None
            cand = (cover_arr[fi] < 1.0) | (cover_arr[fj] < 1.0) | (edge_arr[fi] > 0.0) | (edge_arr[fj] > 0.0)
            # Check any face whose center-to-center segment box touches ANY ring edge
            # (catches concave outer notches as well as razor-thin interior slots/holes).
            if ring_tree is not None:
                seg_boxes = shapely_box(
                    np.minimum(centers[fi, 0], centers[fj, 0]),
                    np.minimum(centers[fi, 1], centers[fj, 1]),
                    np.maximum(centers[fi, 0], centers[fj, 0]),
                    np.maximum(centers[fi, 1], centers[fj, 1]),
                )
                hit_face, _ = ring_tree.query(seg_boxes, predicate='intersects')
                if hit_face.size:
                    cand[hit_face] = True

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
                    frac = np.zeros(len(sel), dtype=float)
                    for comp in components:
                        frac += geometry.segments_open_fraction(
                            coord_norm, lo_t, hi_t, axis, comp, eps=1e-9 * pitch[axis])
                    lo_v = np.minimum(centers[si, axis], centers[sj, axis])
                    hi_v = np.maximum(centers[si, axis], centers[sj, axis])
                    blocked_samples = []
                    for off in (0.125, 0.375, 0.625, 0.875):
                        c_ray = lo_t + off * (hi_t - lo_t)
                        blocked = np.zeros(len(sel), dtype=bool)
                        for comp in components:
                            blocked |= geometry.axis_segments_blocked_by_rings(
                                c_ray, lo_v, hi_v, axis, comp)
                        if region_multi is not None:
                            if axis == 0:
                                x_a, y_a, x_b, y_b = lo_v, c_ray, hi_v, c_ray
                            else:
                                x_a, y_a, x_b, y_b = c_ray, lo_v, c_ray, hi_v
                            # A cut leaf can have its centre in air while part of the
                            # cell still lies on the board; it must stay connected to
                            # the board side.  Only a ray whose two centres are both
                            # solid but whose midpoint is in a gap crosses components.
                            inside_a = shapely.contains_xy(region_multi, x_a, y_a)
                            inside_b = shapely.contains_xy(region_multi, x_b, y_b)
                            inside_mid = shapely.contains_xy(
                                region_multi, 0.5 * (x_a + x_b), 0.5 * (y_a + y_b))
                            blocked |= inside_a & inside_b & ~inside_mid
                        blocked_samples.append(blocked)
                    open_rays = np.mean([~blocked for blocked in blocked_samples], axis=0)
                    frac = np.minimum(frac, open_rays)
                    frac[frac < 1e-12] = 0.0
                    ap[sel] = frac

            keep = ap > 0.0
            omitted_faces = faces[~keep].copy()
            faces = faces[keep]
            face_aperture = ap[keep]
        else:
            face_aperture = np.empty(0, dtype=float)

    return Mesh((ny, nx), pitch, cells[:, :2], cells[:, 2],
                np.stack(list(leaves.values()), axis=1), faces, cut_copper,
                cover=cover_arr, edge_length=edge_arr, face_aperture=face_aperture,
                extra_level=extra_level, base_size=sub, root_size=root,
                omitted_faces=omitted_faces)


def _overlap_edge_targets(problem, rt, shape, boxes, pad, halo):
    """Find cut cells in source windows even when pixel centres miss a sliver.

    Only split leaf targets. The new cells are not registered image pixels:
    keep the ordinary shared-face channels and never use the 4:1 grey-tip law.
    """
    ny, nx = shape
    board = problem.board
    pitch = np.array([board.width / nx, board.height / ny])
    window = np.zeros(shape, dtype=bool)
    for lo, hi in boxes:
        left, bottom = np.maximum(0, np.floor((lo-pad)/pitch)).astype(np.intp)
        right, top = np.minimum([nx, ny], np.ceil((hi+pad)/pitch)).astype(np.intp)
        if right > left and top > bottom:
            window[bottom:top, left:right] = True

    def spans(count, spacing, pixels, origin):
        # The tree fits the actual extent. Snap shared endpoints before taking
        # floor/ceil, including cancellation in the bottom row of a cropped map.
        edges = (np.arange(count+1)*spacing*1000. - origin)/rt.pitch
        rounded = np.rint(edges)
        edges = np.where(abs(edges-rounded) <= 8*np.spacing(float(pixels)), rounded, edges)
        low = np.clip(np.floor(edges[:-1]).astype(np.intp), 0, pixels-1)
        high = np.clip(np.ceil(edges[1:]).astype(np.intp)-1, 0, pixels-1)
        return low, high

    x0, x1 = spans(nx, pitch[0], rt.nx, 0.)
    y0, y1 = spans(ny, pitch[1], rt.ny, rt.y_origin)
    uncertain = {int(item['layer'])-1 for item in getattr(rt, 'conflicts', ())
                 if item.get('unresolved') and item.get('kind') == 'gerber_subresolution'}
    mixed = np.zeros_like(window)
    # A cell spans at most five pixels on each axis. Bound gathers even when
    # the union of source windows covers the board. Repeat the last valid index
    # for shorter runs, preserving both any() and all().
    dx = np.arange(1+int((x1-x0).max()))
    dy = np.arange(1+int((y1-y0).max()))
    stride = max(1, 32768//nx)
    for start in range(0, ny, stride):
        stop = min(ny, start+stride)
        row, col = np.nonzero(window[start:stop])
        if not len(row):
            continue
        row += start
        xs = np.minimum(x0[col, None]+dx, x1[col, None])[:, None, :]
        ys = np.minimum(y0[row, None]+dy, y1[row, None])[:, :, None]
        for layer, plane in enumerate(rt.foil):
            if layer in uncertain and rt.unresolved_mask[layer, ys, xs].any():
                raise ValueError(f'第 {layer+1} 层热源窗口存在低于铜图分辨率的 Gerber 特征，'
                                 '请减小 pixel_mm 并重新核对铜间隙')
            cells = plane[ys, xs]
            mixed[row, col] |= cells.any((1, 2)) & ~cells.all((1, 2))
    if not mixed.any():
        return None, dict(active=False, reason='热源窗口内没有铜与基材交叠的基础格')
    # A single base-cell ring covers both requested fine-grid halo widths.
    selected = binary_dilation(mixed, np.ones((3, 3), bool))
    fine_mm = pitch*1000./4.
    return selected, dict(active=True, method='overlap', windows=len(boxes), halo=halo,
                          pad_mm=float(pad*1000.), pitch_mm=fine_mm.tolist(),
                          step_mm=float(fine_mm.max()), mixed_cells=int(mixed.sum()),
                          selected_cells=int(selected.sum()))


def source_edge_targets(problem, rt, base, shape, halo, refine=(), refine_radius=0.):
    """Optional copper-edge detail around heat sources.

    Base pitch and halo radii are separate. A board thickness of lateral
    spread is a geometric selection heuristic, not a temperature estimate.
    Form edge masks only in the requested windows. Include neighbours
    outside each window in the stencil to make overlapping windows agree.
    """
    def empty(reason):
        return None, dict(active=False, reason=reason)

    ny, nx = shape
    boxes = [(h.polygon.min(axis=0), h.polygon.max(axis=0)) for h in problem.heaters]
    boxes.extend((np.asarray(point)-refine_radius, np.asarray(point)+refine_radius)
                 for point in refine)
    if not boxes:
        return empty('未指定热源或加密点')
    pad = max(2*base, problem.board.total_thickness())
    if (rt is None or (rt.ny, rt.nx) != (4*ny, 4*nx) or
            abs(rt.y_origin) > 1e-9 or abs(rt.pitch*4e-3-base) > 1e-12 or
            abs(ny*base-problem.board.height) > 1e-12 or
            abs(nx*base-problem.board.width) > 1e-12):
        if rt is not None:
            ratio = base*1000./rt.pitch
            if 1. < ratio < 4. and abs(ratio-round(ratio)) > 8*np.spacing(ratio):
                return _overlap_edge_targets(problem, rt, shape, boxes, pad, halo)
        return empty('基础格需与 4 × 4 原图像素对齐，或边长为 1 至 4 个原图像素之间的非整数')
    tile = np.zeros(shape, bool)
    pad_px = halo+1
    uncertain = {int(item['layer'])-1 for item in getattr(rt, 'conflicts', ())
                 if item.get('unresolved') and item.get('kind') == 'gerber_subresolution'}
    for lo, hi in boxes:
        left, bottom = np.maximum(0, np.floor((lo-pad)/base)).astype(np.intp)
        right, top = np.minimum([nx, ny], np.ceil((hi+pad)/base)).astype(np.intp)
        if right <= left or top <= bottom:
            continue
        x0, y0 = max(0, 4*left-pad_px), max(0, 4*bottom-pad_px)
        x1, y1 = min(rt.nx, 4*right+pad_px), min(rt.ny, 4*top+pad_px)
        for layer in uncertain:
            if rt.unresolved_mask[layer, y0:y1, x0:x1].any():
                raise ValueError(f'第 {layer+1} 层热源窗口存在低于铜图分辨率的 Gerber 特征，'
                                 '请减小 pixel_mm 并重新核对铜间隙')
        edge = np.zeros((y1-y0, x1-x0), bool)
        for plane in rt.foil:
            crop = plane[y0:y1, x0:x1]
            dx = crop[:, 1:] != crop[:, :-1]
            edge[:, 1:] |= dx
            edge[:, :-1] |= dx
            dy = crop[1:] != crop[:-1]
            edge[1:] |= dy
            edge[:-1] |= dy
        edge = binary_dilation(edge, np.ones((3, 3), bool), iterations=halo)
        window = edge[4*bottom-y0:4*top-y0, 4*left-x0:4*right-x0]
        tile[bottom:top, left:right] |= window.reshape(top-bottom, 4, right-left, 4).any((1, 3))
    if not tile.any():
        return empty('热源窗口未触及铜边')
    # Fill only isolated one-cell holes surrounded by four marked faces.
    # One simultaneous pass prevents a cascade of new refinement requests.
    enclosed = (tile[1:-1, :-2] & tile[1:-1, 2:] & tile[:-2, 1:-1]
                & tile[2:, 1:-1] & ~tile[1:-1, 1:-1])
    tile[1:-1, 1:-1] |= enclosed
    return tile, dict(active=True, windows=len(boxes), pad_mm=float(pad*1000),
                      native_mm=float(rt.pitch), halo=halo, selected_cells=int(tile.sum()),
                      isolated_cells=int(enclosed.sum()))


def source_quadrants(problem, rt, base, original, mask, halo, detail, refine=(),
                     refine_radius=0., contact_boxes=()):
    """Trim only redundant source-edge splits on a registered 4:1 raster.

    A 2x2 quadrant may replace four native cells if its halo and one
    extra pixel (the opposite side of any candidate edge) are uniform
    on every layer. Bare resin on a heater layer can carry a steep
    gradient even well away from an edge. Always leave it at full detail.
    """
    detail['uniform_quadrants'] = 0
    heated = {h.layer for h in problem.heaters}
    if not heated or len(rt.source_layers) != rt.layers:
        return None
    eligible = mask & (original < 2)
    # Preserve isolated holes filled by source_edge_targets, and avoid
    # relaxing a quadrant between two dense native bands.
    eligible[1:-1, 1:-1] &= ~(mask[1:-1, :-2] & mask[1:-1, 2:]
                              & mask[:-2, 1:-1] & mask[2:, 1:-1])
    ny, nx = mask.shape

    def protect(lo, hi, pad):
        left, bottom = np.maximum(0, np.floor((lo-pad)/base)).astype(np.intp)
        right, top = np.minimum([nx, ny], np.ceil((hi+pad)/base)).astype(np.intp)
        if right > left and top > bottom:
            eligible[bottom:top, left:right] = False

    for via in problem.vias:
        center = np.array([via.x, via.y])
        protect(center, center, .5*via.diameter+halo*base)
    for point in refine:
        center = np.asarray(point)
        protect(center, center, refine_radius+max(2*base, problem.board.total_thickness()))
    for lo, hi in contact_boxes:
        protect(np.asarray(lo), np.asarray(hi), halo*base)
    if not eligible.any():
        return None

    # Keep the level-one splits formerly induced by all four sides of
    # each native base cell. Then only four-to-one replacements are possible.
    targets = original.astype(np.int8)
    targets[mask] = 2
    targets[(targets == 0) & binary_dilation(targets == 2)] = 1
    targets[targets == 0] = -1
    quadrants = targets.repeat(2, 0).repeat(2, 1)
    offset = np.arange(-halo-1, halo+3)
    trimmed = 0
    # Bound index gathers independently of the area of the source windows.
    flat = eligible.ravel()
    for start in range(0, flat.size, 1024):
        cells = np.flatnonzero(flat[start:start+1024])+start
        if not cells.size:
            continue
        by, bx = divmod(cells, nx)
        y = 2*by.repeat(4)+np.tile([0, 0, 1, 1], len(cells))
        x = 2*bx.repeat(4)+np.tile([0, 1, 0, 1], len(cells))
        inside = ((2*x >= halo+1) & (2*y >= halo+1) &
                  (2*x+halo+3 <= rt.nx) & (2*y+halo+3 <= rt.ny))
        y, x = y[inside], x[inside]
        row = 2*y[:, None, None]+offset[None, :, None]
        col = 2*x[:, None, None]+offset[None, None, :]
        ok = np.ones(len(y), bool)
        for k in rt.source_layers:
            labels = rt.labels[k, row, col]
            same = (labels == labels[:, :1, :1]).all((1, 2))
            raw = rt.raw[k, row, col]
            solid = (labels[:, 0, 0] > 0) & (raw == 255).all((1, 2))
            if k not in heated:
                solid |= (labels[:, 0, 0] == 0) & (raw == 0).all((1, 2))
            ok &= same & solid
            ok &= ~(rt.unresolved_mask[k, row, col] | rt.cut_pixels[k, row, col]).any((1, 2))
            ok &= ~rt.blocked_x[k, row, col[:, :, :-1]].any((1, 2))
            ok &= ~rt.blocked_y[k, row[:, :-1], col].any((1, 2))
        quadrants[y[ok], x[ok]] = 1
        trimmed += int(ok.sum())
    detail['uniform_quadrants'] = trimmed
    return quadrants if trimmed else None


def build(problem, cell_mm, max_level=3, halo=2, refine=(), *, max_leaves=None,
          refine_radius=0., contact_boxes=(), max_extra_level=2,
          artwork=None, raster_topology=None, allow_coarse_raster=False, via_targets=(), load_focus=None,
          raster_kernels=None, source_edge_detail=False, protect_high_loss=None, fine_seed=None, fine_required=None):
    """cell_mm is the maximum root pitch. refine contains extra (x,y) seeds in metres.

    Resolve imported copper at least at native pixel resolution. An input coverage
    byte >=128 means copper per the project's binary mask convention. Drawn
    polygons are rasterised at finest pixel centres; irregular board outlines,
    cutouts, routed slots and NPTH holes use exact union-safe multi-ring coverage,
    exact sidewall lengths and zero-conduction face apertures across air gaps.
    Narrow air slots/notches and copper gaps strictly narrower than the base
    finest pitch automatically trigger up to ``max_extra_level`` (0..2) local
    refinement levels while maintaining global 2:1 balance.

    A window may supply a boolean fine_seed on its exact (ny, nx) grid,
    including any imported topology cuts. The pitches then follow the board
    extent independently and no further subdivision is allowed. fine_required
    fixes the layer-stencil transition cells after growing the feature halo.
    """
    if not isinstance(max_level, int) or not 0 <= max_level <= 10 or halo not in (1, 2):
        raise ValueError('Expected levels 0..10 and one or two halo rings')
    if not isinstance(max_extra_level, int) or not 0 <= max_extra_level <= 2:
        raise ValueError('Expected max_extra_level in 0..2')
    if not np.isfinite(cell_mm) or cell_mm <= 0:
        raise ValueError('Invalid cell_mm')
    board = problem.board
    step_base = cell_mm * 1e-3 / (1 << max_level)
    source = copper.resolve(None, problem)
    masks = {}
    if source is not None:
        if raster_topology is None:
            raster_topology = RasterTopology(problem, artwork or {})
        if not allow_coarse_raster:
            step_base = min(step_base, source.pix)
        # Corrected topology is already binary. Reverse rows by view, so
        # sampling needs no second board-sized copy of every copper layer.
        masks = {k: np.asarray(raster_topology.foil[k], dtype=bool)[::-1] for k in source.layers}
    rings = board.rings()
    edge_boxes, _, ring_tree = _ring_edge_boxes(rings) if rings else (None, (), None)
    zones = [z for z in problem.zones if z.layer not in masks and z.fill]
    if any(z.fill != 1 for z in zones):
        raise ValueError('Fractional drawn copper requires a resolved mask')

    allowed_extra = min(max_extra_level, max(0, 10 - max_level))
    extra_level, boxes_l1, boxes_l2 = _detect_narrow_features(
        rings, zones, step_base, max_extra_level=allowed_extra
    )
    local_targets = None
    raster_seed = fine_seed
    if fine_seed is not None:
        if (fine_seed.ndim != 2 or fine_seed.dtype != bool or not fine_seed.size
                or max_extra_level or via_targets or protect_high_loss is not None):
            raise ValueError('细窗保护掩码须匹配固定的最细网格')
    elif source is not None and raster_topology is not None:
        nx_base = max(1, int(math.ceil(board.width / step_base - 1e-10)))
        ny_base = max(1, int(math.ceil(board.height / step_base - 1e-10)))
        raster_seed = raster_topology.topology_seed(
            step_base * 1000.0, board.width * 1000.0, board.height * 1000.0,
        )
        if raster_seed.shape != (ny_base, nx_base):
            fitted = np.zeros((ny_base, nx_base), dtype=bool)
            r = min(ny_base, raster_seed.shape[0])
            c = min(nx_base, raster_seed.shape[1])
            fitted[:r, :c] = raster_seed[:r, :c]
            raster_seed = fitted
    if allowed_extra > 0 and (zones or (source is not None and raster_topology is not None and allow_coarse_raster)):
        nx_base = max(1, int(math.ceil(board.width / step_base - 1e-10)))
        ny_base = max(1, int(math.ceil(board.height / step_base - 1e-10)))
        local_targets = np.zeros((ny_base, nx_base), dtype=np.uint8)
        if zones:
            vt = _vector_boundary_targets(zones, step_base, board.width, board.height)
            nr = min(ny_base, vt.shape[0])
            nc = min(nx_base, vt.shape[1])
            local_targets[:nr, :nc] = np.maximum(local_targets[:nr, :nc], vt[:nr, :nc])
        if source is not None and raster_topology is not None and allow_coarse_raster:
            rt_targets = raster_topology.refinement_targets(
                step_base * 1000.0, board.width * 1000.0, board.height * 1000.0,
                max_levels=allowed_extra,
            )
            nr = min(ny_base, rt_targets.shape[0])
            nc = min(nx_base, rt_targets.shape[1])
            local_targets[:nr, :nc] = np.maximum(local_targets[:nr, :nc], rt_targets[:nr, :nc])
        if np.any(local_targets):
            extra_level = max(extra_level, min(allowed_extra, int(local_targets.max())))
    detail_mask = None
    if source_edge_detail:
        detail = dict(active=False, reason='热源铜边加密需要启用双级原始铜图细化')
        if allowed_extra == 2 and allow_coarse_raster and source is not None and local_targets is not None:
            detail_mask, detail = source_edge_targets(problem, raster_topology, step_base,
                                                       local_targets.shape, halo, refine, refine_radius)
            if detail_mask is not None:
                original_targets = local_targets
                original_extra = extra_level
                local_targets = local_targets.copy()
                detail['promoted_cells'] = int(np.count_nonzero(local_targets[detail_mask] < 2))
                local_targets[detail_mask] = 2
                extra_level = 2
    if via_targets:
        extra_level = allowed_extra
    quadrant_targets = None
    eligible = None
    if load_focus is not None:
        circuit, status, power, data = load_focus
        if extra_level == 2 and not zones and local_targets is not None:
            from .load_focus import focus_ratio, plan
            try:
                cfg = data.get('adaptive_mesh') or {}
                # Keep the established 3–4 pixel route, including its existing fallbacks.
                balanced = (cfg.get('balanced_focus') is True and raster_topology is not None
                            and focus_ratio(step_base*1000., raster_topology.pitch) < 3.)
                if balanced and ((data.get('electrical') or {}).get('transient_backend') != 'cpu'
                                 or halo != 2 or via_targets or source_edge_detail or cfg.get('source_patch_detail')):
                    raise ValueError('平衡后合并仅适用于双圈 Halo 的 CPU 网格，不能叠加手动孔或热源局部细化')
                selection = plan(raster_topology, local_targets, problem, step_base*1000.,
                                 circuit, contact_boxes, refine, status, power, data, max_level,
                                 keep_native=detail_mask, balanced=balanced)
                if balanced:
                    eligible = selection
                else:
                    quadrant_targets = selection
            except (ValueError, MemoryError) as exc:
                status.update(active=False, reason=str(exc) or '工况分区不可用')
        else:
            status.update(active=False, reason='仅支持原始铜图双级细化')
    protected_base = fine_required
    if fine_required is not None and (fine_seed is None or fine_required.shape != fine_seed.shape
                                      or fine_required.dtype != bool):
        raise ValueError('细窗分层掩码与最细网格不匹配')
    if protect_high_loss is not None:
        from .load_focus import high_loss_targets
        densities, protection = protect_high_loss
        try:
            protected_base = high_loss_targets(raster_topology, board,
                                               getattr(raster_seed, 'shape', None), densities, protection)
            protection.update(active=True)
        except (ValueError, MemoryError) as exc:
            protection.update(active=False, reason=str(exc) or '高铜耗区投影内存不足')
    while True:
        # Use exactly the unpartitioned grid when plan, topology validation
        # or the partitioned build declined. Never relax the same patch twice.
        selected = quadrant_targets
        registered_detail = detail_mask is not None and detail.get('method') != 'overlap'
        if selected is None and registered_detail and not (rings or zones or via_targets):
            selected = source_quadrants(problem, raster_topology, step_base, original_targets,
                                        detail_mask, halo, detail, refine, refine_radius, contact_boxes)
        use_l1 = boxes_l1 if extra_level >= 1 else []
        use_l2 = boxes_l2 if extra_level >= 2 else []
        if extra_level == 1 and boxes_l2:
            use_l1 = list(boxes_l1) + list(boxes_l2)
            use_l2 = []
        try:
            mesh = _build_at_level(
                problem, step_base, max_level, extra_level, halo, refine,
                max_leaves, refine_radius, contact_boxes, source, masks,
                rings, edge_boxes, ring_tree, zones, use_l1, use_l2,
                local_targets=local_targets, raster_seed=raster_seed, via_targets=via_targets,
                quadrant_targets=selected, protected_base=protected_base,
                base_shape=None if fine_seed is None else fine_seed.shape,
            )
            if source_edge_detail:
                mesh.source_edge_detail = detail
                mesh.source_edge_mask = detail_mask if registered_detail else None
                # Unregistered grids also have a protected window. Keep it
                # distinct from the registered-only contact correction.
                mesh.merge_protected = detail_mask
            if raster_kernels is not None:
                mesh.raster_kernels = raster_kernels
            if source is not None and raster_topology is not None and allow_coarse_raster:
                mesh.raster_topology = raster_topology
                mesh.residual_multi_island = raster_topology.residual_multi_island(mesh)
            elif source is not None:
                mesh.raster_topology = raster_topology
            if quadrant_targets is not None or eligible is not None:
                from pcbthermal import memory
                try:
                    required = memory.process_rss_bytes()+len(mesh.size)*2600+16*2**20
                    if eligible is not None:
                        required += 32*eligible.size
                    if not memory.check_desktop_budget('load_focus_topology', required)[0]:
                        raise ValueError('工况网格复核预算不足')
                    if mesh.residual_multi_island:
                        raise ValueError('工况网格存在未分离铜岛')
                    if eligible is not None:
                        from .load_focus import merge_balanced
                        if protected_base is not None:
                            h, w = eligible.shape
                            groups = protected_base[:2*h, :2*w].reshape(h, 2, w, 2)
                            eligible &= ~groups.any((1, 3))
                        merged = merge_balanced(mesh, eligible, status)
                        validate_mesh_topology(merged, full_rectangle=not rings)
                        if raster_kernels is not None:
                            merged.raster_kernels = raster_kernels
                        if raster_topology.residual_multi_island(merged):
                            raise ValueError('合并网格存在未分离铜岛')
                        status['active'] = True
                        return merged
                    validate_mesh_topology(mesh, full_rectangle=True)
                except (ValueError, MemoryError) as exc:
                    load_focus[1].update(active=False, reason=str(exc) or '工况网格复核失败')
                    if eligible is not None:
                        return mesh
                    quadrant_targets = None
                    del mesh
                    continue
            return mesh
        except (ValueError, MemoryError) as exc:
            if protected_base is not None and (isinstance(exc, MemoryError) or '内存预算' in str(exc)):
                # Retry all original targets before reducing any existing detail.
                protection.update(active=False, reason='高铜耗区加密超出内存预算，恢复原始目标')
                protected_base = None
                continue
            if isinstance(exc, MemoryError):
                raise
            if max_leaves and extra_level > 0 and '内存预算' in str(exc):
                if eligible is not None:
                    load_focus[1].update(active=False, reason='触发网格预算保护')
                    eligible = None
                if quadrant_targets is not None:
                    load_focus[1].update(active=False, reason='触发网格预算保护')
                    quadrant_targets = None
                    continue
                if detail_mask is not None:
                    # Retry the unmodified R1-R4 mesh before reducing mandatory detail.
                    detail = dict(active=False, reason='热源铜边加密超出网格预算，恢复原始目标')
                    local_targets, detail_mask = original_targets, None
                    extra_level = allowed_extra if via_targets else original_extra
                else:
                    extra_level -= 1
                continue
            raise
