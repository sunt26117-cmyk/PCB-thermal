"""Conforming planar P1/Q1 meshes of board-local geometry in millimetres."""
from dataclasses import dataclass
import math

import numpy as np
import shapely as s

from pcbthermal import memory


# GEOS snap rounding removes round-off slivers at coincident CAD edges. Do
# not round connectivity keys afterwards: noding has to precede polygonizing.
_GRID = 1.e-8  # mm
_MAX_NODES = 460_000
PLAN_NODE_BYTES = 4800
_MAX_TARGET_CELLS = 4_000_000
_MAX_LEVEL = 4
_BUDGET_ERROR = '局部混合网格超出预算，请增大网格间距或缩小窗口'


@dataclass(frozen=True)
class Mesh:
    """Counterclockwise connectivity. Rectangles start at the lower left."""
    xy: np.ndarray
    tri: np.ndarray
    quad: np.ndarray
    fan_nodes: int = 0  # final XY rows hold interior transition points
    curves: object = None  # analytic circular sides, indexed by triangle row


def element_geometry(mesh):
    """One polygon per element, triangles first, then quadrilaterals."""
    return np.concatenate([s.polygons(mesh.xy[c]) for c in (mesh.tri, mesh.quad)])


def triangulated(mesh):
    """Split each Q1 cell into two P1 cells without changing any nodes."""
    q = mesh.quad
    return Mesh(mesh.xy, np.vstack((mesh.tri, q[:, [0, 1, 2]], q[:, [0, 2, 3]])), q[:0],
                mesh.fan_nodes, mesh.curves)


def _grid_lines(bounds, origin, pitch):
    lo, hi = np.reshape(bounds, (2, 2))
    for axis in (0, 1):
        start = math.floor((lo[axis] - origin[axis]) / pitch) + 1
        end = math.ceil((hi[axis] - origin[axis]) / pitch)
        if end <= start:
            continue
        lines = np.empty((end-start, 2, 2))
        lines[:, :, axis] = (origin[axis] + np.arange(start, end)*pitch)[:, None]
        lines[:, :, 1-axis] = lo[1-axis], hi[1-axis]
        yield s.multilinestrings(s.linestrings(lines))


def _balanced_steps(target, level=0):
    """Side of each cell's covering leaf in fine steps, sharing a dyadic origin.

    A parent may merge only if its children *and* the neighbouring children
    across its four sides reached the previous level. Apply this restriction
    bottom up before reducing each 2x2 block. A missing child beyond the
    window never vetoes a merge: the actual perimeter will clip that leaf.
    """
    h, w = target.shape
    if target.max() <= level:
        return np.full((h, w), 1 << level, dtype=np.uint8)
    if level:
        ready = target >= level
        safe = ready.copy()
        safe[1:] &= ready[:-1]
        safe[:-1] &= ready[1:]
        safe[:, 1:] &= ready[:, :-1]
        safe[:, :-1] &= ready[:, 1:]
        target[~safe] = np.minimum(target[~safe], level)
    padded = np.pad(target, ((0, h % 2), (0, w % 2)), constant_values=_MAX_LEVEL)
    parent = padded.reshape((h+1)//2, 2, (w+1)//2, 2).min(axis=(1, 3))
    sizes = _balanced_steps(parent, level+1)
    sizes[parent <= level] = 1 << level
    return sizes.repeat(2, axis=0)[:h].repeat(2, axis=1)[:, :w]


def _window(bounds, origin, pitch, steps):
    lo, hi = np.reshape(bounds, (2, 2))
    start = np.maximum(0, np.floor((lo-origin)/pitch).astype(int))
    end = np.minimum(steps.shape[::-1], np.ceil((hi-origin)/pitch).astype(int))
    x, y = start
    return start, steps[y:end[1], x:end[0]]


def _leaf_bound(bounds, origin, pitch, steps):
    # Count lower-left corners, including leaves straddling this island's
    # bounding box. Charge for perimeter nodes as in the uniform estimate.
    (x, y), side = _window(bounds, origin, pitch, steps)
    h, w = side.shape
    columns = np.arange(x, x+w, dtype=np.int32) % side == 0
    rows = np.arange(y, y+h, dtype=np.int32)[:, None] % side == 0
    columns[:, 0] = rows[0, :] = True
    return np.count_nonzero(columns & rows) + 2*(columns[0].sum()+rows[:, 0].sum()+2)


def _detail_bound(detail):
    # An n x n subdivision adds at most (n+1)^2 - 4 nodes. Count shared
    # edges twice here to reserve room for cuts near the transition.
    return 5*np.count_nonzero(detail) + 16*np.count_nonzero(detail == 2)


def _graded_lines(bounds, origin, pitch, steps):
    """Emit maximal straight runs. Joint noding adds the hanging midpoints."""
    start, side = _window(bounds, origin, pitch, steps)
    lo, hi = np.reshape(bounds, (2, 2))

    def runs(axis, cut, indices, offsets):
        rows, ends = np.nonzero(np.diff(cut, axis=1, prepend=False, append=False))
        if not len(rows):
            return
        lines = np.empty((len(rows)//2, 2, 2))
        other = 1-axis
        along = origin[other] + (start[other]+ends.reshape(-1, 2))*pitch
        lines[:, :, other] = np.clip(along, lo[other], hi[other])
        for offset in offsets:
            at = origin[axis] + (indices[rows[::2]]+offset)*pitch
            keep = (lo[axis] < at) & (at < hi[axis])
            if keep.any():
                lines[:, :, axis] = at[:, None]
                yield s.multilinestrings(s.linestrings(lines[keep]))

    for axis, lengths in enumerate((side.T, side)):
        # On either axis a leaf starts exactly at a multiple of its side.
        indices = np.arange(len(lengths), dtype=np.int32) + start[axis]
        size = lengths[1:]
        if lengths.min() < 1:
            # Keep the nominal grid. Add only the odd lines within
            # subdivided cells, never expanding the entire target raster.
            yield from runs(axis, lengths <= .5, indices, (.5,))
            yield from runs(axis, lengths == .25, indices, (.25, .75))
            size = np.maximum(1, size).astype(np.uint8)
        yield from runs(axis, indices[1:, None] % size == 0, indices[1:], (0.,))


def _local_pitch(xy, origin, pitch, steps):
    # At an interface use the smaller of the incident leaf sizes. In
    # particular a fine-side T may fall halfway along a coarse side.
    lower, upper = [np.clip(np.floor((xy-origin+d)/pitch).astype(int),
                            0, np.array(steps.shape[::-1])-1).T for d in (-_GRID, _GRID)]
    side = np.minimum.reduce([steps[y, x] for x in (lower[0], upper[0])
                              for y in (lower[1], upper[1])])
    # Fractional steps are stored compactly but CAD tolerances require
    # double precision when converting the leaf size to millimetres.
    return np.multiply(side, pitch, dtype=float)


def _clip_runs(grid, low, high):
    """Subtract break boxes in 1D along each axis-aligned synthetic run.

    Thousands of overlapping CAD neighbourhoods need no polygon union.
    A box query is exact here because each run has one constant coordinate.
    Intersect its intervals, then take the complement within the run.
    """
    tree = s.STRtree(s.box(*low.T, *high.T))
    result = []
    for lines in grid:
        runs = s.get_parts(lines)
        xy = s.get_coordinates(runs).reshape(-1, 2, 2)
        row, j = tree.query(runs)
        if not len(row):
            result.append(lines)
            continue
        axis = int(np.argmax(xy[0, 1]-xy[0, 0]))
        lo, hi = xy[:, :, axis].T
        left = np.maximum(lo[row], low[j, axis])
        right = np.minimum(hi[row], high[j, axis])
        order = np.lexsort((left, row))
        row, left, right = row[order], left[order], right[order]
        # Prefix maximum of (row, right) resets at a row change. Ranking
        # avoids adding offsets to coordinates and losing CAD precision.
        order = np.lexsort((right, row))
        rank = np.empty_like(order)
        rank[order] = np.arange(len(row))
        end = right[order[np.maximum.accumulate(rank)]]
        first = np.flatnonzero(np.r_[True, (row[1:] != row[:-1]) | (left[1:] > end[:-1])])
        ids = np.r_[np.arange(len(runs)), row[first]]
        begin = np.r_[lo, end[np.r_[first[1:]-1, len(row)-1]]]
        stop = np.r_[hi, left[first]]
        a, b = np.lexsort((begin, ids)), np.lexsort((stop, ids))
        out = xy[ids[a]]
        out[:, 0, axis], out[:, 1, axis] = begin[a], stop[b]
        result.append(s.multilinestrings(s.linestrings(out[begin[a] < stop[b]])))
    return np.asarray(result, dtype=object)


def _grid_hits(grid, features):
    """Locate candidates for releasing synthetic grid lines, not CAD cuts.

    Avoid GEOS re-noding the entire copper artwork once for *each* family
    of grid runs. Bound memory by querying lines in batches. The final
    partition still nodes all physical and surviving grid edges together.
    """
    if s.get_num_coordinates(features) < 4096:
        return s.get_coordinates(s.intersection(grid, features, grid_size=_GRID))
    parts = s.get_parts(features)
    runs = s.get_parts(grid)
    tree = s.STRtree(runs)
    hits = []
    for start in range(0, len(parts), 4096):
        lines = parts[start:start+4096]
        i, j = tree.query(lines, predicate='intersects')
        if len(i):
            hits.append(s.get_coordinates(s.intersection(lines[i], runs[j], grid_size=_GRID)))
    return np.vstack(hits) if hits else np.empty((0, 2))


def _release_grid(grid, features, origin, pitch, steps):
    """Release synthetic cuts that would create very short edges.

    A CAD vertex just off a grid line, or a crossing just off a grid corner,
    can leave a stiff sliver. Open a small break in the grid at each of these
    sites. Polygonize ignores the dangling ends. No physical boundary moves.
    """
    if not len(grid):
        return grid
    xy = np.vstack((s.get_coordinates(features), _grid_hits(grid, features)))
    if steps is not None:
        xy = np.unique(xy, axis=0)
    local = pitch if steps is None else _local_pitch(xy, origin, pitch, steps)[:, None]
    delta = abs(xy-origin - local*np.rint((xy-origin)/local))
    tolerance = (.025 if steps is None else .20)*local
    near = np.any((delta > _GRID) & (delta < tolerance), axis=1)
    if steps is not None:
        # A crossing can also lie close to another cut or CAD vertex in
        # the middle of a long cell side. Only the synthetic cuts may move.
        from scipy.spatial import cKDTree
        distance, _ = cKDTree(xy).query(xy, k=2)
        near |= distance[:, 1] < tolerance[:, 0]
    if not near.any():
        return grid
    points = np.unique(xy[near], axis=0) if steps is None else xy[near]
    radius = .05*pitch if steps is None else tolerance[near]
    if len(points) > 1024:
        return _clip_runs(grid, points-radius, points+radius)
    breaks = s.union_all(s.box(*(points-radius).T, *(points+radius).T))
    return s.difference(grid, breaks)


def _graded_parts(graph, origin, pitch, steps, capacity, guides=None):
    """Restore local resolution on long runs of released CAD intersections.

    A single 45-degree edge can run all the way from the finest zone into
    the coarsest. Bisect its long segments adaptively, sampling both halves
    again after each split. Process the noded graph once for both faces.
    """
    parts = s.get_parts(graph)
    threshold = 1.5*pitch*(min(1., float(steps.min())) if steps is not None else 1.)
    long = s.length(parts) > threshold
    xy, ids = s.get_coordinates(parts[long], return_index=True)
    changed = False
    while True:
        length = np.hypot(*np.diff(xy, axis=0).T)
        i = np.flatnonzero((ids[1:] == ids[:-1]) & (length > threshold))
        mid = (xy[i] + xy[i+1])*.5
        split = (length[i] > 1.5*_local_pitch(mid, origin, pitch, steps)
                 if steps is not None else np.ones(len(i), bool))
        if guides is not None and split.any():
            # Only the approved bore guides occupy this protected strip.
            # A linear midpoint on a chord would lie inside the true hole.
            rows, _ = guides.query(s.points(mid), predicate='dwithin', distance=2*_GRID)
            split[rows] = False
        if not split.any():
            break
        if len(ids) + split.sum() > 5*capacity:
            raise ValueError(_BUDGET_ERROR)
        changed = True
        i = i[split]
        xy = np.insert(xy, i+1, mid[split], axis=0)
        ids = np.insert(ids, i+1, ids[i])
    if changed:
        parts[long] = s.linestrings(xy, indices=ids)
    return parts


def _grade_junctions(parts, pitch, capacity, protected=None):
    """Grade long sides next to small CAD chords at a multi-face junction.

    Work on the noded graph, before polygonization, so both neighbouring
    materials get exactly the same knots. Nothing is added along an analytic
    drill, to a near-zero sliver, or beyond the optional knot allowance.
    """
    sizes = s.get_num_coordinates(parts)
    ids = np.flatnonzero(sizes >= 2)
    if not len(ids):
        return parts
    start = np.cumsum(sizes)-sizes
    stop = start+sizes-1
    xy = s.get_coordinates(parts)
    budget = min(capacity-len(xy), max(6, len(xy)//100))
    if budget <= 0:
        return parts
    first, last = start[ids], stop[ids]
    tips = np.r_[first, last]
    step = np.repeat([1, -1], len(ids))
    _, vertex, degree = np.unique(xy[tips], axis=0, return_inverse=True, return_counts=True)
    # An isolated endpoint or ordinary bend has no transverse interface.
    mid = np.flatnonzero((degree[vertex] >= 3) & (degree[vertex] <= 8))
    if not len(mid):
        return parts
    v = xy[tips+step]-xy[tips]
    length = np.linalg.norm(v, axis=1)
    short = np.full(len(degree), np.inf)
    np.minimum.at(short, vertex, length)
    h = short[vertex[mid]]
    mid = mid[(length[mid] > np.maximum(5*h, pitch)) & (h > .08*pitch)]
    if not len(mid):
        return parts
    order = vertex.argsort()
    count = degree[vertex[mid]]
    pos = np.cumsum(degree)[vertex[mid]]-count
    a = np.repeat(mid, count)
    b = order[np.repeat(pos-np.cumsum(count)+count, count)+np.arange(count.sum())]
    cosine = (v[a]*v[b]).sum(1)/np.maximum(length[a]*length[b], 1.e-30)
    # In a triangle straddling this junction, the altitude relative to
    # the longer spoke predicts a sub-target angle at its other end.
    height = length[b]*np.sqrt(np.maximum(0., 1-cosine*cosine))
    acute = ((cosine > 0.) & (cosine < .98) & (length[a] > 5*length[b]) &
             (height < .09*(length[a]-length[b]*cosine)))
    size = np.full(len(tips), np.inf)
    np.minimum.at(size, a[acute], length[b[acute]])
    edges = mid[np.isfinite(size[mid])]
    if not len(edges):
        return parts
    if protected is not None:
        center = xy[tips[edges]]+.5*v[edges]
        hit, _ = protected.query(s.points(center), predicate='dwithin', distance=2*_GRID)
        edges = np.delete(edges, np.unique(hit))
    # Keep at most three new knots per end. The two ends have disjoint
    # insertion intervals and cannot create a short edge in the middle.
    edges = edges[np.argsort(size[edges]/length[edges])]
    row = np.repeat(edges, 3)
    factor = np.tile([1.5, 4., 10.], len(edges))
    t = size[row]*factor/length[row]
    where = np.flatnonzero(t < .43)[:budget]
    if not len(where):
        return parts
    row, t = row[where], t[where]
    idx = tips[row]
    positions = idx+t*step[row]
    order = positions.argsort()
    new = xy[idx]+v[row]*t[:, None]
    offset = np.ceil(positions[order]).astype(int)
    owner = np.repeat(np.arange(len(parts)), sizes)
    touched = np.unique(owner[offset])
    joined = np.insert(xy, offset, new[order], axis=0)
    keys = np.insert(owner, offset, owner[offset])
    mask = np.isin(keys, touched)
    copy = parts.copy()
    copy[touched] = s.linestrings(joined[mask], indices=np.searchsorted(touched, keys[mask]))
    return copy


def _snap(regions):
    # A collapsed island, slot, hole or narrow neck must not silently
    # disappear from either a conductor or the material map.
    rounded = s.set_precision(regions, _GRID)
    if (np.any(s.is_empty(rounded)) or
            np.any(s.get_num_geometries(rounded) != s.get_num_geometries(regions)) or
            s.get_num_interior_rings(s.get_parts(rounded)).sum() !=
            s.get_num_interior_rings(s.get_parts(regions)).sum()):
        raise ValueError('局部轮廓或间隙低于混合网格几何精度')
    return rounded


def _partition(island, interfaces, origin, pitch, capacity, steps, curved_rims=None,
               grade_junctions=False):
    # As in signal_integrity.ground, node all lines *together*. Clipping cells
    # individually would duplicate intersections and can leave hanging nodes.
    snapped = _snap(island)
    # Round both operands before noding. An aperture can have the same
    # drill rim on several layers, and must produce exactly one chain.
    cuts = s.intersection(s.boundary(interfaces), snapped, grid_size=_GRID)
    guides = []
    protected = None
    if curved_rims:
        from .bore_plan import guides as bore_guides
        guides, low, high = bore_guides(curved_rims)
        # Snap *before* union, just like the coincident foil and drill rings.
        # Otherwise a single shared endpoint can produce two adjacent nodes.
        guides = list(s.set_precision(guides, _GRID))
        protected = s.STRtree(s.polygons(guides))
    features = s.union_all([snapped.boundary, *cuts, *guides], grid_size=_GRID)
    # Long serpentine routes can cross a lattice many more times than
    # suggested by the number of original artwork vertices.
    if s.get_num_coordinates(features) + 2*features.length/pitch > capacity:
        raise ValueError(_BUDGET_ERROR)
    lines = (_grid_lines(island.bounds, origin, pitch) if steps is None else
             _graded_lines(island.bounds, origin, pitch, steps))
    grid = np.asarray(list(lines), dtype=object)
    if guides and len(grid):
        grid = _clip_runs(grid, low, high)
        grid = grid[~s.is_empty(grid)]
    grid = _release_grid(grid, features, origin, pitch, steps)
    graph = s.union_all([features, *grid], grid_size=_GRID)
    # Long, nearly aligned interfaces can lose a run of grid cuts. Restore
    # resolution along those edges exactly once, before creating either face.
    if s.get_num_coordinates(graph) > 5*capacity:
        raise ValueError(_BUDGET_ERROR)
    if steps is None and not guides:
        parts = [s.segmentize(graph, 1.5*pitch)]
    else:
        parts = _graded_parts(graph, origin, pitch, steps, capacity, protected)
        if steps is not None and grade_junctions:
            parts = _grade_junctions(parts, pitch, capacity, protected)
    if s.get_num_coordinates(parts).sum() > 5*capacity:
        raise ValueError(_BUDGET_ERROR)
    faces = s.get_parts(s.polygonize(parts))
    s.prepare(snapped)
    return faces[s.contains(snapped, s.point_on_surface(faces))]


def _elements(faces, origin, pitch, steps):
    # Four corners alone are insufficient: a clipped cell can be a trapezoid.
    # A rectangle with any extra side vertex also belongs to the transition
    # band, so the adjacent triangle has an entire matching edge.
    ids = np.flatnonzero(s.get_num_coordinates(faces) == 5)
    corners = s.get_coordinates(faces[ids]).reshape(-1, 5, 2)[:, :4]
    low, high = corners.min(axis=1), corners.max(axis=1)
    side = pitch if steps is None else _local_pitch((low+high)*.5, origin, pitch, steps)[:, None]
    regular = (np.all((corners == low[:, None]) | (corners == high[:, None]), axis=(1, 2))
               & np.all(abs(high-low-side) <= 2*_GRID, axis=1))
    cut = np.ones(len(faces), dtype=bool)
    cut[ids[regular]] = False
    lo, hi = low[regular], high[regular]
    quad = np.stack((lo, np.c_[hi[:, 0], lo[:, 1]], hi, np.c_[lo[:, 0], hi[:, 1]]), axis=1)
    triangles, face = s.get_parts(s.constrained_delaunay_triangles(faces[cut]), return_index=True)
    tri = s.get_coordinates(triangles).reshape(-1, 4, 2)[:, :3]
    # GEOS triangular rings may have either winding.
    a, b = tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]
    twice = a[:, 0]*b[:, 1] - a[:, 1]*b[:, 0]
    # A tiny, well-shaped triangle at the intersection of almost coincident
    # foils can be perfectly valid. Test degeneration relative to edge scale.
    scale = (a*a + b*b).sum(axis=1)
    if np.any(abs(twice) <= 1.e-12*scale):
        raise ValueError('局部三角形退化，请检查轮廓和微小间隙')
    tri[twice < 0] = tri[twice < 0, ::-1]
    area = .5*abs(twice).sum() + (hi-lo).prod(axis=1).sum()
    points = np.vstack((tri.reshape(-1, 2), quad.reshape(-1, 2)))
    xy, idx = np.unique(points, axis=0, return_inverse=True)
    idx = idx.ravel()
    return Mesh(xy, idx[:3*len(tri)].reshape(-1, 3), idx[3*len(tri):].reshape(-1, 4)), area, face


def build_mesh(domain, pitch, *, interfaces=(), origin=None, levels=None, detail=None,
               fan_node_bytes=PLAN_NODE_BYTES, curved_rims=None, grade_junctions=False,
               material_patch=None):
    """Mesh a polygon or multipolygon with optional polygonal material cuts.

    All distances are mm. The Cartesian lattice passes through origin (default
    (0, 0)). An interface may extend outside the board or cross other cuts.
    Separate islands have independent node numbers even at a shared point.
    Optional levels[y, x] gives the maximum coarsening exponent (0..4)
    per pitch cell, from origin towards positive X and Y. The array may
    cover more than the domain, e.g. an island inside a larger patch.
    Optional detail[y, x] subdivides nominal cells by 2 or 4 (depth 1 or
    2) with 2:1 transitions. Neither raster changes shape.
    fan_node_bytes reserves stack headroom for optional graded fan repair.
    """
    if not hasattr(s, 'constrained_delaunay_triangles') or s.geos_version < (3, 10, 0):
        raise ValueError('混合网格需要 Shapely 2.1 及 GEOS 3.10 或更高版本')
    origin = np.asarray((0., 0.) if origin is None else origin, dtype=float)
    pitch = float(pitch)
    if (origin.shape != (2,) or not np.isfinite(origin).all() or
            not math.isfinite(pitch) or pitch <= 2*_GRID):
        raise ValueError('局部网格原点或间距无效')
    regions = []
    for region in (domain, *interfaces):
        if not isinstance(region, (s.Polygon, s.MultiPolygon)) or not region.is_valid:
            raise ValueError('局部网格需要有效的多边形轮廓')
        if not region.is_empty:
            regions.append(region)
    steps = None
    if levels is not None:
        levels = np.asarray(levels)
        if levels.size > _MAX_TARGET_CELLS:
            raise ValueError(_BUDGET_ERROR)
        if (levels.ndim != 2 or not levels.size or levels.dtype.kind not in 'iu'
                or levels.min() < 0 or levels.max() > _MAX_LEVEL):
            raise ValueError('分级目标需要 0–4 的二维整数数组')
        lo, hi = np.reshape(domain.bounds, (2, 2))
        if np.any(lo < origin-_GRID) or np.any(hi > origin+pitch*np.array(levels.shape[::-1])+_GRID):
            raise ValueError('分级网格目标未覆盖局部轮廓')
        steps = _balanced_steps(levels.astype(np.uint8, copy=False))
    if detail is not None:
        detail = np.asarray(detail)
        if (steps is None or detail.shape != steps.shape or detail.dtype.kind not in 'iu'
                or detail.min() < 0 or detail.max() > 2):
            raise ValueError('局部细分需要与分级目标同尺寸的 0–2 二维整数数组')
        if detail.any():
            steps = steps.astype(np.float32)
            steps[detail == 1] = .5
            steps[detail == 2] = .25
            for side in (steps, steps.T):
                a, b = side[:-1], side[1:]
                if np.any(a > 2*b) or np.any(b > 2*a):
                    raise ValueError('局部细分缺少 2:1 过渡')
    if domain.is_empty:
        return Mesh(np.empty((0, 2)), np.empty((0, 3), int), np.empty((0, 4), int))

    islands = s.get_parts(domain)
    # Polygonization builds the entire Cartesian arrangement inside each
    # bounding box, even for tiny copper fill. Check before allocating lines.
    extent = s.bounds(islands)
    if steps is None:
        bound = np.prod(np.ceil((extent[:, 2:]-extent[:, :2]) / pitch) + 2, axis=1).sum()
    else:
        bound = 0
        for bounds in extent:
            bound += _leaf_bound(bounds, origin, pitch, steps)
            if detail is not None:
                bound += _detail_bound(_window(bounds, origin, pitch, detail)[1])
            if bound > _MAX_NODES:
                raise ValueError(_BUDGET_ERROR)
    bound += s.get_num_coordinates(regions).sum()
    if curved_rims:
        bound += sum(n for _, n in curved_rims.values())
    if not np.isfinite(bound) or bound > _MAX_NODES:
        raise ValueError(_BUDGET_ERROR)
    ok, budget = memory.check_desktop_budget('hybrid_mesh', bound * PLAN_NODE_BYTES)
    if not ok:
        limit = budget.get('budget_bytes')
        detail_msg = '' if limit is None else f" {limit/1e9:.3f} GB"
        raise memory.MemoryGuardError(f"混合网格平面建网预计 {bound*PLAN_NODE_BYTES/1e9:.3f} GB，"
                                      f"超出预算{detail_msg}")
    capacity = min(_MAX_NODES, budget['budget_bytes']//PLAN_NODE_BYTES)

    coords, tris, quads, owners = [], [], [], []
    offset = face_offset = 0
    try:
        tree = s.STRtree(_snap(regions[1:]))
        per_island = {}
        if curved_rims:
            keys = list(curved_rims)
            holes, owner = s.get_rings(islands, return_index=True)
            interior = np.flatnonzero(np.diff(owner) == 0)+1
            ids, hit = s.STRtree(s.polygons(holes[interior])).query(s.points(keys), predicate='within')
            if not np.array_equal(np.sort(ids), np.arange(len(keys))):
                raise ValueError('曲边孔壁与板框内孔无法一一匹配')
            for i, j in zip(ids, owner[interior[hit]]):
                per_island.setdefault(j, {})[keys[i]] = curved_rims[keys[i]]
        for k, island in enumerate(islands):
            cuts = tree.geometries[tree.query(island)]
            faces = _partition(island, cuts, origin, pitch, capacity-offset, steps, per_island.get(k),
                               grade_junctions)
            local, area, face = _elements(faces, origin, pitch, steps)
            if not area or abs(area-island.area) > max(1.e-12, 2*_GRID*island.length):
                raise ValueError('局部混合网格面积不守恒，请检查轮廓和微小间隙')
            if offset + len(local.xy) > capacity:
                raise ValueError(_BUDGET_ERROR)
            coords.append(local.xy)
            tris.append(local.tri + offset)
            quads.append(local.quad + offset)
            if steps is not None:
                owners.append(face+face_offset)
                face_offset += len(faces)
            offset += len(local.xy)
    except s.errors.GEOSException as exc:
        raise ValueError('局部混合网格剖分失败，请检查轮廓或调整网格间距') from exc
    mesh = Mesh(np.vstack(coords), np.vstack(tris), np.vstack(quads))
    # All mandatory island nodes take precedence. Index sets of distinct
    # islands are disjoint even when their face IDs or coordinates coincide.
    if steps is not None:
        from .hybrid_fans import repair_fans
        limit = min(capacity, int(budget['budget_bytes']//fan_node_bytes))
        if limit > offset:
            face = np.concatenate(owners)
            if material_patch is not None:
                from .arc_transition import support
                mesh,face = support(mesh,face,material_patch,min(limit-offset,max(2,offset//500)))
            mesh = repair_fans(mesh, face, limit-len(mesh.xy),
                               local_pitch=lambda p: _local_pitch(p, origin, pitch, steps))
    return mesh
