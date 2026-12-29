"""Geometry, shared footprints and through-thickness heat flow of plated slots.

All coordinates, thicknesses and lengths are in metres, relative to the board.
Slots are openings in mesh_rings. The liner occupies a strip *inside* the cut,
so it adds copper volume without replacing board material a second time.
"""
from dataclasses import dataclass
import math

import numpy as np
import shapely

from . import viawell


@dataclass(frozen=True, eq=False)
class PlatedSlot:
    ring: np.ndarray  # clockwise tool sweep perimeter (open coordinate array)
    path: np.ndarray  # tool centreline, not the finished wall
    diameter: float

    @property
    def perimeter(self):
        if len(self.path) == 2:
            return 2 * np.linalg.norm(self.path[1] - self.path[0]) + math.pi*self.diameter
        return float(shapely.Polygon(self.ring).length)

    def copper_area(self, plating):
        if not 0 < plating < self.diameter/2:
            raise ValueError('金属化槽孔的孔壁镀铜厚度须大于零且小于槽宽的一半')
        if len(self.path) == 2:
            # Exact parallel strip and two half-annuli for a straight slot.
            return float(plating * (self.perimeter - math.pi*plating))
        opening = shapely.Polygon(self.ring)
        finished = opening.buffer(-plating, join_style='mitre')
        if finished.is_empty or finished.geom_type != 'Polygon' or finished.interiors:
            raise ValueError('金属化曲槽镀铜后开口消失或分裂，请检查镀厚和刀具轨迹')
        return opening.area - finished.area

    def edges(self):
        delta = np.roll(self.ring, -1, axis=0) - self.ring
        lengths = np.linalg.norm(delta, axis=1)
        if not np.all(lengths > 0):
            raise ValueError('金属化槽壁存在退化边')
        # The slot is clockwise, so its left-hand normal points into the board.
        normal = np.column_stack((-delta[:, 1], delta[:, 0])) / lengths[:, None]
        return delta, lengths, normal

    def samples(self, count):
        """Midpoints of equal perimeter intervals and unit normals into the board."""
        if count < 1:
            raise ValueError('槽壁分段数须为正')
        delta, lengths, normal = self.edges()
        cumulative = np.r_[0., np.cumsum(lengths)]
        positions = (np.arange(count) + .5) * (cumulative[-1]/count)
        idx = np.searchsorted(cumulative, positions, side='right') - 1
        f = (positions - cumulative[idx]) / lengths[idx]
        return self.ring[idx] + f[:, None]*delta[idx], normal[idx]


def _same_profile(slot, opening, cut, origin_mm):
    """Certify a second rendering of this cut. Proximity alone is insufficient."""
    if not cut.is_valid or cut.interiors or not cut.area > 0:
        return False
    if opening.equals(cut):
        return True
    pts = np.asarray(cut.exterior.coords)[:-1]
    eps = 1e-12  # numerical roundoff in metres
    if len(pts) == len(slot.ring):
        # Both contours are clockwise. Allow a rotated start and an exact
        # rendering of the vertices at common metric Gerber precisions.
        first = np.argmin(np.linalg.norm(pts-slot.ring[0], axis=1))
        ordered = np.roll(pts, -first, axis=0)
        source = slot.ring*1000 + origin_mm
        for digits in (4, 5, 6):
            expected = (source.round(digits)-origin_mm)*.001
            if np.max(abs(ordered-expected)) <= eps:
                return True
    if len(slot.path) != 2 or not cut.equals(cut.convex_hull):
        return False
    # A Gerber arc and a swept straight tool can use different chord counts.
    # Require the same four tangent points and radius. Every chord must
    # remain within the arc parser's sagitta tolerance of the ideal capsule.
    from .gerber.parser import ARC_TOLERANCE
    start, end = slot.path
    length = np.linalg.norm(end-start)
    if length <= eps:
        return False
    axis = (end-start)/length
    radius = slot.diameter/2
    offset = radius*np.array([-axis[1], axis[0]])
    for anchor in (start+offset, start-offset, end+offset, end-offset):
        if np.min(np.linalg.norm(pts-anchor, axis=1)) > eps:
            return False

    def radial(points):
        along = ((points-start) @ axis).clip(0., length)
        return np.linalg.norm(points-start-along[:, None]*axis, axis=1)

    mid = .5*(pts + np.roll(pts, -1, axis=0))
    return (np.max(abs(radial(pts)-radius)) <= eps and
            np.min(radial(mid)) >= radius-min(ARC_TOLERANCE*.001, radius/4)-eps)


def validate_openings(slots, outer, others, *, profile=(), origin_mm=(0., 0.)):
    """Return duplicate profile indices. All other cuts must be disjoint."""
    boundary = shapely.Polygon(outer)
    openings = [shapely.Polygon(s.ring) for s in slots]
    edges = [shapely.Polygon(h) for h in profile]
    tree = shapely.STRtree(openings + edges + [shapely.Polygon(h) for h in others])
    duplicate = set()
    for index, opening in enumerate(openings):
        if (not opening.is_valid or not opening.area > 0 or opening.interiors or
                not shapely.contains_properly(boundary, opening)):
            raise ValueError('金属化槽孔须完整位于板内，暂不支持开边槽或含孤岛的闭环槽')
        hits = [i for i in tree.query(opening, predicate='intersects') if i != index]
        if not hits:
            continue
        if any(i >= len(openings)+len(edges) for i in hits):
            raise ValueError('金属化槽孔与非金属化开口相交，请核对 PTH / NPTH 标记和钻孔')
        edge = hits[0]-len(openings)
        if len(hits) == 1 and 0 <= edge < len(edges):
            cut = edges[edge]
            # A profile may describe the same opening once, never another
            # intersecting cut, NPTH or second plated tool operation.
            if (_same_profile(slots[index], opening, cut, origin_mm) and
                    shapely.contains_properly(boundary, cut) and
                    len(tree.query(cut, predicate='intersects')) == 2):
                duplicate.add(edge)
                continue
        raise ValueError('金属化槽孔与其他槽孔或开口相交，请核对钻孔和板框')
    return duplicate


def validate_vias(board, vias):
    if not board.plated_slots:
        return
    if vias:
        points = shapely.points([(v.x, v.y) for v in vias])
        radii = np.array([v.diameter/2 for v in vias])
    for slot in board.plated_slots:
        slot.copper_area(board.via_plating)
        if vias and np.any(shapely.distance(shapely.LineString(slot.path), points)
                           <= radii + slot.diameter/2 + 1e-12):
            raise ValueError('金属化槽孔与金属化圆孔相交，请检查钻孔文件或手工过孔')


def _leaf_ids(mesh, xy):
    # O(leaves) storage even for a forest with very large unrefined regions.
    index = getattr(mesh, '_slot_lookup', None)
    width = mesh.shape[1]
    if index is None:
        keys = mesh.origin[:, 1].astype(np.int64)*width + mesh.origin[:, 0]
        order = np.argsort(keys)
        index = mesh._slot_lookup = (keys[order], order, np.unique(mesh.size))
    keys, order, sizes = index
    ids = np.full(len(xy), -1, dtype=np.intp)
    for side in sizes:
        cells = xy // side * side
        query = cells[:, 1].astype(np.int64)*width + cells[:, 0]
        found = np.minimum(np.searchsorted(keys, query), len(keys)-1)
        ok = (keys[found] == query) & (mesh.size[order[found]] == side)
        ids[ok] = order[found[ok]]
    return ids


def segment_footprint(slot, board, xy, normals, *, mesh=None, shape=None, pitch=None, active=None):
    """Map wall samples to the board-side thermal cells, never to pinned air."""
    if mesh is not None:
        shape, pitch = mesh.shape, mesh.pitch
    pitch = np.asarray(pitch, dtype=float)
    xy, normals = np.asarray(xy, dtype=float), np.asarray(normals, dtype=float)
    ny, nx = shape
    ids = np.full(len(xy), -1, dtype=np.intp)
    for eps in (1e-8, 1e-6, 1e-4):
        # A segment on a grid edge must pick the board side. Increase the
        # offset only for samples falling in numerically discarded slivers.
        missing = ids < 0
        cells = np.floor((xy[missing] + eps*min(pitch)*normals[missing]) / pitch).astype(np.intp)
        if np.any(cells < 0) or np.any(cells >= (nx, ny)):
            raise ValueError('金属化槽孔位于热网格边界，请核对板框')
        if mesh is not None:
            ids[missing] = _leaf_ids(mesh, cells)
        else:
            col, row = cells.T
            hits = row*nx + col
            if active is not None:
                hits[~np.asarray(active, dtype=bool).reshape(-1)[hits]] = -1
            ids[missing] = hits
        if np.all(ids >= 0):
            return ids
    raise ValueError('金属化槽壁未找到相邻的有效热单元，请细化网格')


def _pieces(slot, pitch):
    """Cut each polygon edge at thermal grid lines; retain actual arclengths."""
    delta, lengths, normals = slot.edges()
    for start, vector, length, normal in zip(slot.ring, delta, lengths, normals):
        fractions = [np.array([0., 1.])]
        for a, v, step in zip(start, vector, pitch):
            if abs(v) <= 1e-15:
                continue
            lo, hi = sorted((a/step, (a+v)/step))
            cuts = (np.arange(math.floor(lo)+1, math.ceil(hi))*step - a) / v
            fractions.append(cuts[(cuts > 0.) & (cuts < 1.)])
        f = np.unique(np.concatenate(fractions))
        widths = np.diff(f)
        keep = widths > 1e-12
        centers = ((f[1:] + f[:-1])*.5)[keep]
        yield (start + centers[:, None]*vector, np.broadcast_to(normal, (len(centers), 2)),
               length*widths[keep])


def footprints(board, *, mesh=None, shape=None, pitch=None, active=None):
    """Return (flat XY indices, fractions) in board.plated_slots order."""
    out = []
    for slot in board.plated_slots:
        points, normals, lengths = map(np.concatenate, zip(*_pieces(slot, mesh.pitch if mesh is not None else pitch)))
        ids = segment_footprint(slot, board, points, normals, mesh=mesh, shape=shape, pitch=pitch, active=active)
        cells, inverse = np.unique(ids, return_inverse=True)
        weights = np.bincount(inverse, weights=lengths)
        out.append((cells, weights/weights.sum()))
    return out


def thermal_terms(board, capacity, walls, *, bottom=None):
    """Add each wall's copper capacity once and return parallel axial links.

    The liner has no separate storage nodes. Its volume is shared by the
    adjacent copper planes, independently of any dielectric ladder nodes.
    The only back contact on a single-sided board is the bottom face.
    """
    material = board.materials
    areas = [slot.copper_area(board.via_plating) * weights
             for slot, (_, weights) in zip(board.plated_slots, walls, strict=True)]
    ids, inverse = np.unique(np.concatenate([ids for ids, _ in walls]), return_inverse=True)
    cross = np.bincount(inverse, weights=np.concatenate(areas))
    if board.layers == 1:
        if bottom is None or bottom <= 0:
            raise ValueError('单层板的金属化槽壁需要底面热节点')
        planes = np.array([0, bottom], np.intp)
        t = board.copper_thickness[0]
        d = board.total_thickness() - t
        slab = np.array([t + d/2, d/2])
        distance = np.array([d + t/2])
    else:
        planes = np.arange(board.layers)
        slab = board.slab_thicknesses()
        distance = viawell.barrel_length(board, board.gap_thicknesses())
    storage = material.rho_copper * material.cp_copper
    capacity[np.ix_(planes, ids)] += storage * slab[:, None] * cross
    return planes, ids, material.k_copper * cross / distance[:, None]


def window_slots(slots, origin, extent):
    """Translate complete slots. A cut through a liner would break its axial model."""
    region = shapely.box(0., 0., *extent)
    result = []
    for slot in slots:
        ring = slot.ring - origin
        opening = shapely.Polygon(ring)
        if region.disjoint(opening):
            continue
        if not shapely.contains_properly(region, opening):
            raise ValueError('金属化槽孔跨越子域外边界，请增大窗口')
        result.append(PlatedSlot(ring, slot.path - origin, slot.diameter))
    return tuple(result)
