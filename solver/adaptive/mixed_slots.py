"""Shared plated slot traces on the uncondensed P1/Q1 mesh (XY in mm)."""
from dataclasses import dataclass

import numpy as np
import shapely as s

from pcbthermal.slotwall import PlatedSlot
from .hybrid_mesh import _GRID


@dataclass(frozen=True, eq=False)
class SlotEdges:
    index: int
    slot: PlatedSlot
    cell: np.ndarray  # incident integration cell, triangles precede quads
    side: np.ndarray  # local edge, corner side -> (side + 1) % order
    a: np.ndarray
    b: np.ndarray
    length_m: np.ndarray
    area_m2: np.ndarray


def match_slots(slots, artwork):
    """Pair by actual tool sweep, never by nearest centre, net or drill number."""
    from signal_integrity.geometry_artwork import QUADRANTS
    if len(slots) != len(artwork):
        raise ValueError('电热网格的金属化槽孔数量不一致')
    if not slots:
        return ()
    rims = [rim for _, rim, _ in artwork]
    tree = s.STRtree(rims)
    result, used = [], set()
    for slot in slots:
        # Thermal import and SI use different chord counts on round end caps.
        # Rebuild from the same tool path at the SI resolution for this check.
        path = s.LineString(slot.path * 1000)
        sweep = path.buffer(slot.diameter * 500, quad_segs=QUADRANTS)
        candidates = [i for i in tree.query(sweep)
                      if abs(artwork[i][2] - slot.diameter*1000) <= _GRID
                      and s.hausdorff_distance(sweep.exterior, rims[i]) <= _GRID]
        if len(candidates) != 1 or candidates[0] in used:
            raise ValueError('金属化槽壁与钻铣轨迹未能一一对应')
        used.add(candidates[0])
        result.append((slot, rims[candidates[0]]))
    return tuple(result)


def slot_edges(mesh, slot_rims, plating):
    """Certify closed, non-duplicated mesh boundaries, then distribute SI measures.

    Keep only edges incident on the physical void. An interior diagonal with
    two endpoints on the wall is not a rim contact, even in a concave bend.
    """
    if not slot_rims:
        return ()
    rims = np.asarray([rim for _, rim in slot_rims], object)
    tol = 2 * _GRID
    tree = s.STRtree(rims)
    owner = np.full(len(mesh.xy), -1, np.int32)
    for lo in range(0, len(mesh.xy), 65536):
        vertex, index = tree.query(s.points(mesh.xy[lo:lo+65536]), predicate='dwithin', distance=tol)
        if len(np.unique(vertex)) != len(vertex):
            raise ValueError('金属化槽壁间距低于混合网格几何精度')
        owner[lo + vertex] = index
    parts = []
    for offset, cells in ((0, mesh.tri), (len(mesh.tri), mesh.quad)):
        tags = owner[cells]
        face, side = np.nonzero((tags >= 0) & (tags == np.roll(tags, -1, axis=1)))
        parts.append((offset+face, side, cells[face, side], cells[face, (side+1) % cells.shape[1]]))
    cell, side, a, b = map(np.concatenate, zip(*parts))
    code = np.minimum(a, b).astype(np.int64)*len(mesh.xy) + np.maximum(a, b)
    _, ids, counts = np.unique(code, return_index=True, return_counts=True)
    exterior = ids[counts == 1]
    order = exterior[np.argsort(owner[a[exterior]])]
    ends = np.searchsorted(owner[a[order]], np.arange(len(rims)+1))
    result = []
    for j, (slot, rim) in enumerate(slot_rims):
        idx = order[ends[j]:ends[j+1]]
        mid = .5*(mesh.xy[a[idx]] + mesh.xy[b[idx]])
        if len(idx) < 3 or not np.all(s.dwithin(rim, s.points(mid), tol)):
            raise ValueError('金属化槽壁与混合网格边界不符')
        idx = idx[np.argsort(s.line_locate_point(rim, s.points(mid)))]
        if b[idx[0]] != a[idx[1]]:
            idx = idx[::-1]
        u, v = a[idx], b[idx]
        length = np.linalg.norm(mesh.xy[u] - mesh.xy[v], axis=1)
        if (len(np.unique(u)) != len(u) or not np.array_equal(v, np.roll(u, -1))
                or not np.all(length > 0.)
                or not np.isclose(length.sum(), rim.length, rtol=1.e-6, atol=tol)):
            raise ValueError('混合网格未完整解析金属化槽壁')
        weight = length/length.sum()
        result.append(SlotEdges(j, slot, cell[idx], side[idx], u, v, weight*slot.perimeter,
                                weight*slot.copper_area(plating)))
    return tuple(result)
