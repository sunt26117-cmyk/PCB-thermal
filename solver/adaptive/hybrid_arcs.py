"""Conservative reduction of tessellated copper arcs, in board-local mm."""
from dataclasses import replace
import math

import numpy as np
import shapely as s


def _cross(a, b):
    return a[:, 0] @ b[:, 1] - a[:, 1] @ b[:, 0]


def _resample(path, chord, angle, limit):
    """Preserve endpoints and signed swept area, including on open arcs."""
    n = len(path)-1
    # For small turns the radial correction scales as r*(turn_new²-turn_old²)/6.
    # Use this only to seed the search. Test both polylines against each other.
    stride = min(.35/angle, math.sqrt(1.+6.*limit/(chord*angle)))
    m = max(2, math.ceil(n/stride))
    p = path-path[0]
    area = _cross(p[:-1], p[1:])
    while m < n:
        # Quadratic interpolation for evenly spaced knots on the arc.
        t = np.linspace(0., n, m+1)
        i = t[1:-1].astype(int)
        w = (t[1:-1]-i)[:, None]
        q = np.empty((m+1, 2))
        q[0], q[-1] = p[0], p[-1]
        q[1:-1] = (p[i] + .5*w*(p[i+1]-p[i-1])
                   + .5*w*w*(p[i+1]-2*p[i]+p[i-1]))
        # Translate interior knots along their local normals. Twice the
        # shoelace area of q+h*d is quadratic in h, with positive linear term.
        tangent = q[2:]-q[:-2]
        length = np.hypot(*tangent.T)
        if not length.min() > 0:
            return None
        normal = np.column_stack((tangent[:, 1], -tangent[:, 0]))/length[:, None]
        a = _cross(normal[:-1], normal[1:])
        b = length.sum()
        c = area-_cross(q[:-1], q[1:])
        if b*b+4*a*c < 0:
            return None
        q[1:-1] += (2*c/(b+math.sqrt(b*b+4*a*c)))*normal
        # With a common parameter the pointwise difference is piecewise
        # linear. Its maximum norm occurs at a knot of one of the two paths.
        q += path[0]
        q[0], q[-1] = path[0], path[-1]
        u = np.arange(n+1)
        old = np.column_stack([np.interp(t, u, v) for v in path.T])
        new = np.column_stack([np.interp(u, t, v) for v in q.T])
        shift = max(np.hypot(*(q-old).T).max(), np.hypot(*(new-path).T).max())
        if shift <= limit:
            return np.rint(t).astype(int), q, float(shift)
        m += max(1, m//10)
    return None


def _clearances(points, edges, eid, candidates, prev, nxt, domain, protected, limit):
    """Only the two incident continuation edges can be ignored at a degree-2 joint."""
    # Testing thousands of chords against a large port-connected island
    # one by one is quadratic. Index the wall segments for distances and
    # query in the opposite direction for containment, preparing each
    # protected polygon once. An arc wholly within a pad is fixed too.
    rings = s.get_rings(s.get_parts([domain, *protected]))
    walls, ring = s.get_coordinates(rings, return_index=True)
    i = np.flatnonzero(ring[1:] == ring[:-1])
    border = s.linestrings(np.stack((walls[i], walls[i+1]), axis=1))
    lines = s.linestrings(points[edges])
    tree = s.STRtree(np.concatenate((lines, border)))
    left, right = tree.query(lines[eid[candidates]], predicate='dwithin', distance=10*limit)
    i = candidates[left]
    take = (right != eid[i]) & (right != eid[prev[i]]) & (right != eid[nxt[i]])
    a, b = eid[i[take]], right[take]
    clearance = np.full(len(edges), 10*limit)
    np.minimum.at(clearance, a, s.distance(lines[a], tree.geometries[b]))
    if protected:
        active = eid[candidates]
        covered = s.STRtree(lines[active]).query(protected, predicate='intersects')[1]
        clearance[active[covered]] = 0.
    return clearance[eid]


def compact_arcs(case, pitch, protected=()):
    """Reduce only regular chains with identical edge incidence on all foils.

    Work on a copy of the copper. The domain, barrel, source and port artwork
    stay fixed. A failure on one foil vetoes the entire set of shared edits.
    """
    parts, layer = s.get_parts(case.copper, return_index=True)
    live = ~s.is_empty(parts)
    parts, layer = parts[live], layer[live]
    rings, owner = s.get_rings(parts, return_index=True)
    before = int(s.get_num_coordinates(rings).sum()-len(rings))
    info = dict(copper_vertices_before=before, copper_vertices_after=before,
                arc_groups=0, shared_arc_groups=0, max_arc_shift_mm=0.)
    if before < 6:
        return case, info
    xy, ring = s.get_coordinates(rings, return_index=True)
    # Remove only the closing duplicate vertex of each ring.
    keep = np.r_[ring[1:] == ring[:-1], False]
    xy, ring = xy[keep], ring[keep]
    starts = np.flatnonzero(np.r_[True, ring[1:] != ring[:-1]])
    ends = np.r_[starts[1:], before]-1
    nxt = np.arange(before)+1
    nxt[ends] = starts
    prev = np.empty_like(nxt)
    prev[nxt] = np.arange(before)
    delta = xy[nxt]-xy
    length = np.hypot(*delta.T)
    heading = np.arctan2(delta[:, 1], delta[:, 0])
    turn = (heading-heading[prev]+np.pi) % (2*np.pi)-np.pi
    # Three equal chords and two equal signed turns. The first and last
    # edge of a partial arc are left intact even at tangent trace joins.
    same = (np.abs(length-length[prev]) < 1.e-8) & (length > 1.e-6)
    regular = (same & same[nxt] & (np.abs(turn-turn[nxt]) < 1.e-7)
               & (np.abs(turn) > 1.e-6) & (np.abs(turn) < .2))
    if not regular.any():
        return case, info

    # Use exact coordinate identities, independent of winding and ring start.
    # A layer joining or leaving the shared path creates a branch. Lock both
    # incident edges there. Never merge a close but distinct concentric arc.
    order = np.lexsort(xy.T)
    distinct = np.r_[True, np.any(xy[order[1:]] != xy[order[:-1]], axis=1)]
    points = xy[order[distinct]]
    vid = np.empty(before, np.int64)
    vid[order] = np.cumsum(distinct)-1
    keys = np.sort(np.column_stack((vid, vid[nxt])), axis=1)
    code = keys[:, 0]*len(points) + keys[:, 1]
    _, first, eid, copies = np.unique(code, return_index=True, return_inverse=True, return_counts=True)
    edges = keys[first]
    degree = np.bincount(edges.ravel())
    regular &= (degree[vid] == 2) & (degree[vid[nxt]] == 2)
    eligible = np.ones(len(edges), bool)
    eligible[eid[~regular]] = False
    candidates = first[eligible]
    if not len(candidates):
        return case, info
    fixed = [area for _, area, _ in case.sources] + list(protected)
    if case.foil is not None:
        fixed.append(case.foil)
    limit = min(.001, .01*pitch)
    clearance = _clearances(points, edges, eid, candidates, prev, nxt, case.domain, fixed, limit)
    # Freeze crossings plus a neighbouring chord. Both sides of a narrow
    # gap may move, each by at most one tenth of the original clearance.
    free = clearance > 1.e-7
    run = (eligible[eid] & (first[eid] == np.arange(before)) & free & free[prev] & free[nxt]
           & (.1*clearance > .15*length*np.abs(turn)))
    # Anchor one edge of any entirely free ring. Open chains can wrap the seam.
    run[ends[np.logical_and.reduceat(run, starts)]] = False
    moved = points.copy()
    retain = np.ones(len(points), bool)
    groups = shared = 0
    max_shift = 0.
    for start in np.flatnonzero(run & ~run[prev]):
        chain = [start]
        while run[chain[-1]]:
            chain.append(nxt[chain[-1]])
        if len(chain) < 6:
            continue
        cap = min(limit, .1*clearance[chain[:-1]].min())
        change = _resample(xy[chain], length[start], abs(turn[start]), cap)
        if change is None:
            continue
        index, q, shift = change
        ids = vid[chain]
        retain[ids] = False
        retain[ids[index]] = True
        moved[ids[index]] = q
        groups += 1
        shared += int(copies[eid[start]] > 1)
        max_shift = max(max_shift, shift)
    if not groups:
        return case, info

    take = retain[vid]
    new_rings = s.linearrings(moved[vid[take]], indices=ring[take])
    changed = s.polygons(new_rings, indices=owner)
    if (np.any(s.is_ccw(rings) != s.is_ccw(new_rings))
            or np.any(s.get_num_interior_rings(parts) != s.get_num_interior_rings(changed))
            or not np.allclose(s.area(parts), s.area(changed), rtol=1.e-10, atol=1.e-12)):
        return case, info
    copper = list(case.copper)
    for k in np.unique(layer):
        pieces = changed[layer == k]
        old = copper[k]
        new = s.MultiPolygon(pieces) if old.geom_type == 'MultiPolygon' else pieces[0]
        if (not new.is_valid or len(pieces) != s.get_num_geometries(old)
                or abs(new.area-old.area) > 1.e-10*max(1., old.area)):
            return case, info
        copper[k] = new
    info.update(copper_vertices_after=int(take.sum()), arc_groups=groups,
                shared_arc_groups=shared, max_arc_shift_mm=max_shift)
    return replace(case, copper=copper), info
