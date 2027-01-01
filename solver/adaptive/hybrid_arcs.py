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
    features = s.get_parts([domain, *protected])
    rings = s.get_rings(features)
    walls, ring = s.get_coordinates(rings, return_index=True)
    i = np.flatnonzero(ring[1:] == ring[:-1])
    border = s.linestrings(np.stack((walls[i], walls[i+1]), axis=1))
    lines = s.linestrings(points[edges])
    # A point or line may lie wholly inside the sliver being removed.
    # Such objects have no polygon rings and must be indexed directly.
    other = features[s.get_type_id(features) != s.GeometryType.POLYGON]
    tree = s.STRtree(np.concatenate((lines, border, other)))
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


def _inscribe(path, side, clearance, limit, pitch):
    """Keep original vertices only. Copper is on the left for side=+1.

    A legal chord has the whole replaced polyline on its non-copper side.
    Monotone projection gives a pointwise displacement bound, even on an
    arc with unequal chords, repeated rounding errors or local inflections.
    """
    n = len(path)-1
    keep = np.ones(n+1, bool)
    stack = [(0, n)]
    shift = 0.
    while stack:
        a, b = stack.pop()
        if b-a < 2:
            continue
        u, v = path[b]-path[a]
        length = math.hypot(u, v)
        if 0. < length <= .5*pitch and b-a <= 64:
            x, y = (path[a:b+1]-path[a]).T
            along = x*u+y*v
            distance = side*(x[1:-1]*v-y[1:-1]*u)/length
            cap = min(limit, .1*clearance[a:b].min())
            if (distance.min() >= 0. and distance.max() <= cap
                    and np.all(along[1:] > along[:-1])):
                keep[a+1:b] = False
                shift = max(shift, float(distance.max()))
                continue
        mid = (a+b)//2
        stack.extend(((a, mid), (mid, b)))
    return np.flatnonzero(~keep), shift


def _loaded_islands(reference, driven):
    """Locate SI components before any bore or foil approximation.

    An island can occur on several foils. If geometry identity cannot be
    established, keep the existing complete protection for that selection.
    """
    idx = s.STRtree(reference)
    mask = np.zeros(len(reference), bool)
    for part in driven:
        ids = idx.query(part)
        ids = ids[np.all(s.bounds(reference[ids]) == s.bounds(part), axis=1)]
        try:
            ids = ids[s.equals(reference[ids], part)]
        except s.errors.GEOSException:
            return None
        if not len(ids):
            return None
        mask[ids] = True
    return mask


def compact_arcs(case, pitch, protected=(), *, inward=False, original=None, adaptive=False,
                 driven=()):
    """Reduce chains with identical edge incidence on all foils.

    Work on a copy of the copper. The domain, barrel, source and port artwork
    stay fixed. The reference mode preserves area. The one-sided mode also
    handles irregular short chords without adding any metal. The adaptive
    mode fits lines and circles with separate added and removed area audits.
    """
    parts, layer = s.get_parts(case.copper, return_index=True)
    live = ~s.is_empty(parts)
    parts, layer = parts[live], layer[live]
    rings, owner = s.get_rings(parts, return_index=True)
    before = int(s.get_num_coordinates(rings).sum()-len(rings))
    info = dict(copper_vertices_before=before, copper_vertices_after=before,
                arc_groups=0, shared_arc_groups=0, max_arc_shift_mm=0.)
    if adaptive:
        info.update(line_fits=0, circle_fits=0, arc_added_mm2=[0.]*len(case.copper))
    if inward or adaptive:
        info['arc_removed_mm2'] = [0.]*len(case.copper)
        reference = parts if original is None else s.get_parts(original)
        reference = reference[~s.is_empty(reference)]
        if len(reference) != len(parts):
            return case, info
    loaded = None
    if driven:
        loaded = _loaded_islands(reference, driven) if adaptive else None
        if loaded is None:
            protected = [*protected, *driven]
        else:
            info.update(loaded_islands=int(loaded.sum()), loaded_fits=0)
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
    if inward or adaptive:
        # Recognize candidate strokes regardless of the exporter step.
        smooth = np.abs(turn) < .2
        regular = (smooth | smooth[nxt]) & (length > 1.e-6) & (length < (.5 if adaptive else .2)*pitch)
    else:
        # The fine reference requires three equal chords and two equal
        # signed turns, allowing tiny coordinate rounding on export.
        chord_tol = np.minimum(3.e-6, .001*length)
        turn_tol = np.minimum(.03*np.abs(turn), 6.e-6/np.maximum(length, 1.e-6))
        same = (np.abs(length-length[prev]) < np.maximum(1.e-8, chord_tol)) & (length > 1.e-6)
        regular = (same & same[nxt] & (np.abs(turn-turn[nxt]) < np.maximum(1.e-7, turn_tol))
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
    if inward or adaptive:
        exterior = np.r_[True, owner[1:] != owner[:-1]]
        side = np.where(s.is_ccw(rings) == exterior, 1, -1)[ring]
        # Independent of ring winding. Opposite copper sides on a shared
        # edge cannot both shrink, so lock the entire opposing incidence.
        direction = side*np.where(vid < vid[nxt], 1, -1)
        eligible[eid[direction != direction[first[eid]]]] = False
    candidates = first[eligible]
    if not len(candidates):
        return case, info
    fixed = [area for _, area, _ in case.sources] + list(protected)
    if case.foil is not None:
        fixed.append(case.foil)
    limit = min(.001, .01*pitch)
    clearance = _clearances(points, edges, eid, candidates, prev, nxt, case.domain, fixed,
                            1.e-7 if adaptive else limit)
    # Freeze crossings plus a neighbouring chord. Adaptive clearance and
    # width limits are applied to the physical spans after this lock.
    free = clearance > 1.e-7
    representative = eligible[eid] & (first[eid] == np.arange(before))
    run = representative & free & free[prev] & free[nxt]
    if adaptive:
        from .hybrid_curves import Contours, simplify
        allowance = .001*s.area(reference)
        if hasattr(case, 'rim_charge'):
            allowance -= case.rim_charge
        elif original is not None and original is not case.copper:
            allowance -= s.area(s.symmetric_difference(parts, reference))
        active = None
        if loaded is not None:
            # Apply the tightest rules to every occurrence of a shared edge.
            active = np.zeros(len(first), bool)
            active[eid[loaded[owner[ring]]]] = True
        graph = Contours(xy, ring, rings, owner, layer, starts, nxt, prev, heading, turn, smooth,
                         vid, eid, first, copies, active)
        result = simplify(graph, allowance, case.domain, fixed, pitch, run, representative)
        if result is None:
            return case, info
        loops, changed, take, touched, gross, stats = result
        if (np.any(s.is_ccw(loops) != s.is_ccw(rings))
                or np.any(s.get_num_interior_rings(changed) != s.get_num_interior_rings(parts))):
            return case, info
        copper = list(case.copper)
        for k in np.unique(layer[touched]):
            pieces = changed[layer == k]
            new = s.MultiPolygon(pieces) if copper[k].geom_type == 'MultiPolygon' else pieces[0]
            if not new.is_valid or len(pieces) != s.get_num_geometries(copper[k]):
                return case, info
            copper[k] = new
        if loaded is not None:
            focus = touched[loaded[touched]]
            if len(focus):
                # Contact, drill and cut geometry must remain untouched
                # after committing all shared edits and charging the bores.
                try:
                    swept = s.symmetric_difference(parts[focus], changed[focus])
                    if (np.any(s.area(swept) > allowance[focus]) or
                            len(s.STRtree([case.domain.boundary, *fixed]).query(
                                swept, predicate='intersects')[0])):
                        return case, info
                except s.errors.GEOSException:
                    return case, info
        delta = s.area(changed[touched])-s.area(parts[touched])
        total = gross[touched]
        for key, area in [('arc_added_mm2', np.maximum(0., (total+delta)*.5)),
                          ('arc_removed_mm2', np.maximum(0., (total-delta)*.5))]:
            info[key] = np.bincount(layer[touched], weights=area, minlength=len(copper)).tolist()
        plan = stats.pop('_foil_arcs', None)
        info.update(stats, copper_vertices_after=int(take.sum()))
        updated = replace(case, copper=copper)
        if plan is not None:
            updated.foil_arcs = plan
            info.update(foil_arc_candidates=len(plan.edges),
                        foil_arc_reserve_mm2=np.pad(plan.reserve, (0,len(case.copper)-len(plan.reserve))).tolist(),
                        max_arc_shift_mm=max(stats['max_arc_shift_mm'], plan.bound))
        return updated, info
    if not inward:
        run &= .1*clearance > .15*length*np.abs(turn)
    # Anchor one edge of any entirely free ring. Open chains can wrap the seam.
    run[ends[np.logical_and.reduceat(run, starts)]] = False
    moved = points.copy()
    retain = np.ones(len(points), bool)
    groups = shared = 0
    max_shift = 0.
    edits = []
    # A corner can be the endpoint of two chains but never be removed.
    breaks = ~run[prev]
    if inward:
        breaks |= ~smooth
    for start in np.flatnonzero(run & breaks):
        chain = [start]
        while run[chain[-1]]:
            chain.append(nxt[chain[-1]])
            if inward and not smooth[chain[-1]]:
                break
        if len(chain) < 6:
            continue
        if inward:
            remove, shift = _inscribe(xy[chain], side[start], clearance[chain[:-1]], limit, pitch)
            if len(remove):
                ids = vid[chain][remove]
                retain[ids] = False
                edits.append((ids, shift, copies[eid[start]] > 1))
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
    if inward and edits:
        # A tiny island must not be charged against a plane's area budget.
        # Roll back every occurrence of an affected shared chain together.
        take = retain[vid]
        trial = s.polygons(s.linearrings(xy[take], indices=ring[take]), indices=owner)
        loss = s.area(reference)-s.area(trial)
        veto = (loss < 0.) | (loss > .001*s.area(reference)) | ~s.is_valid(trial)
        locked = np.zeros(len(points), bool)
        locked[vid[veto[owner[ring]]]] = True
        for ids, shift, multiple in edits:
            if locked[ids].any():
                retain[ids] = True
                continue
            groups += 1
            shared += int(multiple)
            max_shift = max(max_shift, shift)
    if not groups:
        return case, info

    take = retain[vid]
    new_rings = s.linearrings(moved[vid[take]], indices=ring[take])
    changed = s.polygons(new_rings, indices=owner)
    if (np.any(s.is_ccw(rings) != s.is_ccw(new_rings))
            or np.any(s.get_num_interior_rings(parts) != s.get_num_interior_rings(changed))):
        return case, info
    if inward:
        affected = np.unique(owner[ring[~take]])
        a, b = reference[affected], changed[affected]
        loss = s.area(a)-s.area(b)
        if (np.any(loss < 0.) or np.any(loss > .001*s.area(a)) or not s.is_valid(b).all()
                or not s.covers(a, b).all()):
            return case, info
    elif not np.allclose(s.area(parts), s.area(changed), rtol=1.e-10, atol=1.e-12):
        return case, info
    copper = list(case.copper)
    removed = [0.]*len(copper)
    for k in np.unique(layer):
        pieces = changed[layer == k]
        old = copper[k]
        new = s.MultiPolygon(pieces) if old.geom_type == 'MultiPolygon' else pieces[0]
        if not new.is_valid or len(pieces) != s.get_num_geometries(old):
            return case, info
        if inward:
            if new.area > old.area:
                return case, info
            removed[k] = old.area-new.area
        elif abs(new.area-old.area) > 1.e-10*max(1., old.area):
            return case, info
        copper[k] = new
    if inward:
        info['arc_removed_mm2'] = removed
    info.update(copper_vertices_after=int(take.sum()), arc_groups=groups,
                shared_arc_groups=shared, max_arc_shift_mm=max_shift)
    return replace(case, copper=copper), info
