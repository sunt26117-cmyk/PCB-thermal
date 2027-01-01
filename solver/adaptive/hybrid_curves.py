"""Line/arc fitting for the common mixed-board geometry, in millimetres.

All inputs are immutable, already clipped artwork. Only the resulting knots
are used in the mesh. Nothing here is evaluated at a temperature or time step.
"""
import math
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
import shapely as s


@dataclass(frozen=True)
class Contours:
    """Paths and their shared topology. One outgoing edge per ring vertex."""
    xy: np.ndarray
    ring: np.ndarray
    rings: np.ndarray
    owner: np.ndarray
    layer: np.ndarray
    starts: np.ndarray
    nxt: np.ndarray
    prev: np.ndarray
    heading: np.ndarray
    turn: np.ndarray
    smooth: np.ndarray
    vid: np.ndarray
    eid: np.ndarray
    first: np.ndarray
    copies: np.ndarray
    active: np.ndarray | None = None


@lru_cache(maxsize=96)
def _unit_ring(n):
    a = np.arange(n)*(2*math.pi/n)
    return np.column_stack((np.cos(a), np.sin(a)))


@lru_cache(maxsize=256)
def _regular_cost(old, n):
    """Scale-independent symmetric difference for concentric regular rings."""
    target = s.Polygon(_unit_ring(old))
    r = math.sqrt(2*target.area/(n*math.sin(2*math.pi/n)))
    return r, (target ^ s.Polygon(r*_unit_ring(n))).area


def equal_area_circle(center, radius, ring, pitch, limit, budget):
    """Re-discretize a circular contour, including unequally sampled arcs.

    Preserve the *input polygon* area. Bound both the displacement from
    that polygon and the deviation from the drill radius, on every ray.
    """
    xy = s.get_coordinates(ring)[:-1]-center
    old = len(xy)
    if (old <= 12 or old > 4096 or np.max(abs(np.hypot(*xy.T)-radius)) > 1.e-6
            or not s.contains_xy(s.Polygon(ring), *center)):
        return None
    # Require a full turn, with no backtracking. The centre alone is
    # insufficient for a comb or a slot whose vertices happen to be radial.
    theta = np.arctan2(xy[:, 1], xy[:, 0])
    step_angle = np.diff(np.unwrap(np.r_[theta, theta[0]]))
    if not (np.all(step_angle > 0) or np.all(step_angle < 0)):
        return None
    at = xy[:, 0].argmax()
    indices = (np.arange(old)-at)*(1 if step_angle[0] > 0 else -1)
    noise = np.hypot(*(xy-radius*_unit_ring(old)[indices]).T).max()
    r_lo = s.distance(s.Point(center), ring)
    r_hi = np.hypot(*xy.T).max()
    target = s.Polygon(ring)
    area = target.area
    limit = min(limit, .04*pitch, .024*radius)
    if budget <= 0.:
        return None
    # The symmetric difference for equal-area polygons scales as r²/n².
    # Seed conservatively and check the actual area for every proposal.
    seed = 4*int(min(old-4, 2.5*radius/math.sqrt(budget))/4)
    for n in range(max(12, seed), old, 4):
        step = 2*math.pi/n
        r = math.sqrt(2*area/(n*math.sin(step)))
        error = max(r-min(radius, r_lo), max(radius, r_hi)-r*math.cos(step/2))
        if error > limit or 2*r*math.sin(step/2) > pitch:
            continue
        # Absolute changed area, so outward and inward lobes cannot cancel.
        if noise < 1.e-10:
            scale, unit = _regular_cost(old, n)
            # Charge even the small departures from the cached unit rings.
            change = unit*radius**2 + 2*math.pi*max(r, radius)*(noise+abs(scale*radius-r))
        else:
            change = (target ^ s.Polygon(center+r*_unit_ring(n))).area
        if change <= budget:
            return s.LinearRing(center+r*_unit_ring(n)), r, n, float(error), change
    return None


def _swept_area(x, dy):
    """Exact integral of the absolute linear difference, including zero crossings."""
    left, right = dy[:-1], dy[1:]
    heights = abs(left)+abs(right)
    opposite = left*right < 0.
    heights[opposite] += 2*left[opposite]*right[opposite]/heights[opposite]
    return .5*float(np.diff(x) @ heights)


def _piece(path, pitch, limits, *, circular=False):
    """Fit a minor arc constrained by both endpoints, or a straight chord.

    In the chord frame the circle centre is (L/2, c). Least squares on
    x*(x-L)+y*y = 2*c*y works for nonuniform knots and either curvature.
    A fit is only a proposal. Compare the actual two polylines at *all*
    their knots in the same monotone chord coordinate. Between knots the
    signed discrepancy is linear, so this also bounds the reverse error.
    """
    end = path[-1]-path[0]
    length = math.hypot(*end)
    if length <= 1.e-8:
        return None
    tangent = end/length
    normal = np.array([-tangent[1], tangent[0]])
    p = path-path[0]
    x, y = p @ tangent, p @ normal
    x[-1], y[-1] = length, 0.
    if np.any(np.diff(x) <= 0.):
        return None
    limit = limits.min()
    height = abs(y).max()
    if height <= limit or np.all(np.maximum(abs(y[:-1]), abs(y[1:])) <= limits):
        return path[[0, -1]], float(height), 'line', _swept_area(x, y)
    if len(path) < 5:
        return None
    c = (y @ (x*(x-length)+y*y))/(2.*(y @ y))
    radius = math.hypot(.5*length, c)
    half = math.atan2(.5*length, abs(c))
    if half > math.pi/3:
        return None
    residual = np.max(abs(np.hypot(x-.5*length, y-c)-radius))
    if residual > .3*limits.max():
        return None
    # Limit both sagitta and chord length. The latter prevents a new long
    # spoke ending at an otherwise fine contact region.
    sagitta = min(radius, 2*(limits.max()-residual))
    angle = min(.45, pitch/radius, 4*math.asin(math.sqrt(sagitta/(2*radius))))
    count = max(2, math.ceil(2*half/angle))
    if circular:
        # A fitted copper interface may only be bent on part of its length
        # after the CAD partition. Keep *both* the fallback chords and the
        # circular sides within the pointwise tolerance. Only take this extra
        # knot cost when we still remove at least half of the exporter edges.
        for m in range(max(3, count), min(2*count+3, (len(path)+1)//2)):
            phi = np.linspace(-half, half, m+1)
            u = .5*length+radius*np.sin(phi)
            v = math.copysign(radius, c)*(math.cos(half)-np.cos(phi))
            u[0], u[-1], v[0], v[-1] = 0., length, 0., 0.
            sample = np.sort(np.r_[x, u[1:-1]])
            error = np.interp(sample, u, v)-np.interp(sample, x, y)
            shift = float(np.max(abs(error)))
            if shift + 2*radius*math.sin(half/(2*m))**2+2.e-8 > limit:
                continue
            knots = path[0]+u[:, None]*tangent+v[:, None]*normal
            knots[0], knots[-1] = path[0], path[-1]
            return knots, shift, 'circle', _swept_area(sample, error)
    for m in range(count, min(count+max(3, count//2), len(path)-1)):
        t = np.linspace(-half, half, m+1)
        u = .5*length+radius*np.sin(t)
        v = math.copysign(radius, c)*(math.cos(half)-np.cos(t))
        u[0], u[-1], v[0], v[-1] = 0., length, 0., 0.
        sample = np.sort(np.r_[x, u[1:-1]])
        error = np.interp(sample, u, v)-np.interp(sample, x, y)
        # One offset on the interior knots balances the swept area while
        # retaining both endpoints. Each original edge defines an interval
        # of admissible offsets. Intersect all intervals before accepting.
        left = np.maximum(0, np.searchsorted(x, sample)-1)
        right = np.minimum(len(limits)-1, np.searchsorted(x, sample, side='right')-1)
        bound = np.minimum(limits[left], limits[right])[1:-1]
        weight = np.minimum(1., np.minimum(sample/u[1], (length-sample)/(length-u[-2])))
        lo = ((-bound-error[1:-1])/weight[1:-1]).max()
        hi = ((bound-error[1:-1])/weight[1:-1]).min()
        if lo > hi:
            continue
        dx = np.diff(sample)
        ideal = -float(dx @ (error[1:]+error[:-1]))/(u[-2]+length-u[1])
        shift = min(hi, max(lo, ideal))
        v[1:-1] += shift
        error += shift*weight
        if np.any(abs(error[1:-1]) > bound):
            continue
        knots = path[0]+u[:, None]*tangent+v[:, None]*normal
        knots[0], knots[-1] = path[0], path[-1]
        return knots, float(abs(error).max()), 'circle', _swept_area(sample, error)
    return None


def _fit(path, pitch, limits, *, circular=False):
    """Bisect a compound trace until each piece is certified independently."""
    stack = [(0, len(path)-1)]
    while stack:
        a, b = stack.pop()
        if b-a < 2:
            continue
        limit = limits[a:b].min()
        result = _piece(path[a:b+1], pitch, limits[a:b], circular=circular) if limit > 1.e-7 else None
        if result is not None:
            yield a, b, *result
        elif b-a > 2:
            k = (a+b)//2
            stack.extend(((k, b), (a, k)))


def _spans(run, smooth, heading, nxt, prev, starts):
    """Bound the tangent cone. A span cannot contain its own opposite side."""
    closed = np.logical_and.reduceat(run & smooth, starts)
    breaks = ~run[prev] | ~smooth
    breaks[starts[closed]] = True
    for start in np.flatnonzero(run & breaks):
        chain = [start]
        while run[chain[-1]]:
            chain.append(nxt[chain[-1]])
            if breaks[chain[-1]]:
                break
        if len(chain) < 3:
            continue
        chain = np.asarray(chain)
        angles = np.unwrap(heading[chain[:-1]])
        stack = [(0, len(chain)-1)]
        while stack:
            a, b = stack.pop()
            if b-a < 2:
                continue
            sweep = np.ptp(angles[a:b])
            if sweep <= math.pi/3 and b-a <= 256:
                yield chain[a:b+1], sweep
            else:
                mid = (a+b)//2
                stack.extend(((mid, b), (a, mid)))


def _limits(graph, paths, sweep, domain, fixed, pitch):
    """Compute a budget per edge. Ignore only its own forward continuations.

    Comparing every chord to the next-but-one chord would turn the file's
    tessellation step into a false clearance. Group short edges first.
    A folded path, hole, slot or the far wall of the same island remains
    in the spatial index. Crossings only tighten budgets near the crossing.
    """
    xy, eid, first, copies = graph.xy, graph.eid, graph.first, graph.copies
    owner = graph.owner[graph.ring]
    prev, nxt, turn = graph.prev, graph.nxt, graph.turn
    count = len(paths)
    group = np.full(len(first), -1, int)
    start, end = np.array([(p[0], p[-1]) for p in paths]).T
    for k, p in enumerate(paths):
        group[eid[p[:-1]]] = k
    unused = np.flatnonzero(group < 0)
    group[unused] = count+np.arange(len(unused))
    other = first[unused]
    lines = np.concatenate(([s.LineString(xy[p]) for p in paths],
                            s.linestrings(np.stack((xy[other], xy[nxt[other]]), axis=1))))
    indices = np.r_[start, other]
    # Most exporters change their polygonization step at a tangent junction.
    # A nearby *continuation* of the very same ring is not its opposite
    # wall. Only discount a chain if the entire path along the ring is
    # almost as short as the Euclidean gap. A fold across a neck, a hole
    # or a near pass of two distinct nets must not satisfy this test.
    edge_mm = np.linalg.norm(xy[nxt]-xy, axis=1)
    offsets = np.r_[0., np.cumsum(edge_mm)[:-1]]
    perimeter = np.add.reduceat(edge_mm, graph.starts)
    ring = graph.ring[indices]
    begin = offsets[indices]
    stops = np.r_[end, nxt[other]]
    finish = offsets[stops]
    length = (finish-begin) % perimeter[ring]
    heading = xy[nxt]-xy
    heading /= np.maximum(edge_mm[:, None], 1.e-30)
    island = owner[indices]
    layers = graph.layer[island]
    shared = copies[eid[indices]] > 1
    if copies.max() > 1:
        # A span may have several different opposite walls, one per foil.
        # Joining their owner labels here only tightens the width guard.
        import scipy.sparse as sp
        repeat = first[eid] != np.arange(len(eid))
        row, col = owner[repeat], owner[first[eid[repeat]]]
        m = owner.max()+1
        adjacency = sp.csr_matrix((np.ones(len(row), bool), (row, col)), shape=(m, m))
        _, labels = sp.csgraph.connected_components(adjacency, directed=False)
        island = labels[island]
    cone = np.r_[sweep, np.zeros(len(other))]
    adjacent = group[eid[np.c_[prev[start], end]]]
    # A sharp reversal cannot be ignored as a tangent continuation.
    joined = cone[adjacent]+cone[:count, None]+abs(turn[np.c_[start, end]])
    adjacent[joined > math.radians(165.)] = -1
    tree = s.STRtree(lines)
    width = np.full(count, 1.)
    clearance = np.full(count, .1)
    live = np.zeros(count, bool)
    if graph.active is not None:
        live = np.array([graph.active[eid[p[:-1]]].any() for p in paths])
        adjacent[live[:, None] & (abs(turn[np.c_[start, end]]) > math.pi/2)] = -1
    for lo in range(0, count, 128):
        i, j = tree.query(lines[lo:min(count, lo+128)], predicate='dwithin', distance=1.)
        i += lo
        take = (j != i) & (j != adjacent[i, 0]) & (j != adjacent[i, 1])
        i, j = i[take], j[take]
        dist = s.distance(lines[i], lines[j])
        same = np.flatnonzero((ring[i] == ring[j]) & (dist > 1.e-7))
        u, v = i[same], j[same]
        around = perimeter[ring[u]]
        forward = (begin[v]-begin[u]) % around
        ab, ba = forward-length[u], around-forward-length[v]
        along = np.minimum(ab, ba)
        local = np.zeros(len(i), bool)
        # Even a short return can be the end cap of a U-shaped trace.
        # Both adjoining tangents must point FORWARD across the interval.
        a = stops[np.where(ab <= ba, u, v)]
        b = indices[np.where(ab <= ba, v, u)]
        delta = xy[b]-xy[a]
        local[same] = ((along > 0) & (along <= 1.2*dist[same]+1.e-8)
                       & ((delta*heading[prev[a]]).sum(axis=1) > .5*along)
                       & ((delta*heading[b]).sum(axis=1) > .5*along)
                       & ((heading[prev[a]]*heading[b]).sum(axis=1) > 0))
        same_layer = (layers[i] == layers[j]) | shared[i] | shared[j]
        across = (island[i] == island[j]) & same_layer & ~local
        # Connected-component labels can span different foils. A crossing
        # on another layer has zero projected distance, not zero trace width.
        # Its incident chords and neighbours stay pinned by the intersection
        # test and the per-edge limits below.
        projected = (layers[i] != layers[j]) & (dist <= 1.e-7)
        across &= ~projected
        np.minimum.at(width, i[across], dist[across])
        # Use the tightest same-layer clearance on the whole span. Other
        # layers can genuinely cross. Lock those intersections and apply
        # the per-chord guard below on either side of each crossing.
        separate = (dist > 1.e-7) & same_layer & ~local
        np.minimum.at(clearance, i[separate], dist[separate])
    del tree
    limit = np.minimum(np.minimum(.005*width, .05*clearance), .04*pitch)
    limit[width < .35] = np.minimum(limit[width < .35], .001)
    # Protect narrow current paths and close, independent same-plane nets.
    # Even on wide traces, a loaded edge gets at most a micron of movement.
    limit[live] = np.minimum(limit[live], .001)
    limit[live & ((width < .1) | (clearance < .05))] = 0.
    # The board edge, slots, drill cuts, pads and point probes are immutable.
    # Use boundaries for the distance; containment is locked before fitting.
    shapes = s.get_parts([domain, *fixed])
    borders = np.concatenate((s.get_rings(shapes), shapes[s.get_type_id(shapes) != s.GeometryType.POLYGON]))
    if fixed:
        near = s.STRtree(fixed).query(lines[:count], predicate='dwithin', distance=4*pitch)[0]
        limit[near] = np.minimum(limit[near], .002)
    cap = np.zeros(len(xy))
    edges = np.concatenate([p[:-1] for p in paths])
    guard = s.STRtree(np.concatenate((lines, borders)))
    for lo in range(0, len(edges), 512):
        ix = edges[lo:lo+512]
        block = group[eid[ix]]
        cap[ix] = limit[block]
        part = s.linestrings(np.stack((xy[ix], xy[nxt[ix]]), axis=1))
        i, j = guard.query(part, predicate='dwithin', distance=.1)
        k = block[i]
        take = (j != k) & (j != adjacent[k, 0]) & (j != adjacent[k, 1])
        i, j = i[take], j[take]
        np.minimum.at(cap, ix[i], .05*s.distance(part[i], guard.geometries[j]))
    return cap


def _circles(rings, eligible, domain, fixed, owner, allowance, pitch, starts, vid):
    """Handle a free circular pad as one turn, without an artificial seam."""
    if not eligible.any():
        return
    obstacles = np.concatenate((rings, s.get_rings(s.get_parts(domain)), np.asarray(fixed, object)))
    tree = s.STRtree(obstacles)
    loads = s.STRtree(fixed)
    for k in np.flatnonzero(eligible):
        path = s.get_coordinates(rings[k])[:-1]
        if not 16 <= len(path) <= 4096:
            continue
        center = path.mean(axis=0)
        radii = np.hypot(*(path-center).T)
        if np.ptp(radii) > 1.e-6:
            continue
        near = tree.query(rings[k], predicate='dwithin', distance=1.)
        distance = s.distance(rings[k], obstacles[near])
        same = near[distance <= 1.e-8]
        if np.any(same >= len(rings)) or not s.equals(rings[k], rings[same]).all():
            continue
        # A free circle may still be the rim of a thin annulus.
        neighbours = near[distance > 1.e-8]
        d = distance[distance > 1.e-8]
        local = neighbours < len(rings)
        facing = np.zeros(len(d), bool)
        facing[local] = np.isin(owner[neighbours[local]], owner[same])
        width = min(2*radii.min(), d[facing].min(initial=1.))
        cap = min(.05*d.min(initial=.1), .005*width, .001 if width < .35 else .005)
        if fixed and len(loads.query(rings[k], predicate='dwithin', distance=4*pitch)):
            cap = min(cap, .002)
        proposal = equal_area_circle(center, radii.mean(), rings[k], pitch, cap, allowance[owner[same]].min())
        # The whole circle has already been evaluated against its complete
        # area budget. Do not re-fit individual sectors to evade a rejection.
        ids = vid[starts[k]:starts[k]+len(path)]
        if proposal is None:
            yield k, None
            continue
        new, _, _, shift, cost = proposal
        knots = s.get_coordinates(new)
        if not s.is_ccw(rings[k]):
            knots = knots[::-1]
        yield k, (np.r_[ids, ids[0]], knots, shift, 'circle', len(same) > 1, cost)


def simplify(graph, allowance, domain, fixed, pitch, run, representative):
    """Commit a shared edit on every incidence or none. Never move a joint."""
    if not run.any():
        return None
    xy, ring, owner, rings = graph.xy, graph.ring, graph.owner, graph.rings
    starts, smooth = graph.starts, graph.smooth
    vid, eid, copies = graph.vid, graph.eid, graph.copies
    edits = []
    arcs = {}
    closed = np.logical_and.reduceat(run & smooth, starts)
    if graph.active is not None:
        # Keep a closed powered pad on its original artwork, including
        # every incidence of a common loop on another layer.
        fixed_circle = closed & np.logical_or.reduceat(graph.active[eid], starts)
        representative[fixed_circle[ring]] = False
        closed[fixed_circle] = False
    if closed.any():
        for k, proposal in _circles(rings, closed, domain, fixed, owner, allowance, pitch, starts, vid):
            start = starts[k]
            representative[start:start+s.get_num_coordinates(rings[k])-1] = False
            if proposal is not None:
                edits.append(proposal)
    # Keep the tangent continuation through fixed intersections for sizing.
    # Split there *before* fitting so the junction itself never moves.
    spans = [(p, sweep) for p, sweep in _spans(representative, smooth, graph.heading,
                                               graph.nxt, graph.prev, starts) if run[p[:-1]].any()]
    paths = ()
    if spans:
        paths, sweep = zip(*spans)
        limits = _limits(graph, paths, sweep, domain, fixed, pitch)
    for p in paths:
        cuts = np.diff(run[p[:-1]].astype(np.int8), prepend=0, append=0)
        for begin, end in zip(np.flatnonzero(cuts == 1), np.flatnonzero(cuts == -1)):
            path = p[begin:end+1]
            loaded = graph.active is not None and graph.active[eid[path[:-1]]].any()
            for a, b, knots, shift, kind, cost in _fit(xy[path], pitch, limits[path[:-1]],
                                                       circular=loaded):
                ids = vid[path[a:b+1]]
                edits.append((ids, knots, shift, kind, copies[eid[path[a]]] > 1, cost))
                if loaded and kind == 'circle':
                    arcs[int(ids[1])] = float(limits[path[a:b]].min())
    if not edits:
        return None

    def apply(proposals):
        take = np.ones(vid.max()+1, bool)
        points = np.empty((len(take), 2))
        points[vid] = xy
        charge = np.zeros(len(take))
        for ids, knots, _, _, _, cost in proposals:
            # One interior vertex identifies all incidences of this edit,
            # regardless of layer, winding or the start of the ring.
            charge[ids[1]] = cost
            take[ids[1:-1]] = False
            if ids[0] == ids[-1]:
                points[ids[0]] = knots[0]
            # The indices carry the new knots in order, also in reverse on
            # the other side of a shared edge. They are not new CAD IDs.
            chosen = ids[1:len(knots)-1]
            take[chosen] = True
            points[chosen] = knots[1:-1]
        mask = take[vid]
        if np.any(np.bincount(ring[mask], minlength=len(owner)) < 3):
            return None, None
        loops = s.linearrings(points[vid[mask]], indices=ring[mask])
        changed = s.polygons(loops, indices=owner)
        touched = np.unique(owner[ring[~mask]])
        invalid = ~s.is_valid(changed)
        gross = np.bincount(owner[ring], weights=charge[vid], minlength=len(allowance))
        invalid |= gross > allowance
        return (loops, changed, mask, touched, gross), invalid

    # A tiny island cannot consume another one's budget or block unrelated
    # edits. Roll back all incidences of any rejected span together.
    trial, invalid = apply(edits)
    if trial is None:
        return None
    if invalid.any():
        veto = np.zeros(vid.max()+1, bool)
        veto[vid[invalid[owner[ring]]]] = True
        edits = [edit for edit in edits if not veto[edit[0][1:-1]].any()]
        if not edits:
            return None
        trial, invalid = apply(edits)
        if trial is None or invalid.any():
            return None
    info = dict(arc_groups=len(edits), shared_arc_groups=sum(int(p[4]) for p in edits),
                max_arc_shift_mm=max(p[2] for p in edits), line_fits=sum(p[3]=='line' for p in edits),
                circle_fits=sum(p[3]=='circle' for p in edits))
    if graph.active is not None:
        loaded_ids = np.zeros(vid.max()+1, bool)
        loaded_ids[vid[graph.active[eid]]] = True
        info['loaded_fits'] = sum(int(loaded_ids[p[0][1:-1]].any()) for p in edits)
        # Certify the final knots and charge the possible curved area to
        # every incident island after any partial rollbacks.
        from .foil_arcs import candidates
        info['_foil_arcs'] = candidates(graph, edits, arcs, allowance-trial[-1])
    return (*trial, info)
