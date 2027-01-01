"""Match redundant cross-layer chords before noding a common XY mesh (mm).

Only the scaffold is shared. A material patch records the strip to integrate
on each original foil. The Boolean island labels stay independent.
"""
from copy import copy
from dataclasses import dataclass

import numpy as np
import shapely as s

from .foil_arcs import FoilArcs
from .hybrid_mesh import _GRID

_MAX_MOVE = .001
_MIN_SEGMENTS = 12


@dataclass(frozen=True)
class MaterialPatch:
    # XOR of old/new straight geometry by layer, before bending shared sides.
    strips: tuple
    edges: np.ndarray
    centers: np.ndarray
    original: tuple
    delta: np.ndarray


def _chains(xy, starts, nxt, prev, pitch):
    """Open runs between shoulders. Never cut a free circle at its seam."""
    d = xy[nxt]-xy
    lengths = np.linalg.norm(d, axis=1)
    short = (lengths > 1.e-8) & (lengths < min(.06, .45*pitch))
    forward = (d*d[prev]).sum(1) > .94*lengths*lengths[prev]
    split = short & ~(short[prev] & forward)
    if not split.any():
        return []
    # Cyclic indices avoid choosing a privileged CAD origin.
    ends = np.r_[starts[1:],len(xy)]
    paths = []
    for i in np.flatnonzero(split):
        k = i
        for _ in range(1024):
            k = nxt[k]
            if not short[k] or not forward[k]:
                break
        else:
            continue
        layer_ring = np.searchsorted(ends, i, side='right')
        size = ends[layer_ring]-starts[layer_ring]
        count = (k-i) % size
        if _MIN_SEGMENTS <= count <= size-3:
            paths.append((i-starts[layer_ring]+np.arange(count+1))%size+starts[layer_ring])
    return paths


def _groups(paths, xy, radius=_MAX_MOVE):
    """Nearby pairs must match both endpoints, including reversed windings."""
    if len(paths) < 2:
        return
    from scipy.spatial import cKDTree
    ends = np.array([xy[p[[0,-1]]] for p in paths])
    tree = cKDTree(ends.mean(axis=1))
    used = set()
    for i, pair in enumerate(ends):
        if i in used:
            continue
        hits = tree.query_ball_point(pair.mean(axis=0),radius)
        if not 2 <= len(hits) <= 64:
            continue
        found = []
        for j in sorted(hits):
            if j in used:
                continue
            q = paths[j]
            if np.max(np.linalg.norm(ends[j]-pair, axis=1)) <= radius:
                found.append(q)
            elif np.max(np.linalg.norm(ends[j,::-1]-pair, axis=1)) <= radius:
                found.append(q[::-1])
            else:
                continue
            used.add(j)
        if len(found) > 1:
            yield found


def _fixed_inner_spans(paths,xy):
    """Recover a common interior even when the shoulders cannot move.

    Anchor both ends at existing, coincident CAD knots. Keep the original
    shoulder segments on both sides, including their intersections. The
    relaxed search radius is never used as a displacement tolerance.
    """
    for runs in _groups([p for p in paths if len(p)>=36],xy,4*_MAX_MOVE):
        # Only genuine repeated intersections benefit from this pass.
        if all(np.array_equal(xy[p],xy[runs[0]]) for p in runs[1:]):
            continue
        cuts = []
        for p in runs:
            keys = map(tuple, np.rint(xy[p]/_GRID).astype(np.int64))
            cuts.append({q:j for j,q in enumerate(keys) if 1<=j<len(p)-1})
        common = [key for key in cuts[0] if all(key in other for other in cuts[1:])]
        if len(common)<4:
            continue
        start = [idx[common[0]] for idx in cuts]
        stop  = [idx[common[-1]] for idx in cuts]
        if min(b-a for a,b in zip(start,stop))<2*_MIN_SEGMENTS:
            continue
        inner = [p[a:b+1] for p,a,b in zip(runs,start,stop)]
        tails = [end for p,a,b in zip(runs,start,stop) for end in (p[a::-1],p[b:])]
        yield inner,tails


def _common_spans(paths, xy, plane):
    """A fillet may end on one layer and continue into another turn on the next.

    Match from a common shoulder to the last existing knot of the shorter
    trace. The longer trace keeps its own continuation, including its first
    untouched knot. No extrapolation or matching by circle centre alone.
    """
    from scipy.spatial import cKDTree
    runs = [p for p in paths if len(p)>=2*_MIN_SEGMENTS]
    if len(runs)<2:
        return
    runs += [p[::-1] for p in runs]
    endpoints = xy[[p[0] for p in runs]]
    tree = cKDTree(endpoints)
    for i,neighbours in enumerate(tree.query_ball_point(endpoints,_MAX_MOVE)):
        if not 2<=len(neighbours)<=64:
            continue
        p = runs[i]
        end = xy[p[-1]]
        found,tails = [p],[]
        for j in sorted(neighbours):
            q = runs[j]
            if plane[q[0]]==plane[p[0]]:
                continue
            if np.linalg.norm(xy[q[-1]]-end)<=_MAX_MOVE:
                found.append(q)
                continue
            d = np.linalg.norm(xy[q]-end,axis=1)
            stop = d.argmin()
            if (d[stop]>_MAX_MOVE or stop<_MIN_SEGMENTS or
                    len(q)-stop<3 or stop<.4*(len(q)-1)):
                continue
            # Only a forward, diverging continuation can be exempted from
            # the close-neighbour check. A folded neck stays protected.
            tangent = xy[q[stop]]-xy[q[stop-1]]
            tail = xy[q[stop+1:]]-xy[q[stop]]
            if np.min(tail @ tangent)<=0.:
                continue
            found.append(q[:stop+1])
            tails.append(q[stop:])
        if tails:
            yield found,tails


def _split_at_crossings(xy,paths,obstacles,pitch):
    """Keep every transverse crossing and a collar of original vertices.

    Try each shoulder once. The retained tail includes the crossing itself,
    so neither its intersection position nor its edge direction can move.
    """
    blocked = s.union_all(obstacles)
    for direction in (1,-1):
        runs = [p[::direction] for p in paths]
        stop = []
        for p in runs:
            segments = s.linestrings(np.stack([xy[p[:-1]],xy[p[1:]]],axis=1))
            near = np.flatnonzero(s.dwithin(segments,blocked,.006))
            if not len(near):
                break
            stop.append(int(near[0])-1)
        if len(stop)!=len(runs) or min(stop)<2*_MIN_SEGMENTS:
            continue
        # Phase-shifted Gerbers can have unequal knot counts. End the
        # common section at a nearby original knot on every layer.
        for last in range(stop[0],max(_MIN_SEGMENTS,stop[0]-5),-1):
            anchor = xy[runs[0][last]]
            cut = [int(np.argmin(np.linalg.norm(xy[p[:end+1]]-anchor,axis=1)))
                   for p,end in zip(runs,stop)]
            if min(cut)<_MIN_SEGMENTS:
                continue
            prefix = [p[:k+1] for p,k in zip(runs,cut)]
            trial = _fit([xy[p] for p in prefix],pitch)
            if trial is not None:
                yield prefix,trial,[p[k:] for p,k in zip(runs,cut)]
                break


def _fit(paths, pitch, *, budget=_MAX_MOVE):
    """Certify whole segments, including closest interior projections.

    Monotone polar angles give a two-way bound for every angle in the
    common interval. Charge the two endpoint mismatches separately.
    """
    a, b = np.mean([p[[0,-1]] for p in paths], axis=0)
    d = b-a
    width = np.linalg.norm(d)
    if width < .025:
        return None
    u = d/width
    n = np.array([-u[1],u[0]])
    samples = np.vstack(paths)
    tolerance = min(_MAX_MOVE,.02*pitch,budget)
    ends = max(np.linalg.norm(p[[0,-1]]-[a,b],axis=1).max() for p in paths)
    if ends > .5*tolerance:
        return None
    if max(np.abs((samples-a) @ n)) <= .25*tolerance:
        if any((np.diff(p,axis=0) @ u <= 0).any() for p in paths):
            return None
        error = ends+max(np.abs((samples-a) @ n))
        return np.array([a,b]), None, error+2.e-8, 0.
    # Least-squares centre constrained to the common end bisector.
    q = samples-(a+b)*.5
    h = 2*(q @ n)
    if h @ h <= 1.e-18:
        return None
    c = (a+b)*.5+n*(h @ ((q*q).sum(1)-.25*width**2)/(h @ h))
    r = np.linalg.norm(a-c)
    sweep = 2.*np.arcsin(min(1.,.5*width/r))
    if not .025 < sweep < 2.95:
        return None
    direction = np.sign((a[0]-c[0])*(b[1]-c[1])-(a[1]-c[1])*(b[0]-c[0]))
    bound = 0.
    for path in paths:
        p = path-c
        v = np.diff(p,axis=0)
        polar = np.unwrap(np.arctan2(p[:,1],p[:,0]))
        if (direction*np.diff(polar) <= 0.).any() or abs(polar[-1]-polar[0]) >= np.pi:
            return None
        # Squared radius is quadratic on each entire input segment.
        t = np.clip(-(p[:-1]*v).sum(1)/(v*v).sum(1), 0., 1.)
        radii = np.linalg.norm(np.vstack([p,p[:-1]+t[:,None]*v]),axis=1)
        tip = p[[0,-1]]
        projection = c+r*tip/np.linalg.norm(tip,axis=1)[:,None]
        bound = max(bound, np.abs(radii-r).max()+np.linalg.norm(projection-[a,b],axis=1).max())
    room = tolerance-bound-4.e-8
    if room <= 0.:
        return None
    # The chord must pass even if a later cut precludes a two-sided arc.
    step = min(.39, 4*np.arcsin(np.sqrt(min(1.,room/(2*r)))))
    m = max(2, int(np.ceil(sweep/step)))
    if m*2 > min(len(p)-1 for p in paths):
        return None
    theta = np.arctan2(*(a-c)[::-1])+direction*np.linspace(0.,sweep,m+1)
    knots = c+r*np.c_[np.cos(theta),np.sin(theta)]
    knots[0],knots[-1] = a,b
    reserve = .5*r*r*m*(sweep/m-np.sin(sweep/m))+2.e-8*np.linalg.norm(np.diff(knots,axis=0),axis=1).sum()
    return knots,c,bound+2*r*np.sin(.25*sweep/m)**2+2.e-8,reserve


def align(case, pitch, protected=(), original=None):
    """Retain exact selected networks, contacts, holes and ambiguous artwork."""
    stats = dict(shared_fits=0)
    if len(case.copper) < 2:
        return case,stats
    parts, layers = s.get_parts(case.copper,return_index=True)
    valid = ~s.is_empty(parts)
    parts,layers = parts[valid],layers[valid]
    if len(parts) < 2:
        return case,stats
    rings, owner = s.get_rings(parts,return_index=True)
    sizes = s.get_num_coordinates(rings)-1
    starts = np.cumsum(sizes)-sizes
    idx = np.arange(sizes.sum())
    ring = np.repeat(np.arange(len(rings)), sizes)
    xy = s.get_coordinates(rings)[idx+ring]
    nxt,prev = idx+1,idx-1
    nxt[starts+sizes-1],prev[starts] = starts,starts+sizes-1
    plane = layers[owner[ring]]
    paths = _chains(xy,starts,nxt,prev,pitch)
    groups = list(_common_spans(paths,xy,plane))
    groups.extend((p,[]) for p in _groups(paths,xy))
    groups.extend(_fixed_inner_spans(paths,xy))
    if not groups:
        return case,stats
    # Frozen features are protected as filled polygons, even when the whole
    # arc lies inside a power terminal or on a different foil underneath it.
    fixed = [case.domain.boundary,*protected,*getattr(case,'driven',())]
    fixed.extend(area for _,area,_ in case.sources)
    if case.foil is not None:
        fixed.append(case.foil)
    old_arcs = getattr(case,'foil_arcs',None)
    if old_arcs is not None:
        fixed.extend(s.linestrings(old_arcs.edges))
    freeze = s.STRtree(fixed)
    # Fit on the untouched chords, before the ordinary one-layer pass.
    # Keep only the edges which could actually hit a clearance query.
    candidates = []
    for paths,tails in groups:
        if len({plane[p[0]] for p in paths}) != len(paths):
            continue
        proposal = _fit([xy[p] for p in paths],pitch)
        if proposal is not None:
            candidates.append((paths,proposal,tails))
    if not candidates:
        return case,stats
    edge_ids = idx
    if len(candidates) <= 96:
        low,high = np.minimum(xy,xy[nxt]).T, np.maximum(xy,xy[nxt]).T
        possible = np.zeros(len(idx),bool)
        for paths,(knots,*_),_ in candidates:
            ends = np.array([p[[0,-1]] for p in paths])
            points = np.vstack([knots,xy[prev[ends.ravel()]],xy[nxt[ends.ravel()]]])
            a,b = points.min(0)-.101
            u,v = points.max(0)+.101
            possible |= (high[0]>=a) & (high[1]>=b) & (low[0]<=u) & (low[1]<=v)
        edge_ids = idx[possible]
    edges = s.linestrings(np.stack([xy[edge_ids],xy[nxt[edge_ids]]],axis=1))
    tree = s.STRtree(edges)
    used = np.zeros(len(xy), bool)
    take = np.ones(len(xy), bool)
    points = xy.copy()
    reserve = np.zeros(len(parts))
    records = []
    locks = []
    partial = 0
    anchored = 0
    # At most two non-recursive, independently guarded shoulders per arc.
    from collections import deque
    pending = deque(candidates)
    while pending:
        paths,trial,tails = pending.popleft()
        ids = np.array([p[0] for p in paths])
        ids_all = np.concatenate(paths)
        if used[ids_all].any():
            continue
        knots,center,error,charge = trial
        support = []
        for p in paths:
            a,b = (p[0],p[-1]) if nxt[p[0]] == p[1] else (p[-1],p[0])
            support.extend((prev[a],b))
        support = np.asarray(support)
        involved = np.unique(np.r_[support,ids_all])
        # Stop a transition on its own lead before any unrelated crossing.
        # Its deviation decreases linearly to zero at the fixed anchor.
        chain = s.LineString(knots)
        ends = np.array([p[[0,-1]] for p in paths])
        far = np.array([[prev[p[0]],nxt[p[-1]]] if nxt[p[0]] == p[1] else
                        [nxt[p[0]],prev[p[-1]]] for p in paths])
        vec = xy[far]-xy[ends]
        span = np.linalg.norm(vec,axis=2)
        continuing = np.isin(ends, [q[0] for q in tails])
        pinned = bool(continuing.all())
        if np.any((span < .005) & ~continuing):
            continue
        if tails:
            # Leave the outgoing edges in place. The adjusted endpoint must
            # precede its first neighbour and every tail must stay beyond
            # the common arc's final cross-section.
            outgoing = [q[:-1] if nxt[q[0]]==q[1] else q[1:] for q in tails]
            safe_tails = True
            for q in tails:
                tip,other_tip = (0,1) if q[0] in ends[:,0] else (-1,-2)
                vec_out = knots[tip]-knots[other_tip]
                if (np.any((xy[q[1:]]-knots[tip]) @ vec_out <= 0.) or
                    np.linalg.norm(xy[q[0]]-knots[tip])>.4*np.linalg.norm(xy[q[1]]-xy[q[0]])):
                    safe_tails = False
                    break
                forward = nxt[q[0]]==q[1]
                other = nxt[q[-1]] if forward else prev[q[-1]]
                last = xy[q[-1]]-xy[q[-2]]
                lead = xy[other]-xy[q[-1]]
                # The far tangent, like the continuation, may still lie
                # inside the clearance search radius on a short arc.
                if (last@lead>.94*np.linalg.norm(last)*np.linalg.norm(lead)
                        and lead@vec_out>0. and (xy[q[-1]]-knots[tip])@vec_out>0.):
                    outgoing.append(np.array([q[-1] if forward else other]))
            if not safe_tails:
                continue
            involved = np.concatenate([involved,*outgoing])
        common = np.all(xy[far]==xy[far[0]],axis=(0,2))
        if common.any():
            # A shared distant end does not authorize rotating the entire
            # lead across another foil. Shorten just the affected transition.
            long = np.flatnonzero((common & (span>.05)).ravel())
            if len(long):
                rays = s.linestrings(xy[np.stack([ends.ravel()[long],far.ravel()[long]],axis=1)])
                i,j = tree.query(rays,predicate='crosses')
                common[long[i[~np.isin(edge_ids[j],involved)]]%2] = False
        full = common|continuing
        scale = np.where(full,1.,np.minimum(.5,.025/span))
        anchor = xy[ends]+vec*scale[:,:,None]
        leads = s.linestrings(np.stack([xy[ends].reshape(-1,2),anchor.reshape(-1,2)],axis=1))
        snapped = np.floor(knots/_GRID+.5)*_GRID
        replacements = [np.vstack([q[:int(not lock[0])],snapped,q[1+int(lock[1]):]])
                        for q,lock in zip(anchor,full)]
        if (len(freeze.query(chain,predicate='dwithin',distance=.005)) or
                len(freeze.query(leads,predicate='dwithin',distance=.002)[0])):
            continue
        hits = tree.query(chain,predicate='dwithin',distance=.10)
        hits = hits[~np.isin(edge_ids[hits],involved)]
        if len(hits):
            dist = s.distance(edges[hits],chain)
            close = (dist < .10) & np.isin(plane[edge_ids[hits]],plane[ids])
            if close.any():
                if not pinned or center is None:
                    continue
                # Reserve at least 95% of the original local separation
                # even if BOTH boundaries move in opposite directions.
                clearance = dist[close].min()-error
                if clearance<=0.:
                    continue
                if error>.025*clearance:
                    tighter = _fit([xy[p] for p in paths],pitch,budget=.025*clearance)
                    if tighter is not None and len(tighter[0])>len(knots):
                        pending.appendleft((paths,tighter,tails))
                    continue
            if (dist < .002).any():
                if not tails and center is not None:
                    pending.extend(_split_at_crossings(xy,paths,edges[hits[dist<.002]],pitch))
                continue
        # Retain branches and close same-foil neighbours at both leads.
        i,local = tree.query(leads,predicate='dwithin',distance=.05)
        j = edge_ids[local]
        # All unmatched layers must keep their intersection positions.
        endpoint = np.tile(common,len(paths))[i]
        neighbour = ((far.ravel()[i] == nxt[j]) | (far.ravel()[i] == j))
        # Neighbouring segments may share the unchanged endpoint on
        # several foils. Keep any intersection inside the lead protected.
        distant = xy[far.ravel()[i]]
        end_hit = np.all(xy[j]==distant,axis=1) | np.all(xy[nxt[j]]==distant,axis=1)
        unmatched = ~np.isin(j,involved) & ~(endpoint & (neighbour | end_hit))
        same = plane[np.repeat(ids,2)[i]] == plane[j]
        incident = np.isin(j,np.r_[prev[support],nxt[support]])
        if (np.any(same & unmatched & ~incident) or
                np.any(s.distance(leads[i[unmatched]],edges[local[unmatched]]) < .002)):
            continue
        for p,replacement in zip(paths,replacements):
            take[p] = False
            take[p[:len(replacement)]] = True
            # Use the same chord vertices here and in the GEOS overlay.
            # Otherwise the thin gap between them is assigned the wrong
            # material sign in a cell cut along a rotated interface.
            points[p[:len(replacement)]] = replacement
            locks.append(s.LineString(points[p[:len(replacement)]]))
        used[ids_all] = True
        used[support] = True
        used[nxt[support]] = True
        reserve[owner[ring[ids]]] += charge
        records.append((knots,center,error))
        partial += int(bool(tails))
        anchored += int(pinned)
    if not records:
        return case,stats
    # A shared edit commits on every layer or nowhere. Exterior orientation,
    # containment, hole count, same-layer clearance and contacts are invariant.
    loops = s.linearrings(points[take],indices=ring[take])
    changed = np.unique(ring[~take])
    if (not s.is_simple(loops[changed]).all() or
            (s.is_ccw(loops[changed]) != s.is_ccw(rings[changed])).any()):
        return case,stats
    new = s.polygons(loops,indices=owner)
    if not s.is_valid(new).all():
        return case,stats
    rebuilt = list(case.copper)
    for k in np.unique(layers[owner[changed]]):
        pieces = new[layers==k]
        group = s.MultiPolygon(pieces) if rebuilt[k].geom_type=='MultiPolygon' else pieces[0]
        if not group.is_valid or len(pieces)!=s.get_num_geometries(rebuilt[k]):
            return case,stats
        rebuilt[k] = group
    strip = s.symmetric_difference(s.polygons(rings[changed]),s.polygons(loops[changed]))
    cost = np.bincount(owner[changed],weights=s.area(strip),minlength=len(parts))
    reference = parts if original is None else s.get_parts(original)
    reference = reference[~s.is_empty(reference)]
    if len(reference)!=len(parts):
        return case,stats
    prior = getattr(case,'rim_charge',0.)
    allowance = getattr(case,'contour_spare',.001*s.area(reference)-prior)
    if np.any(cost+reserve > np.maximum(0.,allowance)) or len(freeze.query(strip,predicate='intersects')[0]):
        return case,stats
    pieces,number = s.get_parts(strip,return_index=True)
    valid = s.area(pieces)>0.
    pieces,number = pieces[valid],number[valid]
    loc = layers[owner[changed[number]]]
    regions = tuple(pieces[loc==k] for k in range(len(case.copper)))
    out = copy(case)
    out.copper = rebuilt
    out.shared_locks = locks
    out.rim_charge = prior+cost+reserve
    arc = [(p,c) for p,c,_ in records if c is not None]
    out.foil_arcs = old_arcs
    shared = np.empty((0,2,2))
    if arc:
        shared = np.vstack([np.stack([p[:-1],p[1:]],axis=1) for p,c in arc])
        centers = np.vstack([np.broadcast_to(c,(len(p)-1,2)) for p,c in arc])
        segs = shared
        sums = np.bincount(layers,weights=reserve,minlength=len(case.copper))
        if old_arcs is not None:
            segs = np.concatenate((old_arcs.edges,segs))
            centers = np.vstack((old_arcs.centers,centers))
            sums[:len(old_arcs.reserve)] += old_arcs.reserve
        out.foil_arcs = FoilArcs(segs,centers,max(max(q[2] for q in records),
                                                  getattr(old_arcs,'bound',0.)),sums)
    delta = np.bincount(layers,weights=s.area(parts)-s.area(new),minlength=len(case.copper))
    out.material_patch = MaterialPatch(regions,shared,centers[-len(shared):] if arc else np.empty((0,2)),
                                       tuple(case.copper),delta)
    stats.update(shared_fits=len(records),shared_partial=partial,shared_anchored=anchored,
                 shared_arc_sides=len(shared),shared_lines=len(records)-len(arc),
                 shared_strip_mm2=np.bincount(layers,weights=cost,minlength=len(case.copper)).tolist(),
                 shared_reserve_mm2=np.bincount(layers,weights=reserve,minlength=len(case.copper)).tolist(),
                 shared_max_mm=float(max(q[2] for q in records)),
                 shared_removed_vertices=int((~take).sum()))
    return out,stats
