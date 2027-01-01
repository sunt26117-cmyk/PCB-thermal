"""Local repair of acute P1 fans within a single polygonized material face."""
import math

import numpy as np


MIN_ANGLE_DEG = 5.
MIN_AREA_RATIO = 1.e-4
_ANGLE = math.radians(MIN_ANGLE_DEG)
_SHARP = math.sin(_ANGLE)
_MIN_RUN = 4


def _shape(points):
    """Signed twice-area, sine of smallest angle, its vertex, sorted squared lengths."""
    a, b, c = points.transpose(1, 0, 2)
    p, q = b-a, c-a
    det = p[:, 0]*q[:, 1]-p[:, 1]*q[:, 0]
    sides = np.column_stack([np.einsum('ij,ij->i', v, v) for v in (c-b, q, p)])
    corner = sides.argmin(axis=1)
    sides.sort(axis=1)
    denom = np.sqrt(sides[:, 1]*sides[:, 2])
    return det, np.divide(det, denom, out=np.zeros_like(det), where=denom > 0), corner, sides


def acceptable_stars(before, after, first, next_first):
    """Reject optional contractions creating or worsening a poor triangle.

    Each independent star uses the longest edge of its original cells as
    the local length scale. A protected corner may already be below target.
    """
    area, angle, _, sides = _shape(before)
    new_area, new_angle, _, _ = _shape(after)
    floor = 2*MIN_AREA_RATIO*np.maximum.reduceat(sides[:, -1], first)
    return ((np.minimum.reduceat(new_area, next_first) >=
             np.minimum(floor, np.minimum.reduceat(area, first))) &
            (np.minimum.reduceat(new_angle, next_first) >=
             np.minimum(_SHARP, np.minimum.reduceat(angle, first))) &
            (np.add.reduceat((new_angle < _SHARP).astype(int), next_first) <=
             np.add.reduceat((angle < _SHARP).astype(int), first)))


def _runs(xy, tri, face):
    # Orient each skinny triangle as (tip, start, end). The next one must
    # share the entire radial edge AND the same original material face.
    # Work in batches even if the whole board is one polygon with holes.
    rows, wedges = [], []
    for i in range(0, len(tri), 32768):
        part = tri[i:i+32768]
        _, sine, corner, _ = _shape(xy[part])
        at = np.flatnonzero(sine < _SHARP)
        if len(at):
            rows.append(i+at)
            wedges.append(part[at[:, None], (corner[at, None]+np.arange(3)) % 3])
    if not rows:
        return
    ids, edges = np.concatenate(rows), np.vstack(wedges)
    v, u, w = edges.T
    many = np.bincount(v)[v] >= _MIN_RUN
    if not many.any():
        return
    ids, edges = ids[many], edges[many]
    v, u, w = edges.T
    base = v.astype(np.int64)*len(xy)
    key = base+u
    order = key.argsort()
    if np.any(np.diff(key[order]) == 0):
        # Ambiguous directed edges cannot define a simple open fan.
        return
    nxt = order[np.minimum(np.searchsorted(key, base+w, sorter=order), len(order)-1)]
    linked = (key[nxt] == base+w) & (face[ids] == face[ids[nxt]])
    first = np.ones(len(ids), bool)
    first[nxt[linked]] = False
    # Process the longest chains first when the extra node budget is tight.
    runs = []
    for start in np.flatnonzero(first & linked):
        chain = [start]
        while linked[chain[-1]]:
            chain.append(nxt[chain[-1]])
        if len(chain) >= _MIN_RUN:
            runs.append(chain)
    for chain in sorted(runs, key=len, reverse=True):
        yield ids[chain], edges[chain]


def _local_shape(xy, nodes, replacement):
    local = xy[replacement.clip(min=0)]
    new = replacement < 0
    local[new] = nodes[replacement[new]]
    return _shape(local)


def _transition(xy, fan, count, *, previous=None, min_area=0.):
    """Keep the exact fan perimeter and replace its spokes by a short strip."""
    tip = fan[0, 0]
    rim = np.r_[fan[:, 1], fan[-1, 2]]
    if len(np.unique(rim)) != len(rim):
        return None
    old, before, _, original = _shape(xy[fan])
    if count == 1 and np.arcsin(before).sum() < _ANGLE:
        # After edge reduction this whole sector can be a single acute
        # corner. A lone locked knot would force two acute corners there.
        return None
    # Dimension the transition from the local chain, independent of board
    # pitch. Initially place knots on the old spokes. Flip the shared edges
    # between groups to join the new knots to each other.
    if previous is None:
        cuts = np.rint(np.linspace(0, len(fan), count+1)).astype(int)
    else:
        # Extend each end by one spoke and give the outer knots a wider
        # group than the ordinary eight chords. Keep the same node budget.
        cuts = np.r_[0, np.rint(np.linspace(10, len(fan)-10, count-1)).astype(int),
                     len(fan)]
    mid = xy[rim[(cuts[:-1]+cuts[1:])//2]]
    toward = xy[tip]-mid
    span = np.linalg.norm(np.diff(xy[rim[cuts]], axis=0), axis=1)
    fraction = np.minimum(.4, .55*span/np.linalg.norm(toward, axis=1))
    nodes = mid+toward*fraction[:, None]
    if previous is not None:
        # On a shallow end, advancing down the middle spoke leaves a flat
        # triangle against the terminal ray. Instead construct that triangle
        # by the sine rule, targeting 163.5 degrees at the interior knot.
        anchors = xy[rim[[0, -1]]]
        radial = xy[tip]-anchors
        inward = radial[:, ::-1]*np.array([[1., -1.], [-1., 1.]])
        ratio = np.minimum(.4, 1.2*span[[0, -1]]/np.linalg.norm(radial, axis=1))
        beta = math.radians(16.5)
        angle = beta-np.arcsin(ratio*math.sin(beta))
        nodes[[0, -1]] = (anchors+(ratio*np.cos(angle))[:, None]*radial
                          +(ratio*np.sin(angle))[:, None]*inward)
    # Negative IDs refer to the appended knots in the small local buffer.
    k = np.arange(-count, 0)
    outer = fan.copy()
    outer[:, 0] = np.repeat(k, np.diff(cuts))
    ends = [[tip, rim[0], k[0]], [tip, k[-1], rim[-1]]]
    inner = np.column_stack((np.full(count-1, tip), k[:-1], k[1:]))
    bridges = np.column_stack((rim[cuts[1:-1]], k[1:], k[:-1]))
    replacement = np.vstack((outer, ends, inner, bridges))
    # A simple boundary with unchanged directed edges and positive areas
    # tiles the same disk. Reject a concave or crowded patch atomically.
    areas, after, corner, sides = _local_shape(xy, nodes, replacement)
    # Improving a tip must not introduce a shorter edge or a nearly flat
    # obtuse triangle elsewhere. Test the largest angle by the cosine rule.
    a, b, c = sides.T
    if (not np.all(areas > 0) or abs(areas.sum()-old.sum()) > 1.e-10*old.sum()
            or areas.min() < min(2*min_area, old.min())
            or np.count_nonzero(areas < 2*min_area) > np.count_nonzero(old < 2*min_area)
            or a.min() < original[:, 0].min()
            or np.any(c > a+b+2*math.cos(math.radians(15.))*np.sqrt(a*b))
            or after.min() <= before.min() or np.count_nonzero(after < _SHARP)*2 > len(fan)):
        return None
    if previous is not None:
        # A valid extension still has to beat the already accepted core.
        # Do not simply transfer the acute angles to the support points.
        _, prior, _, lengths = _local_shape(xy, *previous)
        acute = np.flatnonzero(after < _SHARP)
        at = replacement[acute, corner[acute]]
        if (np.any(after[replacement[:, 0] == tip] < _SHARP)
                or after.min() < prior.min() or a.min() < lengths[:, 0].min()
                or len(acute) >= np.count_nonzero(prior < _SHARP)
                or np.bincount(-at[at < 0], minlength=1).max() > _MIN_RUN):
            return None
    return nodes, replacement


def _core(xy, fan):
    """Find a contiguous subfan away from tangencies of the two end rays."""
    area, _, _, sides = _shape(xy[fan])
    # The shorter edge is the rim. The smaller sine of its two angles
    # measures how nearly the rim runs along a spoke. Leave shallow end
    # triangles alone if a full strip cannot be inserted safely.
    clear = area >= .5*np.sqrt(sides[:, 0]*sides[:, 2])
    changes = np.diff(clear.astype(np.int8), prepend=0, append=0)
    left, right = np.flatnonzero(changes > 0), np.flatnonzero(changes < 0)
    if not len(left):
        return slice(0, 0)
    i = (right-left).argmax()
    return slice(left[i], right[i])


def repair_fans(mesh, face, spare, *, local_pitch=None):
    """Bound optional refinement independently of mandatory CAD and Q1 nodes."""
    budget = min(spare, max(16, len(mesh.xy)//25))
    if budget <= 0 or len(mesh.tri) < _MIN_RUN:
        return mesh
    keep = np.ones(len(mesh.tri), bool)
    nodes, cells = [mesh.xy], []
    offset = len(mesh.xy)
    for ids, fan in _runs(mesh.xy, mesh.tri, face):
        count = max(1, (len(fan)+4)//8)
        if count > budget:
            continue
        floor = 0.
        if local_pitch is not None:
            # A locked slot end can occupy only a fraction of a background
            # cell. Its transition cannot be sized beyond the available rim.
            points = mesh.xy[fan]
            span = np.linalg.norm(points[:, 1]-points[:, 2], axis=1).sum()
            h = min(span, local_pitch(points.mean(axis=1)).min())
            floor = MIN_AREA_RATIO*h*h
        result = _transition(mesh.xy, fan, count, min_area=floor)
        if result is None and len(fan) > _MIN_RUN:
            section = _core(mesh.xy, fan)
            if _MIN_RUN <= section.stop-section.start < len(fan):
                count = max(1, (len(fan[section])+4)//8)
                result = _transition(mesh.xy, fan[section], count, min_area=floor)
                if (result is not None and count >= 5
                        and section.start > 0 and section.stop < len(fan)):
                    wider = slice(section.start-1, section.stop+1)
                    extended = _transition(mesh.xy, fan[wider], count, previous=result, min_area=floor)
                    if extended is not None:
                        section, result = wider, extended
                ids = ids[section]
        if result is None:
            continue
        points, replacement = result
        keep[ids] = False
        nodes.append(points)
        offset += count
        replacement[replacement < 0] += offset
        cells.append(replacement)
        budget -= count
        if not budget:
            break
    if not cells:
        return mesh
    return type(mesh)(np.vstack(nodes), np.vstack([mesh.tri[keep], *cells]), mesh.quad,
                      fan_nodes=mesh.fan_nodes+offset-len(mesh.xy))
