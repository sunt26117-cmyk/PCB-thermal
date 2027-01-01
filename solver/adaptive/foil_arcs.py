"""Paired curvilinear P1 elements on certified, open copper interfaces.

All dimensions in mm. The common straight partition still owns connectivity.
Only bend an entire edge when BOTH adjacent triangles admit the same arc.
"""
from dataclasses import dataclass, replace
import numpy as np

from .hybrid_bores import Curves, _cross


@dataclass(frozen=True)
class FoilArcs:
    edges: np.ndarray
    centers: np.ndarray
    bound: float
    reserve: np.ndarray


def candidates(graph, edits, limits, remaining):
    """Reserve a worst-case area charge on *each* incident island.

    Unshifted fits can carry an analytic arc all the way to both ends.
    Never infer a circle from a pair of chords or from a balanced fit
    whose end knots are demonstrably on a different radius.
    """
    if not limits:
        return None
    order = graph.vid.argsort()
    vertices = graph.vid[order]
    reserve = np.zeros_like(remaining)
    bound = 0.
    edges, centers = [], []
    for ids, knots, shift, kind, _, _ in edits:
        key = int(ids[1])
        if key not in limits or kind != 'circle' or len(knots) < 4:
            continue
        path = knots
        d = path[-1]-path[0]
        axis = np.array([-d[1], d[0]])
        middle = .5*(path[0]+path[-1])
        v = path[len(path)//2]-middle
        det = 2.*(axis @ v)
        if abs(det) < 1.e-8*(d @ d):
            continue
        center = middle+axis*((v @ v-.25*(d @ d))/det)
        radius = np.linalg.norm(path-center, axis=1)
        r = radius.mean()
        if np.ptp(radius) > 1.e-9:
            continue
        chord = np.linalg.norm(np.diff(path, axis=0), axis=1)
        if chord.min() < max(.002, .001*r) or chord.max() > .4*r:
            continue
        phi = 2.*np.arcsin(.5*chord/r)
        sag = 2.*r*np.sin(.25*phi.max())**2
        # Use the sum, never cancellation between chord and arc deviations.
        error = shift+sag+2.e-8
        if error > limits[key]:
            continue
        a = np.searchsorted(vertices, key)
        b = np.searchsorted(vertices, key, side='right')
        owners = np.unique(graph.owner[graph.ring[order[a:b]]])
        charge = .5*r*r*(phi-np.sin(phi)).sum()+2.e-8*chord.sum()
        if np.any(reserve[owners]+charge > remaining[owners]):
            continue
        reserve[owners] += charge
        bound = max(bound, error)
        edges.append(np.stack([path[:-1], path[1:]], axis=1))
        centers.append(np.broadcast_to(center, (len(chord), 2)))
    if not edges:
        return None
    return FoilArcs(np.concatenate(edges), np.vstack(centers), bound,
                    np.bincount(graph.layer, weights=reserve))


def attach(mesh, plan):
    """Unsplit open edges only. No changes to topology, no new unknowns."""
    from scipy.spatial import cKDTree
    xy, tri = mesh.xy, mesh.tri
    if not len(tri):
        return mesh
    dist, nodes = cKDTree(xy).query(plan.edges, k=2)
    ok = (dist[:, :, 0] < 1.e-8).all(axis=1) & (dist[:, :, 1] > 2.e-8).all(axis=1)
    a, b = nodes[:, :, 0].T
    n = len(xy)
    tags = (tri.astype(np.int64)*n+np.roll(tri, -1, axis=1)).ravel()
    order = tags.argsort()
    keys = np.c_[a*n+b, b*n+a]
    loc = np.searchsorted(tags[order], keys)
    loc = order[loc.clip(max=len(tags)-1)]
    ok &= (tags[loc] == keys).all(axis=1)
    # Each mapped P1 triangle has exactly one curved side.
    cell, side = np.divmod(loc, 3)
    count = np.bincount(cell[ok].ravel(), minlength=len(tri))
    old = mesh.curves
    if old is not None:
        count[old.cell] += 1
    ok &= (count[cell] == 1).all(axis=1)
    if not ok.any():
        return mesh
    cell, side = cell[ok], side[ok]
    a, b = xy[nodes[ok, :, 0]].transpose(1, 0, 2)
    # Restore a common radius after GEOS precision snapping, without
    # displacing either CAD vertex. Project the centre onto the bisector.
    mid, normal = .5*(a+b), (b-a)[:, ::-1]*[-1., 1.]
    c = mid+normal*(((plan.centers[ok]-mid)*normal).sum(1)/(normal*normal).sum(1))[:, None]
    radius = np.linalg.norm(a-c, axis=1)
    xy3 = xy[tri[cell[:, :, None], (side[:, :, None]+np.arange(3)) % 3]]
    u, v, p = (xy3-c[:, None, None, :]).transpose(2, 0, 1, 3)
    sweep = np.arctan2(_cross(v, u), (u*v).sum(2))
    r = radius[:, None]
    area2 = _cross(u-p, v-p)
    # The exterior apex must lie beyond both end tangents. The interior
    # apex must be inside the circle, so there is only one forward root.
    # Leave poorly conditioned or very flat neighbours on the chord.
    sign = np.sign(sweep)
    sine = np.minimum.reduce([sign*((p-u)*u).sum(2)/(r*np.linalg.norm(p-u, axis=2)),
                              sign*((p-v)*v).sum(2)/(r*np.linalg.norm(p-v, axis=2)),
                              area2/(np.linalg.norm(p-u, axis=2)*np.linalg.norm(p-v, axis=2))])
    good = ((sine >= np.sin(np.deg2rad(5.))) &
            ((sweep > 0.) | (np.linalg.norm(p, axis=2) < .999999*r)) &
            (area2 > 10*r*r*abs(sweep-np.sin(sweep)))).all(axis=1)
    if not good.any():
        return mesh
    rows = cell[good].ravel()
    angles = np.arctan2(u[:, :, 1], u[:, :, 0])[good].ravel()
    values = [rows, side[good].ravel(), c[good].repeat(2, axis=0), radius[good].repeat(2),
              angles, sweep[good].ravel(), (r*abs(sweep))[good].ravel(), area2[good].ravel()*.5]
    foil = np.ones(len(rows), bool)
    if old is not None:
        fields = (old.cell, old.side, old.center, old.radius, old.angle, old.sweep,
                  old.length, old.chord_area)
        values = [np.concatenate([a, b]) for a, b in zip(fields, values)]
        foil = np.r_[np.zeros(len(old.cell), bool), foil]
    order = values[0].argsort()
    return replace(mesh, curves=Curves(*(x[order] for x in values), foil=foil[order]))


def partners(mesh, cells):
    """Other half of each interior arc, for points between arc and chord."""
    c = mesh.curves
    selected = c.cell[c.foil]
    sides = c.side[c.foil]
    a, b = mesh.tri[selected[:, None], (sides[:, None]+np.arange(2)) % 3].T
    n = len(mesh.xy)
    tags = a.astype(np.int64)*n+b
    order = tags.argsort()
    ii = np.searchsorted(selected, cells)
    keys = b[ii].astype(np.int64)*n+a[ii]
    idx = np.searchsorted(tags[order], keys)
    if np.any(idx >= len(tags)) or np.any(tags[order[idx]] != keys):
        raise ValueError('铜边曲面缺少另一侧单元')
    return selected[order[idx]]
