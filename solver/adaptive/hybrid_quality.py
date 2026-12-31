"""Conservative geometry reduction and mesh quality controls."""
from dataclasses import replace
import math

import numpy as np
import shapely as s

from .hybrid_arcs import compact_arcs


def _circle(ring):
    xy = np.asarray(ring.coords)[:-1]
    if len(xy) < 16:
        return None
    center = xy.mean(axis=0)
    r = np.linalg.norm(xy-center, axis=1)
    if np.ptp(r) > 1.e-8 or np.ptp(np.linalg.norm(xy-np.roll(xy, 1, axis=0), axis=1)) > 1.e-8:
        return None
    return (*np.round(center, 9), round(float(r.mean()), 9), len(xy))


def _reduced(ring, key, pitch):
    """Regular equal-area n-gon. Bound both inward and outward radial change."""
    x, y, r, old = key
    area = s.Polygon(ring).area
    limit = min(.005, .04*pitch, .024*r)
    for n in range(12, old, 4):
        radius = math.sqrt(2*area/(n*math.sin(2*math.pi/n)))
        # Include the original chord sagitta when bounding the difference.
        error = max(radius-r*math.cos(math.pi/old), r-radius*math.cos(math.pi/n))
        if error <= limit:
            phi = np.arange(n)*2*math.pi/n
            xy = radius*np.column_stack((np.cos(phi), np.sin(phi))) + (x, y)
            return s.LinearRing(xy), error, radius, n
    return None


def compact_rims(case, pitch):
    """Replace only isolated, complete concentric drill and annulus rings.

    A shared rim must change on every foil, in the board domain and in the
    conducting island together. Any nearby unrelated contour (including a
    partial rim contact) vetoes the edit on every layer. SI's cached artwork
    stays immutable. The actual drill diameter still sets barrel conductance.
    """
    regions = [case.domain, *case.copper]
    obstacles = [region.boundary for _, region, _ in case.sources]
    if case.foil is not None:
        regions.append(case.foil)
        obstacles.extend((case.source.boundary, case.sink.boundary))
    rings = [ring for g in regions for p in s.get_parts(g) for ring in (p.exterior, *p.interiors)
             if not ring.is_empty]
    keys = [_circle(r) for r in rings]
    holes = {k for p in s.get_parts(case.domain) for ring in p.interiors if (k := _circle(ring))}
    before = sum(k[3] for k in holes)
    info = dict(rim_vertices_before=before, rim_vertices_after=before, max_rim_shift_mm=0.)
    if not holes:
        return case, {}, info
    centers = {k[:2] for k in holes}
    tree = s.STRtree(rings + obstacles)
    changes, walls = {}, {}
    checked = set()
    for ring, key in zip(rings, keys):
        if key is None or key[:2] not in centers or key in checked:
            continue
        checked.add(key)
        candidate = _reduced(ring, key, pitch)
        if candidate is None:
            continue
        new, delta, radius, sides = candidate
        # Reserve enough room even if the other contour also moves.
        near = tree.query(ring, predicate='dwithin', distance=delta+.0050001)
        # Equal radii and vertex counts do not imply the same chord phase.
        if any(i >= len(keys) or keys[i] != key or
               (not rings[i].equals(ring) and s.hausdorff_distance(rings[i], ring) > 1.e-8)
               for i in near):
            continue
        changes[key] = new
        info['max_rim_shift_mm'] = max(info['max_rim_shift_mm'], delta)
        if key in holes:
            info['rim_vertices_after'] -= key[3]-sides
            walls[key[:2]] = (radius, sides)
    if not changes:
        return case, {}, info

    def adjust(ring):
        return changes.get(_circle(ring), ring)

    def rebuild(g):
        if g.is_empty:
            return g
        pieces = [s.Polygon(adjust(p.exterior), [adjust(h) for h in p.interiors])
                  for p in s.get_parts(g)]
        result = pieces[0] if len(pieces) == 1 else s.MultiPolygon(pieces)
        if not result.is_valid or abs(result.area-g.area) > 1.e-10*max(1., g.area):
            raise ValueError('孔周简化破坏截面，需保留原始轮廓')
        return result

    adjusted = [rebuild(g) for g in regions]
    return replace(case, domain=adjusted[0], copper=adjusted[1:1+len(case.copper)],
                   foil=adjusted[-1] if case.foil is not None else None), walls, info


def triangle_quality(mesh, pitch):
    if not len(mesh.tri):
        return dict(min_edge_mm=None, short_triangles=0, triangles=0)
    xy = mesh.xy[mesh.tri]
    lengths = np.linalg.norm(xy-np.roll(xy, 1, axis=1), axis=2)
    return dict(min_edge_mm=float(lengths.min()), triangles=len(mesh.tri),
                short_triangles=int(np.count_nonzero(lengths.min(axis=1) < pitch*.1)))


def macro_mesh(mesh, fill, distance, gradient=None):
    """Remove redundant free temperature points, never their integration cells.

    An interior edge contraction must preserve the node links, orientation,
    and layer interfaces. In particular, two boundaries on a given layer
    may meet only along an existing interface edge on *that* layer. This
    vetoes a shortcut across a gap. Keep perimeter, via and Q1 nodes fixed.
    """
    import scipy.sparse as sp
    from .hybrid_fem import sampling
    from .hybrid_mesh import Mesh

    xy, tri = mesh.xy, mesh.tri.copy()
    if not len(tri):
        return mesh, None
    live = np.ones(len(tri), bool)
    keep = np.ones(len(xy), bool)
    # Bound the diameter of merged clusters, even on densely sampled arcs.
    locked = np.zeros(len(xy), bool)
    locked[mesh.quad] = True
    span = np.zeros(len(xy))
    affected = None
    for _ in range(12):
        t = tri[live]
        u, v = t, np.roll(t, 1, axis=1)
        short = np.square(xy[u]-xy[v]).sum(axis=2) < distance**2
        if not short.any():
            break
        edges = np.unique(np.sort(np.c_[u[short], v[short]]), axis=0)
        if affected is not None:
            edges = edges[affected[edges].any(axis=1)]
            if not len(edges):
                break
        lengths = np.square(xy[edges[:, 0]]-xy[edges[:, 1]]).sum(axis=1)
        index = np.flatnonzero(live)
        incidence = sp.csr_matrix((np.ones(t.size, bool), (t.ravel(), index.repeat(3))),
                                  shape=(len(xy), len(tri)))
        touched = np.zeros(len(xy), bool)
        changed = False
        for a, b in edges[lengths.argsort(kind='stable')]:
            if touched[a] or touched[b] or (locked[a] and locked[b]):
                continue
            around = [incidence.indices[incidence.indptr[i]:incidence.indptr[i+1]] for i in (a, b)]
            common = np.intersect1d(*around, assume_unique=True)
            if len(common) != 2:
                continue
            neighbors = [np.unique(tri[ii]) for ii in around]
            if touched[neighbors[0]].any() and touched[neighbors[1]].any():
                continue
            if len(np.intersect1d(*neighbors, assume_unique=True)) != 4:
                continue
            borders = [np.any(fill[:, ii] != fill[:, ii[:1]], axis=1) for ii in around]
            along = fill[:, common[0]] != fill[:, common[1]]
            if np.any(borders[0] & borders[1] & ~along):
                continue
            # Prefer retaining the point on the most material interfaces.
            order = (1, 0) if borders[0].sum() >= borders[1].sum() else (0, 1)
            step = math.dist(xy[a], xy[b])
            # Separate layers can have nearby parallel foil edges. Joining
            # the two traces over a resolvable distance can smear a very
            # steep temperature gradient in the resin between tracks.
            if (gradient is not None and step*max(gradient[a], gradient[b]) > .02
                    and borders[0].any() and borders[1].any() and np.any(borders[0] != borders[1])):
                continue
            if borders[0].sum() == borders[1].sum() and span[b] > span[a]:
                order = (0, 1)
            for k in order:
                src, dst = (a, b) if k == 0 else (b, a)
                if locked[src] or span[src]+step > distance*1.3 or len(neighbors[k]) != len(around[k])+1:
                    continue  # incident fan is open at the physical perimeter
                fan = around[k]
                ii = fan[(fan != common[0]) & (fan != common[1])]
                moved = np.where(tri[ii] == src, dst, tri[ii])
                A, B, C = xy[moved].transpose(1, 0, 2)
                p, q = B-A, C-A
                if np.any(p[:, 0]*q[:, 1]-p[:, 1]*q[:, 0] <= 1.e-10*(p*p+q*q).sum(axis=1)):
                    continue
                # Neither material may disappear at a third vertex of the
                # two retired faces, e.g. at the end of a thin copper bridge.
                if np.any(along):
                    pair = tri[common]
                    opposite = pair[(pair != a) & (pair != b)]
                    safe = True
                    for point in opposite:
                        adj = incidence.indices[incidence.indptr[point]:incidence.indptr[point+1]]
                        other = adj[(adj != common[0]) & (adj != common[1])]
                        before = np.any(fill[:, adj] != fill[:, adj[:1]], axis=1)
                        if not len(other) or np.any(before & along & np.all(fill[:, other] ==
                                                                           fill[:, other[:1]], axis=1)):
                            safe = False
                            break
                    if not safe:
                        continue
                if np.any(touched[neighbors[k]]):
                    continue
                tri[ii] = moved
                live[common] = False
                keep[src] = False
                span[dst] = max(span[dst], span[src]+step)
                touched[neighbors[0]] = touched[neighbors[1]] = True
                changed = True
                break
        if not changed:
            break
        # A rejected contraction can only become eligible if one of its
        # two stars, or the fan of an opposite vertex, has changed.
        affected = touched.copy()
        affected[t[touched[t].any(axis=1)]] = True

    if keep.all():
        return mesh, None
    ids = np.cumsum(keep)-1
    result = Mesh(xy[keep], ids[tri[live]], ids[mesh.quad])
    removed = np.flatnonzero(~keep)
    weights = sampling(result, xy[removed]).tocoo()
    P = sp.csr_matrix((np.r_[np.ones(keep.sum()), weights.data],
                       (np.r_[np.flatnonzero(keep), removed[weights.row]],
                        np.r_[ids[keep], weights.col])), shape=(len(xy), len(result.xy)))
    if (np.max(abs(P.sum(axis=1).A1-1)) > 1.e-12 or np.max(abs(P @ result.xy-xy)) > 1.e-8):
        raise ValueError('分级网格局部约束未保持线性场')
    return result, P
