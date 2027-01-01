"""Conservative geometry reduction and mesh quality controls."""
from dataclasses import replace
import math

import numpy as np
import shapely as s

from .hybrid_arcs import compact_arcs
from .hybrid_curves import equal_area_circle


def _circle(ring):
    xy = np.asarray(ring.coords)[:-1]
    if len(xy) < 16:
        return None
    center = xy.mean(axis=0)
    r = np.linalg.norm(xy-center, axis=1)
    if np.ptp(r) > 1.e-8 or np.ptp(np.linalg.norm(xy-np.roll(xy, 1, axis=0), axis=1)) > 1.e-8:
        return None
    return (*np.round(center, 9), round(float(r.mean()), 9), len(xy))


def _reduced(ring, key, pitch, allowance=None):
    """Use equal area by default. A capped drill must enclose all old facets."""
    x, y, r, old = key
    area = s.Polygon(ring).area
    limit = min(.005, .04*pitch, .024*r)
    if allowance is not None:
        limit = min(limit, .001, .01*pitch)
    for n in range(12, old, 4):
        if allowance is None:
            radius = math.sqrt(2*area/(n*math.sin(2*math.pi/n)))
        else:
            # The apothem, not the circumradius, must clear every old
            # vertex. Include the CAD identity and mesh rounding scales.
            radius = (r+2.e-8)/math.cos(math.pi/n)
            if .5*n*radius**2*math.sin(2*math.pi/n)-area > allowance:
                continue
        # Include the original chord sagitta when bounding the difference.
        error = max(radius-r*math.cos(math.pi/old), r-radius*math.cos(math.pi/n))
        if error <= limit:
            phi = np.arange(n)*2*math.pi/n
            xy = radius*np.column_stack((np.cos(phi), np.sin(phi))) + (x, y)
            return s.LinearRing(xy), error, radius, n
    return None


def _drill_rims(case, pitch, protected, reservations):
    """One shared contour per complete plated bore, never a partial contact."""
    regions = [case.domain, *case.copper]
    parts, layer = s.get_parts(regions, return_index=True)
    rings, owner = s.get_rings(parts, return_index=True)
    exterior = np.r_[True, np.diff(owner) != 0]
    holes = np.flatnonzero((layer[owner] == 0) & ~exterior)
    before = int((s.get_num_coordinates(rings[holes])-1).sum())
    info = dict(rim_vertices_before=before, rim_vertices_after=before, max_rim_shift_mm=0.,
                fitted_drills=0, driven_drills=0, rim_changed_mm2=[0.]*len(case.copper))
    if not len(holes) or not case.vias or case.foil is not None:
        return case, {}, info
    vias = np.asarray(case.vias)
    vi, hi = s.STRtree(s.polygons(rings[holes])).query(s.points(vias[:, :2]), predicate='within')
    unique = (np.bincount(hi)[hi] == 1) & (np.bincount(vi)[vi] == 1)
    tree = s.STRtree(rings)
    fixed = s.STRtree([area for _, area, _ in case.sources] + list(protected))
    share = .001*s.area(parts)/np.maximum(1, s.get_num_interior_rings(parts))
    driven = getattr(case, 'driven_vias', ())
    ids = getattr(case, 'via_indices', range(len(vias)))
    walls = {}
    result = rings.copy()
    changed = np.zeros(len(regions))
    charge = np.zeros(len(parts))
    start = np.zeros(len(parts), int)
    start[owner[exterior]] = np.flatnonzero(exterior)
    for i, j in zip(vi[unique], holes[hi[unique]]):
        rim = rings[j]
        if len(fixed.query(rim, predicate='dwithin', distance=.0030001)):
            continue
        # The same line must be a complete interior ring on every contacting
        # layer. A crossing, a half pad or an antipad touching it vetoes it.
        near = tree.query(rim, predicate='dwithin', distance=.6)
        dist = s.distance(rim, rings[near])
        same = near[dist <= 1.e-8]
        layers = layer[owner[same]]
        if (len(same) < 3 or len(np.unique(layers)) != len(same) or exterior[same].any()
                or not np.all(s.equals(rim, rings[same]))):
            continue
        active = ids[i] in driven
        # Include adjacent annulus thickness, even on the passive foils.
        limit = min(.0005 if active else .003, .005*dist[dist > 1.e-8].min(initial=.6))
        center = vias[i, :2]
        radius = .5*vias[i, 2]
        available = share[owner[same]].copy()
        if not active:
            # Share the displacement budget with the outer edge of a free
            # annular pad. With error proportional to r²/n², minimizing
            # the combined chord count allocates area in proportion to r^(2/3).
            for pos, index in enumerate(same):
                if layers[pos] and s.get_num_interior_rings(parts[owner[index]]) == 1:
                    outer = _circle(rings[start[owner[index]]])
                    if outer and math.dist(outer[:2], center) < 1.e-7:
                        available[pos] /= 1.+(outer[2]/radius)**(2./3.)
        fit = equal_area_circle(center, radius, rim, pitch, limit, available.min())
        if fit is None:
            continue
        new, radius, n, shift, change = fit
        result[same] = new
        walls[tuple(center)] = (radius, n)
        changed[layers] += change
        budgeted = change
        if reservations is not None:
            # The original vertices lie on the drill circle. Replacing the
            # inscribed input by a circle removes the intervening segments.
            # Reserve the worse of that cost and the legacy equal-area edit
            # before the outer foil contour can spend its own allowance.
            r = .5*vias[i, 2]
            removed = math.pi*r*r-s.Polygon(rim).area
            radial = r-s.distance(s.Point(center), rim)
            eligible = (0. <= removed <= available.min() and radial <= min(limit, .04*pitch, .024*r))
            if eligible:
                budgeted = max(change, removed)
            reservations[tuple(center)] = (eligible, change, shift, removed, radial)
        charge[owner[same]] += budgeted
        info['max_rim_shift_mm'] = max(info['max_rim_shift_mm'], shift)
        info['rim_vertices_after'] -= int(s.get_num_coordinates(rim)-1-n)
        info['driven_drills'] += int(active)
    if not walls:
        return case, {}, info
    # Empty foils need to keep their original index.
    live, indices = np.unique(owner, return_inverse=True)
    trial = parts.copy()
    trial[live] = s.polygons(result, indices=indices)
    rebuilt = list(regions)
    for k in np.flatnonzero(changed):
        pieces = trial[layer == k]
        rebuilt[k] = s.MultiPolygon(pieces) if regions[k].geom_type == 'MultiPolygon' else pieces[0]
    if not s.is_valid(rebuilt).all() or not np.allclose(s.area(trial), s.area(parts),
                                                       rtol=1.e-10, atol=1.e-12):
        raise ValueError('圆孔重采样未保持铜岛拓扑或截面积')
    info.update(fitted_drills=len(walls), rim_changed_mm2=changed[1:].tolist())
    adjusted = replace(case, domain=rebuilt[0], copper=rebuilt[1:])
    # Carried only between the two preprocessing passes. Never attach
    # numerical changes to the cached SI artwork or to layer identities.
    adjusted.rim_charge = charge[(layer > 0) & ~s.is_empty(parts)]
    return adjusted, walls, info


def compact_rims(case, pitch, *, inward=False, protected=(), adaptive=False, reservations=None):
    """Replace only isolated, complete concentric drill and annulus rings.

    A shared rim must change on every foil, in the board domain and in the
    conducting island together. Any nearby unrelated contour (including a
    partial rim contact) vetoes the edit on every layer. SI's cached artwork
    stays immutable. The actual drill diameter still sets barrel conductance.
    """
    if adaptive:
        return _drill_rims(case, pitch, protected, reservations)
    regions = [case.domain, *case.copper]
    obstacles = [region if inward else region.boundary for _, region, _ in case.sources]
    if inward:
        obstacles.extend(protected)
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
    budgets = {}
    if inward:
        # Only a complete passive plated drill can change. Do not touch
        # annulus exteriors, slots, NPTHs or an incident powered island.
        drills = {tuple(np.round((x, y, d/2), 9)) for x, y, d in case.vias}
        budgets = {k:math.inf for k in holes if k[:3] in drills}
        i = 0
        for region in regions:
            for piece in s.get_parts(region):
                if piece.is_empty:
                    continue
                count = len(piece.interiors)
                per_hole = .001*piece.area/max(1, count)
                for j in range(count+1):
                    key = keys[i+j]
                    if key in budgets:
                        budgets[key] = min(budgets[key], per_hole if j else 0.)
                i += count+1
    centers = {k[:2] for k in holes}
    tree = s.STRtree(rings + obstacles)
    changes, walls = {}, {}
    checked = set()
    for ring, key in zip(rings, keys):
        if key is None or key[:2] not in centers or key in checked:
            continue
        checked.add(key)
        if inward and not budgets.get(key):
            continue
        candidate = _reduced(ring, key, pitch, budgets.get(key))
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
        if inward:
            original = s.get_parts(g)
            loss = s.area(original)-s.area(pieces)
            if (not result.is_valid or np.any(loss < 0.) or np.any(loss > .001*s.area(original))
                    or not s.covers(original, pieces).all()):
                return None
        elif not result.is_valid or abs(result.area-g.area) > 1.e-10*max(1., g.area):
            raise ValueError('孔周简化破坏截面，需保留原始轮廓')
        return result

    adjusted = [rebuild(g) for g in regions]
    if inward:
        if any(g is None for g in adjusted):
            info.update(rim_vertices_after=before, max_rim_shift_mm=0.)
            return case, {}, info
        info['rim_removed_mm2'] = [a.area-b.area for a, b in zip(case.copper, adjusted[1:])]
        info['rim_domain_removed_mm2'] = case.domain.area-adjusted[0].area
    return replace(case, domain=adjusted[0], copper=adjusted[1:1+len(case.copper)],
                   foil=adjusted[-1] if case.foil is not None else None), walls, info


def triangle_quality(mesh, pitch, *, origin=(0., 0.), steps=None):
    """Scale the area test to the local balanced grid, including sub-pitch detail."""
    from .hybrid_fans import _shape, MIN_ANGLE_DEG, MIN_AREA_RATIO
    from .hybrid_mesh import _local_pitch
    stats = dict(min_edge_mm=None, short_triangles=0, triangles=len(mesh.tri),
                 min_angle_deg=None, min_area_mm2=None, acute_triangles=0, tiny_triangles=0,
                 target_angle_deg=MIN_ANGLE_DEG, target_area_ratio=MIN_AREA_RATIO)
    if not len(mesh.tri):
        return stats
    # Avoid a second board-sized set of geometry temporaries during assembly.
    edge = area = sine = math.inf
    for i in range(0, len(mesh.tri), 32768):
        vertices = mesh.xy[mesh.tri[i:i+32768]]
        twice, angles, _, sides = _shape(vertices)
        if mesh.curves is not None:
            from .hybrid_bores import physical_quality
            physical_quality(mesh, i, vertices, twice, angles, sides)
        if not np.all(np.isfinite(twice) & (twice > 0.)):
            raise ValueError('混合网格含非正面积或无效三角形')
        h = pitch if steps is None else _local_pitch(vertices.mean(axis=1), origin, pitch, steps)
        stats['short_triangles'] += int(np.count_nonzero(sides[:, 0] < (.1*pitch)**2))
        stats['acute_triangles'] += int(np.count_nonzero(angles < math.sin(math.radians(MIN_ANGLE_DEG))))
        stats['tiny_triangles'] += int(np.count_nonzero(twice < 2*MIN_AREA_RATIO*h*h))
        if angles.min() < sine:
            stats['min_angle_xy_mm'] = vertices[angles.argmin()].mean(axis=0).tolist()
        if twice.min() < area:
            stats['min_area_xy_mm'] = vertices[twice.argmin()].mean(axis=0).tolist()
        edge, area, sine = min(edge, sides[:, 0].min()), min(area, twice.min()), min(sine, angles.min())
    stats.update(min_edge_mm=math.sqrt(edge), min_angle_deg=math.degrees(math.asin(sine)),
                 min_area_mm2=float(.5*area))
    return stats


def macro_mesh(mesh, fill, distance, gradient=None):
    """Remove redundant free temperature points, never their integration cells.

    An interior edge contraction must preserve the node links, orientation,
    and layer interfaces. In particular, two boundaries on a given layer
    may meet only along an existing interface edge on *that* layer. This
    vetoes a shortcut across a gap. Keep perimeter, via and Q1 nodes fixed.
    """
    import scipy.sparse as sp
    from .hybrid_fans import acceptable_stars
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
    if mesh.curves is not None:
        locked[tri[mesh.curves.cell]] = True
    span = np.zeros(len(xy))
    affected = None
    for _ in range(12):
        t = tri[live]
        u, v = t, np.roll(t, 1, axis=1)
        short = np.square(xy[u]-xy[v]).sum(axis=2) < distance**2
        if not short.any():
            break
        edges = np.unique(np.sort(np.c_[u[short], v[short]]), axis=0)
        if mesh.fan_nodes:
            # Neither absorb a transition point nor move a material edge
            # onto it. Both operations can recreate the original sharp fan.
            edges = edges[edges[:, 1] < len(xy)-mesh.fan_nodes]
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
                if not len(moved) or not acceptable_stars(xy[tri[fan]], xy[moved], [0], [0])[0]:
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
    result = Mesh(xy[keep], ids[tri[live]], ids[mesh.quad], mesh.fan_nodes)
    if mesh.curves is not None:
        from .hybrid_bores import remap_controls
        result = remap_controls(mesh, result, ids)
    removed = np.flatnonzero(~keep)
    weights = sampling(result, xy[removed]).tocoo()
    P = sp.csr_matrix((np.r_[np.ones(keep.sum()), weights.data],
                       (np.r_[np.flatnonzero(keep), removed[weights.row]],
                        np.r_[ids[keep], weights.col])), shape=(len(xy), len(result.xy)))
    if (np.max(abs(P.sum(axis=1).A1-1)) > 1.e-12 or np.max(abs(P @ result.xy-xy)) > 1.e-8):
        raise ValueError('分级网格局部约束未保持线性场')
    return result, P
