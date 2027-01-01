"""Select complete plated drills and reserve a conforming circular transition.

Only a whole, isolated contour shared by all contacting layers is eligible.
The CAD partition uses inscribed chords. Material and stiffness integrals
use the nominal radius and are assembled by hybrid_bores, never by GEOS.
"""
from collections import Counter
from copy import copy

import numpy as np
import shapely as s


def _ring(center, radius, n, phase=0.):
    theta = (np.arange(n)+phase)*(2*np.pi/n)
    return center+radius*np.column_stack((np.cos(theta), np.sin(theta)))


def extent(radius, n):
    # A radial transition approximately half a chord deep avoids tangency
    # even when the background lattice is much coarser than the bore.
    return radius*(1.+3.6/n)


def plan_bores(case, walls, protected, preset, cfg, pitch, geometry, reservations):
    """Substitute circles only after the existing artwork safety checks.

    A new arc is never allowed to touch a slit, partial pad, imposed load,
    probe or competing hole. Keep the signed-area legacy contour otherwise.
    """
    if not walls:
        return case, walls, {}
    regions = [case.domain, *case.copper]
    parts, layer = s.get_parts(regions, return_index=True)
    rings, owner = s.get_rings(parts, return_index=True)
    outer = np.r_[True, np.diff(owner) != 0]
    tree = s.STRtree(rings)
    guard = s.STRtree(protected)
    result = rings.copy()
    change = np.zeros(len(parts))
    radial, occurrences = {}, {}
    remain = dict(walls)
    selected = set()
    if cfg.get('enabled'):
        selected = {p['via_index'] for net in [cfg, *(cfg.get('additional_networks') or ())]
                    for p in net.get('ports', ()) if p.get('via_index') is not None}
    # Check other drills against the *sum* of both transition widths.
    cxy = np.asarray(case.vias)[:, :2]
    radii = .5*np.asarray(case.vias)[:, 2]
    largest = radii.max()
    rim_changes = np.array(geometry['rim_changed_mm2'])
    points = s.points(cxy)
    holes = s.STRtree(points)
    rejected = Counter()
    for i, (key, r) in enumerate(zip(map(tuple, cxy), radii)):
        if key not in walls:
            continue
        eligible, old_change, _, removed, _ = reservations[key]
        if not eligible:
            rejected['island_or_displacement_budget'] += 1
            continue
        old, previous = walls[key]
        c = cxy[i]
        center = points[i]
        close = tree.query(center, predicate='dwithin', distance=1.5*r+1.e-6)
        same = close[np.abs(s.distance(rings[close], center)-old*np.cos(np.pi/previous)) < 1.e-7]
        planes = layer[owner[same]]
        if (len(same) < 3 or 0 not in planes or len(np.unique(planes)) != len(same)
                or outer[same].any() or not np.all(s.equals(rings[same], rings[same[0]]))):
            rejected['shared_rim'] += 1
            continue
        old_xy = s.get_coordinates(rings[same[0]])[:-1]
        if len(old_xy) != previous or not np.allclose(np.linalg.norm(old_xy-c, axis=1), old,
                                                       rtol=0., atol=1.e-8):
            rejected['noncircular'] += 1
            continue
        other = np.setdiff1d(close, same)
        clearance = s.distance(rings[other], center).min(initial=np.inf)
        near = holes.query(center, predicate='dwithin', distance=1.5*(r+largest)+1.e-6)
        near = near[near != i]
        if len(near):
            clearance = min(clearance, (np.linalg.norm(cxy[near]-c, axis=1)-1.45*radii[near]).min())
        idx = case.via_indices[i]
        # Direct terminals and live barrels of a balanced solve get extra
        # angular resolution. Never coarsen a circle beyond the local scale.
        minimum = (16 if idx in selected else
                   12 if preset == 'balanced' and idx in case.driven_vias else 8)
        for n in (8, 12, 16):
            size = extent(r, n)
            if (n < minimum or 2*r*np.sin(np.pi/n) > 1.5*pitch or
                    clearance <= size+.05*r+1.e-6 or
                    len(guard.query(center, predicate='dwithin', distance=size+1.e-6))):
                continue
            break
        else:
            rejected['clearance_or_pitch'] += 1
            continue
        new = s.LinearRing(_ring(c, r, n))
        result[same] = new
        change[owner[same]] += s.Polygon(rings[same[0]]).area-s.Polygon(new).area
        radial[key] = (float(r), n)
        occurrences[key] = same
        del remain[key]
        rim_changes[planes[planes > 0]-1] += removed-old_change
        geometry['rim_vertices_after'] += n-previous
    geometry['rim_changed_mm2'] = np.maximum(0., rim_changes).tolist()
    geometry['max_rim_shift_mm'] = max(v[4] if key in radial else v[2]
                                       for key, v in reservations.items())
    geometry['curved_vias'] = len(radial)
    geometry['curved_segments'] = {str(n):k for n, k in Counter(n for r, n in radial.values()).items()}
    geometry['curved_excluded'] = dict(rejected)
    if not radial:
        return case, walls, {}
    model = _replace_rings(case, regions, parts, layer, result, owner, change)
    model.bore_occurrences = occurrences
    return model, remain, radial


def _replace_rings(case, regions, parts, layer, result, owner, change):
    live, locations = np.unique(owner, return_inverse=True)
    updated = parts.copy()
    updated[live] = s.polygons(result, indices=locations)
    if not np.allclose(s.area(updated), s.area(parts)+change, atol=1.e-12, rtol=1.e-10):
        raise ValueError('曲边孔壁辅助剖分未保持铜岛面积')
    rebuilt = list(regions)
    for k in np.unique(layer[change != 0]):
        p = updated[layer == k]
        rebuilt[k] = s.MultiPolygon(p) if regions[k].geom_type == 'MultiPolygon' else p[0]
    if not s.is_valid(rebuilt).all():
        raise ValueError('曲边孔壁辅助剖分改变了铜岛拓扑')
    model = copy(case)
    model.domain, model.copper = rebuilt[0], rebuilt[1:]
    return model


def refine_bores(case, targets, geometry):
    """One predictor pass. A finer ring is wholly inside its validated collar."""
    regions = [case.domain, *case.copper]
    parts, layer = s.get_parts(regions, return_index=True)
    result, owner = s.get_rings(parts, return_index=True)
    change = np.zeros(len(parts))
    radial = case.curved_rims.copy()
    for key, n in targets.items():
        r, old = radial[key]
        if n not in (12, 16) or n <= old:
            raise ValueError('曲边孔壁反馈只允许增加至 12 或 16 段')
        same = case.bore_occurrences[key]
        new = s.LinearRing(_ring(np.asarray(key), r, n))
        change[owner[same]] += s.Polygon(result[same[0]]).area-s.Polygon(new).area
        result[same] = new
        radial[key] = (r, n)
        geometry['rim_vertices_after'] += n-old
    geometry['curved_segments'] = {str(n):k for n, k in Counter(n for r, n in radial.values()).items()}
    geometry['curved_refined'] = len(targets)
    model = _replace_rings(case, regions, parts, layer, result, owner, change)
    model.curved_rims = radial
    return model


def guides(rims):
    """Separate each curved triangle from adjacent materials and synthetic cuts."""
    guides, centers, sizes = [], [], []
    for center, (r, n) in rims.items():
        c = np.asarray(center)
        size = extent(r, n)
        end = _ring(c, r, n)
        apex = _ring(c, size, n, .5)
        guides.append(s.LinearRing(np.stack((end, apex), axis=1).reshape(-1, 2)))
        centers.append(c)
        sizes.append(size+1.e-7)
    c, h = np.array(centers), np.array(sizes)[:, None]
    return guides, c-h, c+h
