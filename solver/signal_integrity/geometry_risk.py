"""Net proximity on the unsimplified Gerber polygons. All distances are in mm."""
import math

import numpy as np
import shapely as s

from .geometry_artwork import polygons


def options(board, cfg, a, b):
    radius = cfg.get('distance_mm', 1.5)
    if (type(radius) not in (int, float) or not 0 < radius <= 50 or
            not math.isfinite(radius)):
        raise ValueError('近邻距离应大于 0 且不超过 50 mm')
    ref = cfg.get('reference')
    if ref is None or ref == '':
        ref = None
    elif not isinstance(ref, str) or ref in (a, b) or ref not in board['nets']:
        raise ValueError('请选择独立于两网且连通已确认的参考网，或留空')
    return float(radius), ref


class Overlay:
    """Keep complete hole rings of selected polygons. Never budget the scalar results."""
    def __init__(self):
        self.points = 48000
        self.objects = 3000
        self.omitted = False

    def take(self, shapes):
        out = []
        for group in shapes:
            count = sum(int(s.get_num_coordinates(x)) for x in group)
            if count > self.points or len(group) > self.objects:
                self.omitted = True
                continue
            self.points -= count
            self.objects -= len(group)
            out.extend(s.get_coordinates(x).round(6).tolist() for x in group)
        return out

    def rings(self, shape):
        if not shape.area:
            return []
        parts = sorted(polygons(shape.simplify(.003, preserve_topology=True)),
                       key=lambda p: p.area, reverse=True)
        return self.take((p.exterior, *p.interiors) for p in parts)

    def lines(self, shape):
        parts = s.get_parts(shape.simplify(.003, preserve_topology=True))
        return self.take((line,) for line in sorted(parts, key=lambda x: x.length, reverse=True))


def _edges(foil, drill_cut):
    # Remove manufactured hole walls but retain legitimate edges around reliefs,
    # anti-pads and other cutouts in planes, including inner contours.
    lines = foil.boundary
    if not drill_cut.is_empty:
        lines = lines.difference(drill_cut)
    xy, ix = s.get_coordinates(s.get_parts(lines), return_index=True)
    segments = np.stack((xy[:-1], xy[1:]), axis=1)
    return segments[(ix[1:] == ix[:-1]) & np.any(xy[1:] != xy[:-1], axis=1)]


def _intervals(p, u, length, targets, radius):
    """Clip p+t*u against the union of radius-neighbourhoods of target segments.

    Each neighbourhood is a rectangle plus two circular caps. This avoids a
    polygonal approximation of the selected distance and never double counts
    neighbouring segments, including coincident threshold-length parallel runs.
    """
    v = targets[:,1] - targets[:,0]
    size = np.hypot(v[:,0], v[:,1])
    v /= size[:,None]
    w = p - targets[:,0]
    lo, hi = np.zeros(len(v)), np.full(len(v), length)
    for axis, lower, upper in ((v, 0, size), (np.stack((-v[:,1],v[:,0]),axis=1), -radius, radius)):
        start = np.sum(w*axis,axis=1)
        rate = axis @ u
        stationary = np.abs(rate) < 1e-14
        hi[stationary & ((start < lower-1e-12) | (start > upper+1e-12))] = -1.
        rate[stationary] = 1.
        x, y = (lower-start)/rate, (upper-start)/rate
        np.maximum(lo, np.minimum(x,y), out=lo, where=~stationary)
        np.minimum(hi, np.maximum(x,y), out=hi, where=~stationary)
    offset = targets.reshape(-1,2) - p
    t = offset @ u
    cross = offset[:,0]*u[1] - offset[:,1]*u[0]
    half = np.sqrt(np.maximum(0., radius**2-cross**2))
    lo = np.concatenate((lo, np.maximum(0., t-half)))
    hi = np.concatenate((hi, np.minimum(length, t+half)))
    valid = hi > lo
    intervals = sorted(zip(lo[valid],hi[valid]))
    merged = []
    for left,right in intervals:
        if merged and merged[-1][1] >= left:
            merged[-1][1] = max(merged[-1][1], right)
        else:
            merged.append([left,right])
    return merged


def close_edges(source, target, radius):
    """Exact segment-length integration on the input piecewise-linear boundaries."""
    if not len(source) or not len(target):
        return s.MultiLineString([])
    if len(source)+len(target) > 250000:
        raise ValueError('近邻铜边超过 25 万段，请精简图元后再分析')
    tree = s.STRtree(s.linestrings(target))
    delta = source[:,1] - source[:,0]
    lengths = np.hypot(delta[:,0],delta[:,1])
    # Distance is 1-Lipschitz. A midpoint can certify a whole segment either
    # way, but is never used as an estimate for an uncertain interval.
    centers = s.points(source.mean(axis=1))
    distances = s.distance(centers,tree.geometries[tree.nearest(centers)])
    inside = distances+lengths/2 <= radius
    ambiguous = (~inside) & (distances-lengths/2 <= radius+1e-12)
    pieces = list(source[inside])
    checks = 0
    for i in np.flatnonzero(ambiguous):
        p,q = source[i]
        length = lengths[i]
        u = delta[i]/length
        candidates = tree.query(s.LineString([p,q]), predicate='dwithin', distance=radius+1e-12)
        checks += len(candidates)
        if checks > 3000000:
            raise ValueError('近邻候选线段过多，请减小距离或精简铜面')
        if not len(candidates):
            continue
        for left,right in _intervals(p,u,length,target[candidates],radius):
            pieces.append((p if left == 0 else p+left*u, q if right == length else p+right*u))
    if not pieces:
        return s.MultiLineString([])
    return s.line_merge(s.multilinestrings(np.asarray(pieces)))


def near(board, k, a, b, gap, radius, display):
    result = []
    if gap <= radius+1e-12:
        edges = {n:_edges(board['nets'][n][k],board['_drill_cut']) for n in (a,b)}
    for n, other in ((a,b),(b,a)):
        length, lines = 0., []
        if gap <= radius+1e-12:
            shape = close_edges(edges[n], edges[other], radius)
            length = shape.length
            if length:
                lines = display.lines(shape)
        result.append(dict(net=n,layer=k,length_mm=length,lines=lines))
    return result


def coverage(board, victim, ref, display):
    out = []
    if not ref:
        return out
    reference = board['nets'][ref]
    for i,foil in enumerate(board['nets'][victim]):
        if foil.is_empty:
            continue
        for j in (i-1, i+1):
            if not 0 <= j < len(reference):
                continue
            gap = foil.difference(reference[j])
            covered = foil.intersection(reference[j]).area
            out.append(dict(victim_layer=i, reference_layer=j, victim_mm2=foil.area,
                            covered_mm2=covered, gap_mm2=gap.area, gap_rings=display.rings(gap),
                            fraction=min(1.,covered/foil.area)))
    return out
