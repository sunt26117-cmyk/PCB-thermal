"""Measure parallel faces of verified SI copper nets in board-local mm.

Only paired, constant-width Gerber strokes over a continuous adjacent plane
qualify for a local cross-section estimate. Drawing order is not current flow.
"""
from collections import defaultdict
import math

import numpy as np
import shapely as s
from shapely.affinity import translate

from pcbthermal import gerber
from signal_integrity import geometry, geometry_artwork, geometry_risk


_EPS = 1.e-8  # mm, coordinate arithmetic only
_MIN_RUN = .1  # mm. Ignore short facets of polygonized arcs.
_MAX_RUNS = 48


def _strip(edge, offset):
    return s.Polygon([edge[0], edge[1], edge[1]+offset, edge[0]+offset])


def _edges(foil):
    """Orient every boundary so copper is to its left, including holes."""
    if s.get_num_coordinates(foil) > 250000:
        raise ValueError('单层候选铜边超过 25 万点，请精简铜面')
    boundary = s.orient_polygons(foil).boundary
    xy, ix = s.get_coordinates(s.get_parts(boundary), return_index=True)
    lines = np.stack([xy[:-1], xy[1:]], axis=1)
    length = np.linalg.norm(lines[:, 1] - lines[:, 0], axis=1)
    return lines[(ix[1:] == ix[:-1]) & (length >= _MIN_RUN-_EPS)]


def _parallel(ga, gb, radius):
    """Intersect facing edges in the axial coordinate, never sum perimeters."""
    a, b = _edges(ga), _edges(gb)
    if not len(a) or not len(b):
        return
    tree = s.STRtree(s.linestrings(b))
    checks = hits = 0
    for p, q in a:
        ids = tree.query(s.LineString([p, q]), predicate='dwithin', distance=radius+_EPS)
        checks += len(ids)
        if checks > 500000:
            raise ValueError('并行铜边候选过多，请减小近邻距离')
        if not len(ids):
            continue
        size = math.dist(p, q)
        axis = (q-p) / size
        normal = np.array([axis[1], -axis[0]])
        delta = b[ids] - p
        t = delta @ axis
        z = delta @ normal
        lo, hi = np.maximum(t[:, 1], 0.), np.minimum(t[:, 0], size)
        # The other boundary must run in reverse and face this one.
        ok = ((hi-lo >= _MIN_RUN-_EPS) & (z[:, 0] > _EPS) &
              (z[:, 0] <= radius+_EPS) & (abs(z[:, 0]-z[:, 1]) <= _EPS))
        for j in np.flatnonzero(ok):
            hits += 1
            if hits > 512:
                raise ValueError('平行候选超过 512 处，请减小近邻距离')
            edge = np.array([p+lo[j]*axis, p+hi[j]*axis])
            gap = float(z[j].mean())
            corridor = _strip(edge, gap*normal)
            # A nearer part of either net must not occupy the same strip.
            if any(corridor.intersection(g).area > _EPS*corridor.length for g in (ga, gb)):
                continue
            if axis[np.argmax(abs(axis))] < 0:
                edge = edge[::-1]
            yield gap, float(hi[j]-lo[j]), edge, normal


class _Sources:
    """Resolve an exposed copper face to its original operation, when unique."""
    def __init__(self, d, board, k):
        f = d['files'][k]
        self.layer = gerber.parse_layer(f['text'], f['name'])
        self.origin = np.asarray(board['origin_mm'])
        self.tree = s.STRtree(s.box(*self.layer.op_boxes().T))

    def lookup(self, xy):
        point = s.Point(xy + self.origin)
        matches = []
        for i in sorted(map(int, self.tree.query(point, predicate='dwithin', distance=_EPS))):
            op = self.layer.ops[i]
            kind, dark, args = op
            shape = geometry_artwork.primitive(op)
            if shape.boundary.distance(point) > _EPS:
                continue
            row = dict(kind=kind, index=i, positive=bool(dark != self.layer.negative))
            if kind == 'stroke':
                ap = args[0]
                row.update(aperture=ap.kind, size_mm=list(ap.p),
                           centerline_mm=(np.asarray(args[1:]).reshape(2, 2)-self.origin).tolist())
            matches.append(row)
            if len(matches) > 1:
                return dict(kind='ambiguous', indices=[m['index'] for m in matches])
        return matches[0] if matches else dict(kind='unresolved')


def _nominal(source, inward):
    """The aperture dimension is useful at a bend but not a cross-section."""
    if source['kind'] != 'stroke' or not source['positive']:
        return None
    p, q = np.asarray(source['centerline_mm'])
    if math.dist(p, q) <= _EPS or abs(float((q-p) @ inward)) > _EPS:
        return None
    ap = source['size_mm']
    if source['aperture'] == 'C' and len(ap) == 1:
        return float(ap[0])
    if source['aperture'] == 'R' and len(ap) == 2 and min(abs(inward)) < _EPS:
        return float(abs(inward) @ ap)
    return None


def _width(source, edge, inward, foil, width):
    """Only a straight draw with both long sides intact has a trace width."""
    if not width:
        return None
    p, q = np.asarray(source['centerline_mm'])
    size = math.dist(p, q)
    t = (edge-p) @ ((q-p)/size)
    if min(t) < -_EPS or max(t) > size+_EPS or max(abs((p-edge) @ inward - width/2)) > _EPS:
        return None
    body = _strip(edge, inward*width)
    back = _strip(edge+inward*width, inward*min(.001, width*.01))
    if body.difference(foil).area > _EPS*body.length or back.intersection(foil).area > _EPS*back.length:
        return None
    return width


def _occupants(board, k, shape, a, b):
    """Fraction of the area occupied by other islands, including unlabelled copper."""
    tree, labels = board['_indexes'][k]
    shape = translate(shape, *board['origin_mm'])
    by_name = defaultdict(float)
    for i in tree.query(shape):
        if labels[i] in (a, b):
            continue
        area = tree.geometries[i].intersection(shape).area
        if area > _EPS*shape.length:
            by_name[labels[i]] += area / shape.area
    unknown = by_name.pop(None, 0.)
    return dict(by_name), unknown


def _gaps(d, count):
    # The DC solver can impute missing dielectric gaps. A field model cannot.
    gaps, cu, thick = d.get('gaps'), d.get('cu'), d.get('thick')
    if (isinstance(gaps, list) and len(gaps) == count-1 and
            isinstance(cu, list) and len(cu) == count and
            all(type(x) in (int, float) and .001 <= x <= 10. for x in gaps) and
            all(type(x) in (int, float) and 1. <= x <= 500. for x in cu) and
            type(thick) in (int, float) and .1 <= thick <= 10. and
            abs(sum(gaps) + sum(cu)*.001 - thick) < .0005):
        return gaps
    return None


def _segment(board, a, b, ref, k, gaps, sources, gap, length, ea, normal):
    eb = ea + gap*normal
    corridor = _strip(ea, gap*normal)
    axis = (ea[1]-ea[0])/length
    sa, sb = sources.lookup(ea.mean(axis=0)), sources.lookup(eb.mean(axis=0))
    ga, gb = board['nets'][a][k], board['nets'][b][k]
    na, nb = _nominal(sa, -normal), _nominal(sb, normal)
    wa, wb = _width(sa, ea, -normal, ga, na), _width(sb, eb, normal, gb, nb)
    between, unknown = _occupants(board, k, corridor, a, b)
    reasons = []
    if wa is None or wb is None:
        reasons.append('至少一侧为铺铜、焊盘、变宽或来源不明的铜边，无法确认双线截面')
    if between or unknown:
        reasons.append('间隙内还有其他铜，不能忽略屏蔽或第三导体')
    if k not in (0, len(board['layers'])-1):
        reasons.append('内层走线需要多参考面模型')
    if not gaps:
        reasons.append('缺少可核对的逐层介质厚度、铜厚或总板厚')
    planes = []
    if ref:
        for j in (k-1, k+1):
            if not 0 <= j < len(board['layers']):
                continue
            foil = board['nets'][ref][j]
            if not foil.is_empty:
                planes.append((j, foil, min(1., corridor.intersection(foil).area/corridor.area)))
    if gaps:
        planes.sort(key=lambda p: (gaps[min(k, p[0])], -p[2]))
    ref_layer, plane, fraction = planes[0] if planes else (None, None, None)
    margin = coverage = None
    continuous = False
    if not planes:
        reasons.append('未指定参考网或相邻层无该网铜面')
    elif wa is not None and wb is not None and gaps:
        margin = 3.*gaps[min(k, ref_layer)]
        window = _strip(ea-normal*(wa+margin), normal*(wa+gap+wb+2*margin))
        coverage = min(1., window.intersection(plane).area/window.area)
        # Test the full rectangle, not just a few sections or its four corners.
        continuous = bool(plane.covers(window))
        if not continuous:
            reasons.append('两线、间隙及两侧三倍介厚范围内参考铜不连续')
        other, unlabelled = _occupants(board, k, window, a, b)
        if other or unlabelled:
            reasons.append('截面窗口存在第三导体')
        if window.intersects(board['_drill_cut']):
            reasons.append('截面窗口存在钻孔或槽')
        for foil, strip in ((ga, _strip(ea, -normal*wa)), (gb, _strip(eb, normal*wb))):
            if window.intersection(foil).symmetric_difference(strip).area > _EPS*window.length:
                reasons.append('截面窗口中选定网另有铜、分叉或缺口')
                break
    return dict(layer=k, length_mm=length, gap_mm=gap, axis=axis.tolist(),
                a_edge_mm=ea.tolist(), b_edge_mm=eb.tolist(),
                nominal_width_a_mm=na, nominal_width_b_mm=nb,
                width_a_mm=wa, width_b_mm=wb, source_a=sa, source_b=sb,
                reference_layer=ref_layer, reference_margin_mm=margin,
                reference_gap_coverage=fraction, reference_coverage=coverage,
                reference_continuous=continuous, between=between, unnamed_fraction=unknown,
                current_confirmed=False, restricted=bool(reasons),
                grade='geometry_only' if reasons else 'uniform', reasons=reasons)


def _cut_groups(board, net, kcut, segment):
    """Virtual cut of the nearest source stroke. The result is topology only."""
    width = segment['width_a_mm']
    slots = board.get('slots', {}).get(net, ())
    if not width or len(board['vias'][net])+len(slots) > 512:
        return None
    edge = np.asarray(segment['a_edge_mm'])
    normal = (np.asarray(segment['b_edge_mm'])[0]-edge[0])/segment['gap_mm']
    half = np.asarray(segment['axis'])*min(.005, width/8)
    center = edge.mean(axis=0) + normal*.0001
    cut = _strip(np.array([center-half, center+half]), -normal*(width+.0002))
    if cut.intersects(board['_drill_cut']):
        return None
    groups = []
    for k, foil in enumerate(board['nets'][net]):
        if k == kcut:
            foil = foil.difference(cut)
        for poly in geometry_artwork.polygons(foil):
            joined = {v.index for v in slots if k in v.contacts and
                      poly.intersection(v.contacts[k]).length > 1.e-6}
            pins = {p['id'] for p in board['pins'][net] if p['layer'] == k and
                    (p['slot_index'] in joined if 'slot_index' in p else
                     poly.distance(s.Point(p['x'], p['y'])) <= p['diameter']/2+.001)}
            holes = {i for i, ((x, y, d), levels) in enumerate(
                zip(board['vias'][net], board['via_layers'][net]))
                if k in levels and abs(poly.distance(s.Point(x, y))-d/2) <= .001}
            holes.update(('slot', i) for i in joined)
            rest = []
            for prev_pins, prev_holes in groups:
                if holes & prev_holes:
                    pins |= prev_pins
                    holes |= prev_holes
                else:
                    rest.append((prev_pins, prev_holes))
            groups = rest + [(pins, holes)]
    return sorted([dict(pins=sorted(p), holes=len(h)) for p, h in groups], key=lambda g: g['pins'])


def extract(d, board, cfg):
    """Extract a selected net pair from the same input used for geometry.build()."""
    a, b = cfg.get('aggressor'), cfg.get('victim')
    if a == b or any(not isinstance(n, str) or n not in board['nets'] for n in (a, b)):
        raise ValueError('请选择两个不同且已确认连通的网络')
    radius, ref = geometry_risk.options(board, cfg, a, b)
    gaps = _gaps(d, len(board['layers']))
    warnings = list(board['warnings'])
    warnings.append('方向仅为几何轴。走线可能属于驱动或分流支路，不能据网名分配整相电流或确定互感极性。')
    warnings.append('仅检查同层等距平行边，最短 0.1 mm。铺铜边长不能作为等宽双线的耦合长度。')
    closest, candidates = None, []
    for k, (ga, gb) in enumerate(zip(board['nets'][a], board['nets'][b])):
        if ga.is_empty or gb.is_empty:
            continue
        line = s.shortest_line(ga, gb)
        if closest is None or line.length < closest['gap_mm']:
            between, unnamed = geometry._between(board, k, line, a, b)
            closest = dict(layer=k, gap_mm=line.length, points_mm=s.get_coordinates(line).tolist(),
                           between=between, unnamed_mm=unnamed)
        if line.length <= radius+_EPS:
            for gap, length, edge, normal in _parallel(ga, gb, radius):
                candidates.append((gap, length, k, edge, normal))
    candidates.sort(key=lambda item: (round(item[0], 9), -item[1], item[2]))
    truncated = len(candidates) > _MAX_RUNS
    if truncated:
        warnings.append('按间距和长度仅列出前 48 个平行段，不可汇总为整网寄生量。')
    segments = []
    selected = candidates[:_MAX_RUNS]
    layers = {row[2] for row in selected}
    if closest:
        layers.add(closest['layer'])
    for k in sorted(layers):
        sources = _Sources(d, board, k)
        if closest and closest['layer'] == k:
            p, q = closest['points_mm']
            closest.update(source_a=sources.lookup(p), source_b=sources.lookup(q))
        for gap, length, layer, edge, normal in selected:
            if k == layer:
                segments.append(_segment(board, a, b, ref, k, gaps, sources, gap, length, edge, normal))
    segments.sort(key=lambda r: (round(r['gap_mm'], 9), -r['length_mm'], r['layer']))
    if not segments:
        warnings.append('近邻范围内没有可核实的同层平行段。不能据此判定耦合为零。')
    else:
        first = segments[0]
        first['branch_groups_a'] = _cut_groups(board, a, first['layer'], first)
    grade = 'none' if not segments else ('uniform' if any(not r['restricted'] for r in segments)
                                          else 'geometry_only')
    return dict(aggressor=a, victim=b, reference=ref, distance_mm=radius, closest=closest,
                segments=segments, candidate_count=len(candidates), truncated=truncated,
                restricted=grade != 'uniform', grade=grade, warnings=warnings)
