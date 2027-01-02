"""Gerber vector subset for SI. Keep the importer's original datum until net assembly."""
import itertools
import math

import numpy as np
import shapely as s
from shapely.affinity import rotate, translate
from intake import combined_drills
from pcbthermal import gerber, slotwall


QUADRANTS = 24


def _macro(ap):
    """Compose in aperture coordinates. Clear primitives affect only this flash.

    The importer already evaluated parameters in file units, converted lengths
    to mm and rotated centres about the macro origin. A rectangle's dimensions
    are half-extents and its angle already includes any vector-line heading.
    """
    from pcbthermal.gerber.macros import MAX_MACRO_PARTS
    if not ap.macro or len(ap.macro) > MAX_MACRO_PARTS:
        raise ValueError('宏光圈为空或超过图元数量限制')
    result = s.Polygon()
    for part in ap.macro:
        kind, *p = part['vector']
        if kind == 'disk':
            cx, cy, radius = p
            g = s.Point(cx, cy).buffer(radius, quad_segs=QUADRANTS)
        elif kind == 'box':
            cx, cy, dx, dy, angle = p
            g = rotate(s.box(cx-dx, cy-dy, cx+dx, cy+dy), angle, (cx, cy))
        elif kind == 'outline':
            pts, angle = p
            g = rotate(s.Polygon(pts), angle, (0., 0.))
        elif kind == 'regular':
            cx, cy, radius, n, angle = p
            a = np.arange(n)*(math.tau/n) + math.radians(angle)
            g = s.Polygon(np.column_stack((cx+radius*np.cos(a), cy+radius*np.sin(a))))
        elif kind == 'thermal':
            cx, cy, outer, inner, gap, angle = p
            center = s.Point(cx, cy)
            ring = center.buffer(outer, quad_segs=QUADRANTS) - center.buffer(inner, quad_segs=QUADRANTS)
            cross = (s.box(cx-gap, cy-outer, cx+gap, cy+outer) |
                     s.box(cx-outer, cy-gap, cx+outer, cy+gap))
            g = ring - rotate(cross, angle, (cx, cy))
        else:
            raise ValueError('不支持的宏光圈图元，请转换为标准光圈或铜区轮廓')
        if not g.is_valid or not 0 < g.area < math.inf:
            raise ValueError('宏光圈图元自交、退化或尺寸无效')
        result = result.union(g) if part['exposure'] else result.difference(g)
        if s.get_num_coordinates(result) > 65536:
            raise ValueError('单个宏光圈合成后超过 65536 点，请简化图元')
    if not result.is_valid or not 0 < result.area < math.inf:
        raise ValueError('宏光圈合成后为空或几何无效')
    return result


def primitive(op):
    kind, _, args = op
    if kind == 'region':
        shape = s.Polygon(args)
        if shape.is_valid:
            return shape
        # A contour may double back along a cut to make a hole. Reject ambiguous repairs.
        fixed = shape.buffer(0)
        if (abs(shape.area - fixed.area) > 1e-6 or
                s.make_valid(shape).symmetric_difference(fixed).area > 1e-6):
            raise ValueError('铜区轮廓自交且无法唯一修复，请重新导出 Gerber')
        return fixed
    ap, x, y, *end = args
    p = ap.p
    if ap.kind == 'M':
        if kind != 'flash' or end:
            raise ValueError('宏光圈仅支持 D03 闪绘，无法作为走线截面')
        # Definitions are immutable during drawing. Scope reuse to this parsed
        # aperture, so no global cache retains a previous project.
        if not hasattr(ap, '_local_shape'):
            ap._local_shape = _macro(ap)
        return translate(ap._local_shape, x, y)
    if kind == 'stroke':
        if ap.kind == 'C' and len(p) == 1:
            return s.LineString([(x, y), end]).buffer(p[0]/2, quad_segs=QUADRANTS)
        if ap.kind == 'R' and len(p) == 2:
            return s.MultiPoint([(a+i*p[0]/2, b+j*p[1]/2) for a, b in ((x,y), end)
                                 for i in (-1,1) for j in (-1,1)]).convex_hull
        raise ValueError('信号几何仅支持实心圆形和矩形光圈走线')
    if kind != 'flash':
        raise ValueError('未知 Gerber 图元，已停止网络识别')
    if ap.kind == 'C':
        shape = s.Point(x, y).buffer(p[0]/2, quad_segs=QUADRANTS)
        hole = p[1:]
    elif ap.kind in ('R','O'):
        w, h, *hole = p
        if ap.kind == 'R':
            shape = s.box(x-w/2, y-h/2, x+w/2, y+h/2)
        else:
            dx, dy = max(w-h, 0)/2, max(h-w, 0)/2
            shape = s.LineString([(x-dx,y-dy),(x+dx,y+dy)]).buffer(min(w,h)/2, quad_segs=QUADRANTS)
    elif ap.kind == 'P':
        n = int(p[1])
        rotation = math.radians(p[2] if len(p) > 2 else 0)
        angles = (rotation + i*math.tau/n for i in range(n))
        shape = s.Polygon([(x+p[0]*math.cos(a)/2, y+p[0]*math.sin(a)/2) for a in angles])
        hole = p[3:]
    else:
        raise ValueError('不支持该 Gerber 光圈，请重新导出')
    if len(hole) > 1:
        raise ValueError('暂不支持带矩形开孔的光圈')
    if hole and hole[0] > 0:
        shape = shape.difference(s.Point(x,y).buffer(hole[0]/2, quad_segs=QUADRANTS))
    return shape


def polygons(shape):
    if shape.is_empty:
        return
    if shape.geom_type == 'Polygon':
        yield shape
    elif shape.geom_type in ('MultiPolygon', 'GeometryCollection'):
        for item in shape.geoms:
            yield from polygons(item)


def islands(layer, domain, cut, *, draw=primitive):
    if 'Negative' in layer.attributes.get('FilePolarity', ()) and not layer.negative:
        raise ValueError('文件标有负极性，请导出正片铜层再分析')
    # Count expanded flash vertices, including repeated use of one aperture.
    # A file with just a few definitions can otherwise exhaust memory during union.
    remaining = 2_000_000

    def checked(op):
        nonlocal remaining
        shape = draw(op)
        if op[0] == 'flash' and op[2][0].kind == 'M':
            remaining -= s.get_num_coordinates(shape)
            if remaining < 0:
                raise ValueError('宏光圈展开后超过每层 200 万点，请精简铜图')
        return shape

    copper = s.Polygon()
    for dark, ops in itertools.groupby(layer.ops, key=lambda op: op[1]):
        group = s.union_all([checked(op) for op in ops])
        copper = copper.union(group) if dark else copper.difference(group)
    copper = domain.difference(copper) if layer.negative else domain.intersection(copper)
    return list(polygons(copper.difference(cut)))


def slot_profile(hole, opening, origin):
    """Use the shared slot-wall area law in metres. SI coordinates are mm."""
    ring = s.orient_polygons(opening, exterior_cw=True).exterior
    return slotwall.PlatedSlot((s.get_coordinates(ring)[:-1]-origin)*.001,
                               (np.asarray(hole.centreline)-origin)*.001, hole.diameter*.001)


def _slot_domain(domain, holes, cuts):
    """Keep one copy of an exactly verified board-profile cutout."""
    origin = np.array(domain.bounds[:2])
    slots = []
    paths = [s.LineString(h.centreline) if h.is_slot else s.Point(h.x, h.y) for h in holes]
    cutters = s.STRtree(paths)
    max_radius = max(h.diameter for h in holes)/2
    for i, (h, cut) in enumerate(zip(holes, cuts)):
        if h.is_slot and h.plated:
            slots.append(slot_profile(h, cut, origin))
            # Test the actual tool sweeps. Inscribed polygonal caps can
            # otherwise leave a false sliver of material between two bores.
            for j in cutters.query(paths[i], predicate='dwithin', distance=max_radius+h.diameter/2):
                if j != i and paths[i].distance(paths[j]) <= (h.diameter+holes[j].diameter)/2+1.e-9:
                    raise ValueError('金属化槽孔与其他钻铣开口相交，请核对 PTH / NPTH 标记和钻孔')

    def local(ring):
        return (s.get_coordinates(ring)[:-1]-origin)*.001

    duplicate = slotwall.validate_openings(slots, local(domain.exterior), (),
                                          profile=list(map(local, domain.interiors)), origin_mm=origin)
    return s.Polygon(domain.exterior, [r for j, r in enumerate(domain.interiors) if j not in duplicate])


def artwork(d, notes):
    files = d.get('files')
    if not isinstance(files,list) or not files or len(files) > 32:
        raise ValueError('请导入 1–32 层 Gerber 铜层，按顶层至底层排列')
    if any(not isinstance(f,dict) or not isinstance(f.get('name'),str)
           or not isinstance(f.get('text'),str) for f in files):
        raise ValueError('请提供有效的铜层文件名和 Gerber 文本')
    if len({f['name'] for f in files}) != len(files):
        raise ValueError('铜层文件名重复，请核对层序')
    if sum(len(f['text']) for f in files) > 45000000:
        raise ValueError('信号分析铜层文件过大，请精简后导入')
    layers = []
    vertices = 0
    count = 0
    for index, f in enumerate(files):
        layer = gerber.parse_layer(f['text'], f['name'])
        count += len(layer.ops)
        vertices += sum(len(args) for kind, _, args in layer.ops if kind == 'region')
        if vertices > 2000000:
            raise ValueError('铜区轮廓点超过 200 万，请精简后再分析')
        if count > 120000:
            raise ValueError('矢量图元超过 12 万，请精简后再分析')
        attrs = layer.file_function
        if attrs and (attrs[0].lower() != 'copper' or
                      len(attrs) > 1 and attrs[1].upper().startswith('L') and
                      attrs[1].upper() != f'L{index+1}'):
            raise ValueError('请核对铜层类型和自顶向下的文件次序 ' + f['name'])
        layers.append(layer)
        notes.extend(layer.warnings)
    if not count:
        raise ValueError('没有有效铜层图元')
    if d.get('edge'):
        outline = gerber.read_outline(d['edge']['text'])
        if len(outline.polygons) != 1:
            raise ValueError('仅支持单板板框，请拆开拼板后再分析')
        poly = outline.polygons[0]
        domain = s.Polygon(poly.outer, poly.holes)
    else:
        boxes = [l.bbox() for l in layers if l.ops]
        if not boxes or any(l.negative for l in layers):
            raise ValueError('缺少有效板框，无法确定铜层范围')
        domain = s.box(min(b[0] for b in boxes), min(b[1] for b in boxes),
                       max(b[2] for b in boxes), max(b[3] for b in boxes))
        notes.append('缺少板框，采用铜层包围盒，未扣除板内开槽。')
    if not domain.is_valid or not 0 < domain.area < math.inf:
        raise ValueError('板框无效，请检查边界和开槽')
    drills = []
    if d.get('drill'):
        drills = combined_drills(d['drill'], d.get('pth',False), layers, notes)
        notes.append('钻孔按导入的镀层标记及通孔设置处理，请核对未标注孔的金属化属性。')
    else:
        notes.append('未提供钻孔，仅按各层平面铜判断，无法识别孔壁及跨层连接。')
    holes = [h for df in drills for h in df.holes]
    if len(holes) > 15000:
        raise ValueError('钻孔超过 15000 个，超出矢量分析上限')
    cuts, plated_slots = [], 0
    for h in holes:
        center = s.LineString(h.centreline) if h.is_slot else s.Point(h.x,h.y)
        if not 0 < h.diameter < math.inf:
            raise ValueError('钻孔直径无效')
        opening = center.buffer(h.diameter/2, quad_segs=QUADRANTS)
        if h.is_slot and h.plated:
            if (not center.is_simple or center.is_closed or not center.length > 0
                    or opening.geom_type != 'Polygon' or opening.interiors):
                raise ValueError('金属化槽孔须为不自交、无孤岛的开放刀具轨迹')
            plated_slots += 1
        cuts.append(opening)
    if plated_slots:
        domain = _slot_domain(domain, holes, cuts)
        notes.append(f'{plated_slots} 个金属化通槽按完整刀具扫掠轮廓扣铜，'
                     '仅有连续接触边的铜区接入槽壁。槽孔与圆孔分开统计。')
    cut = s.union_all(cuts)
    if len(s.get_parts(cut)) != len(cuts):
        raise ValueError('存在重叠钻孔，无法唯一判断孔壁，请先核对钻孔文件')
    return layers, domain, holes, cuts, cut
