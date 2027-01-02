"""SI copper extraction. Geometry and pin coordinates are board-local millimetres."""
from collections import defaultdict
from dataclasses import dataclass
import math

import shapely as s
from shapely.affinity import translate

from pcbthermal.slotwall import PlatedSlot
from .geometry_artwork import artwork, islands, primitive, slot_profile
from . import geometry_risk as risk


@dataclass(frozen=True)
class Slot:
    index: int                 # original drill index, including round holes
    liner: PlatedSlot          # metres
    rim: s.LinearRing          # board-local, mm
    center: tuple              # tool path midpoint, mm
    contacts: dict             # layer -> verified finite-length rim arcs, mm


def _anchors(d, layers, declared):
    # intake.flying already converted the source coordinates to mm. Repeated
    # DIP records are identical. Do not turn them into two current terminals.
    seen = set()
    parts = d.get('parts') or {}
    if not isinstance(parts,dict):
        raise ValueError('器件表格式无效')
    for ref, obj in parts.items():
        if not isinstance(obj,dict) or (obj.get('pins') is not None and not isinstance(obj['pins'],list)):
            raise ValueError('引脚表格式无效，请重新导入飞针文件')
        declared[ref] = set()
        k = len(layers)-1 if obj.get('bottom') else 0
        for info in obj.get('pins') or ():
            if not isinstance(info,(tuple,list)) or len(info) != 4:
                raise ValueError('引脚记录需包含编号、X、Y、网名')
            pin, x, y, net = info
            pin_id = f'{ref}_{pin}'
            declared[ref].add(pin_id)
            if type(x) not in (int,float) or type(y) not in (int,float):
                raise ValueError('引脚坐标需为毫米数值')
            if not net:
                continue
            row = (str(net), pin_id, k, float(x), float(y))
            if row not in seen:
                seen.add(row)
                yield (*row, True, None)
    for k, layer in enumerate(layers):
        if layer.negative:
            continue
        for i, op in enumerate(layer.ops):
            kind, dark, args = op
            if kind != 'flash' or not dark:
                continue
            ap, x, y = args
            flash = layer.attrs(i)
            pin = '_'.join(map(str,flash.pin)) if flash.pin else None
            if pin:
                declared.setdefault(flash.pin[0], set()).add(pin)
            elif flash.ref:
                # An identified part with an unnumbered flash has an unknown pin count.
                declared.setdefault(flash.ref, set()).add(None)
            if not flash.net or flash.net == 'N/C':
                continue
            yield flash.net, pin, k, x, y, False, primitive(op) if ap.kind == 'M' else None


def _pad_sites(layer):
    # Pin locations from the archive are in the Gerber datum, including when
    # the board origin is nonzero. No rotation of an already placed pad centre.
    centres, identified = [], defaultdict(list)
    if not layer.negative:
        for i, (kind, dark, args) in enumerate(layer.ops):
            if kind != 'flash' or not dark:
                continue
            ap, x, y = args
            if 'Via' in ap.func:
                continue
            center = s.Point(x,y)
            if ap.kind == 'M':
                shape = primitive(layer.ops[i])
                if shape.geom_type != 'Polygon' or not shape.contains(center):
                    continue
            centres.append(center)
            attrs = layer.attrs(i)
            if attrs.net and attrs.pin:
                pin = '_'.join(map(str,attrs.pin))
                identified[attrs.net,pin].append((ap,x,y))
    return s.STRtree(centres), identified


def build(d):
    """Resolve only single, unambiguous copper components. Never join by name."""
    try:
        return _build(d)
    except s.errors.GEOSException as exc:
        raise ValueError('矢量铜面运算失败，请核对原始轮廓和钻孔重叠') from exc


def _build(d):
    notes = []
    layers, domain, holes, discs, cut = artwork(d, notes)
    x0, y0, x1, y1 = domain.bounds
    parts, trees, starts, level = [], [], [], []
    rims = defaultdict(list)
    slot_arcs = defaultdict(lambda: defaultdict(list))
    centers = [s.LineString(h.centreline).interpolate(.5, normalized=True).coords[0]
               if h.is_slot else (h.x, h.y) for h in holes]
    for k, layer in enumerate(layers):
        pieces = islands(layer, domain, cut)
        tree = s.STRtree(pieces)
        starts.append(len(parts))
        trees.append(tree)
        # A complete drilled ring on one island already proves a positive
        # contact there. Bounds are only an index: require exact topological
        # equality. A partial arc, tangent or slot takes the original overlay.
        complete = {}
        if len(holes) >= 16:
            for j, piece in enumerate(pieces):
                for ring in piece.interiors:
                    complete[ring.bounds] = (j, ring)
        for i, (hole, disc) in enumerate(zip(holes, discs)):
            if hole.plated:
                hit = complete.get(disc.bounds)
                if (hit and not hole.is_slot and disc.exterior.length > 1e-6
                        and hit[1].equals(disc.exterior)):
                    rims[i].append(len(parts)+hit[0])
                    continue
                for j in tree.query(disc):
                    # Require a positive contact arc. A tangent point is not a via.
                    contact = pieces[j].intersection(disc.exterior)
                    if contact.length > 1e-6:
                        rims[i].append(len(parts)+int(j))
                        if hole.is_slot:
                            slot_arcs[i][k].extend(g for g in s.get_parts(contact) if g.length > 0)
        parts.extend(pieces)
        level.extend([k]*len(pieces))
    parent = list(range(len(parts)))

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for ids in rims.values():
        for i in ids[1:]:
            parent[root(i)] = root(ids[0])
    labels, groups = defaultdict(set), defaultdict(set)
    pins, pin_ids = defaultdict(list), {}
    excluded, missed = set(), []
    drill_tree = s.STRtree(discs)
    pad_sites, unverified, declared = {}, [], {}
    for index, (net, pin, k, x, y, external, macro) in enumerate(_anchors(d, layers, declared)):
        if index >= 100000 or len(net) > 256 or (pin and len(pin) > 256):
            raise ValueError('网络或引脚数据超过信号分析上限')
        if not math.isfinite(x) or not math.isfinite(y):
            raise ValueError('引脚坐标须为有限值')
        point = s.Point(x,y)
        through = [int(i) for i in drill_tree.query(point, predicate='covered_by')
                   if math.dist(centers[i], (x, y)) <= .001]
        # D03 is a placement origin, not necessarily part of a macro's copper.
        # A track already under a local opening cannot inherit the pad label.
        if macro is not None:
            anchored = (macro.intersection(discs[through[0]].exterior).length > 1e-6
                        if len(through) == 1 else macro.contains(point))
            if macro.geom_type != 'Polygon' or not anchored:
                missed.append(pin or net)
                excluded.add(net)
                continue
        if external and not through:
            if k not in pad_sites:
                pad_sites[k] = _pad_sites(layers[k])
            centres, identified = pad_sites[k]
            if not len(centres.query(point,predicate='dwithin',distance=.001)):
                # Some exporters use a test point offset inside the actual pad.
                # Trust that pad's own X2 pin and net if it independently matches.
                if any(ap.inside(x-a,y-b) for ap,a,b in identified.get((net,pin),())):
                    continue
                # Landing somewhere on a plane is insufficient evidence of a pin.
                # Still record that copper's conflicting labels below, if any.
                excluded.add(net)
                unverified.append(pin)
        diameter = 0.
        if len(through) == 1:
            ix = through[0]
            ids = [i for i in rims.get(ix, ()) if level[i] == k]
            diameter = holes[ix].diameter
        else:
            ids = [starts[k]+int(i) for i in trees[k].query(point, predicate='within')]
        if len(ids) != 1:
            missed.append(pin or net)
            excluded.add(net)
            continue
        group = root(ids[0])
        groups[net].add(group)
        labels[group].add(net)
        if pin:
            if pin in pin_ids:
                prev, px, py, pg = pin_ids[pin]
                if net != prev or group != pg or math.hypot(px-x,py-y) > .001:
                    excluded.update((prev,net))
                    missed.append(pin)
                continue
            pin_ids[pin] = net, x, y, group
            pins[net].append(dict(id=pin,x=x-x0,y=y-y0,layer=k,diameter=diameter))
            if diameter and holes[ix].is_slot:
                pins[net][-1]['slot_index'] = ix
    conflicts = [sorted(names) for names in labels.values() if len(names) > 1]
    split = {n:len(ids) for n,ids in groups.items() if len(ids)>1}
    if unverified:
        notes.append(f'{len(unverified)} 个飞针位置无法用同层 D03 焊盘中心、孔心或 X2 引脚核实，'
                     '已排除相关网。中心容差 1 μm，区域焊盘或偏置测点请复核。示例 ' + '、'.join(unverified[:5]))
    if missed:
        notes.append(f'{len(missed)} 处引脚或焊盘无法唯一定位，已排除相关网。示例 ' + '、'.join(missed[:5]))
    if conflicts or split:
        notes.append(f'{len(conflicts)} 处异名网共铜、{len(split)} 个同名网分离，已排除相关网。')
    if not groups:
        notes.append('未找到有效网名，请导入带飞针引脚表或带 X2 焊盘网名的 Gerber。')
    if any(l.net_names() for l in layers):
        notes.append('X2 仅采用正片实绘焊盘中心的网名，不根据走线注释推断网络。')
    notes.append('网络按铜面和金属化通孔连通，不跨接元件。请核对顶到底层序，圆弧按多边形近似。')
    by_group = {next(iter(groups[n])):n for n in sorted(groups)
                if n not in excluded and n not in split and len(labels[next(iter(groups[n]))]) == 1}
    shapes = {n:[[] for _ in layers] for n in by_group.values()}
    for i, shape in enumerate(parts):
        name = by_group.get(root(i))
        if name:
            shapes[name][level[i]].append(shape)
    nets = {n:[translate(s.union_all(g),-x0,-y0) if g else s.Polygon() for g in layer_parts]
            for n,layer_parts in shapes.items()}
    vias, via_layers = {n:[] for n in nets}, {n:[] for n in nets}
    slots = {n:[] for n in nets}
    owners = [None if h.plated else '' for h in holes]
    for i, ids in rims.items():
        name = by_group.get(root(ids[0]))
        owners[i] = name
        if name:
            h = holes[i]
            if h.is_slot:
                arcs = {k:translate(s.line_merge(s.union_all(edges)),-x0,-y0)
                        for k,edges in slot_arcs[i].items()}
                x, y = centers[i]
                slots[name].append(Slot(i, slot_profile(h, discs[i], (x0, y0)),
                                        translate(discs[i].exterior,-x0,-y0), (x-x0, y-y0), arcs))
                continue
            vias[name].append((h.x-x0,h.y-y0,h.diameter))
            via_layers[name].append(sorted({level[j] for j in ids}))
    # Keep the spatial index in file coordinates, including unnamed islands.
    indexes = [(tree, [by_group.get(root(starts[k]+j)) for j in range(len(tree.geometries))])
               for k,tree in enumerate(trees)]
    # Physical component IDs are also needed to guard driven copper during
    # meshing. Unlike optional net labels, these include unnamed islands.
    island_groups = [[root(start+j) for j in range(len(tree.geometries))]
                     for start, tree in zip(starts, trees)]
    return dict(_domain=translate(domain,-x0,-y0), _indexes=indexes, _drill_owners=owners,
                _island_groups=island_groups,
                _drill_groups={i:root(ids[0]) for i,ids in rims.items() if ids},
                _declared_part_pins=declared, _drill_index=drill_tree,
                _drill_layers={i: {level[j] for j in ids} for i,ids in rims.items()},
                _slot_drills=[(i, bool(h.plated)) for i,h in enumerate(holes) if h.is_slot],
                _slot_rims=[(owners[i],translate(discs[i].exterior,-x0,-y0),h.diameter)
                            for i,h in enumerate(holes) if h.is_slot and h.plated],
                slots=slots, _slot_thickness_mm=d.get('thick'),
                _drill_cut=translate(cut,-x0,-y0), layers=[l.name for l in layers], origin_mm=[x0,y0], width_mm=x1-x0, height_mm=y1-y0,
                nets=nets, pins={n:pins[n] for n in nets}, vias=vias, via_layers=via_layers,
                conflicts=conflicts, split=split, warnings=notes)


def _highlights(board, names, notes):
    # Render only. Never simplify the polygons used in measurements or DC.
    out, budget = [], 80000
    for n in names:
        if n not in board['nets']:
            raise ValueError('请从已确认连通的网络中选择高亮网')
        for k, layer in enumerate(board['nets'][n]):
            if layer.is_empty:
                continue
            shape = layer.simplify(.005, preserve_topology=True)
            budget -= s.get_num_coordinates(shape)
            if budget < 0:
                notes.append('高亮点数超过 8 万，已省略轮廓，几何计算仍使用原始铜面。')
                return []
            rings = [s.get_coordinates(r).round(5).tolist() for poly in s.get_parts(shape)
                     for r in (poly.exterior,*poly.interiors)]
            out.append(dict(net=n, layer=k, rings=rings))
    return out


def inspect(board, cfg):
    result = {k:board[k] for k in ('layers','origin_mm','width_mm','height_mm','conflicts','split')}
    notes = list(board['warnings'])
    names = cfg.get('highlight_nets',list(board['nets']))
    if not isinstance(names,list) or not all(isinstance(n,str) for n in names):
        raise ValueError('高亮网络须为网名列表')
    result['highlights'] = _highlights(board,dict.fromkeys(names),notes)
    result['slots'] = []
    budget = 20000
    for i, plated in board.get('_slot_drills', ()):
        opening = board['_drill_index'].geometries[i].simplify(.01, preserve_topology=True)
        budget -= s.get_num_coordinates(opening)
        if budget < 0:
            notes.append('槽孔显示超过 2 万点，已省略槽孔轮廓，计算保留原始开口。')
            result['slots'] = []
            break
        x0, y0 = board['origin_mm']
        rings = [s.get_coordinates(r).round(5).tolist()
                 for poly in s.get_parts(translate(opening, -x0, -y0)) for r in s.get_rings(poly)]
        result['slots'].append(dict(plated=plated, rings=rings))
    result['nets'] = [dict(name=n,pins=board['pins'][n],via_count=len(board['vias'][n]),
                           vias=[dict(x=x, y=y, diameter=diameter, layers=list(indices))
                                 for (x,y,diameter), indices in zip(board['vias'][n], board['via_layers'][n])],
                           slot_count=len(board.get('slots', {}).get(n, ())),
                           slots=[dict(drill_index=v.index, center_mm=list(v.center),
                                       width_mm=v.liner.diameter*1000, perimeter_mm=float(v.liner.perimeter*1000),
                                       layers=sorted(v.contacts)) for v in board.get('slots', {}).get(n, ())],
                           area_mm2=sum(g.area for g in shapes), layer_area_mm2=[g.area for g in shapes],
                           layers=[k for k,g in enumerate(shapes) if not g.is_empty])
                      for n,shapes in board['nets'].items()]
    return dict(result,warnings=notes)


def _between(board, layer, line, a, b):
    """Planar length of OTHER copper on the segment, without any shielding model."""
    tree, labels = board['_indexes'][layer]
    segment = translate(line, *board['origin_mm'])
    named = defaultdict(float)
    unnamed = 0.
    for j in tree.query(segment):
        name = labels[j]
        if name in (a,b):
            continue
        length = segment.intersection(tree.geometries[j]).length
        if length > 1e-8:
            if name:
                named[name] += length
            else:
                unnamed += length
    return dict(named), unnamed


def pair(board, cfg):
    a, b = cfg.get('aggressor'), cfg.get('victim')
    if a == b or any(not isinstance(n,str) or n not in board['nets'] for n in (a,b)):
        raise ValueError('请选择两个不同且已确认连通的网络')
    notes = list(board['warnings'])
    distance, reference = risk.options(board,cfg,a,b)
    display = risk.Overlay()
    same, adjacent, nearby = [], [], []
    for i, ga in enumerate(board['nets'][a]):
        if ga.is_empty:
            continue
        for j, gb in enumerate(board['nets'][b]):
            if gb.is_empty:
                continue
            if i == j:
                line = s.shortest_line(ga,gb)
                between, unnamed = _between(board,i,line,a,b)
                nearby.extend(risk.near(board,i,a,b,line.length,distance,display))
                same.append(dict(layer=i,gap_mm=line.length,points_mm=s.get_coordinates(line).tolist(),
                                 between=between,unnamed_mm=unnamed))
            elif abs(i-j) == 1:
                overlap = ga.intersection(gb)
                adjacent.append(dict(a_layer=i,b_layer=j,overlap_mm2=overlap.area,rings=display.rings(overlap)))
    coverage = risk.coverage(board,b,reference,display)
    notes.append('近邻长度逐网统计阈值内的铜边，含焊盘和铺铜，扣除钻孔孔缘。两侧不能相加或当作平行走线长度。')
    if reference:
        notes.append('参考覆盖只比较受扰网与每一相邻层参考铜面的正投影，未判定屏蔽或实际回流路径。')
    if display.omitted:
        notes.append('近邻、交叠和缺口高亮超出 48000 点或 3000 条轮廓，已省略部分图形，数值按完整几何统计。')
    if cfg.get('extract_parasitics') is True:
        notes.append('间距和投影仅用于定位。局部截面估值不能代表整网寄生量或接收端干扰电压。')
    else:
        notes.append('同层边距和相邻层投影仅用于定位，未计算寄生参数、感应电压或接收阈值。')
    notes.append('最短线段不代表平行走线长度。中间铜只统计该线段的相交长度，不能判定地铜屏蔽效果。')
    if not same:
        notes.append('没有共同铜层，无法给出同层间距。')
    return dict(aggressor=a,victim=b,closest=min(same,key=lambda item:item['gap_mm'],default=None),
                distance_mm=distance,reference=reference,nearby=nearby,coverage=coverage,
                same_layer=same,adjacent=adjacent,highlights=_highlights(board,[a,b],notes),warnings=notes)
