"""Resolve a board-local click and bind lumped components to verified board terminals."""
import math
import sys

import shapely as s


def _finite(value):
    return type(value) in (int, float) and abs(value) <= sys.float_info.max


def pick(board, cfg):
    layer = cfg.get('layer')
    xy = cfg.get('point_mm')
    tolerance = cfg.get('tolerance_mm', .3)
    if type(layer) is not int or not 0 <= layer < len(board['layers']):
        raise ValueError('点选层号无效，请选择当前板的铜层')
    if not isinstance(xy, (list, tuple)) or len(xy) != 2 or not all(map(_finite, xy)):
        raise ValueError('点选位置须为两项有限板内毫米坐标')
    if not _finite(tolerance) or tolerance < 0:
        raise ValueError('焊盘点选容差须为非负有限毫米数值')

    x, y = xy
    result = dict(net=None, pin=None, candidates=[], warnings=[])
    if (not 0 <= x <= board['width_mm'] or not 0 <= y <= board['height_mm']
            or not board['_domain'].covers(s.Point(x, y))):
        result['warnings'].append('点选位置在板框外或板内开槽中')
        return result

    # The retained island and drill indexes still use the Gerber file datum.
    x0, y0 = board['origin_mm']
    point = s.Point(x + x0, y + y0)
    copper, labels = board['_indexes'][layer]
    copper_hits = {labels[i] for i in copper.query(point, predicate='covered_by')}
    named = copper_hits - {None}
    holes = board['_drill_index']
    openings = holes.query(point, predicate='covered_by')
    contacted = {}
    for index in openings:
        owner = board['_drill_owners'][index]
        if owner and layer in board['_drill_layers'].get(index, ()):
            contacted[owner] = holes.geometries[index]
    named.update(contacted)
    if len(openings) and not contacted:
        result['warnings'].append('此开口在所选层没有已核实网络的镀孔接触')
    if None in copper_hits:
        result['warnings'].append('该处铜岛的网名缺失或连通性未核实，请核对异名共铜、同名分离和引脚表')
    # Do not silently snap across an unnamed island, NPTH or antipad.
    if result['warnings'] and not named:
        return result

    candidates = result['candidates']
    pads = set()
    for net, pins in board['pins'].items():
        for pin in pins:
            if pin['layer'] != layer:
                continue
            px, py = pin['x'], pin['y']
            if math.hypot(x-px, y-py) > tolerance:
                if (not pin['diameter'] or net not in contacted
                        or not contacted[net].covers(s.Point(px+x0, py+y0))):
                    continue
            candidates.append(dict(net=net, pin=pin['id'], layer=layer, x=px, y=py))
            pads.add(net)
    for net in named - pads:
        candidates.append(dict(net=net, pin=None, layer=layer, x=x, y=y))
    candidates.sort(key=lambda c: (math.hypot(c['x']-x, c['y']-y), c['net'], c['pin'] or ''))
    if len(candidates) == 1 and not result['warnings']:
        result['net'] = candidates[0]['net']
        result['pin'] = candidates[0]['pin']
    elif candidates:
        result['warnings'].append('此位置有多个可能的命中，请从候选中明确选择')
    else:
        result['warnings'].append('该层此处没有命中已核实的铜网或邻近焊盘')
    return result


def _pad(board, net, pin_id):
    if isinstance(pin_id, str):
        for pin in board['pins'][net]:
            if pin['id'] == pin_id:
                return pin
    raise ValueError(f'器件焊盘须为 {net} 网已核实的引脚')


def _outer_faces(board, net, pin):
    outer = {0, len(board['layers']) - 1}
    if not pin['diameter']:
        return outer.intersection([pin['layer']])
    x0, y0 = board['origin_mm']
    point = s.Point(pin['x'] + x0, pin['y'] + y0)
    for i in board['_drill_index'].query(point, predicate='covered_by'):
        if board['_drill_owners'][i] == net:
            return outer.intersection(board['_drill_layers'][i])
    return set()


def _two_terminal(board, net, other, component, kind, second_key):
    from .screen import _kind

    label = '电容' if kind == 'C' else '电阻'
    if not isinstance(component, dict) or component.get('kind') != kind:
        raise ValueError(f'请提供{label} {kind} 的参数和焊盘')
    ref = component.get('ref')
    virtual = component.get('virtual', False)
    if not isinstance(ref, str) or not ref.strip() or ref != ref.strip() or len(ref) > 256:
        raise ValueError(f'请填写有效的{label}位号')
    if type(virtual) is not bool:
        raise ValueError('虚拟器件标记须为布尔值')

    first_pin = _pad(board, net, component.get('pad'))
    second_pin = _pad(board, other, component.get(second_key))
    declared = board['_declared_part_pins']
    if virtual:
        if any(name.casefold() == ref.casefold() for name in declared):
            raise ValueError(f'虚拟{label}位号与板上器件重复，请使用独立位号')
    elif _kind(ref) != kind or declared.get(ref) != {first_pin['id'], second_pin['id']}:
        raise ValueError(f'所选焊盘须恰为同一板上两端{label}的完整引脚')
    return first_pin, second_pin


def validate_shunt(board, net, reference, component):
    """Return the declared pF after resolving both pad IDs on the actual board."""
    if (not isinstance(net, str) or not isinstance(reference, str) or net == reference
            or net not in board['nets'] or reference not in board['nets']):
        raise ValueError('并联电容须跨接受扰网与独立且已核实的参考网')
    signal, ground = _two_terminal(board, net, reference, component, 'C', 'ground_pad')
    if not _outer_faces(board, net, signal) & _outer_faces(board, reference, ground):
        raise ValueError('电容两只焊盘须可从同一外层接入，请核对板面和镀孔接触')
    value = component.get('value_pF')
    if not _finite(value) or value <= 0:
        raise ValueError('请填写大于零的有限电容值（pF）')
    return float(value)


def validate_series(board, net, reference, series):
    """Bind a series resistor across a verified copper break; return its ohms."""
    other = series.get('other_net') if isinstance(series, dict) else None
    names = (net, other, reference)
    if any(not isinstance(n, str) or n not in board['nets'] for n in names) or len(set(names)) != 3:
        raise ValueError('串阻两侧须为已断开的不同铜网，且均与已核实的参考网不同')
    a, b = _two_terminal(board, net, other, series, 'R', 'other_pad')
    if a['layer'] != b['layer'] or a['layer'] not in (0, len(board['layers'])-1):
        raise ValueError('串阻两只焊盘须位于同一外层，不能推断跨层引线')
    value = series.get('value_ohm')
    if not _finite(value) or not 0 < value <= 1e7:
        raise ValueError('串阻阻值须大于零且不超过 10 MΩ')
    return float(value)
