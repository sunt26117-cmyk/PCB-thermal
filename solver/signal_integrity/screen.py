"""Bounded, board-local geometric evidence for several source and receiver nets.

The matrix has one row per selected source and one column per distinct receiver
net. Pin selections do not turn a component or an external cable into a wire.
No waveforms, transfer impedances or threshold decisions are inferred here.
"""
from collections import defaultdict
from functools import lru_cache
import math
import re

import shapely as s

import progress
import si_geometry_extract as traces
from . import geometry, geometry_risk


_MAX_AXIS = 6
_MAX_SEGMENTS = 4
_MAX_PAIR_POINTS = 100000
_MAX_PAIR_LAYERS = 128
_MAX_LAYER_TEXT = 6 * 1024**2
_ISSUES = (ValueError, s.errors.GEOSException)
_GROUND = re.compile(r'(^|[_./+-])([ADPS]?GND[A-Z0-9]*|VSS|0V|EARTH)($|[_./+-])', re.I)
_PWM = re.compile(r'(^|[_./+-])(PWM|SWITCH|GATE|DRV|CLK)', re.I)
_INPUT = re.compile(r'(^|[_./+-])(ADC|AIN|SENSE|HALL|VREF)', re.I)


def _kind(ref):
    match = re.match(r'([A-Za-z]+)', ref)
    return match.group(1).upper() if match else 'unknown'


def suggestions(board):
    """Offer editable candidates from connectivity and conventional designators."""
    rows = dict(aggressors=[], victims=[], reference=[])

    def propose(role, priority, reason):
        rows[role].append((priority, net, reason))

    for net, pins in board['pins'].items():
        refs = {p['id'].rsplit('_', 1)[0] for p in pins}
        kinds = {_kind(r) for r in refs}
        connector = bool(kinds & {'J', 'P', 'H', 'CN', 'CON'})
        ic = bool(kinds & {'U', 'IC'})
        if _GROUND.search(net):
            propose('reference', -len(pins), '网名含参考地标识，请核对真实回流')
        elif connector and ic and sum(_kind(r) == 'Q' for r in refs) == 2:
            propose('aggressors', 0, '连接两个开关器件、芯片及接口，可能是换流节点')
        elif _PWM.search(net):
            propose('aggressors', 1, '网名提示开关、驱动或时钟信号')
        elif connector and {'R', 'C', 'D'} <= kinds and len(pins) <= 12:
            propose('victims', 0, '接口附近同时连接电阻、电容和二极管候选')
        elif connector and ic and 'R' in kinds and len(pins) <= 8:
            propose('victims', 1, '接口与芯片、电阻同网，需核对接收方向')
        elif _INPUT.search(net):
            propose('victims', 2, '网名提示采样、反馈或参考电压')
    # Prefer corroborated switch nodes. Label hints are a fallback, not
    # independent current excitations to be added to those switch nodes.
    if any(rank == 0 for rank, _, _ in rows['aggressors']):
        rows['aggressors'] = [row for row in rows['aggressors'] if row[0] == 0]
    return {role: [dict(net=n, reason=msg) for _, n, msg in sorted(items)[:_MAX_AXIS]]
            for role, items in rows.items()}


def _selection(board, cfg, *, references=()):
    chosen = []
    for key in ('aggressors', 'victims'):
        names = cfg.get(key)
        if (not isinstance(names, list) or not 1 <= len(names) <= _MAX_AXIS or
                any(not isinstance(n, str) or n not in board['nets'] for n in names) or
                len(set(names)) != len(names)):
            raise ValueError('施扰网和受扰网各选 1 至 6 个不同且连通已确认的网络')
        chosen.append(names.copy())
    sources, victims = chosen
    radius, ref = geometry_risk.options(board, cfg, sources[0], victims[0])
    if set(sources) & set(victims) or ref in sources + victims:
        raise ValueError('施扰、受扰、参考三组网络不能相互重复')
    ports = defaultdict(list)
    request = cfg.get('endpoints')
    if request is not None:
        if not isinstance(request, list) or len(request) > _MAX_AXIS:
            raise ValueError('最多指定 6 组接收脚和参考脚')
        for row in request:
            if not isinstance(row, dict) or row.get('net') not in victims:
                raise ValueError('接收脚须属于已选受扰网')
            net = row['net']
            record = dict(net=net)
            end_ref = ref
            if references:
                end_ref = row.get('reference_net', ref)
                if end_ref not in references:
                    raise ValueError('接收端参考脚须属于已选参考网')
                record['reference_net'] = end_ref
            for key, name in (('pin', net), ('reference_pin', end_ref)):
                value = row.get(key)
                if value is not None and value != '' and (
                        not isinstance(value, str) or not name or
                        not any(p['id'] == value for p in board['pins'][name])):
                    raise ValueError('接收脚或参考脚与所选铜网不匹配')
                record[key] = value or None
            if any(p['pin'] == record['pin'] for p in ports[net]):
                raise ValueError('同一接收网请选择不同的接收脚')
            ports[net].append(record)
    return sources, victims, radius, ref, ports


def _components(d, board):
    """One hop over two-pin parts. Do not traverse multi-pin ICs or connectors."""
    by_part = defaultdict(list)
    for net, pins in board['pins'].items():
        for pin in pins:
            by_part[pin['id'].rsplit('_', 1)[0]].append((net, pin['id']))
    links = defaultdict(list)
    for ref, pair in by_part.items():
        kind = _kind(ref)
        if len(pair) != 2 or pair[0][0] == pair[1][0] or kind not in ('R', 'C', 'L', 'FB', 'D'):
            continue
        # Two remaining pads of an incompletely resolved part are not a dipole.
        part = (d.get('parts') or {}).get(ref) or {}
        declared = {f'{ref}_{p[0]}' for p in part.get('pins') or ()}
        if declared and declared != {pid for _, pid in pair}:
            continue
        for (net, pin), (other, end) in (pair, pair[::-1]):
            links[net].append(dict(ref=ref, kind=kind, from_pin=pin, to_pin=end, to_net=other))
    for items in links.values():
        items.sort(key=lambda r: (r['kind'] not in ('R', 'L', 'FB'), r['ref']))
    return links


def _chain(board, links, net, ports):
    """Pin records retain IC and connector pads even when the device is unknown."""
    entries = []
    for edge in links[net][:12]:
        other = edge['to_net']
        pins = board['pins'][other]
        rest = [r for r in links[other] if r['ref'] != edge['ref']]
        entries.append(dict(edge, pins=[dict(p) for p in pins[:16]],
                            neighbors=[dict(r) for r in rest[:8]],
                            truncated=len(pins) > 16 or len(rest) > 8))
    pins = board['pins'][net]
    return dict(net=net, pins=[dict(p) for p in pins[:64]], endpoints=ports,
                endpoint=ports[0] if ports else None, links=entries, direction=None,
                truncated=len(pins) > 64 or len(links[net]) > 12)


def _point(shape):
    if not shape.area:
        return None
    p = shape.representative_point()
    return [p.x, p.y]


class _GapPoints:
    """Keep a location for each uncovered area instead of sending large overlays."""
    def __init__(self):
        self.points = []

    def rings(self, shape):
        self.points.append(_point(shape))
        return []


def _coverage(board, net, ref):
    display = _GapPoints()
    rows = geometry_risk.coverage(board, net, ref, display)
    for row, point in zip(rows, display.points):
        row.pop('gap_rings')
        row['point_mm'] = point
    return rows


def _measure(board, a, b, gaps, cu, *, side_only=False):
    """All coplanar distances, adjacent overlap and nearest foil across layers."""
    layers = [[(k, g) for k, g in enumerate(board['nets'][n]) if not g.is_empty]
              for n in (a, b)]
    if (len(layers[0])*len(layers[1]) > _MAX_PAIR_LAYERS or
            sum(s.get_num_coordinates(g) for stack in layers for _, g in stack) > _MAX_PAIR_POINTS):
        raise ValueError('层对或铜边超过单格预算，请单独核查')
    same, adjacent, nearest = [], [], None
    for i, ga in layers[0]:
        for j, gb in layers[1]:
            if abs(i-j) == 1 and not side_only:
                area = ga.intersection(gb)
                adjacent.append(dict(a_layer=i, b_layer=j, overlap_mm2=area.area, point_mm=_point(area)))
            if i != j and not gaps:
                continue
            line = s.shortest_line(ga, gb)
            points = s.get_coordinates(line).tolist()
            if i == j:
                same.append(dict(layer=i, gap_mm=line.length, points_mm=points))
            if gaps:
                lo, hi = sorted((i, j))
                z = sum(gaps[lo:hi]) + .001*sum(cu[lo+1:hi])
                distance = math.hypot(line.length, z)
                if nearest is None or distance < nearest['gap_mm']:
                    nearest = dict(a_layer=i, b_layer=j, xy_mm=line.length, z_mm=z,
                                   gap_mm=distance, points_mm=points)
    return same, adjacent, nearest


def _faces(board, a, b, ref, radius, gaps, same, get_sources):
    """Use exactly the pair extractor's Gerber provenance and width checks."""
    rows = []
    for r in same:
        if r['gap_mm'] <= radius+traces._EPS:
            k = r['layer']
            for gap, length, edge, normal in traces._parallel(
                    board['nets'][a][k], board['nets'][b][k], radius):
                rows.append((gap, length, k, edge, normal))
    rows.sort(key=lambda item: (round(item[0], 9), -item[1], item[2]))
    out = [traces._segment(board, a, b, ref, k, gaps, get_sources(k), gap, length, edge, normal)
           for gap, length, k, edge, normal in rows[:_MAX_SEGMENTS]]
    return out, len(rows)


def _cell(d, board, a, chain, ref, radius, gaps, get_sources, coverage, coverage_issue):
    b = chain['net']
    missing, blockers = [], []
    if coverage_issue:
        missing.append(coverage_issue)
    cell = dict(aggressor=a, victim=b, closest=None, closest_foil=None, adjacent=[],
                coverage=coverage, segments=[], sides=[], candidate_count=None,
                status='review', grade='none', truncated=False, missing=missing, blockers=blockers,
                slot_count_a=len(board.get('slots', {}).get(a, ())),
                slot_count_b=len(board.get('slots', {}).get(b, ())),
                via_count_a=len(board['vias'][a]), via_count_b=len(board['vias'][b]))
    if not ref:
        blockers.append('未选参考网，未检查参考面覆盖')
    elif any(row['gap_mm2'] > 1.e-10 for row in coverage):
        blockers.append('受扰铜在相邻层存在参考面缺口，请核对回流')
    if not gaps:
        blockers.append('未核实完整叠层，跨层仅检查相邻投影')
    ports = chain['endpoints']
    if not ports or any(not p['pin'] or not p['reference_pin'] for p in ports):
        blockers.append('接收脚或实际参考脚未选全')
    blockers.extend(('未核实支路电流、换流和共用回流路径，不能套用整网电流',
                     '未计算场耦合、接收电路及门限，不能判断是否超限'))
    try:
        same, cell['adjacent'], cell['closest_foil'] = _measure(board, a, b, gaps, d.get('cu'))
        cell['closest'] = closest = min(same, key=lambda r:r['gap_mm'], default=None)
        if closest:
            k = closest['layer']
            p, q = closest['points_mm']
            between, unnamed = geometry._between(board, k, s.LineString([p, q]), a, b)
            closest.update(between=between, unnamed_mm=unnamed)
            sources = get_sources(k)
            closest.update(source_a=sources.lookup(p), source_b=sources.lookup(q))
    except _ISSUES as exc:
        missing.append('铜面或光圈来源未完整核实。' + str(exc)[:120])
    else:
        try:
            segments, count = _faces(board, a, b, ref, radius, gaps, same, get_sources)
            cell.update(segments=segments, candidate_count=count, truncated=count > len(segments))
            if not segments:
                blockers.append('范围内无已核实的同层平行段，仍需检查跨层和公共回路')
            else:
                cell['grade'] = 'uniform' if any(not v['restricted'] for v in segments) else 'geometry_only'
                first = segments[0]
                if len(board['pins'][a]) <= 128 and cell['via_count_a']+cell['slot_count_a'] <= 128:
                    first['branch_groups_a'] = traces._cut_groups(board, a, first['layer'], first)
                    if len(first['branch_groups_a'] or []) > 1:
                        blockers.append('施扰段虚拟切割分出多个连通组，请确认实际传流支路')
                elif first['width_a_mm']:
                    missing.append('引脚或孔数超过虚拟切割预算')
                if first['restricted']:
                    blockers.extend(first['reasons'])
                if cell['truncated']:
                    missing.append('平行段仅列前四处，请单独检查此网对')
        except _ISSUES as exc:
            missing.append('平行段或支路核查未完成。' + str(exc)[:120])
    # Keep distinct networks on opposite sides of a possible series component.
    # It could also be a pull-up or feedback path. Never assign a signal direction.
    sides = [e for e in chain['links'] if e['kind'] in ('R', 'L', 'FB') and e['to_net'] not in (a, ref)]
    for edge in sides[:2]:
        net = edge['to_net']
        try:
            same, _, _ = _measure(board, a, net, None, None, side_only=True)
            cell['sides'].append(dict(ref=edge['ref'], net=net,
                                      closest=min(same, key=lambda r:r['gap_mm'], default=None)))
        except _ISSUES as exc:
            missing.append(edge['ref']+' 另一侧未核实。'+str(exc)[:100])
    if len(sides) > 2 or chain['truncated']:
        missing.append('器件候选或引脚过多，仅显示部分连接')
    return cell


def candidates(d, board, cfg):
    """Rank a bounded shortlist using the same copper as the screen matrix."""
    source, names = cfg.get('aggressor'), cfg.get('victims')
    if (not isinstance(source, str) or source not in board['nets'] or
            not isinstance(names, list) or not 1 <= len(names) <= 24 or
            not all(isinstance(n, str) and n in board['nets'] and n != source for n in names)
            or len(set(names)) != len(names)):
        raise ValueError('几何候选需要一个已核实施扰网及最多 24 个不同的受扰网')
    gaps = traces._gaps(d, len(board['layers']))
    rows, missing = [], []
    budget = 1_200_000
    for name in names:
        if len(board['pins'][name]) < 2:
            missing.append(f'{name} 缺少两端焊盘')
            continue
        cost = sum(s.get_num_coordinates(g) for n in (source, name) for g in board['nets'][n])
        if cost > budget or cost > _MAX_PAIR_POINTS:
            missing.append(f'{name} 超出铜边预算')
            continue
        budget -= cost
        try:
            same, adjacent, nearest = _measure(board, source, name, gaps, d.get('cu'))
        except _ISSUES:
            missing.append(f'{name} 未取得可靠几何')
            continue
        side = min(same, key=lambda row: row['gap_mm'], default=None)
        face = max((r for r in adjacent if r['overlap_mm2'] > 0),
                   key=lambda row: row['overlap_mm2'], default=None)
        if not (side or face or nearest):
            missing.append(f'{name} 缺同层或相邻投影证据')
            continue
        rows.append(dict(net=name, side=side, face=face, nearest=nearest))

    def rank(row):
        distance = row['nearest'] or row['side']
        area = row['face']['overlap_mm2'] if row['face'] else 0.
        return (distance['gap_mm'] if distance else math.inf, -area, row['net'])

    return dict(aggressor=source, rows=sorted(rows, key=rank), missing=missing,
                stack_known=bool(gaps) or len(board['layers']) == 1, scope='geometry_only')


def screen(d, board, cfg):
    """One request, at most 6 × 6 cells. Never publish a verdict from artwork."""
    sources, victims, radius, ref, ports = _selection(board, cfg)
    gaps = traces._gaps(d, len(board['layers']))
    links = _components(d, board)
    chains = [_chain(board, links, net, ports[net]) for net in victims]
    source_chains = [_chain(board, links, net, []) for net in sources]
    coverage = {}
    for b in victims:
        try:
            if ref and sum(s.get_num_coordinates(g) for n in (ref, b)
                           for g in board['nets'][n]) > 350000:
                raise ValueError('参考铜过于复杂，请单独核查')
            coverage[b] = (_coverage(board, b, ref), None)
        except _ISSUES as exc:
            coverage[b] = ([], '参考面未核实。'+str(exc)[:120])

    @lru_cache(maxsize=2)
    def get_sources(k):
        if len(d['files'][k]['text']) > _MAX_LAYER_TEXT:
            raise ValueError('该层原始铜图超过批量预算，请单独核查')
        return traces._Sources(d, board, k)

    cells = []
    try:
        for a in sources:
            for chain in chains:
                progress.update(message=f"筛查铜面与接收链 {len(cells)+1}/{len(sources)*len(victims)}")
                cells.append(_cell(d, board, a, chain, ref, radius, gaps, get_sources, *coverage[chain['net']]))
    finally:
        get_sources.cache_clear()
    warnings = list(board['warnings']) + [
        '仅提供几何与连通证据。间距、跨层投影和地覆盖不能代表耦合量，未发现平行段也不能排除干扰。',
        '器件类型按位号提示。只追踪已定位的两端器件，不判定串联、反馈、极性或连接器外部走向。',
        '虚拟切割仅核对最近段的引脚连通组。换流状态、回流、器件模型和接收门限均待核实。',
    ]
    if any(c['missing'] for c in cells):
        warnings.append('部分网对存在缺测或截断，详见对应单元格。')
    return dict(aggressors=sources, victims=victims, reference=ref, distance_mm=radius,
                chains=chains, source_chains=source_chains, cells=cells,
                scope='geometry_only', warnings=warnings)
