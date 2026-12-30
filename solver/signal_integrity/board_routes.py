"""Directed board returns with at most one explicitly bound star jumper.

With one link between disjoint copper components there is no current division
to guess. A path either crosses it with its entire unit current or does not
use it. Probe voltages telescope over the same oriented pieces, in reverse.
"""
from collections import defaultdict

from . import ground, loop_inductance, return_matrix


def references(row, default):
    start = row.get('reference', default)
    return start, row.get('end_reference', start)


def validate_link(cfg, pairs):
    crossed = [{a, b} for a, b in pairs if a != b]
    if 'reference_link' not in cfg:
        if crossed:
            raise ValueError('两端参考网不同，须明确指定参考跨接的两个焊盘和直流电阻')
        return None
    link = cfg['reference_link']
    keys = {'net', 'pad', 'other_net', 'other_pad', 'resistance_mOhm'}
    if (not isinstance(link, dict) or set(link) != keys or
            any(not isinstance(link[k], str) or not link[k].strip() for k in keys - {'resistance_mOhm'})):
        raise ValueError('仅支持一条参考跨接，请核对两个铜网、焊盘及电阻')
    if not crossed:
        raise ValueError('没有跨网回程，请移除未使用的参考跨接')
    if any(pair != {link['net'], link['other_net']} for pair in crossed):
        raise ValueError('所有跨网回程须经过同一条已指定的参考跨接')
    value = ground._number(link['resistance_mOhm'], 0., 1e6, '参考跨接电阻 mΩ')
    return dict(link, resistance_mOhm=value)


def harness(value):
    if not isinstance(value, dict) or set(value) - {'start', 'end'}:
        raise ValueError('线束须分别填写入口和出口的板面投影折点')
    paths = {}
    for side, points in value.items():
        if not isinstance(points, list) or len(points) > 16:
            raise ValueError('线束每端最多 16 个折点')
        paths[side] = []
        for p in points:
            if not isinstance(p, list) or len(p) != 2:
                raise ValueError('线束折点须为 [X, Y] 两项板图毫米坐标')
            paths[side].append([ground._number(v, -1000., 1000., '线束折点 mm') for v in p])
    return paths


def solve(d, board, settings):
    sources, receivers = settings['sources'], settings['receivers']
    link = settings['reference_link']
    drives, probes = defaultdict(list), defaultdict(list)
    common = {k: settings[k] for k in ('mesh_mm', 'temperature_C', 'contact_mm')}

    def segments(path):
        rows, _ = loop_inductance._route(path['loop'], path['contacts'], settings['reference'])
        for name, net, (a, b) in rows:
            if name.startswith('return_'):
                yield net, a['id'], b['id']

    for j, source in enumerate(sources):
        for net, a, b in segments(source):
            drives[net].append((j, dict(id=f'S{j+1}', source=a, sink=b)))
    for i, receiver in enumerate(receivers):
        for net, a, b in segments(receiver):
            probes[net].append((i, dict(id=f'V{i+1}', positive=b, negative=a)))

    def direction(path):
        if path['reference'] == path['end_reference']:
            return 0
        return 1 if path['end_reference'] == link['net'] else -1

    resistance = link['resistance_mOhm'] if link else 0.
    # Probe convention is ref_start minus ref_end. A receiver traversing
    # the jumper like the source therefore reads a negative voltage drop.
    jumper = [[-direction(s)*direction(r)*resistance for s in sources] for r in receivers]
    values = [row.copy() for row in jumper]
    totals = [dict(id=f'S{j+1}', drive_mOhm=abs(direction(s))*resistance)
              for j, s in enumerate(sources)]
    results = []
    for net, inputs in drives.items():
        outputs = probes[net]
        case = dict(common, net=net, drives=[item for _, item in inputs],
                    probes=[item for _, item in outputs])
        result = return_matrix.solve_returns(d, board, case, allow_unprobed=True)
        if link is None and len(drives) == len(probes) == 1 and outputs:
            return result
        for (j, _), detail in zip(inputs, result['drives']):
            totals[j]['drive_mOhm'] += detail['drive_mOhm']
        for (i, _), row in zip(outputs, result['transfer_mOhm']):
            for (j, _), value in zip(inputs, row):
                values[i][j] += value
        results.append(result)
    return dict(action='returns', model='dc_separate_returns', unit_current_A=1.,
                reference_link=link, link_transfer_mOhm=jumper, transfer_mOhm=values,
                drives=totals, drive_ids=[row['id'] for row in totals],
                probe_ids=[f'V{i+1}' for i in range(len(receivers))], copper=results, **common)
