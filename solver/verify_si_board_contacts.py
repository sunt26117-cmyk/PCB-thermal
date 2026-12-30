"""Verify Gerber board picks and shunt terminal bindings without field solves."""
import argparse
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

from intake import archive
import signal_integrity as si
from signal_integrity import geometry
from signal_integrity.board_contacts import pick, validate_series, validate_shunt
from verify_si_geometry import HEADER, TOP, payload, rejected


def hit(board, layer, x, y, tolerance=.3):
    return pick(board, dict(layer=layer, point_mm=[x, y], tolerance_mm=tolerance))


def point_queries():
    data = payload()
    board = geometry.build(data)
    assert board['origin_mm'] == [10., 20.]
    # Grounded points and vias are selectable even with no front-end highlights.
    data['signal_integrity'] = dict(action='board_pick', layer=0, point_mm=[5.8, 2.6],
                                    highlights=[], candidates=[dict(net='invented')])
    actual = si.run(data)
    assert actual['candidates'] == [dict(net='B', pin=None, x=5.8, y=2.6, layer=0)]
    data['signal_integrity'].update(layer=1, point_mm=[2., 2.])
    cached = si.run(data)
    assert cached['geometry_reused'] and cached['net'] == 'A' and cached['pin'] == 'K_1'
    assert hit(board, 1, 5.8, 2.6)['net'] == 'C'
    assert hit(board, 0, 2.15, 2., 0)['pin'] == 'J_1'
    assert hit(board, 1, 2.15, 2., 0)['pin'] == 'K_1'
    assert hit(board, 0, 2., 2.)['candidates'] == [dict(net='A', pin='J_1', layer=0, x=2., y=2.)]
    assert not hit(board, 0, -1., 2., 5.)['candidates']

    # Two nearby pads must not be resolved by their order in the flying probe.
    both = hit(board, 0, 3.5, 2., 1.6)
    assert both['net'] is None and both['pin'] is None and both['warnings']
    assert {(p['net'], p['pin']) for p in both['candidates']} == {('A','J_1'), ('B','J_2')}
    data['drill']['text'] = data['drill']['text'].replace('C0.50000', 'C0.01600')
    data['parts'].pop('K')
    board = geometry.build(data)
    # A tiny bore with no bottom-side component pin still picks the bottom net.
    assert hit(board, 1, 2.004, 2., 0)['net'] == 'A'
    assert hit(board, 1, 2.004, 2., 0)['pin'] is None
    data['files'][1]['text'] = HEADER + 'X150000Y220000D03*M02*'
    board = geometry.build(data)
    assert not hit(board, 1, 2., 2., 5.)['candidates']

    # Unnamed/split/conflicting copper must not snap to a nearby known net.
    data = payload()
    data['files'][0]['text'] = HEADER + TOP + '%ADD11R,0.4X4*%D11*X135000Y220000D03*M02*'
    board = geometry.build(data)
    assert not hit(board, 0, 3.5, 2., 2.)['candidates']
    data['parts']['J']['pins'].append(['3', 15, 22, 'SHORT'])
    board = geometry.build(data)
    assert not hit(board, 0, 5., 2., 4.)['candidates']
    data['drill']['plated'] = False
    board = geometry.build(data)
    assert not hit(board, 0, 2., 2., 5.)['candidates']
    for bad in (dict(layer=True), dict(layer=-1), dict(point_mm=[1]), dict(point_mm=[True, 0]),
                dict(point_mm=[0, float('inf')]), dict(tolerance_mm=-1), dict(tolerance_mm='2')):
        rejected(pick, board, dict(dict(layer=0, point_mm=[2., 2.]), **bad))


def slot_queries():
    from verify_si_slots import opening

    data, _ = opening()
    board = geometry.build(data)
    # The drilled slot extends well beyond the tolerance around its centre.
    assert hit(board, 0, 4.05, 4., .01)['pin'] == 'J_1'
    assert hit(board, 1, 5.95, 4., .01)['pin'] == 'K_2'


def shunt_bindings():
    data = payload()
    data['parts']['C1'] = dict(pins=[['1', 12, 22, 'A'], ['2', 15, 22, 'B']])
    board = geometry.build(data)
    cap = dict(kind='C', ref='C1', pad='C1_1', ground_pad='C1_2', value_pF=22)
    assert validate_shunt(board, 'A', 'B', cap) == 22.
    coincident = hit(board, 0, 5., 2.)
    assert coincident['net'] is None and coincident['pin'] is None
    assert {p['pin'] for p in coincident['candidates']} == {'J_2', 'C1_2'}

    virtual = dict(cap, ref='VIRTUAL1', virtual=True, pad='J_2', ground_pad='J_1')
    assert validate_shunt(board, 'B', 'A', virtual) == 22.
    # Through hole J_1 shares the bottom outer face with K_2.
    assert validate_shunt(board, 'C', 'A', dict(virtual, pad='K_2')) == 22.
    rejected(validate_shunt, board, 'C', 'B', dict(virtual, pad='K_2', ground_pad='J_2'))
    rejected(validate_shunt, board, 'B', 'A', dict(virtual, virtual=False))
    rejected(validate_shunt, board, 'B', 'A', dict(virtual, ref='c1'))
    rejected(validate_shunt, board, 'A', 'A', cap)
    rejected(validate_shunt, board, 'A', 'C', cap)
    for bad in (dict(kind='R'), dict(ref='J', pad='J_1', ground_pad='J_2'), dict(pad='J_1'),
                dict(ground_pad='J_1'), dict(virtual='false'), dict(pad={'net':'A'}),
                dict(value_pF=True), dict(value_pF=0), dict(value_pF=float('nan'))):
        rejected(validate_shunt, board, 'A', 'B', dict(cap, **bad))
    # Third terminal declared without a net must forbid inferring a two-pin C.
    data['parts']['C1']['pins'].append(['3', 18., 25., ''])
    rejected(validate_shunt, geometry.build(data), 'A', 'B', cap)
    data['parts']['C1']['pins'].pop()
    data['files'][0]['text'] = HEADER + TOP + '%TO.N,N/C*%%TO.P,C1,3*%X180000Y250000D03*M02*'
    rejected(validate_shunt, geometry.build(data), 'A', 'B', cap)


def series_bindings():
    data = payload()
    data['parts']['R7'] = dict(pins=[['1', 12., 22., 'A'], ['2', 15., 22., 'B']])
    board = geometry.build(data)
    series = dict(kind='R', ref='R7', pad='R7_1', other_pad='R7_2', other_net='B', value_ohm=470)
    assert validate_series(board, 'A', 'C', series) == 470.
    virtual = dict(series, virtual=True, ref='VR1', pad='J_1', other_pad='J_2')
    assert validate_series(board, 'A', 'C', virtual) == 470.
    for change in (dict(other_net='A'), dict(other_net='C'), dict(kind='C'),
                   dict(pad='J_1'), dict(other_pad='K_2'), dict(virtual=True),
                   dict(value_ohm=0), dict(value_ohm=float('nan')), dict(value_ohm=True)):
        rejected(validate_series, board, 'A', 'C', dict(series, **change))
    rejected(validate_series, board, 'A', 'C', dict(virtual, pad='K_1'))
    data['parts']['R7']['pins'].append(['3', 19., 25., ''])
    rejected(validate_series, geometry.build(data), 'A', 'C', series)


def cache_limits():
    data = dict(note='铜层')
    key = si._geometry_key(data)
    with patch.object(si, '_MAX_KEY_BYTES', len(key)):
        assert si._geometry_key(dict(data, signal_integrity=dict(layer=1))) == key
        assert si._geometry_key(dict(note='铜层A')) is None
    with patch.object(si, '_MAX_KEY_BYTES', len(key)-1):
        assert si._geometry_key(data) is None
    board = geometry.build(payload())
    with patch('pcbthermal.memory.desktop_budget_bytes', return_value=1024):
        assert not si._fits_cache(key, board)


def sample(path, net, refnet, ref, signal, ground, top_signal_mm):
    data = archive(path.read_bytes())
    cfg = dict(action='board_pick', layer=0, point_mm=top_signal_mm)
    start = perf_counter()
    first = si.run(dict(data, signal_integrity=cfg))
    built = perf_counter()
    assert not first['geometry_reused'] and (first['net'], first['pin']) == (net, signal), first
    assert si._recent is not None, '板图超出本机缓存预算'
    board = si._recent[1]
    pin, = (pin for pin in board['pins'][refnet] if pin['id'] == ground)
    cfg.update(layer=pin['layer'], point_mm=[pin['x'], pin['y']])
    second = si.run(dict(data, signal_integrity=cfg))
    reused = perf_counter()
    assert second['geometry_reused'] and (second['net'], second['pin']) == (refnet, ground), second
    component = dict(kind='C', ref=ref, pad=signal, ground_pad=ground, value_pF=47.)
    assert validate_shunt(board, net, refnet, component) == 47.
    other_ground = 'GND' if refnet == 'AGND' else 'PGND'
    rejected(validate_shunt, board, net, other_ground, component)
    print(path.name, signal, net, ground, refnet, f'first {built-start:.3f}s, cached {reused-built:.3f}s')
    return board


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--pcb2', type=Path, help='optional second Gerber archive with C39')
    args = parser.parse_args()
    point_queries()
    slot_queries()
    shunt_bindings()
    series_bindings()
    cache_limits()
    bldc = Path(__file__).resolve().parents[1] / 'fixtures/gerber/Gerber_无刷驱动_2026-12-25.zip'
    board = sample(bldc, 'H_A', 'GND', 'C6', 'C6_2', 'C6_1', [56.2, 80.2])
    r3 = dict(kind='R', ref='R3', pad='R3_1', other_pad='R3_2', other_net='$1N3189', value_ohm=47.)
    assert validate_series(board, 'H_A', 'GND', r3) == 47.
    if args.pcb2:
        sample(args.pcb2, 'ADC2_IN13', 'AGND', 'C39', 'C39_1', 'C39_2', [21.3, 32.0])
    print('PASS exact copper, drilled contacts, ambiguous picks, two-pad shunts and series resistors')
