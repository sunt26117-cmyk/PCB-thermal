"""Offline SI regressions on small Gerber/Excellon coupons, no board files."""
from copy import deepcopy
import json
import math

import numpy as np
import shapely as s

import signal_integrity as si
from signal_integrity import board_caps, geometry, ground, loop_inductance, sliced_field
from signal_integrity.geometry_artwork import artwork
from si_geometry_extract import _cut_groups
from verify_excellon import mill
from verify_si_geometry import payload
from verify_si_ground import checks, reject
from verify_si_loop import reverse, validate
from verify_slot_electrical import fixture
from verify_submodel import _gerber_rect, _wrap_gerber


def opening():
    d = fixture()
    d['parts'] = {'J': dict(pins=[['1', 5., 4., 'GND']]),
                  'K': dict(pins=[['2', 5., 4., 'GND']], bottom=True)}
    cfg = dict(action='ground', net='GND', source='J_1', sink='K_2',
               positive='J_1', negative='K_2', mesh_mm=.5)
    return d, cfg


def axial():
    d, cfg = opening()
    row, = si.run(dict(d, signal_integrity=dict(action='inspect')))['nets']
    assert row['slot_count'] == 1 and not row['via_count']
    assert row['slots'][0]['center_mm'] == [5., 4.] and row['slots'][0]['layers'] == [0, 1]
    area = .025*(2*2 + math.pi*(.8-.025))
    expected = 1.724e-5*1.565/area*1000  # mΩ
    r = si.run(dict(d, signal_integrity=cfg))
    checks(r)
    assert r['geometry_reused'] and r['via_count'] == 0
    wall, = r['plated_slots']
    np.testing.assert_allclose(wall['section_mm2'], area, rtol=1e-12)
    np.testing.assert_allclose(wall['axial_A'], [1.], atol=1e-9)
    np.testing.assert_allclose([r['drive_mOhm'], r['transfer_mOhm']], expected, rtol=1e-9)
    assert wall['tangential_W'] == 0.
    returns = dict(action='returns', net='GND', mesh_mm=.5,
                   drives=[dict(id='f', source='J_1', sink='K_2', current_A=3.),
                           dict(id='r', source='K_2', sink='J_1', current_A=1.)],
                   probes=[dict(id='p', positive='J_1', negative='K_2')])
    r = si.run(dict(d, signal_integrity=returns))
    np.testing.assert_allclose(r['transfer_mOhm'], [[expected, -expected]], rtol=1e-9)
    np.testing.assert_allclose(r['offset_mV'], [2*expected], rtol=1e-9)
    json.dumps(r, allow_nan=False)
    # Passive slot probes do not short out the tangential wall current.
    board = geometry.build(d)
    ends = dict(cfg, source=dict(layer=0, x=1., y=4.), sink=dict(layer=1, x=9., y=4.))
    r = ground.solve_ground(d, board, ends)
    foil = ground.solve_ground(d, board, dict(ends, positive=dict(layer=0, x=2., y=3.)))
    assert r['plated_slots'][0]['tangential_W'] > 0 and r['drive_mOhm'] > expected
    assert r['nodes'] == foil['nodes'] and r['drive_mOhm'] == foil['drive_mOhm']
    np.testing.assert_allclose(r['transfer_mOhm'], expected, rtol=1e-8)
    # A declared antipad skips the sheet, while retaining every wall level.
    d['files'].insert(1, dict(name='inner.gbr', text=_wrap_gerber([
        _gerber_rect(0, 0, 10, 8), '%LPC*%', _gerber_rect(3.59, 3.59, 6.41, 4.41)])))
    d['cu'] = [35., 18., 35.]
    d['gaps'] = [.4, 1.112]
    board = geometry.build(d)
    r = ground.solve_ground(d, board, cfg)
    wall, = r['plated_slots']
    assert wall['layers'] == [0, 2]
    np.testing.assert_allclose(wall['axial_A'], [1., 1.], atol=1e-9)
    np.testing.assert_allclose(r['drive_mOhm'], expected, rtol=1e-9)
    reject(lambda: ground.solve_ground(d, board, dict(cfg, positive=dict(x=5., y=4., layer=1))), '未连接')
    d['drill']['text'] = '; #@! TF.FileFunction,Plated,1,2,PTH\n'+d['drill']['text']
    reject(lambda: geometry.build(d), '盲埋孔')
    print('PASS straight slot, signed return matrix, passive probes, antipad and blind-hole rejection')


def cuts():
    d, cfg = opening()
    # A repeated profile must carve the same opening just once.
    d['edge']['text'] = d['edge']['text'].replace('M02*', '''G75*
G01X40000Y36000D02*
X60000Y36000D01*
G03X60000Y44000I0J4000D01*
G01X40000Y44000D01*
G03X40000Y36000I0J-4000D01*
M02*''')
    board = geometry.build(d)
    assert len(board['slots']['GND']) == 1
    assert not board['_domain'].interiors
    d['drill']['text'] = d['drill']['text'].replace('X6000', 'X6010')
    reject(lambda: geometry.build(d), '相交')
    d, cfg = opening()
    d['drill']['extra'] = [fixture(False)['drill']]
    reject(lambda: geometry.build(d), 'NPTH')
    d, cfg = opening()
    d['drill']['text'] = mill('G00X100Y4000\nM15\nG01X6000', 'Plated', '.800')
    reject(lambda: geometry.build(d), '开边槽')
    d['drill']['text'] = mill('G00X4000Y4000\nM15\nG01X6000', 'Plated', '.200')
    d['plate'] = 100
    reject(lambda: geometry_run(d, cfg), '镀铜厚度')
    d, cfg = opening()
    d['drill']['text'] = mill('G00X7000Y4000\nM15\nG03X3000A2000', 'Plated', '.800')
    hole, = artwork(d, [])[2]
    center = s.LineString(hole.centreline).interpolate(.5, normalized=True).coords[0]
    for part in d['parts'].values():
        part['pins'][0][1:3] = list(center)
    r = geometry_run(d, cfg)
    checks(r)
    assert r['plated_slots'][0]['section_mm2'] > .35
    print('PASS plated arc, duplicate profile, overlap, plating thickness and edge rejection')


def geometry_run(d, cfg):
    return ground.solve_ground(d, geometry.build(d), cfg)


def mixed():
    """Both kinds of plated hole, with a nonzero artwork origin."""
    d = dict(payload(), cu=[35., 35.], plate=20., thick=1.6)
    d['parts']['K']['pins'][1][3] = 'B'
    d['drill']['extra'] = [dict(name='slot.ncd',
        text=mill('G00X14500Y22000\nM15\nG01X15500', 'Plated', '.400'))]
    board = geometry.build(d)
    assert board['origin_mm'] == [10., 20.]
    assert board['vias']['A'] == [(2., 2., .5)] and not board['slots']['A']
    assert not board['vias']['B'] and board['slots']['B'][0].center == (5., 2.)
    for pin, net, perimeter in [(1, 'A', math.pi*.48), (2, 'B', 2.+math.pi*.38)]:
        a, b = 'J_'+str(pin), 'K_'+str(pin)
        cfg = dict(net=net, source=a, sink=b, positive=a, negative=b)
        r = ground.solve_ground(d, board, cfg)
        np.testing.assert_allclose(r['drive_mOhm'], 1.724e-2*1.565/(.02*perimeter), rtol=1.e-9)
    print('PASS round via and slot with shifted artwork origin')


def side_contacts():
    d = fixture()
    d['cu'] = [35.]
    d['files'] = d['files'][:1]
    d['parts'] = {'X': dict(pins=[['1', 1., 4., 'G'], ['2', 9., 4., 'G']])}

    def copper(left):
        d['files'][0]['text'] = _wrap_gerber([_gerber_rect(0., 0., left, 8.),
            _gerber_rect(5.1, 0., 10., 8.), 'X10000Y40000D03*X90000Y40000D03*'])

    copper(4.9)
    cfg = dict(net='G', source='X_1', sink='X_2', positive='X_1', negative='X_2', mesh_mm=.5)
    r = geometry_run(d, cfg)
    wall, = r['plated_slots']
    assert wall['tangential_W'] > 0 and wall['axial_A'] == [] and wall['axial_W'] == 0.
    reject(lambda: geometry_run(d, dict(cfg, positive=dict(x=5., y=4., layer=0))), '整圈')
    plain = dict(d, drill=fixture(False)['drill'])
    for other in (plain, dict(d, drill=None)):
        assert geometry.build(other)['split'] == {'G': 2}
        reject(lambda: geometry_run(other, cfg), '单一铜网')
    clash = deepcopy(d)
    clash['parts']['X']['pins'][1][3] = 'H'
    assert geometry.build(clash)['conflicts'] == [['G', 'H']]
    for x in (3.6, 3.5999):  # one point at the cap, then a 0.1 µm clearance
        copper(x)
        assert geometry.build(d)['split'] == {'G': 2}
    print('PASS one-layer finite circumferential path, NPTH, tangent, gap and net conflicts')


def rails():
    """Three opposite-side copper paths joined only by partial slot contacts."""
    d = fixture()
    rows = dict(A=1.5, B=4., R=6.5)
    moves = '\nM16\n'.join(f'G00X4000Y{int(1000*y)}\nM15\nG01X6000' for y in rows.values())
    d['drill']['text'] = mill(moves, 'Plated', '.800')
    d['parts'] = {}
    for k, (x, left, right) in enumerate(((1., .5, 5.25), (9., 4.75, 9.5))):
        items = [_gerber_rect(left, y-.65, right, y+.65) for y in rows.values()]
        items.append('%ADD18R,0.4X0.4*%D18*')
        for name, y in rows.items():
            items.append(f'X{int(10000*x)}Y{int(10000*y)}D03*')
            d['parts'][name+str(k)] = dict(bottom=bool(k), pins=[['1', x, y, name]])
        d['files'][k]['text'] = _wrap_gerber(items)

    def path(name):
        return dict(net=name, start=name+'0_1', end=name+'1_1', return_start='R1_1', return_end='R0_1')

    return d, dict(source=path('A'), victim=path('B'), reference='R', assume_closure=True, mesh_mm=.5)


def loops():
    d, cfg = rails()
    board = geometry.build(d)
    result = loop_inductance.estimate(d, board, cfg)
    m = validate(result)
    for name, sign in [('outgoing', 1.), ('return_path', -1.)]:
        path = result['source'][name]
        assert not path['barrels']
        wall, = path['plated_slots']
        assert wall['tangential_W'] > 0
        np.testing.assert_allclose(wall['axial_A'], [sign], atol=1e-8)
    changed = loop_inductance.estimate(d, board, dict(cfg, source=reverse(cfg['source'])))
    np.testing.assert_allclose(validate(changed), -m, rtol=1e-8)
    segment = dict(width_a_mm=1.3, a_edge_mm=[[1.5, 2.15], [2.5, 2.15]],
                   b_edge_mm=[[1.5, 2.65], [2.5, 2.65]], gap_mm=.5, axis=[1, 0])
    groups = _cut_groups(board, 'A', 0, segment)
    assert groups == [dict(pins=['A0_1'], holes=0), dict(pins=['A1_1'], holes=1)]
    print(f'PASS slot-only cross-layer paths, virtual cut, reciprocity and reversed loop, M = {m:.9f} nH')


def fields():
    d, _ = rails()
    b = geometry.build(d)
    tags = dict(A=1, B=2)
    *_, barrels, conflicts = board_caps._mesh(b, tags, .1, 1., 'R')
    assert not conflicts and set(barrels) == {-1, 0, 1, 2}
    reject(lambda: board_caps._mesh(b, tags, .5, 1., 'R'), '不足两个')
    y, x = board_caps._slot_pixels(b['slots']['B'][0].rim, .1, 0.)
    assert not np.any((abs(x-50) < 7) & (abs(y-40) < 2))  # bore stays open
    line = s.LineString([(5., .1), (5., 7.9)])
    discs = artwork(d, [])[3]
    index = s.STRtree(discs), b['_drill_owners']
    planes = np.array([[0., .035], [1.565, 1.6]])
    names, c, errors, _, cut = sliced_field._slice(line, b, index, planes, 2, 1., 4.)
    assert names == ['A', 'B', 'R'] and cut and max(errors) < 1.e-8
    np.testing.assert_allclose(c, c.T, rtol=1.e-9, atol=1.e-20)
    assert c[0, 1] < 0 and c[1, 2] < 0
    print('PASS whole-board wall raster, open bore, two-sided sections and charge conservation')


if __name__ == '__main__':
    axial()
    cuts()
    mixed()
    side_contacts()
    loops()
    fields()
