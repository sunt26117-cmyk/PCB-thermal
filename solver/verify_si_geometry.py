"""Run python -B solver/verify_si_geometry.py. No thermal or board matrix solves."""
import json
from pathlib import Path
import time

import numpy as np
from shapely import Point, box

from signal_integrity.geometry_risk import Overlay, close_edges

from intake import archive
from signal_integrity import geometry as geo


HEADER = '%FSLAX24Y24*%%MOMM*%%ADD10R,2X2*%D10*'
EDGE = ('%FSLAX24Y24*%%MOMM*%%ADD10C,0.1*%D10*X100000Y200000D02*'
        'X200000Y200000D01*X200000Y300000D01*X100000Y300000D01*X100000Y200000D01*M02*')
TOP = 'X120000Y220000D03*X150000Y220000D03*'
HOLE = 'M48\nMETRIC,LZ,0000.00000\nT01C0.50000\n%\nG05\nG90\nT01\nX12.00000Y22.00000\nM30\n'


def payload():
    return dict(files=[dict(name='a.GTL',text=HEADER+TOP+'M02*'),
                       dict(name='a.GBL',text=HEADER+'X120000Y220000D03*X150000Y220000D03*M02*')],
                edge=dict(text=EDGE), drill=dict(name='holes.drl',text=HOLE,plated=True),
                parts={'J':dict(pins=[['1',12,22,'A'],['1',12,22,'A'],['2',15,22,'B']]),
                       'K':dict(bottom=True,pins=[['1',12,22,'A'],['2',15,22,'C']])})


def rejected(func, *args):
    try:
        func(*args)
    except ValueError:
        return
    raise AssertionError('invalid input accepted')


def synthetic():
    d = payload()
    b = geo.build(d)
    assert b['origin_mm'] == [10,20] and b['width_mm'] == b['height_mm'] == 10
    assert sorted(b['nets']) == ['A','B','C']
    assert b['vias']['A'] == [(2,2,.5)] and b['via_layers']['A'] == [[0,1]]
    assert len(b['pins']['A']) == 2 and b['pins']['C'][0]['layer'] == 1
    assert not b['nets']['A'][0].covers(Point(2,2))
    assert b['nets']['A'][1].covers(Point(2.7,2))
    r = geo.inspect(b,dict(highlight_nets=['A']))
    assert len(r['highlights']) == 2 and len(r['highlights'][0]['rings']) == 2
    p = geo.pair(b,dict(aggressor='A',victim='B'))
    assert p['closest']['gap_mm'] == 1 and p['closest']['layer'] == 0
    p = geo.pair(b,dict(aggressor='B',victim='C'))
    assert p['closest'] is None and p['adjacent'][0]['overlap_mm2'] == 4
    json.dumps([r,p],allow_nan=False)
    for invalid in ['A','missing',None]:
        rejected(geo.pair,b,dict(aggressor='A',victim=invalid))
    # Two source pads, an unlabelled strip between them and a non-zero board datum.
    test = payload()
    test['files'][0]['text'] = HEADER+TOP+'%ADD11R,0.4X4*%D11*X135000Y220000D03*M02*'
    gap = geo.pair(geo.build(test),dict(aggressor='A',victim='B'))['closest']
    assert not gap['between'] and abs(gap['unnamed_mm']-.4) < 1e-8
    test['parts']['J']['pins'].append(['9',13.5,22,'GUARD'])
    gap = geo.pair(geo.build(test),dict(aggressor='A',victim='B'))['closest']
    assert abs(gap['between']['GUARD']-.4) < 1e-8 and not gap['unnamed_mm']
    d['drill']['plated'] = False
    assert 'A' not in geo.build(d)['nets']
    d = payload()
    d['drill'] = None
    assert geo.build(d)['split'] == {'A':2}
    d['parts']['J']['pins'].append(['3',15.5,22,'OTHER'])
    conflict = geo.build(d)
    assert conflict['conflicts'] == [['B','OTHER']] and list(conflict['nets']) == ['C']
    d['parts'] = {}
    assert not geo.build(d)['nets']
    d['files'][0]['text'] = HEADER+'%TO.N,OUT*%%TO.P,R3,1*%X120000Y220000D03*%TD*%M02*'
    assert geo.build(d)['pins']['OUT'][0]['id'] == 'R3_1'
    d['files'][0]['text'] = '%TF.FileFunction,Copper,L2,Bot*%'+HEADER+TOP+'M02*'
    rejected(geo.build,d)
    d = payload()
    d['files'][0]['text'] = (HEADER+'X120000Y220000D03*X150000Y220000D03*'
                            '%LPC*%X150000Y220000D03*M02*')
    assert 'B' not in geo.build(d)['nets']
    d['parts']['J']['pins'][0][1] = float('nan')
    rejected(geo.build,d)
    # A displaced flying-probe record can still land on copper. Do not
    # silently trust it unless the same X2 net and pin verify the pad.
    d = payload()
    d['parts']['J']['pins'][-1][1] += .2
    result = geo.build(d)
    assert 'B' not in result['nets'] and any('D03' in w for w in result['warnings'])
    d['files'][0]['text'] = (HEADER+'X120000Y220000D03*%TO.N,B*%%TO.P,J,2*%'
                            'X150000Y220000D03*%TD*%M02*')
    result = geo.build(d)
    assert result['pins']['B'][0]['x'] == 5. and result['pins']['B'][0]['id'] == 'J_2'
    # Legacy projects can have no pin table. X2 anchors stay available.
    d['parts'] = {'J':dict(pins=None)}
    assert list(geo.build(d)['nets']) == ['B']
    print('synthetic SI geometry OK')


def risk_cases():
    board = geo.build(payload())
    cfg = dict(aggressor='A',victim='B')
    for distance in (0,-1,True,'1',float('inf'),float('nan'),50.001):
        rejected(geo.pair, board, dict(cfg,distance_mm=distance))
    for ref in ('A','B','unknown',42):
        rejected(geo.pair, board, dict(cfg,reference=ref))
    # Two 2x2 pads separated by a 1 mm gap. At 1.5 mm, each pad's facing
    # edge contributes 2 mm and two perpendicular sides contribute .5 mm each.
    for distance,expected in ((.9,0.),(1,2.),(1.5,3.),(50.,8.)):
        r = geo.pair(board,dict(cfg,distance_mm=distance))
        assert not r['coverage'] and r['reference'] is None
        assert len(r['nearby']) == 2
        for entry in r['nearby']:
            assert abs(entry['length_mm']-expected) < 1e-9, entry
            assert bool(entry['lines']) == bool(expected)
    # Ø.5 mm bore through A must not contribute even at 50 mm.
    p = geo.pair(board,dict(cfg,reference='C'))
    assert p['distance_mm'] == 1.5 and p['reference'] == 'C'
    assert p['coverage'] == [dict(victim_layer=0,reference_layer=1,victim_mm2=4.,
                                covered_mm2=4.,gap_mm2=0.,fraction=1.,gap_rings=[])]
    d = payload()
    d['files'][1]['text'] = HEADER+'X120000Y220000D03*X160000Y220000D03*M02*'
    d['parts']['K']['pins'][1][1] = 16
    partial = geo.build(d)
    row = geo.pair(partial,dict(cfg,reference='C'))['coverage'][0]
    assert row['fraction'] == .5 and row['gap_mm2'] == 2. and row['covered_mm2'] == 2.
    assert len(row['gap_rings']) == 1
    cross = geo.pair(partial,dict(aggressor='B',victim='C',reference='A'))
    assert cross['adjacent'][0]['overlap_mm2'] == 2. and cross['adjacent'][0]['rings']
    assert cross['nearby'] == [] and cross['coverage'][0]['fraction'] == 0
    # Distinct circular caps, one repeated segment, exact closed form.
    edge = np.array([[[0.,0.],[10.,0.]]])
    target = np.array([[[x,.5],[x,2.]] for x in (2.,2.,8.)])
    close = close_edges(edge,target,1.)
    assert len(close.geoms) == 2 and abs(close.length - 2*3**.5) < 1e-12
    # A complete polygon with its hole exceeds the budget. No partial fill.
    display = Overlay()
    display.points = 6
    assert not display.rings(box(0,0,4,4).difference(box(1,1,2,2))) and display.omitted
    print('SI risk geometry OK')


def bldc():
    path = Path(__file__).resolve().parents[1]/'fixtures/gerber/Gerber_无刷驱动_2026-12-25.zip'
    d = archive(path.read_bytes())
    start = time.perf_counter()
    b = geo.build(d)
    r = geo.inspect(b,{})
    assert len(r['nets']) == 78 and not r['conflicts'] and not r['split']
    assert sum(len(n['pins']) for n in r['nets']) == 333
    assert len(b['vias']['GND']) == 76 and len(r['highlights']) > 0
    assert {'R1_1','P4_2','U7_4','H4_7'} <= {p['id'] for p in b['pins']['GND']}
    assert 'H4_9' in {p['id'] for p in b['pins']['PGND']}
    pair = geo.pair(b,dict(aggressor='U',victim='U_AD'))
    assert abs(pair['closest']['gap_mm']-24.991314) < 1e-5 and pair['closest']['layer'] == 3
    assert abs(pair['same_layer'][0]['gap_mm']-36.682434) < 1e-5
    assert max(row['overlap_mm2'] for row in pair['adjacent']) == 0
    risk = geo.pair(b,dict(aggressor='W',victim='H_C',reference='GND'))
    gap = risk['closest']
    assert len(risk['coverage']) == 6
    row = risk['coverage'][0]
    assert row['victim_layer'] == 0 and row['reference_layer'] == 1
    assert abs(row['fraction']-.862659) < 1e-6 and len(row['gap_rings']) > 0
    for cover in risk['coverage']:
        assert abs(cover['covered_mm2'] + cover['gap_mm2'] - cover['victim_mm2']) < 1e-7
    for edge, expected in zip(risk['nearby'][:2],(9.00945316,4.35983156)):
        assert abs(edge['length_mm']-expected) < 1e-6 and edge['lines']
    json.dumps(risk,allow_nan=False)
    assert gap['layer'] == 0 and abs(gap['gap_mm']-1.1059) < 1e-6
    assert abs(gap['between']['GND']-.59408646) < 1e-6 and gap['unnamed_mm'] == 0
    print('BLDC SI geometry OK',round(time.perf_counter()-start,3),'s',len(json.dumps(r,allow_nan=False)),'chars')


if __name__ == '__main__':
    synthetic()
    risk_cases()
    bldc()
