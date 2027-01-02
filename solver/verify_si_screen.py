"""Run python -B solver/verify_si_screen.py. No thermal, field or circuit solves."""
import json
import math
import os
from pathlib import Path
from unittest.mock import patch

for key in ('MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS'):
    os.environ[key] = '1'

import engine
from intake import archive
from signal_integrity import screen as batch
from verify_si_geometry import payload, rejected
from verify_si_geometry_extract import coupon


def run(d, **cfg):
    result = engine.run(dict(d, signal_integrity=dict(action='screen', **cfg)))['signal_integrity']
    assert result['action'] == 'screen' and result['scope'] == 'geometry_only'
    assert len(result['cells']) == len(cfg['aggressors'])*len(cfg['victims'])
    assert all(row['status'] == 'review' and row['blockers'] for row in result['cells'])
    assert engine.LAST_FIELD_BYTES is None
    json.dumps(result, allow_nan=False)
    return result


def candidates():
    from shapely.geometry import box, Polygon
    blank = Polygon()
    shapes = {'A': [box(0, 0, 5, 1), blank], 'far': [box(0, 6, 5, 7), blank],
              'near': [box(0, 1.3, 5, 2), blank], 'under': [blank, box(1, 0, 4, 1)],
              'no_pads': [blank, box(1, 0, 4, 1)]}
    pins = {name: [{}, {}] for name in shapes}
    pins['no_pads'] = []
    board = dict(nets=shapes, pins=pins, layers=['top', 'bottom'])
    cfg = dict(aggressor='A', victims=['far', 'near', 'under', 'no_pads'])
    stack = dict(cu=[35, 35], gaps=[.2], thick=.27)
    report = batch.candidates(stack, board, cfg)
    assert [row['net'] for row in report['rows']] == ['under', 'near', 'far']
    assert report['rows'][0]['face']['overlap_mm2'] == 3 and 'no_pads' in report['missing'][0]
    assert report['rows'][0]['nearest']['gap_mm'] == .2
    missing = batch.candidates({}, board, cfg)
    assert not missing['stack_known'] and missing['rows'][-1]['nearest'] is None
    assert not batch.candidates({}, board, dict(cfg, victims=['no_pads']))['rows']
    rejected(lambda: batch.candidates({}, board, dict(cfg, victims=['far']*25)))
    print('PASS bounded candidates, coplanar gap, projection, missing pads and unknown stack')


def synthetic():
    d = coupon()
    cfg = dict(aggressors=['A'], victims=['B'], reference='GND')
    forged = dict(grade='uniform', length_mm=999., width_a_mm=100.)
    cell, = run(d, **cfg, segments=[forged], er=4.2, stack_confirmed=True)['cells']
    row, = cell['segments']
    assert row['grade'] == 'uniform' and row['source_a']['kind'] == 'stroke'
    assert row['length_mm'] == 6. and row['width_a_mm'] == .2 and 'parasitics' not in row
    assert cell['coverage'][0]['point_mm'] is None
    d = coupon(bottom='%LPC*%D10*X150000Y245000D03*')
    result = run(d, **cfg)
    assert not result['geometry_reused']
    cell, = result['cells']
    assert cell['grade'] == 'geometry_only' and cell['coverage'][0]['point_mm']
    assert cell['coverage'][0]['gap_mm2'] > 0.
    cell, = run(d, aggressors=['A'], victims=['B'], reference='')['cells']
    assert not cell['coverage'] and cell['grade'] == 'geometry_only'
    cell, = run(payload(), aggressors=['B'], victims=['C'])['cells']
    assert cell['closest'] is None and cell['closest_foil'] is None
    assert cell['adjacent'][0]['overlap_mm2'] == 4. and cell['adjacent'][0]['point_mm'] == [5., 2.]
    for change in (dict(aggressors='A'), dict(victims=['B', 'B']), dict(victims=[]),
                   dict(victims=['A']), dict(aggressors=['A']*7), dict(victims=['missing']),
                   dict(reference='B'), dict(reference=[]), dict(distance_mm=True),
                   dict(distance_mm=math.nan), dict(endpoints='B'), dict(endpoints=[None]),
                   dict(endpoints=[dict(net='A')]), dict(endpoints=[dict(net='B', pin='x')])):
        rejected(lambda:run(d, **dict(cfg, **change)))
    print('PASS: original geometry only, stack and reference changes, cross-layer overlap, invalid requests')


def isolated_failure():
    d = payload()
    cfg = dict(aggressors=['A'], victims=['B', 'C'])
    original = batch._faces

    def fail_first(board, a, b, *args):
        if b == 'B':
            raise ValueError('limited faces')
        return original(board, a, b, *args)

    with patch.object(batch, '_faces', fail_first):
        failed, kept = run(d, **cfg)['cells']
        assert 'limited faces' in str(failed['missing']) and failed['candidate_count'] is None
        assert failed['closest']['gap_mm'] == 1. and not kept['missing']
        assert kept['closest']['gap_mm'] == 1.
    with patch.object(batch, '_MAX_LAYER_TEXT', 2):
        for cell in run(d, **cfg)['cells']:
            assert cell['closest']['gap_mm'] == 1. and cell['missing']
            assert cell['candidate_count'] is None
    with patch.object(batch, '_MAX_PAIR_POINTS', 1):
        for cell in run(d, **cfg)['cells']:
            assert cell['closest'] is None and cell['missing']
    print('PASS: per-cell budget and geometry failure isolation')


def bldc():
    path = Path(__file__).resolve().parents[1]/'fixtures/gerber/Gerber_无刷驱动_2026-12-25.zip'
    d = archive(path.read_bytes())
    d.update(cu=[70, 35, 35, 70], gaps=[.1968, .9964, .1968], plate=20, thick=1.6)
    info = engine.run(dict(d, signal_integrity=dict(action='inspect', highlight_nets=[])))['signal_integrity']
    chosen = {role:[row['net'] for row in group] for role,group in info['suggestions'].items()}
    sources, victims = chosen['aggressors'], chosen['victims']
    assert sources == ['U', 'V', 'W'] and chosen['reference'][0] == 'GND'
    assert victims == ['H_A', 'H_B', 'H_C', 'U_AD', 'V_AD', 'W_AD']
    cfg = dict(aggressors=sources, victims=victims, reference='GND', distance_mm=1.5)
    result = run(d, **cfg)
    assert result['geometry_reused'] and len(result['cells']) == 18
    cells = {(c['aggressor'], c['victim']):c for c in result['cells']}
    assert len(cells) == 18 and not any(row['missing'] for row in cells.values())
    assert not any(row['grade'] == 'uniform' for row in cells.values())
    assert sum(row['candidate_count'] for row in cells.values()) == 1
    w = cells['W', 'H_C']
    assert math.isclose(w['closest']['gap_mm'], 1.1059)
    assert math.isclose(w['coverage'][0]['fraction'], .862659, abs_tol=1.e-6)
    assert w['coverage'][0]['point_mm'] and w['closest']['source_a']['index'] == 4271
    seg, = w['segments']
    assert math.isclose(seg['length_mm'], 3.40839)
    assert seg['source_b']['kind'] == 'region' and seg['branch_groups_a'][0]['pins'] == ['C3_1','U1_12']
    side, = w['sides']
    assert side['ref'] == 'R5' and math.isclose(side['closest']['gap_mm'], 9.20951)
    u = cells['U', 'U_AD']
    assert abs(u['closest']['gap_mm']-24.991314) < 1.e-6
    assert abs(u['closest_foil']['gap_mm']-21.954966) < 1.e-6
    assert u['closest_foil']['a_layer'] == 3 and u['closest_foil']['b_layer'] == 0
    chains = {c['net']:c for c in result['chains']}
    links = {link['ref']:link for link in chains['H_C']['links']}
    assert links['R5']['to_net'] == '$1N3188' and links['C4']['to_net'] == 'GND'
    assert links['D6']['to_net'] == '+3.3V'
    assert any(p['id'] == 'P5_3' for p in links['R5']['pins'])
    assert any(e['ref'] == 'R6' and e['to_net'] == '+3.3V' for e in links['R5']['neighbors'])
    assert {'U7_7', 'P10_1'} <= {p['id'] for p in chains['U_AD']['pins']}
    assert all(c['direction'] is None for c in chains.values())
    print('PASS: BLDC 3 x 6, labelled cuts, nearest foil and R5/C4/D6/R6 connectivity')

    ports = [dict(net='H_C', pin=pin, reference_pin='H4_7') for pin in ('P3_1','C4_2')]
    small = dict(aggressors=['W'], victims=['H_C'], reference='GND', endpoints=ports)
    for bad in (dict(pin='P5_3'), dict(reference_pin='H4_9')):
        rejected(lambda:run(d, **dict(small, endpoints=[dict(ports[0], **bad)])))
    rejected(lambda:run(d, **dict(small, endpoints=ports*2)))
    # Mutating a response must not change a cached board or the next result.
    links['R5']['pins'][0]['x'] = -999.
    checked = run(d, **small)
    assert checked['geometry_reused'] and checked['chains'][0]['endpoints'] == ports
    assert all(p['x'] >= 0. for link in checked['chains'][0]['links'] for p in link['pins'])
    assert len(checked['cells']) == 1
    print('PASS: endpoint identity, reference pin mismatch, cache isolation')


if __name__ == '__main__':
    candidates()
    synthetic()
    isolated_failure()
    bldc()
