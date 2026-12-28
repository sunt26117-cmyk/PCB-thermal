"""Analytic and geometry regressions for the local transverse field model."""
import os
for key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[key] = '1'

import json
from unittest.mock import patch

import numpy as np
import shapely as s

import signal_integrity as si
from signal_integrity import sliced_field as field
from verify_si_geometry import rejected
from verify_si_geometry_extract import CFG, coupon, evaluate


def plates():
    # Parallel plates with insulated sides and two dielectric layers in series.
    x = np.array([0., .04, .4, 1.7, 3.])
    z = np.array([0., .02, .08, .2, .5])
    labels = np.full((5, 5), -1, dtype=np.int32)
    labels[0], labels[-1] = 0, 1
    eps = np.ones((4, 4))
    eps[:3] = 4.
    C, errors = field._maxwell(x, z, labels, eps, 2)
    exact = field._EPS0*3./(.2/4.+.3)
    np.testing.assert_allclose(C, exact*np.array([[1., -1.], [-1., 1.]]), rtol=1e-12)
    assert max(errors) < 1e-12

    # Two different cross sections share one floating guard. Its total
    # charge vanishes only after integration. Use an independent inverse.
    def section(a, b):
        g = np.array([[0., 2., a, 1.], [2., 0., b, 3.],
                      [a, b, 0., .5], [1., 3., .5, 0.]])
        return np.diag(g.sum(axis=1))-g
    p, q = section(.2, 5.), section(3., .1)
    C = p+q
    names = ['A', 'B', 'guard', 'GND']
    ports = ('A', 'B', 'GND')
    loads = {}
    cm = field._reduce(C, names, ports, loads=loads)
    floating = np.linalg.inv(np.linalg.inv(C[:3, :3])[:2, :2])
    np.testing.assert_allclose([cm['grounded'], loads['grounded']], [-C[0, 1], C[1, 1]])
    np.testing.assert_allclose([cm['floating'], loads['floating']],
                               [-floating[0, 1], floating[1, 1]], rtol=1e-13)
    assert abs(sum(field._reduce(t, names, ports)['floating'] for t in (p, q))-cm['floating']) > .1
    print('PASS dielectric series, electric flux, integrated floating charge, Cm and Cvv')


def coverage():
    left, right = np.array([[0., 0.], [6., 0.]]), np.array([[0., 1.], [6., 1.]])
    domain = s.box(-1., -1., 7., 2.)
    empty = s.STRtree([]), []
    lines = [s.LineString([(x, 0.), (x, 1.)]) for x in (np.arange(32)+.5)*6/32]
    # Two branches belong to the same polygon but connect outside the strip.
    narrow = s.union_all([s.box(.05, -.3, .2, .9), s.box(2.94, -.3, 3.06, .9),
                          s.box(.05, -.3, 3.06, -.1)])
    board = dict(_indexes=[(s.STRtree([narrow]), ['GND'])])
    hole = s.Point(3., .5).buffer(.06)
    for vias in ((s.STRtree([hole]), ['GND']), (s.STRtree([hole]), [''])):
        rejected(field._coverage, dict(_indexes=[]), domain, vias, left, right, lines)
    rejected(field._coverage, board, domain, empty, left, right, lines)
    rejected(field._coverage, dict(_indexes=[]), domain.difference(hole), empty, left, right, lines)
    lines.append(s.LineString([(3., 0.), (3., 1.)]))
    assert field._coverage(board, domain, vias, left, right, lines) == dict(copper_pieces=2, bores=1)
    print('PASS 32-cut blind spot, split branches, plated and unplated holes, board cutout')


def public():
    d = coupon()
    cfg = dict(CFG, action='field', section_index=0, er=4.2, slew_V_ns=1.5,
               edge_mm=evaluate(d)['segments'][0]['a_edge_mm'])
    def run(data, **changes):
        return si.run(dict(data, signal_integrity=dict(cfg, **changes)))
    result = run(d)
    assert result['status'] == 'sensitivity' and result['slew_V_ns'] == 1.5
    json.dumps(result, allow_nan=False)
    runs = result['runs']
    assert [r['cuts'] for r in runs] == [16, 32, 32, 24, 32, 32, 32]
    assert result['cases']['grounded'] == result['cases']['floating']
    final = runs[-1]
    assert final['coverage'] == dict(copper_pieces=3, bores=0)
    for name, row in result['cases'].items():
        assert row['injection_mA'] == row['cm_pF']*1.5
        assert row['victim_pF'] > row['cm_pF'] > 0
        for axis, previous in zip(('slices', 'mesh', 'window'), runs[-4:-1]):
            for key in ('cm_pF', 'victim_pF'):
                expect = abs(previous[key][name]-row[key])/row[key]
                assert result['change'][axis][key+'_'+name] == expect
    assert 0. < result['worst_change'] <= .05
    for key, bad in (('edge_mm', []), ('section_index', True), ('er', False),
                     ('slew_V_ns', float('inf')), ('slew_V_ns', -1.)):
        rejected(lambda: run(d, **{key: bad}))
    unseen = coupon(top='D13*X150000Y242375D03*')
    top = unseen['files'][0]
    top['text'] = top['text'].replace('%ADD10C,0.2*%', '%ADD10C,0.2*%%ADD13C,0.12*%')
    assert evaluate(unseen)['segments'][0]['unnamed_fraction'] > 0
    for payload in (unseen, dict(d, gaps=[])):
        blocked = run(payload)
        assert blocked['status'] == 'review' and not {'runs','cases'}.intersection(blocked)
    with patch.object(field, '_study', return_value=(runs, {'mesh': {'victim_pF_grounded': .051}})):
        blocked = run(d)
        assert blocked['status'] == 'review' and not {'runs','cases'}.intersection(blocked)
    print('PASS API, seven sweeps, last two levels, invalid selections, hidden copper and failed gates')


if __name__ == '__main__':
    plates()
    coverage()
    public()
