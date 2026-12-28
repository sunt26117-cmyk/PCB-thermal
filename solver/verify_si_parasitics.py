"""Single-thread numerical, gating and Gerber-to-segment regression checks."""
import json
import math
import os
from unittest.mock import patch

for key in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
    os.environ[key] = '1'

import numpy as np
import si_parasitics as field
from verify_si_geometry_extract import coupon, evaluate


def benchmark(width, gap, er, reference):
    # Independent thin PEC microstrip references, dimensions normalised by h.
    detail = field._converged(width, width, gap, 0., er)
    C = np.array(detail['c_pF_m'])*1.e-12
    L = np.array(detail['l_same_direction_nH_m'])*1.e-9
    modes = {}
    for name, sign in (('even', 1), ('odd', -1)):
        c, l = C[0, 0]+sign*C[0, 1], L[0, 0]+sign*L[0, 1]
        modes[name] = dict(z_ohm=math.sqrt(l/c), effective_er=float(l*c*field._C0**2))
    ze, zo = reference[:2]
    np.testing.assert_allclose([modes[k]['z_ohm'] for k in ('even', 'odd')], [ze, zo], rtol=.1)
    if len(reference) == 4:
        ee, eo = reference[2:]
        np.testing.assert_allclose([modes[k]['effective_er'] for k in ('even', 'odd')], [ee, eo], rtol=.1)
        cm = .5*(math.sqrt(eo)/zo - math.sqrt(ee)/ze)/field._C0
        mutual = .5*(ze*math.sqrt(ee)-zo*math.sqrt(eo))/field._C0
        np.testing.assert_allclose([-C[0, 1], L[0, 1]], [cm, mutual], rtol=.1)
    return dict(modes=modes, detail=detail)


def regression():
    d = coupon()
    seg = evaluate(d)['segments'][0]
    assert seg['grade'] == 'uniform'
    inputs = dict(er=4.2, stack_confirmed=True)
    solve = field.extract_segment
    out = solve(d, seg, **inputs)
    assert out['status'] == 'estimated' and out['m_nH'] is None and out['missing']
    assert out['confidence'] in ('medium', 'low')
    detail = out['detail']
    assert detail['height_mm'] == .2 and detail['copper_um'] == 35.
    C = np.array(detail['c_pF_m'])
    L = np.array(detail['l_same_direction_nH_m'])
    for matrix in (C, L):
        np.linalg.cholesky(matrix)
        np.testing.assert_allclose(matrix, matrix.T, rtol=1.e-11)
    assert 0. < L[0, 1] < math.sqrt(L[0, 0]*L[1, 1])
    assert C[0, 1] < 0. and (C.sum(axis=1) > 0.).all()
    np.testing.assert_allclose([out['cm_pF'], out['m_abs_nH']],
                               [-C[0, 1]*.006, L[0, 1]*.006])
    assert len(set(r['level'] for r in detail['runs'])) == 3
    assert len(set(r['radius_h'] for r in detail['runs'])) == 3
    assert all(r['nodes'] <= 24000 and r['reciprocity'] <= 1.e-6 for r in detail['runs'])
    for direction in (1, -1):
        reverse = dict(seg, width_a_mm=seg['width_b_mm'], width_b_mm=seg['width_a_mm'],
                       length_mm=2*seg['length_mm'], layer=1, reference_layer=0)
        test = solve(d, reverse, direction=direction, **inputs)
        np.testing.assert_allclose([test['cm_pF'], test['m_nH']],
                                   [2*out['cm_pF'], direction*2*out['m_abs_nH']], rtol=1.e-10)
    air = solve(d, seg, er=1., stack_confirmed=True)
    assert air['m_abs_nH'] == out['m_abs_nH'] and air['cm_pF'] < out['cm_pF']
    np.testing.assert_allclose(np.array(air['detail']['c_pF_m']) @ L*1.e-21 * field._C0**2,
                               np.eye(2), atol=1.e-10)
    wide = solve(d, dict(seg, gap_mm=.65), **inputs)
    assert 0. < wide['cm_pF'] < out['cm_pF'] and 0. < wide['m_abs_nH'] < out['m_abs_nH']

    def unavailable(result):
        assert result['status'] == 'unsupported' and result['missing']
        assert all(result[k] is None for k in ('cm_pF', 'm_nH', 'm_abs_nH'))
        json.dumps(result, allow_nan=False)

    for mod in (dict(gaps=[]), dict(cu=[0, 35]), dict(thick=.28), dict(gaps=[True])):
        unavailable(solve(dict(d, **mod), seg, **inputs))
    for mod in (dict(grade='geometry_only'), dict(reference_layer=0), dict(reference_margin_mm=.4),
                dict(restricted=True), dict(unnamed_fraction=.1), dict(reasons=['third conductor']),
                dict(reference_continuous=False), dict(between={'GND': .1}), dict(length_mm=.1),
                dict(gap_mm=0.), dict(width_b_mm=math.inf), dict(width_a_mm=True), dict(layer=-1)):
        unavailable(solve(d, dict(seg, **mod), **inputs))
    for mod in (dict(er=None), dict(er=math.nan), dict(er=True), dict(stack_confirmed=False),
                dict(direction=0), dict(direction=False)):
        unavailable(solve(d, seg, **dict(inputs, **mod)))
    with patch.object(field.memory, 'check_desktop_budget', return_value=(False, {})):
        unavailable(solve(d, seg, **inputs))
    with patch.object(field, '_MAX_NODES', 5):
        unavailable(solve(d, seg, **inputs))
    with patch.object(field, '_TOL', 0.):
        unavailable(solve(d, seg, **inputs))
    return out


if __name__ == '__main__':
    # Steer, Microwave and RF Design II §5.6 example 1. Ansys Optics,
    # "Coupled microstrip transmission line" (Collin fig. 3.31).
    results = dict(steer=benchmark(1., .5, 10., (59., 37., 7.28, 5.82)),
                   ansys=benchmark(2., .25, 9.7, (40., 22.)), coupon=regression())
    print(json.dumps(results, ensure_ascii=False, allow_nan=False, indent=2))
