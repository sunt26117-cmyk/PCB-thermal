"""P3 Gerber Cauer regression. --grid also compares the existing FVM implementation."""
from copy import deepcopy
import json
import sys
from unittest.mock import patch

import numpy as np
from numpy.testing import assert_allclose

import engine
from adaptive.independent_board import validate
from verify_pure_tree_native import project


def fixture():
    d = project('pulse')
    d.update(submodel={}, fields=True, heat=2, cool=0, steps=8, copperOnly=True,
             packages={'Q': [[1., .1], [2., .2]]})
    d['sources'][0][-1] = 1.
    return d


def check(d, pitch=1.2):
    r = engine.run(dict(d, independent_thermal=dict(pitch_mm=pitch)))
    json.dumps(r, allow_nan=False)
    p3 = r['independent_thermal']
    assert p3['active'] and not p3['fallback'] and not p3['solves'][0]['assembly_reused']
    assert all(s['matrix_reused'] for s in p3['solves'][2:])
    assert p3['package_nodes'] == sum(map(len, d['packages'].values()))
    assert p3['max_residual'] <= 1e-7 and p3['peak_energy_error_J'] <= 1e-7
    assert max(s['balance_W'] for s in p3['solves']) <= 1e-7
    assert r['has_cauer_tj']
    assert_allclose(p3['package_capacity_J_K'], sum(c for rc in d['packages'].values() for _, c in rc))
    assert_allclose(r['power_W'], [sum(s[-1] for s in d['sources'])])
    assert len(p3['layer_controls']) == r['layers'] == 4
    assert sum(p3['layer_controls']) + p3['package_nodes'] == r['nodes']
    if d['runMode'] == 'pulse':
        assert len(r['aux']) == len(r['t']) == len(r['z']) == d['steps']+1
        assert_allclose(r['aux'][0], 0)
        tj = np.max(r['aux'])
        board = max(p3['frame_peak_C'][1:])
    else:
        tj = np.max(r['aux_steady'])
        board = p3['frame_peak_C'][0]
    assert_allclose(r['peak_ref_C'], max(board,d['ambient']+tj), atol=.00051)
    return r


def regression():
    d = fixture()
    d['sources'] += [['bare',1,48,25,2,2,.2], ['passive',4,40,25,2,2,0.]]
    d['packages']['passive'] = [[2.,.08]]
    r = check(d)
    assert r['aux_names'] == ['Tj_Q','Tj_passive']
    assert r['aux'][-1][0][1] > 0.
    assert_allclose(r['ports'][0]['contact_area_mm2'], 4.)
    s = check(dict(d,runMode='steady'))
    assert_allclose(s['aux_steady'], r['aux_steady'])
    for factor in [0., 2., 1.]:
        trial = deepcopy(d)
        for row in trial['sources']:
            row[-1] *= factor
        actual = check(trial)
        for key in ['steady','z','aux','aux_steady']:
            assert_allclose(actual[key], factor*np.array(r[key]), rtol=1.e-7, atol=1.e-9)
    print('PASS multi-source, bottom passive device, zero, twice, cold repeat')
    for bad in [{'Q': []}, {'unknown': [[1,1]]}, {'Q': [[0,1]]}, {'Q': [[1,-1]]},
                {'Q': [[1,float('nan')]]}, {'Q': [[True,1]]}, {'Q': [[1,1]]*13},
                {'Q': {'foster':[[1,1]]}}]:
        try:
            validate(dict(d, packages=bad, independent_thermal=dict(pitch_mm=.6)))
        except ValueError:
            continue
        raise AssertionError(bad)
    for change in [dict(copperOnly=False), dict(packagePaths={'Q':{}}),
                   dict(sources=[['Q',2,40,25,2,2,1.]]), dict(sourcePads={'Q':[]})]:
        try:
            validate(dict(fixture(), independent_thermal=dict(pitch_mm=.6), **change))
        except ValueError:
            continue
        raise AssertionError(change)
    with patch('pcbthermal.fvm.pardiso_stats',side_effect=[{'fallbacks':0},{'fallbacks':1}]):
        try:
            check(dict(d,runMode='steady'))
        except ValueError as e:
            assert 'Pardiso' in str(e)
        else:
            raise AssertionError('hidden backend fallback accepted')
    print('PASS invalid RC, binding, unsupported topology, fallback')


def convergence():
    d = fixture()
    def temperatures(r):
        return np.array([r['aux_steady'][0][0],r['aux'][-1][0][0],*r['z'][-1][0]])
    fvm = temperatures(engine.run(d))
    print('FVM .5 mm, 8 steps, steady junction / final junction / probes K',fvm)
    series = []
    for pitch in (1.2,.6,.4,.3):
        x = temperatures(check(d,pitch))
        series.append(x)
        print('P3',pitch,x)
    assert np.all(abs(series[-1]-series[-2]) < abs(series[1]-series[0]))
    # Both discretizations approximate the same physical model. This bound
    # catches a major regression, it does not certify either as ground truth.
    assert_allclose(series[-1],fvm,rtol=.10)
    history = [check(dict(d,steps=n))['aux'][-1][0][0] for n in (4,8,16,32)]
    print('P3 1.2 mm, junction K for 4/8/16/32 steps',history)
    assert np.all(np.diff(abs(np.diff(history))) < 0)


if __name__=='__main__':
    regression()
    if '--grid' in sys.argv:
        convergence()
