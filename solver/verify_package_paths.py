"""Small, public-entry-point checks for a shared junction and independent D/S paths.
Run with python -B solver/verify_package_paths.py.
"""
from copy import deepcopy

import numpy as np
from numpy.testing import assert_allclose

import engine
import submodel
from verify_source_pads import active
from verify_submodel import _base_payload


def device(manual=False):
    d = _base_payload(width=24, height=16, cu=[35, 35], cell=1., heat=.24, cool=.12, steps=6)
    pads = [dict(path='D', dx=-2, dy=-1, w=2, h=2),
            dict(path='S', dx=2, dy=0, w=1, h=2),
            dict(path='D', dx=-2, dy=1, w=1, h=1)]
    if manual:
        for pad, weight in zip(pads, (1., 17., 3.)):
            pad['weight'] = weight
    d.update(fields=False, sources=[['Q1', 1, 14, 9, 6, 4, .25]],
             probes=[['D1', 1, 12, 8, 2, 2], ['S1', 1, 16, 9, 1, 2], ['D2', 1, 12, 10, 1, 1]],
             sourcePads={'Q1': pads},
             packagePaths={'Q1': dict(junction_J_K=.012,
                                      paths={'D': dict(r_K_W=1.25), 'S': dict(r_K_W=3.)})})
    return d


def equivalent(d, d1):
    # With no internal stages the independent end conductances can be
    # represented by a single ordinary Cauer contact with known weights.
    other = deepcopy(d)
    pkg = other.pop('packagePaths')['Q1']
    paths = pkg['paths']
    r_eq = 1./sum(1./row['r_K_W'] for row in paths.values())
    other['packages'] = {'Q1': [[r_eq, pkg['junction_J_K']]]}
    for pad, share in zip(other['sourcePads']['Q1'], (d1, 1., 1.-d1)):
        pad['weight'] = share/paths[pad.pop('path')]['r_K_W']
    return other


def temperatures(result, d1, steady=False):
    assert result['aux_names'].count('Tj_Q1') == 1
    idx = result['aux_names'].index('Tj_Q1')
    if steady:
        tj, board = result['aux_steady'][0][idx], np.asarray(result['steady'][0])
    else:
        tj = np.asarray(result['aux'])[:, 0, idx]
        board = np.asarray(result['z'])[:, 0, :]
    td = d1*board[..., 0] + (1.-d1)*board[..., 2]
    return np.asarray(tj), np.stack((td, board[..., 1]), axis=-1)

def path_rows(result):
    port, = [p for p in result['ports'] if p['role'] == 'source' and p['name'] == 'Q1']
    assert port['pad_mode'] == 'paths'
    rows = {p['path']: p for p in port['pad_paths']}
    assert len(port['pad_paths']) == 2 and set(rows) == {'D', 'S'}
    return rows['D'], rows['S']


def check_report(result, terminals, pads, flux, atol=1e-8):
    rows = path_rows(result)
    assert_allclose([r['end_pad_C'] for r in rows], pads[-1]+25., atol=atol, rtol=0)
    assert_allclose([r['end_node_C'] for r in rows], terminals[-1]+25., atol=atol, rtol=0)
    assert_allclose([r['end_W'] for r in rows], flux[-1], atol=atol, rtol=0)
    times = np.asarray(result['t'])
    for j, row in enumerate(rows):
        for key, extreme in (('min', min), ('max', max)):
            actual = row[key+'_W']
            assert_allclose(actual, extreme(flux[:, j]), atol=atol, rtol=0)
            if len(flux) > 1:
                i = np.argmin(abs(times-row[key+'_s']))
                assert_allclose(times[i], row[key+'_s'], atol=1e-10, rtol=0)
                assert_allclose(actual, flux[i, j], atol=atol, rtol=0)


def direct():
    for manual, d1 in ((False, .8), (True, .25)):
        d = device(manual)
        result = engine.run(d)
        ref = engine.run(equivalent(d, d1))
        for key in ('steady', 'z', 'power_W', 't'):
            assert_allclose(result[key], ref[key], atol=2e-9, rtol=0, err_msg=key)
        tj, pads = temperatures(result, d1)
        assert_allclose(tj, temperatures(ref, d1)[0], atol=2e-9, rtol=0)
        assert_allclose(result['power_W'], [.25], atol=1e-12, rtol=0)
        assert abs(result['balance']) < 1e-9 and result['transient_balance_W'] < 1e-9
        ends = np.column_stack((tj, tj))
        flux = (ends-pads)/[1.25, 3.]
        check_report(result, ends, pads, flux)
        time = np.asarray(result['t'])
        ordinary = (time[:-1] > 0) & (abs(time[:-1]-d['heat']) > 1e-10)
        power = .25*(time[:-1] < d['heat'])
        balance = .012*np.diff(tj)/np.diff(time) + .5*(flux[:-1]+flux[1:]).sum(axis=1)
        assert_allclose(balance[ordinary], power[ordinary], atol=1e-9, rtol=0)
    print('Direct D/S, within-path area and manual weights, single injection and Cj passed')


def backflow():
    # An idle Q1 lies next to a hot component on its D side. At steady state
    # the only heat reaching the S pad through Q1 must come from the D pad.
    d = device()
    d['sources'][0][-1] = 0.
    d['sources'].append(['Warm', 1, 9.5, 8, 1, 2, .35])
    d['runMode'] = 'steady'
    result = engine.run(d)
    tj, pads = temperatures(result, .8, steady=True)
    flux = (tj-pads)/[1.25, 3.]
    assert pads[0] > tj > pads[1] and flux[0] < -.01 < 0 < flux[1]
    assert_allclose(flux.sum(), 0., atol=1e-10)
    assert_allclose(result['power_W'], [.35], rtol=0, atol=1e-12)
    check_report(result, np.array([[tj, tj]]), pads[None], flux[None])
    print('Passive D-to-S transfer, signed W', flux)


def staged():
    d = device()
    paths = d['packagePaths']['Q1']['paths']
    paths['D']['stages'] = [[2., .025]]
    paths['S']['stages'] = [[6., .075]]
    return d


def reconstruct(result, heat, input_W=.25):
    """Recover the two unreported internal temperature histories from Tj and pad probes.

    At each phase change the first sample follows two implicit half steps.
    The intermediate sample is not exported. On all subsequent full CN
    intervals, each stage temperature is affine in its first measured-time
    value. Two junction balances determine the two initial values. The
    remaining intervals check both branches without using reported flux.
    """
    tj, pads = temperatures(result, .8)
    times = np.asarray(result['t'])
    switch = int(np.argmin(abs(times-heat)))
    assert abs(times[switch]-heat) < 1e-10
    terminals = np.zeros_like(pads)
    cj = .012
    g_j, g_pad = 1./np.array([2., 6.]), 1./np.array([1.25, 3.])
    cap = np.array([.025, .075])
    for start, end, watts in ((1, switch, input_W), (switch+1, len(times)-1, 0.)):
        assert end-start >= 6
        gain, bias = [np.ones(2)], [np.zeros(2)]
        rows, rhs = [], []
        for n in range(start, end):
            dt = times[n+1]-times[n]
            j_mid = (tj[n]+tj[n+1])*.5
            pad_mid = (pads[n]+pads[n+1])*.5
            half_g = (g_j+g_pad)*.5
            a = (cap/dt-half_g)/(cap/dt+half_g)
            b = (g_j*j_mid+g_pad*pad_mid)/(cap/dt+half_g)
            gain.append(a*gain[-1])
            bias.append(a*bias[-1]+b)
            rows.append(.5*g_j*(gain[-2]+gain[-1]))
            rhs.append(cj*(tj[n+1]-tj[n])/dt + g_j @ (j_mid-.5*(bias[-2]+bias[-1])) - watts)
        # Select separated instants for conditioning. All other samples are held out.
        selected = [0, len(rows)//2]
        first = np.linalg.solve(np.asarray(rows)[selected], np.asarray(rhs)[selected])
        trace = np.asarray(gain)*first + np.asarray(bias)
        terminals[start:end+1] = trace
        dt = np.diff(times[start:end+1])
        storage = (cj*np.diff(tj[start:end+1]) + np.diff(trace, axis=0) @ cap)/dt
        sent = (trace-pads[start:end+1]) @ g_pad
        assert_allclose(storage + .5*(sent[1:]+sent[:-1]), watts, atol=1e-9, rtol=0)
    return terminals, pads, (terminals-pads)*g_pad


def check_dynamic():
    d = staged()
    result = engine.run(d)
    tj, pads = temperatures(result, .8, steady=True)
    assert_allclose(((tj-pads)/[3.25, 9.]).sum(), .25, atol=1e-10, rtol=0)
    terminals, pads, flux = reconstruct(result, d['heat'])
    check_report(result, terminals, pads, flux)
    assert abs(result['balance']) < 1e-9 and result['transient_balance_W'] < 1e-9
    assert np.argmax(flux[:, 0]) != np.argmax(flux[:, 1])
    print('Independent internal RC dynamics, final signed W', flux[-1])

    focus = engine.run(dict(d, focus=1.))
    check_report(focus, *reconstruct(focus, d['heat']))
    d['sources'][0][-1] = 0.
    d['sources'].append(['Warm', 1, 9.5, 8, 1, 2, .35])
    passive = engine.run(d)
    terminals, pads, flux = reconstruct(passive, d['heat'], input_W=0.)
    check_report(passive, terminals, pads, flux)
    d_row, s_row = path_rows(passive)
    assert d_row['min_W'] < -.01 and d_row['max_s'] == s_row['min_s'] == 0.
    # Stored energy still rises after the neighbour is switched off.
    assert flux[-1].sum() < -.01 and flux[-1, 1] > 0.
    print('Focus projection and transient passive transfer passed')


def local():
    d = staged()
    d['sources'].insert(0, ['Remote', 2, 2, 2, 1, 1, .02])
    d['submodel'] = dict(margin_mm=2., fine_cell_mm=.5, bidirectional_power=False, target_names=['Q1'])
    result = submodel.run_submodel_ui(d)
    win = result['submodel']['window']
    assert win['in_source_indices'] == [1] and min(win['sub_x0'], win['sub_y0']) > 0
    check_report(result, *reconstruct(result, d['heat']))
    print('Shifted local window, source reindexing and transient path reports passed')


def coupled():
    for mode in ('board', 'smart'):
        d = active(mode)
        d['packages'] = {}
        d['packagePaths'] = staged()['packagePaths']
        d['packagePaths']['Q1']['paths']['D']['stages'] = [[.5, .02], [1.5, .03]]
        for pad, path in zip(d['sourcePads']['Q1'], ('D', 'S')):
            pad['path'] = path
        d['electrical']['tj_limits_C'] = {'Q1': 26.}
        result = engine.run(d)
        e = result['electrical']
        assert e['resolved'] and e['thermal_mesh'] == ('quadtree' if mode == 'smart' else 'board')
        assert e['exceeded'] and e['first_exceeded']['kind'] == 'junction'
        assert e['vias'][0]['rim_contact'] == [1., 0., 1., 0.]
        tj = result['aux_steady'][0][result['aux_names'].index('Tj_Q1')]
        pads = np.asarray(result['steady'][0][:2])
        flux = (tj-pads)/[3.25, 9.]
        assert_allclose(flux.sum(), .1, rtol=0, atol=1e-8)
        assert_allclose(result['power_W'], [.1+e['copper_W']], atol=1e-8, rtol=0)
        check_report(result, (pads+flux*[1.25, 3.])[None], pads[None], flux[None])

        d.update(packagePaths=device()['packagePaths'], runMode='pulse', heat=.024, cool=.012, steps=4)
        pulse = engine.run(d)
        tj = np.asarray(pulse['aux'])[:, 0, pulse['aux_names'].index('Tj_Q1')]
        pads = np.asarray(pulse['z'])[:, 0, :2]
        ends = np.column_stack((tj, tj))
        check_report(pulse, ends, pads, (ends-pads)/[1.25, 3.])
        assert pulse['transient_balance_W'] < 1e-8

        # Distinct pads on a single mesh cell must remain independent.
        d.update(runMode='steady', probes=[['A', 2, 7.02, 5.06, .02, .02], ['B', 2, 7.07, 5.06, .02, .02]])
        d['sourcePads']['Q1'] = [dict(dx=x-10, dy=-.94, w=.02, h=.02, path=key)
                                 for x, key in ((7.02, 'D'), (7.07, 'S'))]
        same = engine.run(d)
        assert_allclose(same['steady'][0][0], same['steady'][0][1], atol=1e-10, rtol=0)
        assert_allclose([row['end_W'] for row in path_rows(same)], .1*np.array([3., 1.25])/4.25,
                        atol=1e-9, rtol=0)
    print('Regular and adaptive electrothermal meshes, stage order, junction trip and shared leaf passed')


def invalid():
    def reject(d):
        with np.testing.assert_raises(ValueError):
            engine.run(dict(d, runMode='steady'))

    reject(dict(device(), packages={'Q1': [[2., .025]]}))
    reject(dict(device(), sourcePads={}))
    reject(dict(device(), packagePaths={}))
    for bad in (0., -1., True, float('nan'), float('inf')):
        d = device()
        d['packagePaths']['Q1']['junction_J_K'] = bad
        reject(d)
        d = device()
        d['packagePaths']['Q1']['paths']['S']['r_K_W'] = bad
        reject(d)
    for stages in ([[0, .01]], [[3., -1.]], [[1., float('nan')]], [[3.]], [[3., .02]]*12):
        d = device()
        d['packagePaths']['Q1']['paths']['S']['stages'] = stages
        reject(d)
    d = device()
    del d['sourcePads']['Q1'][1]['path']
    reject(d)
    for path in ('unknown', 'D'):
        d = device()
        d['sourcePads']['Q1'][1]['path'] = path
        reject(d)
    d = device(manual=True)
    d['sourcePads']['Q1'][1]['weight'] = 0.
    reject(d)
    print('Conflicts, missing paths, empty contacts and invalid RC values rejected')


if __name__ == '__main__':
    direct()
    backflow()
    check_dynamic()
    local()
    coupled()
    invalid()
