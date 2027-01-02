"""Synthetic P3 DC multi-network regression through the project entry point.

The hot oracle shares P3 CAD/thermal element assembly and interpolation. It
builds independent rectangular resistor lattices directly from dimensions,
drives each with unit voltage, and scales by its own input admittance. No
production circuit/topology or coupled iteration is used in the reference.
Temperatures are rises above ambient unless stated otherwise.
"""
from copy import deepcopy
import json
from unittest.mock import patch

import numpy as np
from numpy.testing import assert_allclose
from scipy import sparse as sp
from scipy.sparse.linalg import splu, spsolve

import engine
from adaptive.hybrid_fem import sampling
from adaptive.independent_board import _geometry
from adaptive.nonmatching_direct import build_independent
from adaptive.nonmatching_session import IndependentSession
from verify_p3_dc_feedback import fixture
from verify_submodel import _gerber_rect, _make_excellon, _wrap_gerber


def strips(amps=(5., 2.), *, alpha=.00393, pixel=.2, pitch=.6, steps=0, via=False):
    """Aligned but electrically isolated traces, or two separate PTH paths."""
    d = fixture(pitch=pitch, pixel=pixel, alpha=alpha, pulse=bool(steps), watts=.015)
    # The production Gerber raster pitch is capped by cell/10.
    d.update(cell=10*pixel, rasterMM=pixel, steps=steps or 4)
    dc = d['independent_thermal']['dc']
    rows = []
    for i, (name, a) in enumerate(zip(('A', 'B'), amps)):
        layer = 1 if via else i+1
        y, width = (2.+4*i, 2.) if via else (4., 2.+2*i)
        ports = [dict(layer=k, x_mm=x, y_mm=y, w_mm=.4, h_mm=width)
                 for k, x in ((layer,.2), (2 if via else layer,11.8))]
        rows.append(dict(name=name, current_A=a, return_mode='shared', ports=ports))
        shapes = [(1., 3.), (5., 7.)] if via else [(y-width/2, y+width/2)]
        d['files'][i]['text'] = _wrap_gerber([_gerber_rect(0, lo, 12, hi) for lo,hi in shapes])
    if via:
        d.update(sources=[], drill=dict(name='plated.drl', text=_make_excellon([(6.,2.), (6.,6.)]), plated=True))
        d['probes'] = [['Top',1,3.,2.,1.,1.], ['Bottom',2,9.,6.,1.,1.]]
    dc.update(rows[0], additional_networks=rows[1:])
    return d


def legacy(d, action):
    old = deepcopy(d)
    dc = old.pop('independent_thermal')['dc']
    old['electrical'] = dict(dc, enabled=True, action=action, temperature_C=d['ambient'], maps=False)
    return engine.run(old)


def run(d, observed=None):
    solve = IndependentSession.solve

    def capture(session, *args, **kwargs):
        step = solve(session, *args, **kwargs)
        if observed is not None:
            observed.append((step.rise.copy(), session.model.power.copy()))
        return step

    with patch.object(IndependentSession, 'solve', capture):
        result = engine.run(deepcopy(d))
    json.dumps(result, allow_nan=False)
    stats = result['independent_thermal']
    assert stats['active'] and not stats['fallback']
    frames = stats['feedback']['frames']
    assert len(frames) == (d['steps']+1 if d['runMode']=='pulse' else 1)
    dc = d['independent_thermal']['dc']
    for f in frames:
        nets = f['networks']
        assert len(nets) == 2
        for cfg, net in zip((dc, dc['additional_networks'][0]), nets):
            assert (net['name'],net['current_A']) == (cfg['name'], cfg['current_A'])
            i, v = np.asarray(net['port_A']), np.asarray(net['port_V'])
            assert len(i) == len(v) == len(cfg['ports'])
            assert_allclose(i[0], cfg['current_A'], atol=1.e-9)
            assert_allclose(i.sum(), 0., atol=1.e-9)
            assert_allclose(v[1], 0., atol=1.e-12)
            assert_allclose(net['drop_mV'], max(abs(v[0]-v[1:]))*1000, atol=1.e-10)
            assert 0 <= net['via_W'] <= net['joule_W']
            assert 0 <= net['kcl_error_A'] < 1.e-8
            assert 0 <= net['power_error_W'] < 1.e-9
            assert_allclose([net['terminal_W'], net['branch_W'], net['joule_W']],
                            i @ v, rtol=1.e-9, atol=1.e-11)
            if not cfg['current_A']:
                assert not (i.any() or v.any() or net['joule_W'] or net['drop_mV'])
                assert net['resistance_ohm'] is None
            else:
                assert_allclose(net['resistance_ohm'], (i @ v)/cfg['current_A']**2, rtol=1.e-9)
        for k in ('joule_W','via_W','branch_W','terminal_W'):
            assert_allclose(f[k], sum(n[k] for n in nets), atol=1.e-12)
        assert_allclose(f['source_W'], [row[-1] for row in d['sources']], atol=1.e-12)
        assert_allclose(f['total_W'], f['joule_W']+sum(f['source_W']), atol=1.e-12)
        assert 0 <= f['balance_W'] < 1.e-7 and 0 <= f['residual_W'] < 1.e-7
        assert 0 <= f['max_dT_K'] <= d['nonlinear']['tolT']
        assert 0 <= f['rel_dP_pct'] < 1.e-6
    return result, frames


def lattice(model, d, layer, amps):
    """Face resistance of a square is rho/thickness. Both electrodes span its width."""
    dc = d['independent_thermal']['dc']
    pitch = dc['pixel_mm']
    width = (2.,4.)[layer]
    nx, ny = round(12/pitch), round(width/pitch)
    x, y = np.meshgrid((np.arange(nx)+.5)*pitch, 4.-width/2+(np.arange(ny)+.5)*pitch)
    sample = sampling(model.meshes[layer], np.c_[x.ravel(), y.ravel()]) @ model.maps[layer]
    grid = np.arange(nx*ny).reshape(ny, nx)
    edges = np.vstack((np.column_stack((grid[:, :-1].ravel(),grid[:, 1:].ravel())),
                       np.column_stack((grid[:-1].ravel(),grid[1:].ravel()))))
    B = sp.csr_matrix((np.tile([1.,-1.], len(edges)), edges.ravel(),
                       np.arange(0, 2*len(edges)+1, 2)), shape=(len(edges), nx*ny))
    midpoint = abs(B)*.5
    left = x.ravel() < .4
    free = ~left & (x.ravel() < 11.6)

    def load(rise):
        T = d['ambient'] + sample @ rise
        rho = dc['rho_ohm_m']*(1.+dc['alpha_per_K']*(midpoint @ T-dc['reference_C']))
        conductance = d['cu'][layer]*1.e-6/rho
        graph = B.T @ sp.diags(conductance) @ B
        v = left.astype(float)
        v[free] = spsolve(graph[free][:,free].tocsc(), -(graph @ v)[free])
        volts = amps / (graph @ v)[left].sum()
        currents = conductance * (B @ (v*volts))
        loss = currents**2 / conductance
        heat = sample.T @ (midpoint.T @ loss)
        assert_allclose(heat.sum(), amps*volts, atol=1.e-12)
        return heat, volts
    return load


def direct(d):
    """Full thermal LU, iterating both Dirichlet subproblems at the same state."""
    observed = []
    result, frames = run(d, observed)
    assert len(observed) == len(frames)
    cfg = d['independent_thermal']
    options = _geometry(deepcopy(d), cfg['pitch_mm'])[3]
    model = build_independent(**options, reserve_sources=True)
    dc = cfg['dc']
    networks = [dc, dc['additional_networks'][0]]
    loads = [lattice(model, d, k, net['current_A']) for k,net in enumerate(networks)]
    probes = []
    u = np.linspace(-6.,6.,13)/13.
    for _, layer, x, y, w, h in d['probes']:
        k = layer-1
        xy = np.stack(np.meshgrid(x+w*u, y+h*u), axis=-1).reshape(-1,2)
        probe = sampling(model.meshes[k], xy) @ model.maps[k]
        probes.append((slice(*model.offsets[k:k+2]), probe))
    previous = np.zeros_like(model.C)
    energy = dissipated = 0.
    worst_temperature = worst_power = 0.
    if len(frames)>1:
        assert_allclose(result['z'][0], 0.)
    for j, (frame, (actual, actual_load)) in enumerate(zip(frames,observed)):
        dt = d['heat']/d['steps'] if j else 0.
        mass = model.C/dt if j else np.zeros_like(model.C)
        lu = splu((model.K+sp.diags(mass)).tocsc())
        rise = previous.copy()
        for _ in range(40):
            rhs = model.power.copy()
            for k, load in enumerate(loads):
                sl = slice(*model.offsets[k:k+2])
                q, _ = load(rise[sl])
                rhs[sl] += q
            nxt = lu.solve(rhs + mass*previous)
            if abs(nxt-rise).max() < 1.e-10:
                break
            rise = nxt
        else:
            raise AssertionError('direct thermal iteration did not converge')
        for k, load in enumerate(loads):
            q, v = load(nxt[slice(*model.offsets[k:k+2])])
            net = frame['networks'][k]
            assert_allclose(net['port_V'], [v,0.], atol=1.e-11, rtol=1.e-8)
            assert_allclose(net['joule_W'], q.sum(), atol=1.e-11, rtol=1.e-8)
        assert_allclose(actual, nxt, atol=2.e-8, rtol=2.e-7)
        assert_allclose(actual_load, rhs, atol=1.e-11, rtol=2.e-7)
        worst_temperature = max(worst_temperature, abs(actual-nxt).max())
        worst_power = max(worst_power, abs(actual_load-rhs).max())
        reported = result['z'][j] if j else result['steady']
        assert_allclose(reported[0], [(probe @ nxt[sl]).mean() for sl,probe in probes],
                        atol=2.e-8, rtol=2.e-7)
        assert_allclose(model.g @ nxt + mass @ (nxt-previous), rhs.sum(), atol=1.e-10)
        if j:
            energy += dt*rhs.sum()
            dissipated += dt*(model.g @ nxt)
            assert_allclose([frame['input_J'], frame['rejected_J'], frame['stored_J']],
                            [energy, dissipated, model.C @ nxt], rtol=1.e-7, atol=1.e-10)
            assert_allclose(model.C @ nxt + dissipated, energy, atol=1.e-10)
            previous = nxt
    print('PASS independent lattice and thermal LU A', [r['current_A'] for r in networks],
          'peak control differences K/W', worst_temperature, worst_power)
    return result, frames


def fixed():
    errors = []
    per_mm = np.array([25./2.,4./4.])*1.724e-8/35.e-6
    for pixel in (.2,.1,.05):
        d = strips(alpha=0., pixel=pixel)
        _, (f,) = run(d)
        old = legacy(d,'dc')['electrical']
        watts = [net['joule_W'] for net in f['networks']]
        # The last equipotential pixel centre is half a pitch inside each pad.
        assert_allclose(watts, per_mm*(11.2+pixel), rtol=1.e-8)
        assert_allclose(watts, [n['copper_W'] for n in old['networks']], rtol=1.e-8)
        errors.append(np.array(watts)-per_mm*11.2)
    assert_allclose(np.array(errors[1:])/errors[:-1], .5, rtol=1.e-6)
    print('PASS two analytical strips / legacy DC, pixel errors W', errors)

    d = strips(alpha=0.)
    dc = d['independent_thermal']['dc']
    a, b = dc['ports']
    dc['ports'] = [a, dict(b,h_mm=1.,y_mm=3.5), dict(b,h_mm=1.,y_mm=4.5)]
    _, (shared,) = run(d)
    net = shared['networks'][0]
    assert_allclose(net['port_A'], [5.,-2.5,-2.5], atol=1.e-9)
    assert_allclose(net['joule_W'], per_mm[0]*11.4, rtol=1.e-8)
    dc.update(return_mode='split', current_A=-5.)
    dc['ports'][1]['share'], dc['ports'][2]['share'] = .25, .75
    _, (split,) = run(d)
    net = split['networks'][0]
    assert_allclose(net['port_A'], [-5.,1.25,3.75], atol=1.e-9)
    assert net['drop_mV']*abs(net['current_A'])/1000 > net['joule_W']+1.e-6
    print('PASS shared return and reverse prescribed split A', net['port_A'])


def hot():
    a, fa = direct(strips((5.,2.), steps=8))
    b, fb = run(strips((-5.,-2.), steps=8))
    assert_allclose(a['z'], b['z'], rtol=1.e-8)
    assert_allclose(a['steady'], b['steady'], rtol=1.e-8)
    for p,q in zip(fa,fb):
        for forward, reverse in zip(p['networks'],q['networks']):
            assert_allclose(forward['port_V'], -np.asarray(reverse['port_V']), atol=1.e-11)
            assert_allclose(forward['joule_W'], reverse['joule_W'], rtol=1.e-9)
    direct(strips((.125,-5.)))
    direct(strips((5.,.125)))
    paired = np.array([net['joule_W'] for net in fa[0]['networks']])
    swapped = strips()
    primary = swapped['independent_thermal']['dc']
    secondary = primary['additional_networks'][0]
    for key in secondary:
        primary[key], secondary[key] = secondary[key], primary[key]
    again, (reordered,) = run(swapped)
    assert_allclose(again['steady'], a['steady'], rtol=1.e-8)
    assert_allclose([n['joule_W'] for n in reordered['networks']], paired[::-1], rtol=1.e-9)
    isolated = []
    for k, amps in enumerate(((5.,0.),(0.,2.))):
        _, (f,) = run(strips(amps))
        isolated.append(f['networks'][k]['joule_W'])
    assert np.all(paired > np.array(isolated)+1.e-6)
    print('PASS hot Dirichlet / direct LU, bidirectional thermal feedback W', paired-isolated,
          '8 BE steps energy J', fa[-1]['input_J'])

    ends = [np.asarray(r['z'][-1][0]) for r in (run(strips(steps=4))[0], a, run(strips(steps=16))[0])]
    assert np.all(abs(ends[2]-ends[1]) < abs(ends[1]-ends[0]))
    grid = [np.asarray(r['steady'][0]) for r in (run(strips(pitch=1.2))[0], a, run(strips(pitch=.3))[0])]
    assert np.all(abs(grid[2]-grid[1]) < abs(grid[1]-grid[0]))
    print('PASS dt 1/4, 1/8, 1/16 s and pitch 1.2/.6/.3 mm, probe rises K', ends, grid)

    d = strips(pixel=.05)
    p3, (f,) = run(d)
    old = legacy(d,'coupled')
    assert old['electrical']['resolved']
    previous = [n['copper_W'] for n in old['electrical']['networks']]
    watts = [n['joule_W'] for n in f['networks']]
    # Different spatial discretizations, consistency checks only.
    assert_allclose(watts, previous, rtol=.02)
    assert_allclose(p3['steady'], old['steady'], rtol=.1)
    print('PASS hot P3 / original coupled FVM W and probe rises K',
          watts, previous, p3['steady'], old['steady'])


def barrels():
    d = strips(via=True, alpha=0., pixel=.1)
    _, (f,) = run(d)
    old = legacy(d,'dc')['electrical']
    # One isolated via per network. Each spans both foil centre planes.
    resistance = 1.724e-8*.965e-3 / (np.pi*25.e-6*(400.e-6-25.e-6))
    cold = np.array([n['via_W'] for n in f['networks']])
    assert_allclose(cold, resistance*np.array([25.,4.]), rtol=1.e-8)
    assert_allclose([n['joule_W'] for n in f['networks']],
                    [n['copper_W'] for n in old['networks']], rtol=1.e-8)
    _, (warm,) = run(strips((-5.,2.),via=True,pixel=.1))
    hot = np.array([n['via_W'] for n in warm['networks']])
    assert np.all(hot > cold)
    print('PASS two isolated plated paths, cold / hot barrel W', cold, hot)


if __name__ == '__main__':
    fixed()
    hot()
    barrels()
