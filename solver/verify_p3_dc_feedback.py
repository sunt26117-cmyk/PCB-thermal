"""Independent fixed-current checks through engine.run using small synthetic Gerbers.

The hot strip oracle reuses the production raster Circuit and P3 finite elements,
but independently builds the temperature / heat transfer and solves the entire
thermal system by sparse direct factorization instead of the block iterative path.
"""
from copy import deepcopy
from unittest.mock import patch
import json

import numpy as np
from numpy.testing import assert_allclose
import scipy.sparse as sp
import shapely as s
from scipy.sparse.linalg import splu

import engine
from adaptive.hybrid_fem import operators, sampling
from adaptive.hybrid_mesh import element_geometry
from adaptive.nonmatching_session import IndependentSession
from adaptive.independent_board import _geometry
from adaptive.nonmatching_direct import build_independent
from electrical.dc import Circuit
from electrical.topology import Topology
from verify_submodel import (_base_payload, _gerber_rect, _make_excellon,
                             _make_outline_gerber, _wrap_gerber)


def fixture(*, pitch=.6, pixel=.1, alpha=.00393, via=False, pulse=False, watts=.025):
    d = _base_payload(width=12, height=8, cu=[35,35], thick=1., cell=1.,
                      h_top=80., h_bottom=30., h_side=0., ambient=25.,
                      run_mode='pulse' if pulse else 'steady', heat=1., steps=4)
    dc = dict(name='Rail', current_A=6., return_mode='shared',
              alpha_per_K=alpha, rho_ohm_m=1.724e-8, reference_C=20.,
              pixel_mm=pixel, cell_mm=pixel,
              ports=[dict(layer=layer, x_mm=x, y_mm=4., w_mm=.4, h_mm=2.)
                     for layer,x in ((1,.2),(2 if via else 1,11.8))])
    d.update(files=[dict(name=name, text=_wrap_gerber([_gerber_rect(*rect)]))
                    for name,rect in [('top.gtl',(0,3,12,5)),('bottom.gbl',(0,0,12,8))]],
             edge=dict(name='edge.gko', text=_make_outline_gerber([(0,0),(12,0),(12,8),(0,8)])),
             sources=[['Q',1,3.,4.,1.,1.,watts]],
             probes=[['Top',1,9.,4.,1.,1.], ['Bottom',2,8.,4.,1.,1.]],
             rhoCu=8960., cpCu=385., copperOnly=True, gaps=[.93], fields=False,
             rasterMM=pixel, pth=True, nonlinear=dict(enabled=True, maxIter=50,
                     tolT=1.e-7, tolP=1.e-7, relax=1.),
             independent_thermal=dict(pitch_mm=pitch, dc=dc))
    if via:
        d['drill'] = dict(name='plated.drl', text=_make_excellon([(6.,4.)]), plated=True)
    return d


def legacy_dc(d):
    """Same imports, port geometry and electrical material in the original DC route."""
    old = deepcopy(d)
    cfg = old.pop('independent_thermal')['dc']
    old['electrical'] = dict(cfg, enabled=True, action='dc', temperature_C=d['ambient'], maps=False)
    return engine.run(old)['electrical']


def variable_K(model, d):
    # Independently recover copper fractions from exact rectangular masks,
    # then apply only the change in sheet conductivity to the fixed operator.
    law = d['nonlinear']['copperK']
    layers = []
    for k, (mesh, P) in enumerate(zip(model.meshes, model.maps)):
        op = operators(mesh)
        rectangles = [s.box(0,3,12,5), s.box(0,0,12,8)]
        area = s.area(s.intersection(element_geometry(mesh),rectangles[k]))
        metal = 35.e-6 * area/op.areas
        layers.append((op, P, metal))

    def assemble(x):
        updates = []
        for k, (op, P, metal) in enumerate(layers):
            a, b = model.offsets[k:k+2]
            t = d['ambient'] + op.mean @ (P @ x[a:b])
            if law['level']==1:
                t = op.areas @ t / op.areas.sum()
            conductivity = law['kRef'] + law['aK']*(t-law['tRef'])
            assert np.all((200 < conductivity) & (conductivity < 450))
            delta = metal*(conductivity-d['kcu'])
            assert np.all(delta <= 0.)
            updates.append(-(P.T @ op.stiffness(-delta) @ P))
        return model.K + sp.block_diag(updates)
    return assemble


def hot_strip(d, observed=None):
    cfg = d['independent_thermal']['dc']
    artwork = {}
    problem, _ = engine.board(d, artwork=artwork)
    topology = Topology(problem, artwork, cfg)
    circuit = Circuit(topology, cfg)
    assert not circuit.barrels and not circuit.slot_walls
    layer, iy, ix = np.nonzero(circuit.mask)
    assert not layer.any()
    owners = circuit.pixel_node
    counts = np.bincount(owners)
    if cfg['cell_mm'] > cfg['pixel_mm']:
        assert counts.max() > 1 and counts.min() == 1
    # Share the physical CAD preprocessing. A different orientation of even
    # a simple box may triangulate a cut cell along the other diagonal.
    _, _, _, options, _, _ = _geometry(deepcopy(d), d['independent_thermal']['pitch_mm'])
    model = build_independent(**options)
    xy = np.column_stack((topology.x[ix], topology.y[iy]))
    scan = sampling(model.meshes[0], xy) @ model.maps[0]
    assert_allclose(scan.sum(axis=1).A1, 1., atol=1.e-10, rtol=0)
    probes = []
    for name, k, x, y, w, h in d['probes']:
        u = (np.arange(13)+.5)/13-.5
        xx, yy = np.meshgrid(x+w*u, y+h*u)
        probes.append(sampling(model.meshes[k-1], np.c_[xx.ravel(),yy.ravel()]) @ model.maps[k-1])
    left, right = model.offsets[1:]
    steps = d['steps'] if d['runMode'] == 'pulse' else 0
    at = variable_K(model,d) if d['nonlinear'].get('copperK') else None
    previous = np.zeros_like(model.C)
    history = []
    for step in range(steps+1):
        mass = model.C*d['steps']/d['heat'] if step else np.zeros_like(model.C)
        if at is None:
            lu = splu((model.K + sp.diags(mass)).tocsc())
        trial = previous.copy()
        for _ in range(30):
            # Reduce pixel temperatures by owning electrical node. Scatter a
            # node's heat equally over its own pixels before going back to FE.
            temp = d['ambient'] + np.bincount(owners,scan @ trial[:left])/counts
            sol = circuit.solve(cfg['current_A'], temp)
            extra = np.r_[scan.T @ (sol['heat']/counts)[owners], np.zeros(right-left)]
            assert_allclose(extra @ trial, sol['heat'] @ (temp-d['ambient']), atol=1.e-12)
            rhs = model.power + extra
            if at is not None:
                lu = splu((at(trial) + sp.diags(mass)).tocsc())
            nxt = lu.solve(rhs + mass*previous)
            if np.max(abs(nxt-trial)) < 1.e-10:
                break
            trial = nxt
        else:
            raise AssertionError('direct thermal fixed point did not converge')
        assert_allclose(model.g @ nxt + mass @ (nxt-previous), rhs.sum(), atol=1.e-10)
        if observed is not None:
            actual, power = observed[step]
            assert_allclose(actual, nxt, rtol=2.e-7, atol=2.e-8)
            assert_allclose(power, rhs, rtol=2.e-6, atol=1.e-11)
        history.append((sol['power_W'], [(probes[0]@nxt[:left]).mean(), (probes[1]@nxt[left:]).mean()]))
        if step:
            previous = nxt
    return history


def solve(d):
    r = engine.run(deepcopy(d))
    json.dumps(r, allow_nan=False)
    stats = r['independent_thermal']
    assert stats['active'] and not stats['fallback']
    assert stats['peak_energy_error_J'] < 1.e-7
    frames = stats['feedback']['frames']
    assert len(frames) == (1 if d['runMode']=='steady' else d['steps']+1)
    amps = d['independent_thermal']['dc']['current_A']
    for frame in frames:
        watts = frame['joule_W']
        assert watts > 0 and 0 <= frame['via_W'] < watts
        assert_allclose(frame['source_W'], [row[-1] for row in d['sources']], atol=1.e-12)
        # Multiple prescribed returns can have different potentials. In that
        # case the largest individual drop times total current is not power.
        currents, volts = np.array(frame['port_A']), np.array(frame['port_V'])
        assert_allclose(currents[0], amps, rtol=1.e-8)
        assert_allclose(currents.sum(),0.,atol=1.e-8)
        assert_allclose(watts, currents @ volts, atol=1.e-10, rtol=1.e-8)
        assert_allclose(frame['drop_mV'], max(abs(volts[0]-volts[1:]))*1000, rtol=1.e-8)
        assert_allclose(frame['total_W'], watts + sum(frame['source_W']), atol=1.e-10)
        assert 0 <= frame['kcl_error_A'] < 1.e-7
        assert 0 <= frame['power_error_W'] < 1.e-8
        assert 0 <= frame['residual_W'] < 1.e-7 and 0 <= frame['balance_W'] < 1.e-7
        assert 0 <= frame['max_dT_K'] <= d['nonlinear']['tolT']
        assert 0 <= frame['rel_dP_pct'] <= 1.e-6
    return r, frames


def compare_direct(d):
    observed = []
    original = IndependentSession.solve

    def capture(session, *args, **kwargs):
        step = original(session, *args, **kwargs)
        observed.append((step.rise.copy(), session.model.power.copy()))
        return step

    with patch.object(IndependentSession, 'solve', capture):
        r, frames = solve(d)
    assert len(observed) == len(frames)
    expected = hot_strip(d, observed)
    return r, frames, expected


def cold():
    # Two full-width electrodes of length .4 mm. In the raster model the
    # innermost equipotential centres are one extra pixel apart in total.
    exact = 6**2*1.724e-8*11.2e-3/(2.e-3*35.e-6)
    errors = []
    for pixel in (.1,.05,.025):
        d = fixture(pixel=pixel, alpha=0., watts=0.)
        old = legacy_dc(d)
        r, (row,) = solve(d)
        assert row['via_W'] == 0 and r['steady'][0][0] > 0
        assert_allclose(row['joule_W'], old['copper_W'], rtol=1.e-8)
        assert_allclose(row['joule_W'], exact*(11.2+pixel)/11.2, rtol=1.e-8)
        errors.append(row['joule_W']-exact)
    assert_allclose(np.array(errors[1:])/errors[:-1], .5, atol=1.e-7)
    print('PASS constant rho vs analytical strip and original DC, pixel errors W', errors)


def hot():
    grid = []
    for pitch in (1.2,.6,.3):
        d = fixture(pitch=pitch, pulse=pitch==.6)
        r, frames, expected = compare_direct(d)
        probes = [r['steady'][0]] + [z[0] for z in r['z'][1:]]
        assert len(probes)==len(frames)==len(expected)
        for f, p, (watts, target) in zip(frames, probes, expected):
            assert_allclose(f['joule_W'], watts, rtol=1.e-7)
            assert_allclose(p, target, rtol=1.e-6, atol=1.e-7)
        if d['runMode']=='pulse':
            assert_allclose(r['z'][0],0.)
            losses = [legacy_dc(d)['copper_W'], *[f['joule_W'] for f in frames[1:]], frames[0]['joule_W']]
            assert min(np.diff(losses)) > 0
            print('PASS cold, four BE steps and steady vs direct hot Circuit oracle W', losses)
        grid.append([frames[0]['joule_W'], *probes[0]])
    assert np.all(abs(np.diff(grid,axis=0)[1]) < abs(np.diff(grid,axis=0)[0]))
    print('PASS thermal pitch 1.2/.6/.3 mm, [Joule W, top K, bottom K]', grid)

    d = fixture()
    d['independent_thermal']['dc']['cell_mm'] = .4
    r, (row,), ((watts,target),) = compare_direct(d)
    assert_allclose(row['joule_W'], watts, rtol=1.e-7)
    assert_allclose(r['steady'][0], target, rtol=1.e-6)
    print('PASS mixed-size electrical cells, hot W', watts)

    # Run the same R(T) problem with two distinct copper heat transport laws.
    for level in (1,2):
        d = fixture()
        d['nonlinear']['copperK'] = dict(enabled=True, level=level, kRef=398., aK=-2., tRef=25.)
        r, (row,), _ = compare_direct(d)
        assert r['independent_thermal']['solves'][0]['numeric_builds'] > 2
        assert abs(row['joule_W']-grid[1][0]) > 1.e-6
        print('PASS direct control states and loads for R(T), k(T) level', level, row['joule_W'])

    # Different thermal discretizations. These are consistency bounds on this
    # fixture, not a claim of absolute temperature accuracy.
    d = fixture(pixel=.05)
    d['cell'] = .6
    p3, (frame,) = solve(d)
    cfg = d.pop('independent_thermal')['dc']
    old = engine.run(dict(d, electrical=dict(cfg, enabled=True, action='coupled', maps=False)))
    assert old['electrical']['resolved']
    assert_allclose(frame['joule_W'], old['electrical']['copper_W'], rtol=.02)
    assert_allclose(p3['steady'], old['steady'], rtol=.1)
    print('PASS hot P3 / old coupled FVM W and probe rises K',
          frame['joule_W'], old['electrical']['copper_W'], p3['steady'], old['steady'])


def terminals():
    d = fixture()
    d['sources'] = []
    r, (row,) = solve(d)
    assert_allclose(row['total_W'],row['joule_W'],atol=1.e-12)
    assert r['steady'][0][0] > 0
    cfg = d['independent_thermal']['dc']
    a,b = cfg['ports']
    cfg.update(return_mode='split', ports=[a, dict(b, share=.25, h_mm=1., y_mm=3.5),
                                          dict(b, share=.75, h_mm=1., y_mm=4.5)])
    _, (row,) = solve(d)
    assert_allclose(row['port_A'], [6.,-1.5,-4.5], atol=1.e-8)
    assert row['drop_mV']*.001*cfg['current_A'] > row['joule_W'] + 1.e-6
    print('PASS copper-only load, split outlets, terminal dot product W', row['joule_W'])


def barrels():
    d = fixture(via=True, alpha=0.)
    old = legacy_dc(d)
    _, (fixed,) = solve(d)
    # All six amps cross this one plated barrel. The electrical centre-plane
    # separation is dielectric thickness plus the two half foils.
    cross = np.pi*25.e-6*(400.e-6-25.e-6)
    expected = 6**2 * 1.724e-8 * .965e-3 / cross
    assert_allclose(fixed['via_W'], expected, rtol=1.e-8)
    assert_allclose(fixed['via_W'], old['vias'][0]['copper_W'], rtol=1.e-8)
    assert_allclose(fixed['joule_W'], old['copper_W'], rtol=1.e-8)
    d['independent_thermal']['dc']['ports'] = [dict(via_index=0,layer=k) for k in (1,2)]
    _, (via_ports,) = solve(d)
    assert_allclose(via_ports['via_W'], expected, rtol=1.e-8)
    assert_allclose(via_ports['joule_W'], legacy_dc(d)['copper_W'], rtol=1.e-8)
    _, (warm,) = solve(fixture(via=True))
    assert warm['via_W'] > expected and warm['joule_W'] > fixed['joule_W']
    print('PASS one full-contact PTH, fixed / temperature-dependent barrel loss W',
          fixed['via_W'], warm['via_W'])


def rejects():
    def bad(label, d):
        try:
            engine.run(d)
        except ValueError as exc:
            assert engine.LAST_FIELD_BYTES is None
            print('PASS reject', label, str(exc)[:100])
        else:
            raise AssertionError('accepted '+label)
    d = fixture(via=True)
    d['drill'] = None
    bad('open circuit',d)
    d = fixture(via=True)
    d['files'][1]['text'] = _wrap_gerber([_gerber_rect(0,4,12,8)])
    assert legacy_dc(d)['vias'][0]['peak_A'] > 5.99
    bad('partial rim',d)
    d = fixture()
    ports = d['independent_thermal']['dc']['ports']
    ports[1] = deepcopy(ports[0])
    bad('overlapping electrodes',d)
    for key,value in [('voltage',3.),('layer','1'),('x_mm',float('inf')),('share',1.)]:
        d = fixture()
        d['independent_thermal']['dc']['ports'][0][key] = value
        bad('port '+key,d)
    d = fixture(via=True)
    d['independent_thermal']['dc']['ports'][0] = dict(via_index=0, layer=1, x_mm=6.)
    bad('mixed via and partial rectangle',d)
    d = fixture()
    d.update(runMode='multistage', multistage=[dict(t=t,powers={'Q':.025}) for t in (0.,1.)])
    bad('DC mixed with imported power schedule',d)
    for key, value in [('current_A', -1.e-12), ('current_A', float('nan')), ('rho_ohm_m', 0.),
                       ('alpha_per_K', -.01), ('voltage_V', 1.), ('current_profile', [{'time_s':0.,'scale':1.}]),
                       ('additional_networks', [{}])]:
        d = fixture()
        d['independent_thermal']['dc'][key] = value
        bad(key,d)
    d = fixture()
    d['nonlinear']['enabled'] = False
    bad('feedback disabled',d)
    d = fixture()
    d['nonlinear']['maxIter'] = 1
    bad('unconverged',d)
    d = fixture()
    d['independent_thermal']['dc']['current_A'] = 100.
    bad('excessive constant current',d)


if __name__ == '__main__':
    cold()
    hot()
    terminals()
    barrels()
    rejects()
