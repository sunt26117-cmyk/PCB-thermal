"""Synthetic I(t) checks through engine.run.

Reuse P3 thermal mesh/element assembly, the independent rectangular resistor
lattice from the DC checks and no production electrical or waveform code in
the reference. Temperatures are rises above ambient. The first solve is the
independent whole-record steady reference, never the transient initial state.
"""
from copy import deepcopy
import json
import math
from unittest.mock import patch

import numpy as np
from numpy.testing import assert_allclose
from scipy import sparse as sp
from scipy.sparse.linalg import expm_multiply, splu

import engine
from adaptive.independent_board import _geometry
from adaptive.nonmatching_direct import build_independent
from adaptive.nonmatching_session import IndependentSession
from verify_p3_multinet_oracle import lattice, legacy, strips


def networks(d):
    a = d['independent_thermal']['dc']
    return a, a['additional_networks'][0]


def drive(net, points, interpolation='linear'):
    del net['current_A']
    net['waveform'] = dict(mode='total', interpolation=interpolation, points=points)


def moments(net, start, end):
    """Two interior Gauss points integrate both I and I² exactly on each piece."""
    if 'current_A' in net:
        return net['current_A'], net['current_A']**2
    wave = net['waveform']
    points = wave['points']
    first, second = [], []
    for (t0, i0), (t1, i1) in zip(points, points[1:]):
        lo, hi = max(t0, start), min(t1, end)
        if hi <= lo:
            continue
        for sign in (-1, 1):
            t = (hi+lo)/2 + sign*(hi-lo)/math.sqrt(12)
            amp = i0 if wave['interpolation']=='left_hold' else i0 + (t-t0)*(i1-i0)/(t1-t0)
            first.append((hi-lo)*amp/2)
            second.append((hi-lo)*amp**2/2)
    return math.fsum(first)/(end-start), math.fsum(second)/(end-start)


def solve(d, times, observed=None):
    original = IndependentSession.solve

    def capture(session, *args, **kwargs):
        result = original(session, *args, **kwargs)
        if observed is not None:
            observed.append((result.rise.copy(), session.model.power.copy()))
        return result

    with patch.object(IndependentSession, 'solve', capture):
        result = engine.run(deepcopy(d))
    json.dumps(result, allow_nan=False)
    stats = result['independent_thermal']
    assert stats['active'] and not stats['fallback']
    frames = stats['feedback']['frames']
    assert len(frames) == len(times) == len(result['z'])
    assert_allclose(result['t'], times, atol=2.e-15, rtol=0.)
    assert_allclose(result['z'][0], 0.)
    for j, f in enumerate(frames):
        start, end = (times[j-1],times[j]) if j else (0.,times[-1])
        if j:
            assert_allclose([f['t_s'], f['dt_s']], [end,end-start], atol=2.e-15, rtol=0.)
            assert_allclose(f['stored_J']+f['rejected_J'], f['input_J'], atol=1.e-11, rtol=1.e-7)
        for cfg, net in zip(networks(d), f['networks'], strict=True):
            mean, square = moments(cfg, start, end)
            rms = math.sqrt(square)
            assert cfg['name'] == net['name']
            assert_allclose(net['current_A'], mean, atol=1.e-10)
            assert_allclose(net['port_A'], [mean,-mean], atol=1.e-10)
            if 'waveform' in cfg:
                wave = cfg['waveform']
                assert net['waveform'] and net['interpolation']==wave['interpolation']
                assert_allclose([net['rms_A'],*net['port_rms_A']], [rms]*3, atol=1.e-10)
                if j:
                    t,i = np.transpose(wave['points'])
                    if wave['interpolation']=='linear':
                        left,right = np.interp([start,end], t,i)
                    else:
                        left = right = i[np.searchsorted(t,start,side='right')-1]
                    assert_allclose(net['port_start_A'], [left,-left], atol=1.e-10)
                    assert_allclose(net['port_end_A'], [right,-right], atol=1.e-10)
            assert_allclose(net['port_V'][1], 0., atol=1.e-12)
            assert_allclose(net['drop_mV'], abs(net['port_V'][0])*1000., atol=1.e-10)
            assert_allclose([net['terminal_W'],net['branch_W']], net['joule_W'], atol=1.e-12, rtol=1.e-8)
            if not square:
                assert not (net['drop_mV'] or net['joule_W'])
            assert 0 <= net['kcl_error_A'] < 1.e-8 and 0 <= net['power_error_W'] < 1.e-9
        assert_allclose(f['joule_W'], sum(row['joule_W'] for row in f['networks']), atol=1.e-12)
        assert_allclose(f['total_W'], sum(f['source_W'])+f['joule_W'], atol=1.e-12)
        assert 0 <= f['residual_W'] < 1.e-7 and 0 <= f['balance_W'] < 1.e-7
    if any('waveform' in cfg for cfg in networks(d)):
        summary = stats['current_schedule']
        assert summary['initial']=='ambient' and summary['reference']=='mean_loss'
        assert summary['steps']==len(times)-1 and summary['duration_s']==times[-1]
        for j,(net,cfg) in enumerate(zip(summary['networks'], networks(d), strict=True)):
            assert net['name']==cfg['name']
            integrated = math.fsum(f['dt_s']*f['networks'][j]['joule_W'] for f in frames[1:])
            assert_allclose(net['energy_J'], integrated, atol=1.e-13)
    return result, frames


def analytical():
    # A crosses zero within one thermal step. B has a 1 us pulse away
    # from all uniform knots. A left-held endpoint cannot add any energy.
    d = strips(steps=4, alpha=0.)
    d['sources'] = []
    a, b = networks(d)
    drive(a, [[0.,-3.],[.25,3.],[.5,0.],[1.,0.]])
    drive(b, [[0.,0.],[.31,-5.],[.310001,0.],[1.,11.]], 'left_hold')
    times = [0.,.25,.31,.310001,.5,.75,1.]
    forward, frames = solve(d, times)
    # Equipotential pads .4 mm long, last centre .1 mm inside each.
    resistance = 1.724e-8*11.4/np.array([2.,4.])/35.e-6
    expected = resistance*np.array([1.5,25.e-6])
    for j, frame in enumerate(frames):
        left, right = (times[j-1],times[j]) if j else (0.,1.)
        for cfg, r, net in zip((a,b), resistance, frame['networks']):
            mean, square = moments(cfg, left, right)
            assert_allclose(net['port_V'][0], mean*r, atol=1.e-12)
            assert_allclose(net['joule_W'], square*r, rtol=1.e-8)
    zero_mean = frames[1]['networks'][0]
    assert_allclose(zero_mean['port_A'], 0., atol=1.e-12)
    assert_allclose(zero_mean['joule_W'], 3.*resistance[0], rtol=1.e-8)
    actual = np.array([f['dt_s'] for f in frames[1:]]) @ np.array(
        [[n['joule_W'] for n in f['networks']] for f in frames[1:]])
    assert_allclose(actual, expected, rtol=1.e-8)
    assert_allclose(frames[-1]['input_J'], expected.sum(), rtol=1.e-8)
    assert frames[-1]['stored_J'] < frames[-2]['stored_J']
    for net in (a,b):
        for point in net['waveform']['points']:
            point[1] *= -1
    reverse, opposite = solve(d, times)
    assert_allclose(reverse['z'], forward['z'], atol=1.e-10)
    for f, g in zip(frames, opposite):
        for n, m in zip(f['networks'], g['networks']):
            assert_allclose(n['port_V'], -np.asarray(m['port_V']), atol=1.e-12)
            assert_allclose(n['joule_W'], m['joule_W'], rtol=1.e-9)
    print('PASS zero-mean ramp, narrow pulse, cooling and reversal, strip energies J', actual)


def model_for(d):
    options = _geometry(deepcopy(d), d['independent_thermal']['pitch_mm'])[3]
    return build_independent(**options, reserve_sources=True)


def hot():
    """Both electrical problems and the auxiliary source heat a common board."""
    d = strips(steps=4)
    a,b = networks(d)
    drive(a, [[0.,-4.],[.375,4.],[1.,-2.]])
    drive(b, [[0.,3.],[.1875,0.],[.8125,-5.],[1.,0.]], 'left_hold')
    d.update(runMode='multistage', multistage=[dict(t=t,powers={'Q':p})
             for t,p in [(0.,.04),(.5,0.),(1.,.8)]])
    times = [0.,.125,.1875,.25,.375,.5,.625,.75,.8125,.875,1.]
    observed = []
    result, frames = solve(d, times, observed)
    model = model_for(d)
    slices = [slice(*model.offsets[k:k+2]) for k in range(2)]
    loads = [lattice(model,d,k,1.) for k in range(2)]
    previous = np.zeros_like(model.C)
    source = model.power/d['sources'][0][-1]
    assert_allclose(source.sum(), 1., atol=1.e-12)
    supplied = rejected = worst_t = worst_q = 0.
    for j,(f,(actual,power)) in enumerate(zip(frames, observed, strict=True)):
        start,end = (times[j-1],times[j]) if j else (0.,1.)
        dt = end-start
        drive_moments = [moments(net,start,end) for net in (a,b)]
        watts = .02 if not j else (.04 if end<=.5 else 0.)
        assert_allclose(f['source_W'], [watts], atol=1.e-12)
        mass = model.C/dt if j else np.zeros_like(model.C)
        lu = splu((model.K+sp.diags(mass)).tocsc())
        rise = previous.copy()
        for _ in range(40):
            heat = source*watts
            for load, sl, (_,square) in zip(loads,slices,drive_moments):
                heat[sl] += load(rise[sl])[0]*square
            nxt = lu.solve(heat+mass*previous)
            if abs(nxt-rise).max() < 1.e-10:
                break
            rise = nxt
        else:
            raise AssertionError('thermal LU oracle did not converge')
        for net,load,sl,(mean,square) in zip(f['networks'],loads,slices,drive_moments):
            q,volts = load(nxt[sl])
            assert_allclose(net['port_V'][0], mean*volts, atol=1.e-11, rtol=1.e-8)
            assert_allclose(net['joule_W'], square*q.sum(), atol=1.e-12, rtol=1.e-8)
        assert_allclose(actual, nxt, atol=2.e-8, rtol=2.e-7)
        assert_allclose(power, heat, atol=1.e-11, rtol=2.e-7)
        worst_t = max(worst_t, abs(nxt-actual).max())
        worst_q = max(worst_q, abs(heat-power).max())
        assert_allclose(model.g @ nxt + mass @ (nxt-previous), heat.sum(), atol=1.e-10)
        if j:
            supplied += dt*heat.sum()
            rejected += dt*(model.g @ nxt)
            assert_allclose([f['input_J'],f['stored_J'],f['rejected_J']],
                            [supplied, model.C @ nxt, rejected], rtol=1.e-7, atol=1.e-10)
            assert_allclose(supplied, rejected+model.C @ nxt, atol=1.e-10)
            previous = nxt
    profile = result['independent_thermal']['schedule']
    assert_allclose([profile['device_J'],profile['copper_J'],profile['total_J']],
                    [.02,supplied-.02,supplied], rtol=1.e-7, atol=1.e-10)
    print('PASS independent two hot lattices + P(t) / LU, max control error K/W',
          worst_t, worst_q, 'input J', supplied)


def convergence():
    # I_A = 5 t, I_B = -2. At fixed rho the exact continuous-time thermal
    # system is linear after adjoining x=(1,t,t²) with x'=(0,1,2t).
    d = strips((5.,-2.), alpha=0., pitch=1.2, steps=4)
    drive(networks(d)[0], [[0.,0.],[1.,5.]])
    model = model_for(d)
    q = np.zeros((len(model.C),3))
    q[:,0] = model.power
    for k,col,amps in ((0,2,5.),(1,0,-2.)):
        sl = slice(*model.offsets[k:k+2])
        q[sl,col] += lattice(model,d,k,amps)(np.zeros_like(model.C[sl]))[0]
    inv = sp.diags(1/model.C)
    generator = sp.bmat([[-inv@model.K, sp.csr_matrix(inv@q)],
                         [None, sp.csr_matrix([[0,0,0],[1,0,0],[0,2,0]])]], format='csr')
    exact = expm_multiply(generator, np.r_[np.zeros_like(model.C),1.,0.,0.])[:-3]
    errors = []
    for n in (4,8,16):
        states = []
        solve(dict(d,steps=n), np.linspace(0.,1.,n+1), states)
        errors.append(np.linalg.norm(states[-1][0]-exact, np.inf))
    ratios = np.array(errors[1:])/errors[:-1]
    assert np.all((.45<ratios) & (ratios<.55))
    print('PASS continuous matrix exponential vs 4/8/16 BE steps, max error K', errors)


def constant():
    d = strips((5.,2.), steps=4, pixel=.05)
    times = np.linspace(0.,1.,5)
    fixed, baseline = solve(d, times)
    old = legacy(dict(d, runMode='steady'), 'coupled')
    assert old['electrical']['resolved']
    for net in networks(d):
        amps = net['current_A']
        drive(net, [[0.,amps],[1.,amps]])
    result, frames = solve(d, times)
    assert_allclose(result['z'], fixed['z'], atol=1.e-9)
    assert_allclose(result['steady'], fixed['steady'], atol=1.e-9)
    assert_allclose([r['joule_W'] for r in frames], [r['joule_W'] for r in baseline], rtol=1.e-9)
    # Independent legacy thermal discretization, a consistency check only.
    watts = [n['joule_W'] for n in frames[0]['networks']]
    previous = [n['copper_W'] for n in old['electrical']['networks']]
    assert_allclose(watts, previous, rtol=.02)
    assert_allclose(result['steady'], old['steady'], rtol=.1)
    print('PASS constant I(t) vs DC transient and original coupled steady W', watts, previous)


def barrels():
    d = strips((0.,2.), steps=4, via=True, alpha=0., pixel=.1)
    b = networks(d)[1]
    drive(b, [[0.,0.],[.125,-2.],[.625,4.],[1.,0.]])
    times = [0.,.125,.25,.5,.625,.75,1.]
    result, frames = solve(d, times)
    # All current on B traverses its own plated barrel between foil centres.
    resistance = 1.724e-8*.965e-3 / (np.pi*25.e-6*(400.e-6-25.e-6))
    for j,f in enumerate(frames):
        lo,hi = (times[j-1],times[j]) if j else (0.,1.)
        assert f['networks'][0]['joule_W'] == 0.
        assert_allclose(f['via_W'], moments(b,lo,hi)[1]*resistance, rtol=1.e-8)
    for p in b['waveform']['points']:
        p[1] *= math.sqrt(2.)
    double, doubled = solve(d, times)
    for key in ('steady','z'):
        assert_allclose(double[key], 2.*np.asarray(result[key]), atol=1.e-9)
    assert_allclose(doubled[-1]['input_J'], 2.*frames[-1]['input_J'], rtol=1.e-8)
    print('PASS inactive primary and waveform on plated return, doubled J',
          frames[-1]['input_J'], doubled[-1]['input_J'])


def guards():
    d = strips((0.,0.), steps=4)
    drive(networks(d)[0], [[0.,0.],[1.,0.]])
    for aux in (True,False):
        if not aux:
            d['sources'] = []
        result, frames = solve(d, [0.,.25,.5,.75,1.])
        assert_allclose(frames[-1]['input_J'], .015 if aux else 0., atol=1.e-12)
        if not aux:
            assert_allclose(result['z'], 0.)
    print('PASS all zero I(t) with and without auxiliary watts')
    for label, points, reason in (
            ('missing start', [[.1,1.],[1.,0.]], '0 s'),
            ('short record', [[0.,1.],[.999,0.]], '外推'),
            ('long record', [[0.,1.],[1.001,0.]], '截断'),
            ('duplicate', [[0.,1.],[.5,1.],[.5,2.],[1.,0.]], '递增'),
            ('reversed', [[0.,1.],[.5,1.],[.4,2.],[1.,0.]], '递增'),
            ('nonfinite time', [[0.,1.],[math.inf,0.]], '有限'),
            ('nonfinite current', [[0.,1.],[1.,math.nan]], '有限'),
            ('too close', [[0.,1.],[.5,1.],[.5+1.e-14,2.],[1.,0.]], '过密'),
            ('merged budget', [[j/599,1.] for j in range(600)], '600')):
        case = strips(steps=4)
        drive(networks(case)[1], points)
        try:
            engine.run(case)
        except ValueError as exc:
            assert reason in str(exc), (label,exc)
            assert engine.LAST_FIELD_BYTES is None
        else:
            raise AssertionError('accepted '+label)
        print('PASS reject', label)


if __name__ == '__main__':
    analytical()
    hot()
    convergence()
    constant()
    barrels()
    guards()
