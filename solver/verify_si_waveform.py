"""Regression of the local SI transfer model. No PCB parasitics are inferred."""
import json
import math
import numpy as np
from scipy.integrate import solve_ivp
from signal_integrity.waveform import solve_waveform


BASE = dict(action='waveform', swing_V=24., current_A=5., rise_ns=50., fall_ns=50.,
            current_rise_ns=50., current_fall_ns=50., delay_ns=0., frequency_kHz=20.,
            duty_pct=50., cm_pF=.2, mutual_nH=.2, transfer_mOhm=2.,
            receiver_ohm=1000., input_pF=20., limit_mV=50., sample_ns=50., periodic=False)


def solve(**kwargs):
    result = solve_waveform({**BASE, **kwargs})
    json.dumps(result, allow_nan=False)
    t = np.array(result['time_ns'])
    assert t[0] == 0 and t[-1] == result['period_ns'] and (np.diff(t) > 0).all()
    components = ('capacitive_mV', 'inductive_mV', 'common_mV')
    np.testing.assert_allclose(np.sum([result[k] for k in components], axis=0), result['total_mV'],
                               rtol=1e-12, atol=1e-11)
    assert result['peak_mV'] == result['total_mV'][list(t).index(result['peak_ns'])]
    return result


def shifted_reference():
    # Independent periodic shooting check. Current begins 20 ns before the voltage
    # edge and already has a nonzero value at t=0. Integrate the *combined*
    # disturbance in SI units, stopping at prescribed derivative jumps.
    result = solve(periodic=True, frequency_kHz=10000., duty_pct=60.,
                   rise_ns=10., fall_ns=8., current_rise_ns=32., current_fall_ns=17.,
                   delay_ns=-20., transfer_mOhm=-3., mutual_nH=.1, sample_ns=26.)
    t = np.asarray(result['time_ns'])
    grid = np.array([0, 10, 12, 40, 57, 60, 68, 80, 100])
    volts = np.array([0, 24, 24, 24, 24, 24, 0, 0, 0])
    amps = np.array([20/32, 30/32, 1, 1, 0, 0, 0, 0, 20/32])*5.

    def cycle(initial):
        values = np.zeros(len(t))
        for j, (left, right) in enumerate(zip(grid, grid[1:])):
            dt = (right-left)*1e-9
            dv = (volts[j+1]-volts[j])/dt
            di = (amps[j+1]-amps[j])/dt

            def ode(u, x):
                emf = 1e-10*di - .003*(amps[j]+di*u)
                return (.2e-12*dv+(emf-x)/1000.)/(20.2e-12)

            ref = solve_ivp(ode, [0., dt], [initial], rtol=1e-11, atol=1e-14,
                            method='DOP853', dense_output=True, max_step=dt/12.)
            assert ref.success
            initial = ref.y[0, -1]
            take = (t >= left) & (t <= right)
            values[take] = ref.sol((t[take]-left)*1e-9)[0]
        return values
    z, u = cycle(0.)[-1], cycle(1.)[-1]
    y = cycle(z/(1-u+z))*1000.
    error = float(np.max(np.abs(y-result['total_mV'])))
    assert error < 1e-7 and abs(y[0]-y[-1]) < 1e-8
    print('Periodic shifted current, DOP853 maximum difference mV', error)


def filter_checks():
    # Independent 2-node KCL integration (Radau, 20 kHz). Looking only at
    # edge endpoints misses the peak of the resistor-only case.
    for rf, cf, fraction, side, expected, settling in (
        (100., 1000., 100., 'input', 5.27260249986, 5167.85644474),
        (100., 1000., 40., 'source', 11.20831717654, 4700.35186266),
        (100., 1000., 0., 'input', 5.69271769618, 5168.01408612),
        (100., 0., 100., 'input', 109.839669779, 102.16977463),
        (0., 1000., 100., 'input', 5.78918852702, math.log(100.)*1020.2),
    ):
        r = solve(periodic=True, filter_ohm=rf, filter_pF=cf, filter_cap_side=side,
                  coupling_before_pct=fraction)
        assert abs(r['sample_mV']-expected) < 1e-7
        assert abs(r['settling_1pct_ns']-settling) < 1e-5
        assert abs(r['baseline_peak_abs_mV']-112.53944372) < 1e-7
        assert abs(r['baseline_over_limit_ns']-107.87578506) < 1e-7
        if not cf:
            assert abs(r['peak_ns']-50.00270461) < 1e-7
    for rf in (0., 1e-310):
        a = solve(filter_ohm=rf, filter_pF=1000., filter_cap_side='source', coupling_before_pct=0.)
        b = solve(filter_ohm=rf, filter_pF=1000., filter_cap_side='input', coupling_before_pct=100.)
        assert abs(a['sample_mV']-b['sample_mV']) < 1e-8
    # With a short between A and B, shunts are in parallel. Swapping both
    # capacitors and their sides also preserves a finite-Rf circuit.
    both = solve(filter_ohm=0., filter_pF=850., filter_extra_pF=150.)
    assert both == solve(filter_ohm=0., filter_pF=1000.)
    assert solve(filter_extra_pF=1000.) == solve(filter_pF=1000.)
    pi = solve(filter_ohm=100., filter_pF=850., filter_extra_pF=150.)
    assert pi == solve(filter_ohm=100., filter_pF=150., filter_extra_pF=850., filter_cap_side='source')
    assert len(pi['pole_ns']) == 2 and pi['settling_1pct_ns'] > both['settling_1pct_ns']
    assert solve(filter_ohm=100., filter_pF=0., cm_pF=0., mutual_nH=0., transfer_mOhm=0.)['peak_reduction_pct'] is None
    print('RC generation, A/B position, unfiltered comparison and interior peak OK')


def multi_checks():
    import engine
    src = {k:BASE[k] for k in ('rise_ns','fall_ns','delay_ns','duty_pct','current_rise_ns',
                              'current_fall_ns','swing_V','current_A')}
    first = dict(name='W', phase_deg=0., **src)
    second = dict(first, name='V', swing_V=-24., current_A=-5.)
    link = dict(cm_pF=.2, transfer_mOhm=2., mutual_nH=.2)
    receiver = dict(name='H_C', receiver_ohm=1000.,input_pF=20., sample_ns=50.,
                    limit_mV=50., couplings=[link,link])
    cfg = dict(action='waveform', periodic=True, frequency_kHz=20., sources=[first,second],
               receivers=[receiver,dict(receiver,name='V_AD',filter_ohm=100.,filter_pF=1000.)])
    rows = engine.run(dict(signal_integrity=cfg))['signal_integrity']['receivers']
    for row in rows:
        assert max(map(abs,row['total_mV'])) < 1e-10
        assert row['first_exceeded_ns'] is None
        assert row['contributions'][0]['peak_abs_mV']>1.
    together = dict(cfg, sources=[first,dict(first,name='V')])
    row = solve_waveform(together)['receivers'][0]
    equiv = solve(periodic=True,cm_pF=.4,mutual_nH=.4,transfer_mOhm=4.)
    assert abs(row['sample_mV']-equiv['sample_mV'])<1e-8
    staggered = dict(cfg, sources=[first,dict(first,name='V',phase_deg=120.)])
    for row in solve_waveform(staggered)['receivers']:
        signals = [c['signal_mV'] for c in row['contributions']]
        np.testing.assert_allclose(np.sum(signals,axis=0), row['total_mV'], atol=1e-9)
        assert row['peak_abs_mV'] < sum(c['peak_abs_mV'] for c in row['contributions'])
    for invalid in (dict(periodic=False),dict(sources=[first,first]),
                    dict(receivers=[dict(receiver,couplings=[link])]),dict(receivers=[]),
                    dict(sources=[first]*7),dict(sources=[dict(first,frequency_kHz=0.), second])):
        try:
            solve_waveform(dict(cfg,**invalid))
        except ValueError:
            continue
        raise AssertionError(invalid)
    print('PASS multi-source loading, cancellation, phase shift and input boundaries')


def checks():
    import engine
    routed = engine.run({'signal_integrity': BASE})
    assert routed == {'signal_integrity': solve()}
    assert engine.LAST_FIELD_BYTES is None
    for invalid in ({'signal_integrity': []},
                    {'signal_integrity': {'action': 'unknown'}},
                    {'signal_integrity': BASE, 'electrical': {'enabled': True}}):
        try:
            engine.run(invalid)
        except ValueError:
            continue
        raise AssertionError(invalid)
    for load in (50., 1000.):
        r = solve(receiver_ohm=load)
        # Independent single-edge reference including mutual and ground terms.
        tau = load*20.2e-3
        a = 1.-math.exp(-50./tau)
        target = (load*.2*24/50+20)*a+10*(1-tau*a/50)
        assert abs(r['sample_mV']-target) < 1e-9
        print('Combined at 50 ns, R', load, 'mV', r['sample_mV'])
    c = solve(transfer_mOhm=0., mutual_nH=0.)
    # Capacitive-only first crossing and duration on both isolated edges.
    expected_first = -20.2*math.log1p(-50./96.)
    expected_stop = 50.+20.2*math.log(c['peak_abs_mV']/50.)
    assert abs(c['first_exceeded_ns']-expected_first) < 1e-10
    assert abs(c['over_limit_ns']-2*(expected_stop-expected_first)) < 1e-8
    print('Capacitive crossing ns, duration ns', c['first_exceeded_ns'], c['over_limit_ns'])

    # A signed ramp opposing the mutual term produces an interior extremum.
    p = solve(transfer_mOhm=-3., cm_pF=0., mutual_nH=.2, sample_ns=0.)
    extremum = 20.*math.log1p(20./6.)
    assert min(abs(x-extremum) for x in p['time_ns']) < 1e-10
    assert abs(p['max_mV']-(20.-.3*extremum)) < 1e-9
    reverse = solve(swing_V=-24., current_A=-5.)
    normal = solve()
    np.testing.assert_allclose(reverse['total_mV'], -np.asarray(normal['total_mV']), atol=1e-12)
    zero = solve(periodic=True, cm_pF=0., mutual_nH=0., transfer_mOhm=0.)
    assert zero['peak_abs_mV'] == 0. and zero['first_exceeded_ns'] is None and not zero['over_limit_ns']
    equality = solve(cm_pF=0., transfer_mOhm=0., mutual_nH=.2, limit_mV=20.)
    assert equality['first_exceeded_ns'] is None and not equality['over_limit_ns']
    shifted_reference()
    filter_checks()
    multi_checks()
    for bad in (dict(rise_ns=0), dict(periodic=1), dict(delay_ns=-1),
                dict(sample_ns=51000), dict(receiver_ohm=math.nan), dict(cm_pF=-.1),
                dict(transfer_mOhm=True), dict(frequency_kHz=1e5), dict(duty_pct=0),
                dict(filter_ohm=-10.), dict(filter_pF=-.1), dict(filter_extra_pF=1e8), dict(filter_cap_side='out'),
                dict(coupling_before_pct=101.)):
        try:
            solve(**bad)
        except ValueError:
            continue
        raise AssertionError(bad)
    print('PASS waveform, polarity, extrema, threshold, periodic wrap and invalid inputs')


if __name__ == '__main__':
    checks()
