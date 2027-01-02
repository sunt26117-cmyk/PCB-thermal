"""Synthetic electrothermal oracles for P3. No measured device characteristics.

The iteration tests use independent source/circuit laws and tiny dense linear
steps. The production tests import uniform Gerber planes. Their exact reduced
thermal problem follows from symmetry, separately from P3 mesh assembly.
"""
from copy import deepcopy
from math import expm1, sqrt

import numpy as np
from numpy.testing import assert_allclose
from scipy.optimize import brentq, root
from scipy.sparse import csr_matrix

import engine
from verify_p3_enclosure_oracle import fixture, matrix as shell_matrix


def exercise(K, C, law, previous=None, dt=None, **overrides):
    from adaptive.independent_feedback import iterate

    def evaluate(rise):
        q = law(rise)
        return (csr_matrix(K), K.sum(axis=1), q,
                dict(source_W=q.tolist(), joule_W=0., temperatures_C=(25.+rise).tolist()))

    def linear(matrix, q):
        A = matrix.toarray()
        if dt is not None:
            A += np.diag(C/dt)
            if previous is not None:
                q = q+C*previous/dt
        return np.linalg.solve(A, q)

    options = dict(ambient=25., limit=200., tol_t=1.e-10, tol_p=1.e-11,
                   relax=1., max_iter=100)
    x, meta, metrics = iterate(C, previous, dt, evaluate, linear, **(options | overrides))
    assert metrics['iterations'] >= 1 and 0. <= metrics['balance_W'] < 1.e-7
    assert 0. <= metrics['residual_W'] < 1.e-7
    watts = law(x)
    assert_allclose(meta['source_W'], watts, rtol=1.e-8, atol=1.e-10)
    stored = 0. if dt is None else C*(x if previous is None else x-previous)/dt
    assert_allclose(K@x+stored, watts, rtol=1.e-8, atol=1.e-10)
    return x


def rejected(fn):
    try:
        fn()
    except ValueError:
        return
    raise AssertionError('Unphysical or unresolved model was accepted')


def one_node():
    # Resistive heater, constant source current or constant terminal voltage.
    r0, alpha, amps, rth, cap = .05, .004, 5., 20., .2
    volts = amps*r0
    p = amps**2*r0
    loop = p*rth*alpha
    K, C = np.array([[1/rth]]), np.array([cap])

    def constant_i(x):
        return amps**2*r0*(1.+alpha*x)

    def constant_v(x):
        return volts**2/(r0*(1.+alpha*x))

    expected_i = p*rth/(1.-loop)
    expected_v = 2.*p*rth/(1.+sqrt(1.+4.*loop))
    xi = exercise(K, C, constant_i)
    xv = exercise(K, C, constant_v, relax=.65)
    assert_allclose(xi, [expected_i], rtol=1.e-9)
    assert_allclose(xv, [expected_v], rtol=1.e-9)
    assert xv[0] < p*rth < xi[0]
    # Exactly zero and negative steady denominators, plus a deliberately
    # exhausted iteration budget on a stable physical load.
    for gain in (1., 1.01):
        rejected(lambda: exercise(K, C, lambda x: p+gain*x/rth))
    rejected(lambda: exercise(K, C, constant_i, max_iter=1))
    rejected(lambda: exercise(K, C, constant_i, limit=40.))
    # An oscillating map with a large temperature error must not pass.
    rejected(lambda: exercise(K, C, lambda x: p-x/rth, max_iter=10))
    rejected(lambda: exercise(K, C, constant_i, ambient=-273.15))
    rejected(lambda: exercise(K, C, constant_i, dt=0.))
    rejected(lambda: exercise(K, C, lambda x: np.array([np.nan])))
    errors = []
    total = 3.2
    exact = -expected_i*expm1(-total*(1.-loop)/(cap*rth))
    for n in (4, 8, 16, 32):
        dt = total/n
        x = None
        for _ in range(n):
            x = exercise(K, C, constant_i, previous=x, dt=dt)
        assert_allclose(x, [expected_i*(1.-(1.+dt*(1.-loop)/(cap*rth))**(-n))],
                        rtol=1.e-9)
        errors.append(float(abs(x[0]-exact)))
    ratios = np.array(errors[:-1])/errors[1:]
    assert ((ratios > 1.8) & (ratios < 2.1)).all(), ratios
    print('PASS fixed I / fixed V rises K', xi[0], xv[0], 'unstable cases, BE errors K', errors)


def parallel_circuit():
    # Two traces in parallel followed by one series barrel. This oracle tests
    # iteration with changing current division, not production CAD extraction.
    K = np.array([[.093, -.025, -.018], [-.025, .061, -.016], [-.018, -.016, .058]])
    C = np.array([.2, .1, .08])
    R = np.array([.048, .063, .011])
    current, alpha = 5., .00393

    def law(x):
        resistances = R*(1.+alpha*x)
        traces = 1./resistances[:2]
        amps = current*traces/traces.sum()
        return resistances*np.r_[amps,current]**2

    previous = None
    oracle = np.zeros(3)
    for dt in (None, .05, .2, .3, .175):
        # Independent unknowns are three rises and the common trace voltage.
        # Branch KCL and thermal balance are solved simultaneously by MINPACK.
        def equations(y):
            x, v = y[:3], y[3]
            a,b,c = R*(1.+alpha*x)
            storage = 0. if dt is None else C*(x-oracle)/dt
            return np.r_[K@x+storage-[v*v/a,v*v/b,c*current**2], v/a+v/b-current]

        ref = root(equations, np.r_[oracle,.14], tol=1.e-11)
        assert ref.success and max(abs(equations(ref.x))) < 1.e-10
        x = exercise(K, C, law, previous=previous, dt=dt)
        assert_allclose(x, ref.x[:3], atol=1.e-9, rtol=1.e-9)
        assert_allclose(law(x).sum(), current*(ref.x[3]+current*R[2]*(1.+alpha*x[2])),
                        rtol=1.e-9)
        if dt is not None:
            oracle = ref.x[:3]
            previous = x
    print('PASS parallel traces and barrel, KCL, I*V, warm redistribution and unequal dt')


def dual():
    d = fixture('bare')
    d.update(pads=[], bottom=110., steps=4, heat=3., ambient=37.,
             sources=[['Q',1,6,4,12,8,.18], ['R',2,6,4,12,8,.11]],
             packages=dict(Q=[[1.5,.08]], R=[[2.4,.05]]))
    # The GUI's MOS loss split has conduction/switching/other watts at Tref.
    # Operand order is deliberately opposite the ordered source vector.
    d['nonlinear'].update(enabled=True, relax=1., tolT=1.e-9, tolP=1.e-10,
                          maxIter=100, tLimitC=175., powerModels={
        'R':dict(enabled=True, kind='mos_split', tempNode='Junction', pCond=.09,
                 pSw=.015, pOther=.005, alpha=.006, tRef=25., krTable=[]),
        'Q':dict(enabled=True, kind='mos_split', tempNode='Junction', pCond=.15,
                 pSw=.02, pOther=.01, alpha=.001, tRef=25.,
                 krTable=[[-25.,.8],[25.,1.],[125.,1.4]])})
    return d


def reduced():
    # Full copper on both sides, adiabatic edges. Uniform heating means no
    # lateral heat flow and spatially constant top and bottom temperatures.
    area, gap, foil = 96.e-6, .93e-3, 35.e-6
    cap = area*(gap*.5*1850*1100+foil*8960*385)
    gt = area/(1./80.+foil/(2*398.))
    gb = area/(1./110.+foil/(2*398.))
    z, q, r = area*.3/gap, 1./1.5, 1./2.4
    K = np.array([[gt+z+q,-z,-q,0.],[-z,gb+z+r,0.,-r],
                  [-q,0.,q,0.],[0.,-r,0.,r]])
    return K, np.array([cap,cap,.08,.05])


def target(ambient, baseline, dt=None, previous=None, *, nodes=(2,3)):
    # Eliminate the affine junction feedback exactly into the conductance
    # matrix. Fixed switching and other losses have zero slope. A scheduled
    # absolute wattage preserves only the device's reference conduction share.
    K, C = reduced()
    slopes = np.array(baseline)*[.004*.15/.18, .006*.09/.11]
    b = np.r_[0.,0.,np.array(baseline)+slopes*(ambient-25.)]
    A = K.copy()
    A[[2,3],list(nodes)] -= slopes
    if dt is not None:
        A += np.diag(C/dt)
        b += C*previous/dt
    x = np.linalg.solve(A,b)
    return x, np.array(baseline)+slopes*(x[list(nodes)]+ambient-25.)


def check_dual(d, segments, *, nodes=(2,3)):
    r = engine.run(deepcopy(d))
    stats = r['independent_thermal']
    frames = stats['feedback']['frames']
    assert stats['active'] and not stats['fallback']
    assert r['aux_names'] == ['Tj_Q','Tj_R']
    K, C = reduced()
    assert_allclose(stats['capacity_J_K'], C.sum(), rtol=1.e-10)
    ambient = d['ambient']
    schedule = d['runMode']=='multistage'
    avg = (sum(t*np.array(p) for t,p in segments)/sum(t for t,_ in segments)
           if schedule else np.array([.18,.11]))
    steady, p = target(ambient, avg, nodes=nodes)
    actual = np.r_[r['steady'][0],r['aux_steady'][0]]
    assert_allclose(actual, steady, rtol=1.e-7, atol=1.e-8)

    def check_frame(f, x, watts):
        assert_allclose(f['source_W'], watts, rtol=1.e-7, atol=1.e-9)
        assert_allclose(f['temperatures_C'], x[list(nodes)]+ambient, rtol=1.e-8, atol=1.e-7)
        assert f['joule_W']==0 and f['iterations'] >= 1
        assert max(abs(f['balance_W']), abs(f['residual_W'])) < 1.e-7

    check_frame(frames[0], steady, p)
    assert_allclose(r['power_W'], [p.sum()], rtol=1.e-7, atol=1.e-9)
    assert_allclose(K@actual, np.r_[0.,0.,p], atol=1.e-8, rtol=1.e-7)
    assert len(frames)==1+len(segments)*d['steps']
    worst = max(abs(actual-steady))
    if segments:
        trace = np.c_[np.array(r['z'])[:,0,:], np.array(r['aux'])[:,0,:]]
        assert_allclose(trace[0],0.,atol=1.e-12)
        x = np.zeros(4)
        i = 0
        t = energy = 0.
        supplied = np.zeros(2)
        for duration, base in segments:
            dt = duration/d['steps']
            for _ in range(d['steps']):
                t += dt
                i += 1
                x, watts = target(ambient, base, dt, x, nodes=nodes)
                assert_allclose(r['t'][i], t, atol=1.e-12, rtol=0.)
                assert_allclose(trace[i], x, rtol=1.e-7, atol=1.e-8)
                worst = max(worst,max(abs(trace[i]-x)))
                check_frame(frames[i], x, watts)
                energy += dt*(watts.sum()-K.sum(axis=0)@trace[i])
                supplied += dt*watts
                if schedule:
                    step = stats['schedule']['steps'][i-1]
                    assert_allclose(step['source_W'], watts, rtol=1.e-7, atol=1.e-9)
                    assert_allclose(step['input_J'], supplied.sum(), rtol=1.e-7, atol=1.e-9)
                    assert_allclose(step['stored_J'], energy, rtol=1.e-7, atol=1.e-9)
                assert_allclose(C@trace[i], energy, rtol=1.e-7, atol=1.e-9)
        if schedule:
            profile = stats['schedule']
            assert_allclose(profile['reference_energy_J'], t*avg, atol=1.e-12)
            assert_allclose(profile['energy_J'], supplied, rtol=1.e-7, atol=1.e-9)
            assert_allclose(profile['total_J'], supplied.sum(), rtol=1.e-7, atol=1.e-9)
            assert abs(profile['total_J']-profile['reference_total_J']) > 1.e-4
    kinds = [d['nonlinear']['powerModels'][k]['kind'] for k in ('Q','R')]
    print('PASS two Cauer devices', kinds, nodes, d['runMode'], 'pitch', d['independent_thermal']['pitch_mm'],
          'max error K', worst)
    return actual


def other_models():
    d = dual()
    d.update(runMode='steady')
    models = d['nonlinear']['powerModels']
    for ambient in (-15., 75.):
        d['ambient'] = ambient
        check_dual(d, [])
    d['ambient'] = 37.
    # Same affine equations but one feedback sensor on the copper. The
    # associated power still has to enter the junction, exactly once.
    models['Q'] = dict(kind='alpha', p0=.18, alpha=.004*.15/.18, tRef=25., tempNode='Pad')
    models['R'] = dict(kind='beta', p0=.11, beta=.00054, tRef=25., tempNode='Junction')
    check_dual(d, [], nodes=(0,3))
    models['R'] = dict(kind='power_table', powerTable=[[25.,.11],[125.,.164]],
                       tRef=25., tempNode='Junction')
    check_dual(d, [], nodes=(0,3))
    for ambient in (140., 0.):
        rejected(lambda: engine.run(dict(deepcopy(d), ambient=ambient)))
    for patch in (dict(maxIter=1), dict(runawayTempC=45.), dict(autoNaturalConv=True)):
        invalid = deepcopy(d)
        invalid['nonlinear'].update(patch)
        rejected(lambda: engine.run(invalid))
    rejected(lambda: engine.run(dict(dual(), ambient=140.)))
    print('PASS temperature ranges, limits, unsupported boundary and nonconvergence')


def radiative():
    # Use fourth powers of absolute temperatures independently of the
    # secant conductance in the production solver. Two fully exposed,
    # identical faces of the adiabatic-edged board have the same rise.
    d = fixture('bare')
    d.update(top=10., bottom=10., pads=[], runMode='steady', ambient=33.,
             sources=[['Q',1,6,4,12,8,.04],['R',2,6,4,12,8,.04]])
    controls = dict(enabled=True, convectionInputMode='conv_only', relax=1.,
                    tolT=1.e-8, tolP=1.e-9, maxIter=100,
                    radiation=dict(enabled=True, emissivity=.83))
    d['nonlinear'].update(controls)
    a_sigma = 96.e-6*.83*5.670374419e-8
    ambient = 273.15+d['ambient']
    film = 96.e-6/(1./10+35.e-6/(2*398.))
    exact = brentq(lambda x: film*x+a_sigma*((ambient+x)**4-ambient**4)-.04, 0., 70.)
    result = engine.run(deepcopy(d))
    assert_allclose(result['steady'][0], [exact,exact], rtol=1.e-7)
    assert result['independent_thermal']['solves'][0]['numeric_builds'] > 2
    d['nonlinear']['convectionInputMode'] = 'combined'
    rejected(lambda: engine.run(d))

    # Full top surface covered by a TIM with dynamic block. Only the lower
    # copper radiates to the inside wall, returning exactly the opposite heat.
    d = fixture('metal', dynamic=True, deduct=True)
    d.update(packages=dict(Q=[[1.5,.12]]), steps=4, heat=1.)
    d['nonlinear'].update(controls)
    names, C, K = shell_matrix(d)
    wall = 2+names.index('Shell_in')
    q = np.zeros_like(C)
    q[2] = .25
    direction = np.zeros_like(C)
    direction[1], direction[wall] = 1., -1.
    ambient = 273.15+d['ambient']
    r = engine.run(deepcopy(d))
    assert names == r['aux_names']
    steady = np.r_[r['steady'][0],r['aux_steady'][0]]
    trace = np.c_[np.array(r['z'])[:,0,:], np.array(r['aux'])[:,0,:]]
    assert_allclose(trace[0],0.,atol=1.e-12)
    previous = np.zeros_like(C)
    dt = .25
    worst = 0.
    for i,x in enumerate([steady,*trace[1:]]):
        def balance(y):
            radiation = a_sigma*((ambient+y[1])**4-(ambient+y[wall])**4)
            storage = C*(y-previous)/dt if i else 0.
            return K@y+direction*radiation+storage-q

        ref = root(balance, previous, tol=1.e-10)
        assert max(abs(balance(ref.x))) < 1.e-10
        assert_allclose(x,ref.x,rtol=2.e-7,atol=1.e-8)
        assert max(abs(balance(x))) < 1.e-7
        worst = max(worst,max(abs(x-ref.x)))
        if i:
            previous = ref.x
    print('PASS radiation to ambient K', exact, 'metal shell with TIM and Cauer max error K', worst)


def production():
    d = dual()
    d.update(runMode='steady')
    steady = check_dual(d, [])
    legacy = engine.run({k:deepcopy(v) for k,v in d.items() if k!='independent_thermal'})
    old = np.r_[legacy['steady'][0],legacy['aux_steady'][0]]
    # Different through-thickness discretizations. Independent reference above
    # is the accuracy check, this is just an inter-solver agreement check.
    assert_allclose(steady, old, atol=.001, rtol=0.)
    print('PASS legacy steady difference K',max(abs(steady-old)))
    d.update(runMode='pulse')
    check_dual(d, [(3., [.18,.11])])
    d['independent_thermal']['pitch_mm'] = .8
    check_dual(d, [(3., [.18,.11])])
    segments = [(.25, [.24,.02]), (.5, [0.,.33]), (.125, [0.,0.])]
    d.update(runMode='multistage', multistage=[
        dict(t=0., powers={'R':.02,'Q':.24}), dict(t=.25, powers={'Q':0.,'R':.33}),
        dict(t=.75, powers={'Q':0.,'R':0.}), dict(t=.875, powers={'Q':45.,'R':25.})])
    check_dual(d, segments)


if __name__ == '__main__':
    one_node()
    parallel_circuit()
    production()
    other_models()
    radiative()
