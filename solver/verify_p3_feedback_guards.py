"""Exercise coupled fixture, rejected accelerated trials and cold-request isolation."""
from copy import deepcopy
from time import perf_counter
from unittest.mock import patch

import numpy as np
from numpy.testing import assert_allclose
from scipy import optimize, sparse

import engine
from adaptive import job_cache, independent_feedback as feedback
from adaptive.nonmatching_session import IndependentSession
from verify_p3_dc_feedback import fixture
from verify_p3_job_cache import board


def comparison():
    # Single-node positive feedback, far from the zero denominator.
    # Evaluate public SciPy alternatives on a bounded, synthetic reference.
    def run(x):
        return x-25.*(1.+.004*x)

    for method in (optimize.anderson,optimize.newton_krylov):
        calls = []
        def counted(x):
            calls.append(float(x[0]))
            return run(x)
        temp = method(counted,np.zeros(1),f_tol=1.e-10,maxiter=50)
        assert_allclose(temp,[25./.9],atol=1.e-9)
        print('PASS scalar',method.__name__,len(calls),'residual evaluations',run(temp))
    K = sparse.eye(1,format='csr')
    def physical(x):
        return K,np.ones(1),25.*(1.+.004*x),{}
    def solve(rhs, **overrides):
        options = dict(ambient=25.,limit=350.,tol_t=1.e-8,tol_p=1.e-9,relax=.5,max_iter=80,
                       accelerate=True)
        return feedback.iterate(np.ones(1),None,None,rhs,lambda K,q:q,**(options|overrides))
    a,_,fast = solve(physical)
    b,_,slow = solve(physical,accelerate=False)
    assert_allclose(a,b,rtol=1.e-8)
    assert fast['accepted_accelerations'] and fast['iterations'] < slow['iterations']
    print('PASS scalar iterations',slow['iterations'],fast['iterations'])
    for slope in (1.,1.01):
        try:
            solve(lambda x:(K,np.ones(1),25.+slope*x,{}))
        except ValueError:
            continue
        raise AssertionError('nonphysical branch accepted')


def combined(relax=.5):
    d = fixture(via=True,pulse=True)
    d['nonlinear'].update(copperK=dict(enabled=True,level=2),radiation=dict(enabled=True),
                          convectionInputMode='conv_only',relax=relax)
    d['packages'] = {'Q':[[1.,.03]]}
    d['nonlinear']['powerModels'] = {'Q':dict(kind='mos_split',pCond=.02,pSw=.005)}
    return d


def replay(d):
    states = []
    solve = IndependentSession.solve
    def capture(session, *args, **kwargs):
        out = solve(session,*args,**kwargs)
        m = session.model
        dt = kwargs.get('dt')
        assert_allclose(m.K@np.ones_like(m.g), m.g, atol=1.e-10)
        storage = 0. if dt is None else m.C*(out.rise-(states[-1] if len(states)>1 else 0.))/dt
        residual = m.K@out.rise+storage-m.power
        assert max(abs(residual)) <= 1.e-7
        states.append(out.rise.copy())
        return out
    start = perf_counter()
    with job_cache.job('joint','p3'), patch.object(IndependentSession,'solve',capture):
        r = engine.run(deepcopy(d))
    st = r['independent_thermal']
    diag = st['job_cache']
    assert not any(diag[k] for k in ('retained','mesh_reused','factor_reused','assembly_reused'))
    assert not st['fallback'] and st['peak_energy_error_J'] < 1.e-7
    rows = st['feedback']['frames']
    supplied = elapsed = 0.
    for f in rows[1:]:
        supplied += f['total_W']*f['dt_s']
        elapsed += f['dt_s']
        assert_allclose([f['t_s'], f['input_J'], f['stored_J']+f['rejected_J']],
                        [elapsed,supplied,supplied], rtol=1.e-7,atol=1.e-10)
        assert f['energy_error_J'] < 1.e-7
    for f in rows:
        assert f['kcl_error_A'] < 1.e-7 and f['power_error_W'] < 1.e-7
        assert f['total_W'] == f['joule_W']+f['source_W'][0]
        assert f['via_W'] > 0
    assert_allclose(r['z'][0],0.)
    print('PASS coupled',d['nonlinear']['relax'],'wall s',perf_counter()-start,
          'iterations',[f['iterations'] for f in rows],
          'accelerations',[f['accepted_accelerations'] for f in rows],
          'peak energy error J',st['peak_energy_error_J'])
    return np.array(states)


def exercise():
    comparison()
    for k in range(2):
        with job_cache.job('joint','p3'):
            fixed = engine.run(board(True))['independent_thermal']['job_cache']
            assert fixed['mesh_reused']==bool(k)
    a = replay(combined())
    b = replay(combined(1.))
    assert_allclose(a,b,rtol=1.e-7,atol=1.e-8)
    assert_allclose(replay(combined()),a,rtol=1.e-9,atol=1.e-10)
    print('PASS damped Anderson / plain Picard difference K',max(abs((a-b).ravel())))
    with job_cache.job('joint','p3'):
        assert not engine.run(board(True))['independent_thermal']['job_cache']['mesh_reused']
    for opt in (dict(maxIter=1),dict(autoNaturalConv=True),dict(tolT=float('nan')),
                dict(powerModels={'Q':dict(kind='unsupported')}),
                dict(powerModels={'Q':dict(kind='mos_split',voltage=1.)}),
                dict(powerModels={'Q':dict(kind='mos_split',alpha=0.,pCond=-1.)})):
        d = combined()
        d['nonlinear'].update(opt)
        try:
            with job_cache.job('joint','p3'):
                engine.run(d)
        except ValueError:
            assert engine.LAST_FIELD_BYTES is None
        else:
            raise AssertionError(opt)
    with patch.object(feedback, 'iterate',side_effect=InterruptedError):
        try:
            with job_cache.job('joint','p3'):
                engine.run(combined())
        except InterruptedError:
            assert engine.LAST_FIELD_BYTES is None
        else:
            raise AssertionError('cancel ignored')
    assert_allclose(replay(combined()),a,rtol=1.e-9,atol=1.e-10)
    print('PASS rejected requests, interrupt, retry, linear and nonlinear isolation')


if __name__ == '__main__':
    try:
        exercise()
    finally:
        job_cache.clear()
