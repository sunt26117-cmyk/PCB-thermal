"""P3 signed DC guard, resource lifecycle and public API counterexamples."""
from copy import deepcopy
from unittest.mock import patch

import numpy as np
from numpy.testing import assert_allclose
from scipy.sparse import eye

import engine
from adaptive import independent_dc as dc, job_cache
from adaptive.independent_feedback import iterate
from electrical.dc import Circuit
from electrical import multinet
from verify_p3_dc_feedback import fixture
from verify_p3_multinet_oracle import strips
from verify_submodel import _gerber_rect, _wrap_gerber


def solve(data):
    with job_cache.job('multi-electrical','p3'):
        r = engine.run(deepcopy(data))
    st = r['independent_thermal']
    assert not st['fallback']
    assert not any(st['job_cache'][k] for k in ('retained','mesh_reused','factor_reused'))
    return r, st['feedback']['frames']


def reject(d, expected, exc=ValueError):
    try:
        solve(d)
    except exc as error:
        assert expected in str(error), (expected,error)
        assert engine.LAST_FIELD_BYTES is None
        print('PASS reject',str(error)[:96])
    else:
        raise AssertionError('accepted '+expected)


def guard_inputs():
    d = fixture(via=True)
    main = d['independent_thermal']['dc']
    main['ports'][1]['layer'] = 1
    # Disjoint ports on different layers still share a barrel. Even a
    # disabled second network must not silently alias the active copper.
    main['additional_networks'] = [dict(name='another',current_A=0.,
                                       ports=[dict(p,layer=2) for p in main['ports']])]
    reject(d,'同一连通网络')
    d = strips((0.,-3.))
    a = d['independent_thermal']['dc']
    a['ports'][1]['layer'] = 2
    reject(d,'未导通')
    d = strips()
    a = d['independent_thermal']['dc']
    b = a['additional_networks'][0]
    b['ports'][1] = dict(b['ports'][0])
    reject(d,'重叠')
    reject(strips((0.,0.)),'至少一路')
    for values, reason in [
        (dict(current_A=False),'有限'), (dict(current_A=float('nan')),'有限'),
        (dict(current_A=-1.e-11),'1 nA'),(dict(current_A=1.e7),'有限'),
        (dict(current_profile=[dict(time_s=0,scale=1)]),'附加网络'), (dict(voltage_V=1.),'附加网络'),
        (dict(alpha_per_K=.1),'附加网络'), (dict(name=' A '),'网络名'),
        (dict(name=' '),'网络名'), (dict(ports=[]),'入口'), (dict(return_mode='free'),'出口'),
        (dict(return_mode='split'),'份额'), (dict(current_A=-200.),'失控')]:
        d = strips()
        d['independent_thermal']['dc']['additional_networks'][0].update(values)
        reject(d,reason)
    d = strips()
    d['independent_thermal']['dc']['additional_networks'] *= 8
    reject(d,'8 路')
    d = strips()
    d.update(runMode='multistage',multistage=[dict(t=t,powers={'Q':.1}) for t in (0.,1.)])
    reject(d,'多段')
    with patch.object(dc,'constant_members',side_effect=lambda topo,cfg,**kw:
                      multinet.constant_members(topo,cfg,max_pixels=700)):
        reject(strips(),'活跃像素',MemoryError)
    check = dc.memory.check_desktop_growth
    with patch.object(dc.memory,'check_desktop_growth',
                      side_effect=lambda tag,*a,**kw: (False,None) if tag=='p3_electrical'
                      else check(tag,*a,**kw)):
        reject(strips(),'投影超过',MemoryError)


def eight():
    d = fixture(pixel=.1)
    d['sources'] = []
    names = [f'N{j}' for j in range(8)]
    d['files'][0]['text'] = d['files'][1]['text'] = _wrap_gerber(
        [_gerber_rect(0,y-.5,12,y+.5) for y in (1.,3.,5.,7.)])
    rows = []
    for j,name in enumerate(names):
        ports = [dict(layer=1+j//4,x_mm=x,y_mm=1.+2*(j%4),w_mm=.4,h_mm=1.) for x in (.2,11.8)]
        rows.append(dict(name=name,current_A=(-1)**j*j/4.,ports=ports))
    d['independent_thermal']['dc'].update(rows[0],additional_networks=rows[1:])
    r,(f,) = solve(d)
    assert f['source_W']==[] and f['networks'][0]['resistance_ohm'] is None
    assert [n['name'] for n in f['networks']]==names
    assert_allclose(f['total_W'], sum(n['terminal_W'] for n in f['networks']),rtol=1.e-9)
    assert 'port_A' not in f and 'port_V' not in f
    d['independent_thermal']['dc'].update(rows[-1],additional_networks=rows[:-1])
    rr,(ff,) = solve(d)
    assert_allclose(rr['steady'],r['steady'],atol=1.e-10)
    assert_allclose(ff['joule_W'],f['joule_W'],rtol=1.e-9)
    print('PASS eight networks incl. primary off, no device, reordered inputs',f['joule_W'])


def isolation():
    d = strips((5.,-2.),steps=4)
    d['packages'] = {'Q':[[1.,.01],[2.,.02]]}
    d['nonlinear'].update(powerModels={'Q':dict(kind='mos_split',pCond=.012,pOther=.003)},
                          copperK=dict(enabled=True,level=2),radiation=dict(enabled=True),
                          convectionInputMode='conv_only',relax=.5)
    calls = []
    original = dc._Member.load
    def stop(m, T):
        calls.append(m)
        if len(calls)==2:
            raise InterruptedError('cancel second network')
        return original(m,T)
    with patch.object(dc._Member,'load',stop):
        reject(d,'cancel second',InterruptedError)
    assert len(calls)==2 and all(m.c._factor is None and m.c.wall is None for m in calls)
    solves = {}
    original_voltage = Circuit.unit_voltage
    def record(c, resistance):
        same = np.array_equal(c._last_resistance,resistance)
        prev = c._factor
        out = original_voltage(c,resistance)
        if prev is not None:
            assert (prev is c._factor) == same
        solves.setdefault(c.cfg['name'],[]).append((c,same))
        return out
    with patch.object(Circuit,'unit_voltage',record):
        r,frames = solve(d)
    assert set(solves)=={'A','B'}
    for seq in solves.values():
        assert len({id(c) for c,_ in seq})==1 and sum(not same for _,same in seq)>2
        assert seq[0][0]._factor is None
    for row in frames:
        assert_allclose(row['total_W'],row['terminal_W']+row['source_W'][0],atol=1.e-10)
        assert_allclose(row['source_W'][0],.015+.012*.004*(row['temperatures_C'][0]-25.),atol=1.e-10)
    assert frames[-1]['energy_error_J']<1.e-7
    rr,_ = solve(d)
    for key in ('z','steady','aux','aux_steady'):
        assert_allclose(rr[key],r[key],atol=1.e-10)
    print('PASS cancel, per-network refactor, retry, MOS/Cauer/k(T)/radiation',
          frames[-1]['energy_error_J'],{k:len(v) for k,v in solves.items()})


def weak():
    # Same total, same spatial injection, but not the same power per circuit.
    # A tiny rail must still converge even next to a large one.
    def evaluate(x):
        tiny = 1.e-7 + 1.e-9*x[0]
        return eye(1),np.ones(1),np.ones(1),dict(joule_W=1.,
                networks=[dict(joule_W=1.-tiny),dict(joule_W=tiny)])
    _,_,summary = iterate(np.ones(1),None,None,evaluate,lambda K,q:q,ambient=25.,
                          limit=350.,tol_t=2.,tol_p=.001,relax=1.,max_iter=3)
    assert summary['iterations']==2
    print('PASS weak-rail convergence despite identical summed heat')


if __name__ == '__main__':
    guard_inputs()
    eight()
    isolation()
    weak()
