"""Independent signed port waveform checks through engine.run, synthetic Gerbers.

The reference shares the thermal mesh and interpolation, but builds the copper
lattices from dimensions without Circuit, topology, or production waveform code.
Two-point Gauss integration of instantaneous electrical solves is exact for
linear currents at each implicit thermal state, including all mixed products.
"""
from copy import deepcopy
import json
from unittest.mock import patch

import numpy as np
from numpy.testing import assert_allclose
from scipy import sparse as sp
from scipy.sparse.linalg import splu

import engine
from adaptive.hybrid_fem import sampling
from adaptive.independent_board import _geometry
from adaptive.nonmatching_direct import build_independent
from adaptive.nonmatching_session import IndependentSession
from verify_p3_multinet_oracle import strips


def board(alpha=0.):
    d = strips(steps=4, alpha=alpha)
    a = d['independent_thermal']['dc']
    b = a['additional_networks'][0]
    # Three full-width bars on A. On B the two isolated returns face one
    # full-width input. Fixed shares are deliberately unrelated to the drives.
    for net in (a,b):
        del net['current_A']
        net['return_mode'] = 'split'
        p, q = net['ports']
        if net is a:
            net['ports'] = [p, dict(q, share=.8), dict(q, x_mm=6., share=.2)]
        else:
            net['ports'] = [p, dict(q, share=.3, y_mm=3., h_mm=2.),
                            dict(q, share=.7, y_mm=5., h_mm=2.)]
    a['waveform'] = dict(mode='ports', interpolation='linear',
        points=[[0.,4.,-2.,-2.], [.25,-4.,2.,2.], [.375,0.,0.,0.],
                [.5,0.,0.,0.], [.75,0.,2.,-2.], [1.,0.,-2.,2.]])
    b['waveform'] = dict(mode='ports', interpolation='left_hold',
        points=[[0.,1.,-3.,2.], [.3125,-1.,3.,-2.], [.625,0.,-2.,2.],
                [.6875,0.,0.,0.], [1.,0.,0.,0.]])
    return d


def quadrature(wave, lo, hi):
    points = np.asarray(wave['points'])
    t = points[:,0]
    breaks = np.r_[lo,t[(t>lo) & (t<hi)],hi]
    half = np.diff(breaks)/2
    mid = breaks[:-1]+half
    times = np.r_[mid-half/np.sqrt(3), mid+half/np.sqrt(3)]
    weights = np.tile(half/(hi-lo),2)
    if wave['interpolation']=='linear':
        currents = np.array([np.interp(times, t, col) for col in points.T[1:]])
    else:
        currents = points[np.searchsorted(t,times)-1,1:].T
    assert_allclose(currents.sum(axis=0),0.,atol=1.e-14)
    return weights, currents


def lattice(model, d, k, net):
    dc = d['independent_thermal']['dc']
    width = (2.,4.)[k]
    pitch = dc['pixel_mm']
    nx, ny = round(12./pitch),round(width/pitch)
    x,y = np.meshgrid((np.arange(nx)+.5)*pitch,4.-width/2+(np.arange(ny)+.5)*pitch)
    xy = np.c_[x.ravel(),y.ravel()]
    sample = sampling(model.meshes[k],xy) @ model.maps[k]
    cells = np.arange(nx*ny).reshape(ny,nx)
    pairs = np.vstack([np.c_[cells[:,:-1].ravel(),cells[:,1:].ravel()],
                       np.c_[cells[:-1].ravel(),cells[1:].ravel()]])
    B = sp.csr_matrix((np.tile([1.,-1.],len(pairs)),pairs.ravel(),
                       np.arange(0,2*len(pairs)+1,2)),shape=(len(pairs),nx*ny))
    # Collapse the contact pixels of each ideal electrode. Ground OUT1 only.
    ids = np.arange(nx*ny)+3
    for i,p in enumerate(net['ports']):
        mask = np.abs(xy-[p['x_mm'],p['y_mm']]) < [.5*p['w_mm'],.5*p['h_mm']]
        ids[mask.all(axis=1)] = i
    labels, group = np.unique(ids,return_inverse=True)
    assert list(labels[:3])==[0,1,2]
    ties = sp.eye(len(labels),format='csr')[group]
    E = B @ ties
    free = labels!=1
    mean = abs(B)*.5
    r0 = dc['rho_ohm_m']/(d['cu'][k]*1.e-6)

    def solve(rise, drive):
        weights, amps = drive
        T = d['ambient']+sample@rise
        g = 1./(r0*(1.+dc['alpha_per_K']*(mean@T-dc['reference_C'])))
        graph = E.T @ sp.diags(g) @ E
        rhs = np.zeros((len(labels),len(weights)))
        rhs[:3] = amps
        v = np.zeros_like(rhs)
        v[free] = splu(graph[free][:,free].tocsc()).solve(rhs[free])
        assert_allclose(graph@v,rhs,atol=2.e-10)
        loss = g * (np.square(E@v) @ weights)
        watts = float(np.sum(amps*v[:3],axis=0) @ weights)
        heat = sample.T @ (mean.T @ loss)
        assert_allclose(heat.sum(),watts,atol=1.e-12)
        if not k and not dc['alpha_per_K']:
            # Identical 5.6 mm centre-to-centre resistive lengths between
            # adjacent equipotential bars; the shared leg carries IN.
            expected = r0*5.6/width * ((amps[0]**2+amps[1]**2) @ weights)
            assert_allclose(watts,expected,rtol=1.e-10)
        return heat, watts, v[:3] @ weights
    return solve


def check_net(row, name, drive, watts, volts):
    weights, amps = drive
    avg, rms = amps@weights, np.sqrt(amps**2 @ weights)
    assert row['name']==name and row['waveform'] is True
    assert_allclose(row['port_A'],avg,atol=1.e-10)
    assert_allclose(row['port_rms_A'],rms,atol=1.e-10)
    assert_allclose([row['current_A'],row['rms_A']],[avg[0],rms[0]],atol=1.e-10)
    assert_allclose(row['port_V'],volts,atol=1.e-10)
    assert_allclose(row['drop_mV'],1.e3*max(abs(volts[0]-volts[1:])),atol=1.e-8)
    assert_allclose([row['terminal_W'],row['branch_W'],row['joule_W']],watts,atol=1.e-11)
    assert row['via_W']==0 and 0<=row['kcl_error_A']<1.e-8 and 0<=row['power_error_W']<1.e-9


def direct(d):
    snapshots = []
    solve = IndependentSession.solve

    def capture(session,*args,**kwargs):
        result = solve(session,*args,**kwargs)
        snapshots.append((result.rise.copy(),session.model.power.copy()))
        return result

    with patch.object(IndependentSession,'solve',capture):
        result = engine.run(deepcopy(d))
    json.dumps(result,allow_nan=False)
    stats = result['independent_thermal']
    assert stats['active'] and not stats['fallback']
    frames = stats['feedback']['frames']
    cfg = d['independent_thermal']
    a = cfg['dc']
    nets = [a,*a['additional_networks']]
    times = np.unique([*np.linspace(0.,d['heat'],d['steps']+1),
                       *(r[0] for net in nets for r in net['waveform']['points'])])
    assert len(frames)==len(snapshots)==len(times)
    options = _geometry(deepcopy(d),cfg['pitch_mm'])[3]
    model = build_independent(**options,reserve_sources=True)
    loads = [lattice(model,d,k,net) for k,net in enumerate(nets)]
    spans = [slice(*model.offsets[k:k+2]) for k in range(len(nets))]
    network_energy = np.zeros(len(nets))
    prev = np.zeros_like(model.C)
    energy = rejected = worst = 0.
    for j,(frame,(actual,q_actual)) in enumerate(zip(frames,snapshots)):
        lo,hi = (times[j-1],times[j]) if j else (0.,d['heat'])
        drives = [quadrature(net['waveform'],lo,hi) for net in nets]
        mass = model.C/(hi-lo) if j else np.zeros_like(model.C)
        lu = splu((model.K+sp.diags(mass)).tocsc())
        rise = prev.copy()
        for _ in range(40):
            q = model.power.copy()
            expected = []
            for sl,load,drive in zip(spans,loads,drives):
                heat, watts, volts = load(rise[sl],drive)
                q[sl] += heat
                expected.append((watts,volts))
            new = lu.solve(q+mass*prev)
            if max(abs(new-rise))<1.e-10:
                break
            rise = new
        else:
            raise AssertionError('Direct thermal reference failed to converge')
        assert len(frame['networks'])==len(nets)
        for row,net,drive,(watts,volts) in zip(frame['networks'],nets,drives,expected):
            check_net(row,net['name'],drive,watts,volts)
        copper = sum(item[0] for item in expected)
        assert_allclose([frame[key] for key in ('joule_W','terminal_W','branch_W')],copper,atol=1.e-11)
        assert_allclose(frame['total_W'],q.sum(),atol=1.e-11)
        assert frame['residual_W']<1.e-7 and frame['balance_W']<1.e-7
        assert_allclose(actual,new,rtol=2.e-7,atol=2.e-8)
        assert_allclose(q_actual,q,rtol=2.e-7,atol=1.e-11)
        worst = max(worst,max(abs(actual-new)))
        if j:
            assert_allclose([frame['t_s'],frame['dt_s']],[hi,hi-lo],rtol=1.e-12)
            network_energy += np.array([w for w,_ in expected])*(hi-lo)
            energy += q.sum()*(hi-lo)
            rejected += (model.g @ new)*(hi-lo)
            assert_allclose([frame['input_J'],frame['rejected_J'],frame['stored_J']],
                            [energy,rejected,model.C@new],rtol=1.e-7,atol=1.e-10)
            assert_allclose(model.C@new+rejected,energy,atol=1.e-10)
            prev = new
    records = stats['current_schedule']['networks']
    assert [r['name'] for r in records]==[n['name'] for n in nets]
    assert_allclose([r['energy_J'] for r in records],network_energy,atol=1.e-11)
    print('PASS independent port lattices, Gauss quadrature and thermal LU, alpha',
          a['alpha_per_K'],'steps',len(times)-1,'energy J',energy,'max control error K',worst)
    return result,frames


def correlated():
    d = board()
    _,frames = direct(d)
    plus,minus = [frames[i]['networks'][0] for i in (1,-1)]
    assert_allclose(plus['port_rms_A'][1:],minus['port_rms_A'][1:])
    assert_allclose(plus['port_A'],0.,atol=1.e-12)
    assert_allclose(minus['port_A'],0.,atol=1.e-12)
    assert minus['joule_W']>0 and minus['rms_A']==0
    assert_allclose(plus['joule_W']/minus['joule_W'],5.,rtol=1.e-9)
    print('PASS equal return RMS / zero means, correlated vs anticorrelated W',
          plus['joule_W'],minus['joule_W'])
    d = board(.00393)
    forward,ff = direct(d)
    a = d['independent_thermal']['dc']
    for row in (a,*a['additional_networks']):
        for p in row['waveform']['points']:
            p[1:] = [-v for v in p[1:]]
    reverse,rf = direct(d)
    for key in ('z','steady'):
        assert_allclose(forward[key],reverse[key],atol=1.e-10)
    for f,r in zip(ff,rf):
        for x,y in zip(f['networks'],r['networks']):
            assert_allclose(x['port_V'],-np.array(y['port_V']),atol=1.e-11)
            assert_allclose(x['joule_W'],y['joule_W'],atol=1.e-11)
    print('PASS reversed port drives, unchanged thermal histories')


def identical_rms():
    # Four bars, 3.8 mm pitch, each free span is 3.6 mm. All four
    # electrodes have identical means, RMS and magnitudes in BOTH runs.
    # Through-currents in the three spans are ±(1,2,1) vs ±(1,0,1).
    d = board()
    net = d['independent_thermal']['dc']
    del net['additional_networks']
    first = net['ports'][0]
    net['ports'] = [first]+[dict(first,x_mm=x,share=1./3.) for x in (4.,7.8,11.6)]
    r = net['rho_ohm_m']*3.6/(2.*35.e-6)
    measured = []
    for polarity in ([1.,1.,-1.,-1.],[1.,-1.,1.,-1.]):
        points = [[j/4,*[(-1)**j*v for v in polarity]] for j in range(5)]
        net['waveform']['points'] = points
        stats = engine.run(deepcopy(d))['independent_thermal']
        frames = stats['feedback']['frames']
        expected = r*sum(np.cumsum(polarity)**2)/3.
        for i,frame in enumerate(frames):
            row, = frame['networks']
            assert_allclose(row['port_A'],0.,atol=1.e-12)
            assert_allclose(row['port_rms_A'],1./np.sqrt(3.),atol=1.e-12)
            assert_allclose([row['joule_W'],row['branch_W'],row['terminal_W']],expected,rtol=1.e-9)
            if i:
                assert_allclose(row['port_start_A'],points[i-1][1:],atol=1.e-12)
                assert_allclose(row['port_end_A'],points[i][1:],atol=1.e-12)
        measured.append(stats['current_schedule']['networks'][0]['energy_J'])
        assert_allclose(measured[-1],expected,rtol=1.e-9)
    assert_allclose(measured[0]/measured[1],3.,rtol=1.e-9)
    print('PASS four equal-RMS, zero-mean port records, distinct joint energy J',measured)


def barrels():
    # One plated connection. Only OUT1 is on layer 2, so all of that
    # electrode's current crosses the barrel, even as signs alternate.
    d = strips(via=True,alpha=0.,pixel=.1,steps=4)
    net = d['independent_thermal']['dc']
    del net['additional_networks'],net['current_A']
    net['ports'][1]['share'] = .75
    net['ports'].append(dict(net['ports'][1],layer=1,share=.25))
    points = [[i/4,4.*(-1)**i,-3.*(-1)**i,-1.*(-1)**i] for i in range(5)]
    net.update(return_mode='split',waveform=dict(mode='ports',interpolation='linear',points=points))
    cold = engine.run(deepcopy(d))['independent_thermal']['feedback']['frames']
    r = 1.724e-8*.965e-3/(np.pi*25.e-6*(400.e-6-25.e-6))
    assert_allclose([f['via_W'] for f in cold],r*(3.**2/3.),rtol=1.e-8)
    net['alpha_per_K'] = .00393
    hot = engine.run(deepcopy(d))
    del net['waveform']
    net['current_A'] = 4./3.**.5
    fixed = engine.run(deepcopy(d))
    for key in ('z','steady'):
        assert_allclose(hot[key],fixed[key],rtol=1.e-8,atol=1.e-10)
    for f,g in zip(hot['independent_thermal']['feedback']['frames'],
                   fixed['independent_thermal']['feedback']['frames'],strict=True):
        assert f['via_W']>cold[0]['via_W']
        assert_allclose([f['via_W'],f['joule_W']],[g['via_W'],g['joule_W']],rtol=1.e-8)
        assert_allclose(f['port_A'],0.,atol=1.e-12)
    print('PASS plated barrel loss W, analytical and hot RMS-equivalent DC',r*3.,f['via_W'])


def guards():
    d = board()
    a = d['independent_thermal']['dc']
    del a['additional_networks'][:]
    a['waveform']['points'] = [[0.,0.,-2.,2.],[1.,0.,2.,-2.]]
    _,frames = direct(d)
    assert all(f['joule_W']>0 for f in frames)
    reasons = {'KCL':'KCL','missing':'电流 A 列','extra':'电流 A 列','shared':'独立分流',
               'both':'恒流','share':'份额','too many':'8 个端口','nonfinite':'有限'}
    for error,reason in reasons.items():
        case = deepcopy(d)
        net = case['independent_thermal']['dc']
        row = net['waveform']['points'][-1]
        if error=='KCL':
            row[-1] += .01
        elif error=='missing':
            row.pop()
        elif error=='extra':
            row.append(0.)
        elif error=='shared':
            net['return_mode'] = 'shared'
            for p in net['ports'][1:]:
                del p['share']
        elif error=='both':
            net['current_A'] = 1.
        elif error=='share':
            net['ports'][1]['share'] = .1
        elif error=='too many':
            net['ports'][1:] = [dict(net['ports'][1],x_mm=1.+i,share=.125) for i in range(8)]
            for p in net['waveform']['points']:
                p.extend([0.]*6)
        else:
            row[-1] = float('nan')
        try:
            engine.run(case)
        except ValueError as exc:
            assert reason in str(exc),(error,exc)
            print('PASS reject',error,str(exc)[:100])
        else:
            raise AssertionError('Accepted invalid port waveform: '+error)


if __name__=='__main__':
    correlated()
    identical_rms()
    barrels()
    guards()
