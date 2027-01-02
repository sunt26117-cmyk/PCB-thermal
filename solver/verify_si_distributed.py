"""Distributed PEEC tests through the normal SI request and the pinned matrix."""
import math
from copy import deepcopy
from unittest.mock import patch

import numpy as np
from numpy.testing import assert_allclose
import shapely as s

from signal_integrity import peec_model, peec_pair, peec_distributed as cap
from verify_si_peec import coupon, api, settings
from verify_si_peec_pair import sample, config, matrix


def geometry(p):
    left = s.box(-.49,-.49,-.02,.49)
    right = s.box(.02,-.49,.49,.49)
    def stack(shapes, pitch=1., branches=()):
        nets = {str(i):[v if k==i else s.Polygon() for k,v in enumerate(shapes)]
                for i in range(len(shapes))}
        layers = []
        for k in range(len(shapes)):
            grid = p.build_grid({n:g[k] for n,g in nets.items()},
                                (-pitch,-pitch,pitch,pitch),pitch,sub=7)
            layers.append(p.PlaneLayer(str(k),-k*.000235,grid,35e-6))
        return p.PlaneStack(layers,list(branches)),dict(nets=nets)
    dc,board = stack([left,left])
    ac,info = cap.assemble(p,dc,board,[.2],4.2)
    assert ac.ncap==1
    assert_allclose(info['mapped_mm2'],.47*.98,atol=1e-12)
    assert_allclose(info['total_pF'],8.8541878128e-12*4.2*.47*.98/.2*1e9,rtol=1e-10)
    no,board = stack([left,right])
    assert no.n_nodes==2 and (dc.node==no.node).all()
    with np.testing.assert_raises_regex(ValueError,'无正投影'):
        cap.assemble(p,no,board,[.2],4.2)
    # A partial central foil cannot license a fabricated full top-to-bottom pair.
    outer = s.box(-.49,-.49,.49,.49)
    mid,board = stack([outer,left,outer])
    ac,meta = cap.assemble(p,mid,board,[.2,.2],4.2)
    assert ac.ncap==2 and np.all(ac.cap[:,1]-ac.cap[:,0]==1)
    assert_allclose(meta['total_pF'],2*info['total_pF'])
    print('PASS disjoint / facing in same cell, adjacent layers only, pF',info['total_pF'])

    # 100 mm² per outer plate. The bridge C here is an independent *test*
    # element in a three-node circuit, never appended to a PCB request.
    e = s.box(-5.,-5.,5.,5.)
    a,g,b = [(k,1,1) for k in range(3)]
    f = 140e6
    w = 2*math.pi*f
    r,l = np.array([50.,75.]), np.array([20.,25.])*1e-9
    cm = 10.e-12
    branches = [p.Branch(a,g,lambda hz:r[0]+2j*math.pi*hz*l[0]),
                p.Branch(b,g,lambda hz:r[1]+2j*math.pi*hz*l[1]),
                p.Branch(a,b,lambda hz:1/(2j*math.pi*hz*cm))]
    dc,board = stack([e,e,e],10.,branches)
    ac,_ = cap.assemble(p,dc,board,[.2,.1],4.2)
    cg = 8.8541878128e-12*4.2*1e-4/np.array([.0002,.0001])
    c = np.diag(cg) + cm*np.array([[1,-1],[-1,1]])
    y = np.diag(1/(r+1j*w*l))
    z = np.linalg.inv(y+1j*w*c)
    modes = np.array([[.5,.5],[1.,-1.]])
    c_modes = np.linalg.inv(modes).T @ c @ np.linalg.inv(modes)
    assert_allclose(c_modes, [[cg.sum(),(cg[0]-cg[1])*.5],
                              [(cg[0]-cg[1])*.5,cg.sum()*.25+cm]], atol=1.e-24)
    print('C_modes pF, peak Ic for 1 Vd mA',c_modes*1.e12,1.e3j*w*c_modes[0,1])
    actual = np.empty((2,2),complex)
    for j,injection in enumerate(([1.,-1.,0.],[0.,-1.,1.])):
        i,v,_,_ = ac.solve(f,np.zeros(ac.nb),np.array(injection),tol=1.e-11)
        actual[:,j] = v[[0,2]]-v[1]
        assert_allclose(i[-3:-1],y@z[:,j],atol=1.e-10)
        assert_allclose([i[0]+i[-1],-i[1]-i[-1]],1j*w*c@z[:,j],atol=1.e-10)
        assert_allclose(.5*(abs(i[-3:-1])**2@r),z[j,j].real*.5,atol=1.e-9)
    assert_allclose(actual,z,atol=1.e-9)
    rep = peec_pair.loaded(actual,config()['peec']['pair'])
    assert_allclose(matrix(rep,'zm_ohm')[::-1,::-1],modes@z@modes.T,atol=1.e-9)
    assert_allclose(rep['min_loss_ohm'],np.linalg.eigvalsh(z.real)[0],atol=1.e-9)
    print('PASS 140 MHz independent nodal admittance, average power, mixed Z',actual,modes@z@modes.T,
          'average W at 1 A peak',z[0,0].real*.5)


def board(asymmetric=False, bore='0.08000'):
    data = coupon()
    data['files'][0] = sample(asymmetric)['files'][0]
    data['files'][1]['text'] = data['files'][1]['text'].replace('Y288000','Y220000').replace('8.4X0.9','8.4X4.0')
    # The pinned contact heuristic chooses the +Y rim. Only a bore smaller
    # than a cell puts that contact on the symmetry axis in this fixture.
    data['drill']['text'] = data['drill']['text'].replace('Y28.80000','Y22.00000').replace('C0.30000','C'+bore)
    return data


def check_api():
    d = board()
    cfg = dict(settings(),known_terms_only=True)
    base = api(d,cfg)
    def run(opts, success=True, case=d):
        result = api(case,dict(cfg,peec=opts))
        report = result['peec']
        assert report['status']==('estimated' if success else 'fallback'),report['warnings']
        assert not report['applied']
        for key in ('waveform','baseline','matrix','known_terms_only','omitted'):
            assert result[key]==base[key],key
        return report
    opts = dict(mode='distributed',confirmed=True,mesh_mm=.1,hz=[0,20e6,140e6])
    data = run(opts)
    frames = data['drives'][0]['frequencies']
    assert data['distributed']['total_pF']>0
    dc = run(dict(mode='preview',mesh_mm=.1))['drives'][0]['frequencies'][0]
    assert frames[0]['transfers']==dc['transfers'] and frames[0]['layers']==dc['layers']
    for frame in frames:
        cut = frame['cut']
        current = sum(complex(l['cut_real_A'],l['cut_imag_A']) for l in frame['layers'])
        displacement = complex(cut['displacement_real_A'],cut['displacement_imag_A'])
        assert abs(current+displacement-1.)<1.e-7
        assert (abs(displacement)>1.e-10)==bool(frame['frequency_Hz'])
        assert frame['conductor_balance_A']<1.e-7 and frame['kcl_error_A']<1.e-7
        factor = .5 if frame['frequency_Hz'] else 1.
        assert_allclose(frame['loss_W'],factor*.001*frame['z_loop_mOhm']['real'],rtol=1e-5)
    for bad in [dict(hz=h) for h in ([0],[999],[500000001],[0,1000,1000],[1e7,2e6],list(range(1000,1009)))]+[
            dict(confirmed=False),dict(branches=[{}]),dict(mode='replace'),dict(distributed=False)]:
        run(dict(opts,**bad),False)
    with patch.object(peec_model,'backend',side_effect=ImportError('unavailable')):
        assert 'unavailable' in run(opts,False)['warnings'][0]
    with patch.object(cap,'_budget',side_effect=MemoryError('guard')):
        assert 'guard' in run(opts,False)['warnings'][0]
    pair = dict(config()['peec'], distributed=True)
    pair['pair']['hz']=[0.,115e6,500e6]
    result = run(pair)
    for m in result['matrices']:
        assert max(abs(matrix(m,'h_mixed')[[0,1],[1,0]]))<1.e-9
        assert len(m['audits'])==2 and m['min_loss_ohm']>0
    offset = api(board(bore='0.30000'),dict(cfg,peec=pair))['peec']
    assert offset['status']=='estimated'
    print('Single +Y via contact breaks mirror symmetry for 0.3 mm bore, 115 MHz Hcd',
          matrix(offset['matrices'][1],'h_mixed')[1,0])
    bad = deepcopy(pair)
    bad['pair']['rd']=0.
    run(bad,False)
    d2 = board(True)
    r = api(d2,dict(cfg,peec=pair))['peec']
    assert r['status']=='estimated',r['warnings']
    assert abs(matrix(r['matrices'][1],'h_mixed')[0,1])>1e-6
    print('PASS distributed and loaded pair via engine.run, DC equivalence, guards, legacy waveform unchanged')


if __name__=='__main__':
    geometry(peec_model.backend())
    check_api()
