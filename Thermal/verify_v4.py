"""Numerical regressions. All RC/material values below are synthetic."""
from verify import run,d,np
from port_area import contact
from thermal_ports import Bordered
import scipy.sparse as sp

# Compare the bordered factorisation with a direct dense reference.
rng=np.random.default_rng(82)
A=rng.normal(size=(27,27));A=A.T@A+np.eye(27)
q=rng.normal(size=(27,7))
assert np.allclose(Bordered(sp.csc_matrix(A),3).solve(q),np.linalg.solve(A,q))
# top-left raster origin, rectangular intersections spanning fractional cells.
m=np.array([[255,0],[0,0]],dtype='uint8')
u=contact(m,1,2,2,5,4,.9,1,.7,.8)
assert abs(u.sum()-.45*.4)<1e-12 and not u[:2].any()
for _ in range(100):
    w,h=rng.uniform(.01,1,2);x,y=rng.uniform(.5,1.5,2)
    mat=contact(m,1,2,2,13,17,x,y,w,h)
    ref=max(0,min(x+w/2,1)-x+w/2)*max(0,y+h/2-max(1,y-h/2))
    assert abs(mat.sum()-ref)<1e-12
base=dict(d,width=20,height=16,cell=1,vias=[],heat=2,cool=1,steps=8,
          sources=[['Q1',1,10,8,4,4,2]],probes=[['T1',1,10,8,4,4]])
a=run(base)
p=run(dict(base,packages={'Q1':[[.8,.02],[1.2,.04]]}))
assert abs(p['aux_steady'][0][0]-p['steady'][0][0]-2)<1e-8
assert p['z'][1][0][0]<a['z'][1][0][0]
assert abs(p['transient_balance_W'])<1e-8
for mode,k,rho,cp in [('metal',160,2700,900),('plastic',.22,1150,1400)]:
    e=dict(mode=mode,length=90,width=60,height=25,wall=2,density=rho,specific=cp,inside=5,outside=10,conductivity=k)
    cfg=dict(d,heat=2,cool=1,steps=4,cell=2,environment=e,packages={s[0]:[[.8,.02],[1.2,.04]] for s in d['sources'][:-1]},pads=[[2,30,20,10,10,1000]])
    z=run(cfg);r=run(dict(cfg,mode='load'))
    assert np.allclose(np.asarray(z['aux_steady'])[:,-1],1/z['shell']['external_W_K'])
    pw=np.array([s[-1] for s in d['sources']])
    for key in ('z','aux'):
        assert np.allclose(pw@np.asarray(z[key]),np.asarray(r[key])[:,0],rtol=0,atol=1e-9)
    for s in (r,z):assert max(s['transient_balance_W'],s['balance'],s['residual_W'])<1e-8
    print(mode,'balance',r['transient_balance_W'],r['balance'])
for bad in [{'packages':{'Q1':[[0,.1]]}},{'packages':{'absent':[[1,1]]}},{'environment':dict(e,length=2)}]:
    try:run(dict(base,**bad))
    except ValueError:pass
    else:raise AssertionError(bad)
print('v4 network and geometry OK')
