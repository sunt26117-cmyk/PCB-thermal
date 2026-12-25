from verify import d,run,np
from focus import axis
for n in range(1,70):
    A=axis(n)
    assert np.allclose(A@np.ones(n),1)
    assert np.allclose(A@np.arange(n),np.arange(n))
e=dict(mode='metal',length=90,width=60,height=25,wall=2,density=2700,specific=900,inside=5,outside=10,conductivity=160)
g=dict(d,heat=2,cool=1,steps=4,environment=e,packages={s[0]:[[.8,.02],[1.2,.04]] for s in d['sources'][:-1]},pads=[[2,30,20,10,10,1000]])
base=run(g)
same=run(dict(g,focus=80))
for key in ('z','steady','maps','aux'):
    np.testing.assert_allclose(same[key],base[key],atol=1e-8)
z=run(dict(g,focus=2))
r=run(dict(g,focus=2,mode='load'))
pw=np.array([s[-1] for s in d['sources']])
for key in ('z','aux'):
    np.testing.assert_allclose(pw@np.asarray(z[key]),np.asarray(r[key])[:,0],atol=1e-8)
assert z['reduction'][1]<z['reduction'][0]
assert max(z['balance'],z['transient_balance_W'],z['residual_W'])<1e-8
print('local',z['reduction'],'max diff K',np.max(abs(np.array(z['z'])-base['z'])))
from verify import file
cfg=dict(d,files=[file('top.gtl'),file('bottom.gbl')],edge=file('edge.gko'),drill=file('via.drl'),pth=True,vias=[],auditOnly=True,rasterMM=.05)
a=run(cfg)
assert a['pixel_um']==50 and len(a['viaReview'])==1
row=a['viaReview'][0]
assert row[:4]==['Q1',0,12,29] and len(row)==10
assert abs(row[5]-np.pi*(row[4]*.025-.025**2))<1e-10
try:run(dict(cfg,rasterMM=.2))
except ValueError:pass
else:raise AssertionError()
print('via review and raster lock OK')
