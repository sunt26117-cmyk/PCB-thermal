from engine import run,board
from pathlib import Path
import numpy as np
def file(name):return dict(name=name,text=(Path(__file__).parent/'sample'/name).read_text())
src=[['Q'+str(i+1),1,12+18*(i//2),16 if i%2 else 29,5,5,1.5 if i%2 else 1.2] for i in range(6)]+[['Rs',1,30,6,5,2,.8]]
d=dict(cu=[70,35],width=60,height=40,thick=1.6,cell=1,top=10,bottom=15,side=10,plate=25,ambient=25,kz=.3,kxy=.9,rho=1850,cp=900,gaps=[],sources=src,probes=[s[:6] for s in src],heat=120,cool=30,steps=8,mode='unit',vias=[[x[2]+z,x[3],.3] for x in src[:6] for z in [-1,1]])
if __name__=='__main__':
    a=run(d)
    z=np.array(a['z'])
    assert z.shape[1:]==(7,7) and a['balance']<1e-9 and np.min(np.diff(a['t']))>0
    print('unit',z.shape,a['balance'])
    y=run(dict(d,mode='load'))
    err=np.max(abs(np.array([s[-1] for s in src])@z-np.array(y['z'])[:,0,:]))
    print('superposition',err)
    assert err<1e-8
    g=dict(d,files=[file('top.gtl'),file('bottom.gbl')],edge=file('edge.gko'),drill=file('via.drl'),pth=True,vias=[],pads=[[2,30,20,10,8,500]],mode='load')
    prev=run(g,True)
    assert prev['vias']==[[12,29]] and prev['w']==60
    print('Gerber',run(g)['balance'])
    # Uniform symmetric two-layer slab heated equally on both faces.
    f=dict(d,width=20,height=20,cu=[35,35],vias=[],top=10,bottom=10,side=0,mode='load',heat=300,cool=120,steps=24,
     sources=[['A',1,10,10,20,20,.5],['B',2,10,10,20,20,.5]],probes=[['T',1,10,10,20,20]])
    result=run(f)
    t=np.array(result['t'])
    R=(1/10+35e-6/2/385)/(.02**2*2)
    C=.02**2*(70e-6*8960*385+.00153*1850*900)
    exact=R*(1-np.exp(-np.minimum(t,300)/(R*C)))*np.exp(-np.maximum(t-300,0)/(R*C))
    err=np.max(abs(exact-np.array(result['z'])[:,0,0]))/R
    print('uniform transient max error / plateau',err)
    assert err<.001 and abs(result['steady'][0][0]-R)<1e-6
