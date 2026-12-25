"""Additional validation with synthetic Gerbers. Run from the application folder."""
import io,zipfile
from verify import d,run,file,np
from intake import archive,parts
from engine import board

def example(drill,extra):
    buf=io.BytesIO()
    with zipfile.ZipFile(buf,'w') as z:
        for n in ['top.gtl','bottom.gbl','edge.gko']:z.writestr(n,file(n)['text'])
        z.writestr('a-PTH.drl',drill)
        z.writestr('b-PTH.drl',extra)
        z.writestr('c-NPTH.drl',drill)
    return dict(d,**archive(buf.getvalue()))

if __name__=='__main__':
    t=file('via.drl')['text']
    g=example(t,t.replace('M30','X16.000Y29.000\nM30'))
    g['vias']=[]
    p=run(g,True)
    assert len(p['vias'])==2 and any('重复' in s for s in p['notes'])
    try:board(example(t,t.replace('0.300','0.500')))
    except ValueError as e:assert '冲突' in str(e)
    else:raise AssertionError('conflicting drills')
    o=parts([dict(text='\nRef,Mid X (mil),Mid Y (mil),Side\nQ7,1000,500,B')])
    assert o['Q7']['bottom'] and abs(o['Q7']['x']-25.4)<1e-10
    # Unequal powers and shifted probes ensure that swapping the axes is detectable.
    g=dict(d,cell=2,heat=2,cool=1,steps=4)
    g['probes']=[['T'+str(i),l,x+.35,y,1.5,1] for i,(_,l,x,y,*_) in enumerate(d['sources'])]
    a=run(g);m=run(dict(g,mode='load'))
    q=np.array([v[-1] for v in g['sources']])
    assert np.allclose(q@np.array(a['z']),np.array(m['z'])[:,0,:],atol=1e-9,rtol=0)
    assert a['residual_W']<1e-8 and abs(m['power_W'][0]-sum(q))<1e-10
    assert np.max(abs(np.array(a['steady'])-np.array(a['steady']).T))>1e-4
    print('v0.3 checks passed',a['residual_W'])
