"""Independent geometry regression for CAD-anchored external closure."""
from types import SimpleNamespace
import numpy as np
from signal_integrity import peec_closure as c

pins=[dict(x=x,y=y,layer=0,via=None,area_mm2=np.pi*.15**2,id=str(i))
      for i,(x,y) in enumerate([(1.12,1.23),(3.14,1.29),(3.12,2.35),(1.05,2.32)])]
row=dict(net='A',reference='G',end_reference='G',loop={},contacts=pins)

def check(pitch,origin):
    class Stack:
        def __init__(self):
            self.layers=[SimpleNamespace(z=0.,thickness=35e-6,
                                         grid=SimpleNamespace(d=pitch,x0=origin,y0=origin))]
        def pos(self,node):
            return np.array([node[1]*pitch*.001,node[2]*pitch*.001,0.])
    stack=Stack()
    def contact(n,p):
        i,j=np.rint((np.array([p['x'],p['y']])-origin)/pitch).astype(int)
        return (0,i,j)
    a,b,d,e=[contact(n,p) for n,p in zip(('A','A','G','G'),pins)]
    links=[(b,d,[]),(e,a,[])]
    cad=c.anchors(stack,contact,row,links)
    assert cad is not None
    external=[]
    for u,v,_ in links:
        h=.001+stack.layers[0].thickness/2
        path=c.points(stack,u,v,h,cad)
        assert np.array_equal(path[0],stack.pos(u)) and np.array_equal(path[-1],stack.pos(v))
        # Every external segment other than the overhead wire has nonzero
        # dz: no second planar conductor through the already solved copper.
        top=[(a,b) for a,b in zip(path,path[1:]) if a[2]==b[2]]
        assert len(top)==1 and top[0][0][2]==h
        ends=np.array([p[:2]+origin*.001 for p in top[0]])
        # Change of grid origin does not change physical CAD XY.
        external.append(ends)
        assert np.allclose(ends,np.array([cad[u][0],cad[v][0]])+origin*.001,atol=1e-13)
        assert all(-1e-13<=x[2]<=h+1e-13 for x in path)
    # Unsupported via/harness geometry must retain legacy closure.
    r=dict(row,loop={'harness':{'start':[[0,0]]}})
    assert c.anchors(stack,contact,r,links) is None
    p2=[dict(p) for p in pins];p2[0]['via']=1
    assert c.anchors(stack,contact,dict(row,contacts=p2),links) is None
    p2=[dict(p) for p in pins];p2[0]['area_mm2']=0
    assert c.anchors(stack,contact,dict(row,contacts=p2),links) is None
    return np.array(external)

if __name__=='__main__':
    ref=check(.45,0.)
    assert np.allclose(ref,check(.43,0.),atol=1e-13)
    assert np.allclose(ref,check(.36,-.18),atol=1e-13)
    print('PASS CAD overhead geometry invariant to pitch/origin, closed leads, no added board-plane wire, unsupported guards')
