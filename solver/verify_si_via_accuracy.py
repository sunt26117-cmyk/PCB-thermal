"""Independent analytic checks of actual-rim PEEC via partitioning."""
import math
from types import SimpleNamespace
import numpy as np
import shapely as s
from signal_integrity import peec_model as model, peec_via as via


def two_layer(p):
    centre=(2.,2.)
    hole=s.Point(*centre).buffer(.3,quad_segs=128)
    foil=s.box(0,0,4,4).difference(hole)
    box=(0.,0.,4.,4.)
    layers=[p.PlaneLayer(str(k),-k*.0002,p.build_grid({'G':foil},box,.5,sub=7),35e-6)
            for k in range(2)]
    prim={k:model._via_node(l.grid,k,'G',*centre,.6,foil,set()) for k,l in enumerate(layers)}
    seg,info=via.plan(layers,[('G',0,*centre,.6,[0,1],prim,[foil,foil])],set(prim.values()))
    assert len(seg)==1 and info['multi_contacts']==2,info
    entries=seg[0][-1]
    # The circle crosses four grid boundaries. Analytic arc area by cell
    # is exact independent of whether the centre node survives rasterising
    # its big drill opening.
    assert all(a[1:]==b[1:] for a,b,_ in entries)
    fraction=math.acos(.25/(.3+1e-5))/math.pi
    expected={(4,4):1-4*fraction,(3,4):fraction,(5,4):fraction,(4,3):fraction,(4,5):fraction}
    angle,weight,px,py=via.rim_arcs(layers[0].grid,*centre,.6)
    cell=np.floor(np.c_[px,py]/.5+.5).astype(int)
    for ij,wt in expected.items():
        assert abs(weight[(cell==ij).all(1)].sum()-wt)<1e-12
    assert abs(sum(w for _,_,w in entries)-1)<1e-14
    if not layers[0].grid.node[4,4]:
        assert len(entries)==4 and all(abs(w-.25)<1e-12 for _,_,w in entries)
        assert abs(info['min_represented_arc_fraction']-4*fraction)<1e-12
    else:
        assert len(entries)==5
        for a,b,wgt in entries:
            assert abs(wgt-expected[a[1:]])<1e-12,(entries,expected)
    # If both planes are equipotential at the rim, partition branches reduce
    # exactly to the one barrel impedance. No extra barrel, no extra loss.
    f=140e6; z=p.via_impedance(.0002,.0006)(f)
    zeq=1/sum(1/(z/wgt) for _,_,wgt in entries)
    assert abs(zeq-z)<1e-13*abs(z)
    print('PASS analytic rim cell arcs and exact barrel parallel Z',len(entries),zeq)
    return layers,prim,foil


def symmetric_current_solve(p,layers,prim,foil):
    # Exact rotationally symmetric discrete copper network, separated from
    # polygon rasterisation error (the previous oracle tested real polygons).
    node=np.ones((9,9),bool);node[4,4]=False
    layers=[p.PlaneLayer(str(k),-k*.0002,
          p.Grid(0.,0.,.5,9,9,node.copy(),node[:-1]&node[1:],node[:,:-1]&node[:,1:],
                 label=np.where(node,0,-1),nets=['G']),35e-6) for k in range(2)]
    seg,_=via.plan(layers,[('G',0,2.,2.,.6,[0,1],prim,[foil,foil])],set(prim.values()))
    entries=seg[0][-1]
    base=p.via_impedance(.0002,.0006)
    branches=[p.Branch(a,b,lambda f,wt=wt:base(f)/wt,name='physical via',
                       kind='via',radius=.0003,weight=wt) for a,b,wt in entries]
    for b in branches:b.cad_axis_mm=(2.,2.,0,1)
    st=p.PlaneStack(layers,branches)
    J=np.zeros(st.n_nodes)
    for k in (0,1):
        for i,j in ((0,4),(8,4),(4,0),(4,8)):
            J[st.node_id((k,i,j))]+=(1 if k==0 else -1)*.25
    for f in (0.,20e6,140e6):
        I,V,*_=st.solve(f,np.zeros(st.nb,complex),J,tol=1e-9)
        current=I[st.ns:]
        assert max(abs(current-.25))<1e-7,(f,current)
        assert max(abs(st.A.T@I-J))<1e-7
        assert abs(sum(current)-1)<1e-7
        # The reported physical current is one row, not four via barrels.
        reported=via.reports(branches,current)
        assert len(reported)==1 and abs(complex(reported[0]['real_A'],reported[0]['imag_A'])-1)<1e-7
        _,z_strip,z_tail=st._impedances(f)
        loss=float(z_strip.real@abs(I[:st.ns])**2+z_tail.real@abs(I[st.ns:])**2)
        assert abs(float(np.vdot(J,V).real)-loss)<1e-8
    print('PASS actual PEEC symmetric via current, KCL, DC/20/140MHz power and grouped reporting')


def component_guard(p,layers,prim,foil):
    # A geometric rim point in a retained cell of the same label is not
    # sufficient if that cell's grid strips disconnect it from the original
    # contact. An additional via joint may not conceal that failure.
    grid=layers[0].grid
    arcs=via.rim_arcs(grid,2.,2.,.6)
    labels=np.zeros(grid.node.shape,int)
    labels[3,4]=1
    row=via._row(grid,labels,'G',prim[0],foil,arcs,set())
    assert (0,3,4) not in row
    reserve={(0,5,4)}
    row=via._row(grid,np.zeros_like(labels),'G',prim[0],foil,arcs,reserve)
    assert (0,5,4) not in row
    print('PASS no disconnected or reserved extra copper contact')


def competition(p):
    # Two disjoint holes sharing a coarse cell at their facing rims.
    # Competing extra nodes must not be assigned to either hole.
    x=(.68,1.32); y=1.; diam=.6
    foil=s.box(0,0,3,2)
    for a in x: foil=foil.difference(s.Point(a,y).buffer(diam/2,quad_segs=128))
    layers=[p.PlaneLayer(str(k),-k*.0002,p.build_grid({'G':foil},(0.,0.,3.,2.),.5,sub=7),35e-6)
            for k in range(2)]
    primary=[{0:(0,i,2),1:(1,i,2)} for i in (1,3)]
    records=[('G',j,a,y,diam,[0,1],primary[j],[foil,foil]) for j,a in enumerate(x)]
    reserved=set(n for row in primary for n in row.values())
    segments,info=via.plan(layers,records,reserved)
    assert info['conflicted_extra_cells']>=1,info
    support=[set(n for a,b,w in seg[-1] for n in (a,b)) for seg in segments]
    assert not support[0]&support[1],support
    rev,_=via.plan(layers,records[::-1],reserved)
    assert sorted((seg[1],seg[-1]) for seg in segments)==sorted((seg[1],seg[-1]) for seg in rev)
    print('PASS competing rim cells are order-invariant and never shared')


def cad_axis(p,layers):
    # The continuous via axis must determine external closure mutual
    # regardless of diagonal snapped contact positions.
    first=p.Branch((0,4,4),(1,5,4),lambda f:1.,kind='via',radius=.0003)
    second=p.Branch((0,3,4),(1,4,5),lambda f:1.,kind='via',radius=.0003)
    first.cad_axis_mm=second.cad_axis_mm=(2.,2.,0,1)
    st=SimpleNamespace(nbr=2,branches=[first,second],zs=np.array([0.,-.0002]),layers=layers,
                       pos=lambda node: np.array([node[1]*.0005,node[2]*.0005,-node[0]*.0002]))
    t=p.TraceSegment(np.array([.003,.002,0.]),np.array([.003,.002,.001]),.0002)
    v=via.coupling(p,st,[t])
    expected=p.segment_mutual(t.a,t.b,np.array([.002,.002,0.]),np.array([.002,.002,-.0002]),.0003)
    assert np.allclose(v,[expected,expected],atol=1e-20,rtol=1e-12)
    # Distribution changes branch currents, not unit mutual. The dot
    # product with branch currents counts the same physical barrel once.
    assert abs(v@np.array([.2,.8])-expected)<1e-20
    tilt=p.TraceSegment(np.array([.003,.002,0.]),np.array([.0032,.002,.001]),.0002)
    expected2=p.segment_mutual(tilt.a,tilt.b,np.array([.002,.002,0.]),np.array([.002,.002,-.0002]),.0003)
    assert np.allclose(via.coupling(p,st,[tilt]),[expected2,expected2],atol=1e-20,rtol=1e-12)
    print('PASS actual CAD vertical and tilted mutual and signed partition aggregation',expected,expected2)


if __name__=='__main__':
    p=model.backend()
    layers,prim,foil=two_layer(p)
    symmetric_current_solve(p,layers,prim,foil)
    component_guard(p,layers,prim,foil)
    competition(p)
    cad_axis(p,layers)
