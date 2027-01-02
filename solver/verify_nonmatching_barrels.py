"""Independent plated barrel strip / antipad / storage physical oracles."""
import numpy as np
import scipy.sparse as sp
import shapely as s

from adaptive.nonmatching_barrels import assemble_barrels,from_board
from adaptive.hybrid_mesh import build_mesh
from adaptive.hybrid_heat import build_heat,Via
from pcbthermal import viawell


def angular_trace(nrows,ncols):
    k=np.arange(nrows)
    a=k%ncols;b=(a+1)%ncols
    f=(k%7)/8.
    return sp.csr_matrix((np.r_[1-f,f],(np.r_[k,k],np.r_[a,b])),shape=(nrows,ncols))


def strip_oracle():
    n=16
    counts=[3,5,7,4]
    traces=tuple(angular_trace(2*n,m) for m in counts)
    area=np.array([2.040778588e-8,1.e-8])
    depth=np.array([0.,.0005,.0016,.002])
    slab=np.array([.0002,.0006,.0007,.0005])
    contact=np.ones((4,2*n),bool)
    contact[1,:n]=False
    contact[3,:n]=False
    model=assemble_barrels(traces,contact,area,depth,slab,k_copper=400.,rho_cp=8960*385,active_vias=1)
    off=np.r_[0,np.cumsum(counts)]
    # The contact at layer 1/3 is an antipad; one active barrel connects
    # L1 directly to L3 across 1.6 mm. Passive hole restores capacity only.
    G=400*area[0]/.0016
    T=np.r_[np.full(counts[0],.1/G),np.zeros(sum(counts[1:]))]
    q=model.K@T
    layer_q=np.array([q[a:b].sum() for a,b in zip(off[:-1],off[1:])])
    np.testing.assert_allclose(layer_q,[.1,0.,-.1,0.],atol=1.e-12)
    np.testing.assert_allclose(model.K@np.ones(sum(counts)),0.,atol=1.e-12)
    np.testing.assert_allclose(model.capacity_J_K,8960*385*area.sum()*slab.sum(),rtol=1.e-12)
    assert model.links==n
    rejected=contact.copy();rejected[2,:n]=False
    try:
        assemble_barrels(traces,rejected,area,depth,slab,k_copper=400.,rho_cp=8960*385,active_vias=1)
        raise AssertionError('Missing copper contact not rejected')
    except ValueError as ex:
        assert 'no resolved' in str(ex)
    print('Antipad skip, unequal layer traces, passive storage, and 0.1 W isolated-barrel oracle passed')


def mesh_oracle():
    from adaptive.hybrid_bores import attach_bores
    center=(1.,1.);d=.4
    domain=s.box(0,0,2,2).difference(s.Point(*center).buffer(d/2,quad_segs=16))
    copper=[domain,domain];vias=[(*center,d)]
    h=build_heat(domain,.2,copper,thickness_um=[35,35],dielectric_mm=[1.53],
                 thickness_mm=1.6,h=10.,ambient_C=25.,cut_C=None,
                 vias=vias,plating_um=20.,monitor_vias=True)
    meshes=[build_mesh(domain,.18,interfaces=(domain,)),build_mesh(domain,.27,interfaces=(domain,))]
    result=from_board(h.board,meshes,domain,copper,vias)
    a,b=[len(m.xy) for m in meshes]
    G=h.board.materials.k_copper*Via(*(np.array(vias[0])*1e-3)).copper_area(h.board.via_plating)/viawell.barrel_length(h.board,h.board.gap_thicknesses())[0]
    q=result.K@np.r_[np.ones(a),np.zeros(b)]
    np.testing.assert_allclose([q[:a].sum(),q[a:].sum()],[G,-G],atol=1.e-12)
    np.testing.assert_allclose(result.capacity_J_K,h.via_capacity_J_K,rtol=1.e-10,atol=1.e-12)
    ref=np.r_[np.ones(len(h.mesh.xy)),np.zeros(len(h.mesh.xy))]
    links=sum(float(np.sum((link@ref)**2)) for i,j,ids,root,link in h.barrel_strips)
    np.testing.assert_allclose(G,links,atol=1.e-12)
    print('Real nonmatching round-hole rim traces agree with shared barrel law; G W/K',G,flush=True)


if __name__=='__main__':
    strip_oracle()
    mesh_oracle()

