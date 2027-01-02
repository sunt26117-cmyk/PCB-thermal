"""Independent-layer plated barrel links with common physical angular axis.

Offline P3 component. Each trace matrix evaluates its own layer basis at
the SAME ordered barrel strip sample positions. Skip antipads in each
individual strip, preserve passive-hole storage, and form one B^T B graph.
No arbitrary cross-layer nearest-node connection.
"""
from dataclasses import dataclass
import numpy as np
import scipy.sparse as sp
import shapely as s

@dataclass
class BarrelCoupling:
    K: sp.csr_matrix
    capacity: tuple
    links: int
    active_vias: int
    capacity_J_K: float


def assemble_barrels(traces, contacts, area_m2, depth_m, slab_m, *,
                     k_copper, rho_cp, active_vias=None, sections=None):
    traces=tuple(t.tocsr() for t in traces)
    layers=len(traces)
    area=np.asarray(area_m2,float)
    depth=np.asarray(depth_m,float);slab=np.asarray(slab_m,float)
    if not layers or not len(area) or not (np.isfinite(area).all() and (area>0).all()
            and np.isfinite(depth).all() and np.isfinite(slab).all() and (slab>0).all()
            and depth.shape==slab.shape==(layers,) and (np.diff(depth)>0).all()
            and np.isfinite([k_copper,rho_cp]).all() and min(k_copper,rho_cp)>0):
        raise ValueError('Invalid physical barrel geometry/material')
    nrows=traces[0].shape[0]
    if nrows%len(area) or not nrows:
        raise ValueError('Inconsistent angular sample axis')
    strips=nrows//len(area)
    active=len(area) if active_vias is None else active_vias
    if not isinstance(active,(int,np.integer)) or not 0<=active<=len(area):
        raise ValueError('Invalid active via count')
    contact=np.asarray(contacts,bool)
    if contact.shape!=(layers,nrows):
        raise ValueError('Barrel contact mask must share common angular axis')
    counts=[t.shape[1] for t in traces]
    for t in traces:
        if (t.shape[0]!=nrows or not t.shape[1] or not np.isfinite(t.data).all()
                or t.data.min(initial=0)<-1.e-10 or np.max(abs(t.sum(axis=1).A1-1))>1.e-10):
            raise ValueError('Invalid layer rim interpolation')
    if sections is None:
        section=tuple(t.T@np.repeat(area/strips,strips) for t in traces)
    else:
        section=tuple(np.asarray(a,float) for a in sections)
        if len(section)!=layers:raise ValueError('One storage section per layer')
    caps=[]
    for k,a in enumerate(section):
        if a.shape!=(counts[k],) or not np.isfinite(a).all() or (a<0).any() or not np.isclose(a.sum(),area.sum(),rtol=1.e-10,atol=1.e-15):
            raise ValueError('Barrel cross-section storage not conserved')
        caps.append(rho_cp*slab[k]*a)
    nactive=active*strips
    last=np.full(nactive,-1,int)
    hit_any=np.zeros(nactive,bool)
    kA=k_copper*np.repeat(area[:active]/strips,strips)
    links=[]
    offsets=np.r_[0,np.cumsum(counts)]
    for layer in range(layers):
        hit=contact[layer,:nactive]
        for other in np.unique(last[hit&(last>=0)]):
            ids=np.flatnonzero(hit&(last==other))
            hit_any[ids]=True
            root=np.sqrt(kA[ids]/(depth[layer]-depth[other]))
            a=(sp.diags(root)@traces[other][ids]).tocoo()
            b=(sp.diags(root)@traces[layer][ids]).tocoo()
            link=sp.csr_matrix((np.r_[a.data,-b.data],
                               (np.r_[a.row,b.row],np.r_[a.col+offsets[other],b.col+offsets[layer]])),
                               shape=(len(ids),offsets[-1]))
            links.append(link)
        last[hit]=layer
    if active and not hit_any.reshape(active,strips).any(axis=1).all():
        raise ValueError('Active barrel has no resolved copper-to-copper strip')
    if links:
        B=sp.vstack(links,format='csr')
        K=(B.T@B).tocsr()
        error=abs(K@np.ones(offsets[-1]))
        if np.any(error>1.e-12+1.e-10*np.asarray(abs(K).sum(axis=1)).ravel()):
            raise ValueError('Nonuniform trace creates false isothermal barrel flux')
        count=B.shape[0]
    else:
        K=sp.csr_matrix((offsets[-1],offsets[-1]));count=0
    capacity=float(sum(a.sum() for a in caps))
    np.testing.assert_allclose(capacity,rho_cp*float(area.sum())*float(slab.sum()),rtol=1.e-10,atol=1.e-12)
    return BarrelCoupling(K,tuple(caps),count,int(active),capacity)


def from_board(board,meshes,domain,copper,vias,*,walls=None,passive_vias=(),receiver=None):
    """Reuse existing physical rim sampling and exact circular storage.

    Fail closed if independently curved/rim geometry describes different
    angular sample points across layers. No production dispatch here.
    """
    from .hybrid_heat import _via_trace_and_storage
    from pcbthermal import viawell
    # Use the same Via implementation as hybrid_heat rather than duplicate
    # the physical area convention (finished barrel diameter and plating).
    from .hybrid_heat import Via
    active=len(vias)
    rows=np.asarray([*vias,*passive_vias],float)
    if not len(rows):
        return BarrelCoupling(sp.csr_matrix((sum(len(m.xy) for m in meshes),)*2),
                             tuple(np.zeros(len(m.xy)) for m in meshes),0,0,0.)
    if rows.ndim!=2 or rows.shape[1]!=3 or not np.isfinite(rows).all() or (rows[:,2]*1.e-3<=2*board.via_plating).any():
        raise ValueError('Invalid drilled barrel dimensions')
    if len(np.unique(rows[:,:2],axis=0))!=len(rows) or np.any(s.intersects_xy(domain,*rows[:,:2].T)):
        raise ValueError('Repeated or uncut via')
    n=viawell.RIM_SAMPLES
    angle=(np.arange(n)+.5)*(2*np.pi/n)
    circle=np.column_stack((np.cos(angle),np.sin(angle)))
    radius=np.broadcast_to(rows[:,2:]*.5+1.e-9,(len(rows),n)).copy()
    if walls:
        from scipy.spatial import cKDTree
        centers=list(walls)
        matches=cKDTree(centers).query_ball_point(rows[:,:2],r=1.e-8)
        for i,ids in enumerate(matches):
            if len(ids)>1:raise ValueError('Ambiguous barrel polygon')
            if ids:
                r,sides=walls[centers[ids[0]]];half=np.pi/sides
                radius[i]=r*np.cos(half)/np.cos(angle%(2*half)-half)+1.e-8
    area=np.array([Via(*(v*1.e-3)).copper_area(board.via_plating) for v in rows])
    mat=board.materials; slab=board.slab_thicknesses()
    traces=[];contacts=[];sections=[]
    reference=None
    for layer,mesh in enumerate(meshes):
        cap=np.zeros((board.layers,len(mesh.xy)))
        rim,trace,_=_via_trace_and_storage(board,mesh,rows,area.copy(),radius.copy(),circle,cap)
        if reference is None:reference=rim
        elif not np.allclose(reference,rim,rtol=0,atol=1.e-8):raise ValueError('Mismatched physical rim sample axes')
        traces.append(trace)
        contacts.append(s.intersects_xy(copper[layer],*rim.T))
        sections.append(cap[layer]/(mat.rho_copper*mat.cp_copper*slab[layer]))
    if receiver is not None:
        receiver.rims(traces,contacts,n)
    depth=np.r_[0.,np.cumsum(viawell.barrel_length(board,board.gap_thicknesses()))]
    return assemble_barrels(traces,contacts,area,depth,slab,k_copper=mat.k_copper,
                            rho_cp=mat.rho_copper*mat.cp_copper,active_vias=active,sections=sections)

