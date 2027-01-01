"""Independent plated-slot liner on a shared physical perimeter axis."""
from dataclasses import dataclass
import numpy as np
import scipy.sparse as sp
import shapely as s
from .mixed_slots import slot_edges
from .hybrid_mesh import _GRID
from pcbthermal import viawell

@dataclass
class SlotCoupling:
    K: sp.csr_matrix
    capacity: tuple
    axial_intervals: int

def _intervals(mesh, edges, rim):
    L=float(rim.length)
    tol=5*_GRID
    a,b=edges.a.copy(),edges.b.copy()
    x=np.asarray(s.line_locate_point(rim,s.points(mesh.xy[a])))%L
    y=np.asarray(s.line_locate_point(rim,s.points(mesh.xy[b])))%L
    chord=np.linalg.norm(mesh.xy[a]-mesh.xy[b],axis=1)
    d=(y-x)%L
    reverse=abs(d-chord)>tol
    a[reverse],b[reverse]=b[reverse].copy(),a[reverse].copy()
    x[reverse],y[reverse]=y[reverse].copy(),x[reverse].copy()
    d=(y-x)%L
    if np.any(abs(d-chord)>tol) or np.any(d<=0):
        raise ValueError('Rim trace does not follow the physical perimeter')
    # Use one unwrapped interval per directed edge; split at coordinate zero.
    result=[]
    for u,v,p,h in zip(a,b,x,d):
        q=p+h
        if q>L:
            result.extend([(p,L,p,h,u,v),(0.,q-L,p-L,h,u,v)])
        else:
            result.append((p,q,p,h,u,v))
    result.sort()
    if abs(result[0][0])>tol or abs(result[-1][1]-L)>tol or any(abs(i[1]-j[0])>tol for i,j in zip(result,result[1:])):
        raise ValueError('Nonmatching slot perimeter coverage failed')
    return result

def assemble_slots(board,meshes,slot_rims):
    counts=[len(m.xy) for m in meshes]
    off=np.r_[0,np.cumsum(counts)]
    mat=board.materials
    slab=board.slab_thicknesses()
    if len(meshes)!=board.layers:
        raise ValueError('Slot layer count mismatch')
    caps=[np.zeros(n) for n in counts]
    if not slot_rims:
        return SlotCoupling(sp.csr_matrix((off[-1],off[-1])),tuple(caps),0)
    traces=[slot_edges(m,slot_rims,board.via_plating) for m in meshes]
    distance=viawell.barrel_length(board,board.gap_thicknesses())
    k=mat.k_copper
    cp=mat.rho_copper*mat.cp_copper
    rr=[];cc=[];vv=[];pairs=0
    def link(nodes,vec,scale):
        nodes=np.asarray(nodes)
        rr.extend(np.repeat(nodes,len(nodes)))
        cc.extend(np.tile(nodes,len(nodes)))
        vv.extend((scale*np.outer(vec,vec)).ravel())
    for index,(slot,rim) in enumerate(slot_rims):
        area=slot.copper_area(board.via_plating)
        L=rim.length
        intervals=[]
        for j,m in enumerate(meshes):
            edge=traces[j][index]
            np.add.at(caps[j],edge.a,.5*cp*slab[j]*edge.area_m2)
            np.add.at(caps[j],edge.b,.5*cp*slab[j]*edge.area_m2)
            for a,b,g in zip(edge.a,edge.b,k*slab[j]*edge.area_m2/edge.length_m**2):
                link([a+off[j],b+off[j]],[1.,-1.],g)
            intervals.append(_intervals(m,edge,rim))
        for j,(left,right) in enumerate(zip(intervals,intervals[1:])):
            i=h=0;cover=0.
            while i<len(left) and h<len(right):
                l,r,p,d,a,b=left[i]
                ll,rrr,pp,dd,c,e=right[h]
                lo=max(l,ll);hi=min(r,rrr)
                if hi>lo:
                    delta=hi-lo
                    for q in (.5-.5/np.sqrt(3),.5+.5/np.sqrt(3)):
                        t=lo+q*delta
                        f=(t-p)/d;g=(t-pp)/dd
                        link([a+off[j],b+off[j],c+off[j+1],e+off[j+1]],
                             [1-f,f,g-1,-g],.5*k*area*delta/(L*distance[j]))
                    cover+=delta;pairs+=1
                if r<=rrr:i+=1
                if rrr<=r:h+=1
            if not np.isclose(cover,L,rtol=1.e-7,atol=5*_GRID):
                raise ValueError('Incomplete axial slot overlap')
    K=sp.coo_matrix((vv,(rr,cc)),shape=(off[-1],off[-1])).tocsr()
    error=abs(K@np.ones(off[-1]))
    if np.any(error>1.e-12+1.e-10*np.asarray(abs(K).sum(axis=1)).ravel()):
        raise ValueError('Slot matrix violates constant field conservation')
    expected=cp*sum(slot.copper_area(board.via_plating) for slot,rim in slot_rims)*sum(slab)
    np.testing.assert_allclose(sum(c.sum() for c in caps),expected,rtol=1.e-10,atol=1.e-12)
    return SlotCoupling(K,tuple(caps),pairs)

