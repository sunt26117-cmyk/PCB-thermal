"""Straight-cell nonmatching vertical thermal coupling, offline P3 prototype.

P1 triangles and axis-aligned Q1 rectangles can be meshed independently
on each foil. Intersect adjacent cells locally; integrate their two bases
on the actual overlap. Assemble positive-semidefinite variational links
int(g (N_a,-N_b)^T (N_a,-N_b) dA). No global supermesh temperature DOFs.

Coordinates mm; gap and half-foil correction m; kz W/(m K); K in W/K.
Analytic curved elements, barrels, slots, and production dispatch are not
implemented here. Do not silently omit any of them in a real solve.
"""
from dataclasses import dataclass
import numpy as np
import scipy.sparse as sp
import shapely as s

from .hybrid_mesh import element_geometry

# Positive 7-point degree-five triangle quadrature. Q1*Q1 on planar
# rectangles is degree four; multiplying P1 is no higher. The coefficient
# within an intersected material-element pair is constant.
_BARY = np.array([[1/3,1/3,1/3],
                  [.059715871789770,.470142064105115,.470142064105115],
                  [.470142064105115,.059715871789770,.470142064105115],
                  [.470142064105115,.470142064105115,.059715871789770],
                  [.797426985353087,.101286507323456,.101286507323456],
                  [.101286507323456,.797426985353087,.101286507323456],
                  [.101286507323456,.101286507323456,.797426985353087]])
_WEIGHT=np.array([.225,*([.132394152788506]*3),*([.125939180544827]*3)])
_BARY2=np.array([[2/3,1/6,1/6],[1/6,2/3,1/6],[1/6,1/6,2/3]])
_WEIGHT2=np.full(3,1/3)


@dataclass
class OverlapCoupling:
    K: sp.csr_matrix
    area_mm2: float
    conductance_W_K: float
    overlap_pairs: int
    quadrature_triangles: int
    max_area_error_mm2: float
    max_row_error_W_K: float
    exact_matching_pairs: int = 0
    spatial_workers: int = 1


def _basis(mesh,index,points):
    """Evaluate each requested adjacent cell on overlap quadrature points."""
    nodes=np.empty((len(index),4),int)
    N=np.zeros((len(index),points.shape[1],4))
    is_tri=index<len(mesh.tri)
    if is_tri.any():
        cells=mesh.tri[index[is_tri]]
        nodes[is_tri,:3]=cells
        nodes[is_tri,3]=cells[:,0]
        a,b,c=mesh.xy[cells].transpose(1,0,2)
        u,v=b-a,c-a
        d=u[:,0]*v[:,1]-u[:,1]*v[:,0]
        if np.any(d<=0):
            raise ValueError('Inverted P1 cell')
        q=points[is_tri]-a[:,None,:]
        bb=(q[:,:,0]*v[:,None,1]-q[:,:,1]*v[:,None,0])/d[:,None]
        cc=(u[:,None,0]*q[:,:,1]-u[:,None,1]*q[:,:,0])/d[:,None]
        N[is_tri,:,:3]=np.stack((1-bb-cc,bb,cc),axis=2)
    if (~is_tri).any():
        cells=mesh.quad[index[~is_tri]-len(mesh.tri)]
        nodes[~is_tri]=cells
        a,b,c,d=mesh.xy[cells].transpose(1,0,2)
        dx=b[:,0]-a[:,0];dy=d[:,1]-a[:,1]
        if np.any(dx<=0)|np.any(dy<=0) or not (np.allclose(b[:,1],a[:,1],rtol=0,atol=1e-10)
             and np.allclose(d[:,0],a[:,0],rtol=0,atol=1e-10)
             and np.allclose(c,b+d-a,rtol=0,atol=1e-10)):
            raise ValueError('Expected axis-aligned ordered Q1 rectangles')
        p=(points[~is_tri]-a[:,None,:])/np.stack((dx,dy),axis=1)[:,None,:]
        x,y=p[:,:,0],p[:,:,1]
        N[~is_tri]=np.stack(((1-x)*(1-y),x*(1-y),x*y,(1-x)*y),axis=2)
    if not np.isfinite(N).all():
        raise ValueError('Nonfinite overlap basis')
    if N.min(initial=0)<-1.e-6 or N.max(initial=0)>1+1.e-6:
        bad=np.argwhere((N<-1.e-6)|(N>1+1.e-6))
        t,q,c=bad[0]
        raise ValueError(f'Overlap quadrature outside element {index[t]} N={N[t,q].tolist()}, vertices={mesh.xy[nodes[t]].tolist()}, point={points[t,q].tolist()}')
    if np.max(abs(N.sum(axis=2)-1),initial=0)>1.e-10:
        raise ValueError('Partition of unity failed')
    return nodes,N


def _quadrature(polygons,areas,bary=_BARY):
    """Convex polygon fan; integrate every positive area without dropping it."""
    original_areas=areas
    parent=np.arange(len(polygons))
    # GEOS may return a GeometryCollection (polygon plus zero-area point/
    # line) at coincident snapped boundaries. Retain EVERY positive-area
    # polygon component, with its original material-pair owner. Do not
    # discard a positive-area nonpolygon or a coverage mismatch.
    for _ in range(4):
        if np.all(s.get_type_id(polygons)==3):
            break
        pieces,owner=s.get_parts(polygons,return_index=True)
        positive=s.area(pieces)>0
        pieces,owner=pieces[positive],owner[positive]
        if not len(pieces):
            raise ValueError('Positive overlap has no polygon component')
        polygons,parent=pieces,parent[owner]
    if np.any(s.get_type_id(polygons)!=3) or np.any(s.get_num_interior_rings(polygons)):
        raise ValueError('Unsupported positive-area overlap component')
    areas=s.area(polygons)
    if not np.allclose(np.bincount(parent,weights=areas,minlength=len(original_areas)),
                       original_areas,rtol=1.e-8,atol=1.e-12):
        raise ValueError('Overlap component areas do not conserve original pair')
    nums=s.get_num_coordinates(polygons)
    coord=s.get_coordinates(polygons)
    starts=np.cumsum(nums)-nums
    count=nums-3
    if np.any(count<1):
        raise ValueError('Positive intersection has no polygon fan')
    owner=np.repeat(np.arange(len(polygons)),count)
    step=np.arange(count.sum())-np.repeat(np.cumsum(count)-count,count)+1
    root=starts[owner]
    tri=np.stack((coord[root],coord[root+step],coord[root+step+1]),axis=1)
    ab,ac=tri[:,1]-tri[:,0],tri[:,2]-tri[:,0]
    area=.5*abs(ab[:,0]*ac[:,1]-ab[:,1]*ac[:,0])
    # A zero-area collinear fan piece is harmless; nonzero pieces all count.
    check=np.bincount(owner,weights=area,minlength=len(areas))
    if not np.allclose(check,areas,rtol=1.e-8,atol=1.e-12):
        raise ValueError('Overlap fan does not tile polygon')
    active=area>0
    tri,area,owner=tri[active],area[active],owner[active]
    points=np.einsum('qi,tij->tqj',bary,tri)
    return parent[owner],points,area


def _matching_groups(a,b):
    """Exact cyclic coordinates only; no approximate/near-shape matching."""
    for m,ca,cb,oa,ob in ((3,a.tri,b.tri,0,0),
                          (4,a.quad,b.quad,len(a.tri),len(b.tri))):
        if not len(ca) or not len(cb):continue
        def canonical(mesh,cells):
            coords=mesh.xy[cells]
            first=np.lexsort((coords[:,:,1],coords[:,:,0]),axis=1)[:,0]
            order=(first[:,None]+np.arange(m))%m
            ids=np.take_along_axis(cells,order,axis=1)
            xy=np.ascontiguousarray(mesh.xy[ids],dtype=np.float64)
            xy[xy==0.]=0.
            keys=xy.reshape(len(xy),2*m).view(np.dtype((np.void,16*m))).ravel()
            return ids,keys
        aa,ka=canonical(a,ca);bb,kb=canonical(b,cb)
        _,i,j=np.intersect1d(ka,kb,return_indices=True)
        if not len(i):continue
        if not np.array_equal(a.xy[aa[i]],b.xy[bb[j]]):
            raise ValueError('Exact matching cell keys disagree')
        if m==3:
            mass=(np.ones((3,3))+np.eye(3))/12.
        else:
            mass=np.array([[4,2,1,2],[2,4,2,1],[1,2,4,2],[2,1,2,4]],float)/36.
        yield i+oa,j+ob,aa[i],bb[j],np.kron(np.array([[1.,-1.],[-1.,1.]]),mass)


def assemble_overlap(a,b,*,gap_m,kz,half_a_m=0.,half_b_m=0.,batch=512,pair_batch=4096,merge='tree',exact_matching=False,degree2=False,spatial_workers=1):
    """Use the physical series thickness of each intersecting material pair.

    half_a_m, half_b_m: scalar or per-element extra half-foil resin thickness
    on that side, as in the current shared-grid through-thickness formula.
    """
    if getattr(a,'curves',None) is not None or getattr(b,'curves',None) is not None:
        raise ValueError('Analytic curved-cell overlaps not yet supported')
    if not np.isfinite([gap_m,kz]).all() or gap_m<=0 or kz<=0:
        raise ValueError('Invalid positive gap or conductivity')
    if not 1<=batch<=8192 or not 1<=pair_batch<=8192 or merge not in ('tree','linear'):
        raise ValueError('Invalid batch memory bound or sparse merge policy')
    A,B=element_geometry(a),element_geometry(b)
    if not len(A) or not len(B):
        raise ValueError('Both layers must have physical area')
    area_a,area_b=s.area(A),s.area(B)
    if np.any(area_a<=0) or np.any(area_b<=0):
        raise ValueError('Degenerate material element')
    ha=np.broadcast_to(np.asarray(half_a_m,float),area_a.shape)
    hb=np.broadcast_to(np.asarray(half_b_m,float),area_b.shape)
    if not (np.isfinite(ha).all() and np.isfinite(hb).all() and (ha>=0).all() and (hb>=0).all()):
        raise ValueError('Invalid half-foil correction')
    tree=s.STRtree(B)
    na,nb=len(a.xy),len(b.xy)
    K=sp.csr_matrix((na+nb,na+nb))
    levels=[]
    cov_a=np.zeros(len(A));cov_b=np.zeros(len(B))
    pairs=pieces=0; gtotal=0.
    matched=np.full(len(A),-1,int)
    analytic_pairs=0
    if exact_matching:
        for i,j,an,bn,M in _matching_groups(a,b):
            if np.any(matched[i]>=0):
                raise ValueError('Duplicate analytic pairing')
            matched[i]=j
            ar=area_a[i]
            np.add.at(cov_a,i,ar);np.add.at(cov_b,j,ar)
            g=kz/(gap_m+ha[i]+hb[j])
            gtotal+=float((g*ar*1.e-6).sum())
            for pos in range(0,len(i),pair_batch):
                sel=slice(pos,pos+pair_batch)
                nodes=np.c_[an[sel],na+bn[sel]]
                local=M[None,:,:]*(g[sel]*ar[sel]*1.e-6)[:,None,None]
                rows=np.broadcast_to(nodes[:,:,None],local.shape).ravel()
                cols=np.broadcast_to(nodes[:,None,:],local.shape).ravel()
                chunk=sp.csr_matrix((local.ravel(),(rows,cols)),shape=K.shape)
                K=K+chunk
            analytic_pairs+=len(i)
        pairs+=analytic_pairs
    def process_pairs(payload):
        i,j=payload
        # Only skip the exact pair already integrated analytically.
        # All other intersections still traverse the usual area audit.
        todo=matched[i]!=j
        i,j=i[todo],j[todo]
        if not len(i):return []
        overlap=s.intersection(A[i],B[j])
        ar=s.area(overlap)
        use=ar>0
        i,j,overlap,ar=i[use],j[use],overlap[use],ar[use]
        if not len(i):return []
        g=kz/(gap_m+ha[i]+hb[j])
        total=float((g*ar*1.e-6).sum())
        chunks=[]
        pp=(i<len(a.tri))&(j<len(b.tri))
        groups=[(pp,True),(~pp,False)] if degree2 else [(np.ones(len(i),bool),False)]
        for mask,linear in groups:
            if not mask.any():continue
            owner,pts,subarea=_quadrature(overlap[mask],ar[mask],_BARY2 if linear else _BARY)
            an,anb=_basis(a,i[mask][owner],pts);bn,bnb=_basis(b,j[mask][owner],pts)
            if linear:
                an,anb=an[:,:3],anb[:,:,:3]
                bn,bnb=bn[:,:3],bnb[:,:,:3]
            nodes=np.c_[an,na+bn]
            shape=np.concatenate((anb,-bnb),axis=2)
            weight=(g[mask][owner]*subarea*1.e-6)[:,None]*(_WEIGHT2 if linear else _WEIGHT)
            local=np.einsum('tqi,tqj,tq->tij',shape,shape,weight,optimize=True)
            rows=np.broadcast_to(nodes[:,:,None],local.shape).ravel()
            cols=np.broadcast_to(nodes[:,None,:],local.shape).ravel()
            chunk=sp.csr_matrix((local.ravel(),(rows,cols)),shape=K.shape)
            chunk.eliminate_zeros()
            chunks.append((chunk,len(owner)))
        return [(i,j,ar,total,chunks)]

    def candidates():
        # Each submitted task owns at most pair_batch candidate pairs.
        # This also bounds retained CSR results for a highly nonconforming
        # cell spanning a large number of fine neighbor cells.
        for start in range(0,len(A),batch):
            ia,ib=tree.query(A[start:start+batch],predicate='intersects')
            ia=ia+start
            for k in range(0,len(ia),pair_batch):
                yield ia[k:k+pair_batch],ib[k:k+pair_batch]

    def batches():
        if not isinstance(spatial_workers,int) or not 1<=spatial_workers<=8:
            raise ValueError('Invalid spatial overlap worker count')
        if spatial_workers==1:
            for payload in candidates():
                yield process_pairs(payload)
            return
        from pcbthermal import memory
        from concurrent.futures import ThreadPoolExecutor
        from collections import deque
        estimate=memory.process_rss_bytes()+spatial_workers*(pair_batch*6*64*32+16*(na+nb))
        if not memory.check_desktop_budget('nonmatching_spatial_overlap',estimate)[0]:
            raise MemoryError('Requested spatial overlap threads exceed budget')
        jobs=iter(candidates())
        with ThreadPoolExecutor(max_workers=spatial_workers) as pool:
            pending=deque()
            for _ in range(spatial_workers):
                payload=next(jobs,None)
                if payload is not None:pending.append(pool.submit(process_pairs,payload))
            while pending:
                yield pending.popleft().result()
                payload=next(jobs,None)
                if payload is not None:pending.append(pool.submit(process_pairs,payload))

    for items in batches():
        for i,j,ar,total,chunks in items:
            np.add.at(cov_a,i,ar);np.add.at(cov_b,j,ar)
            gtotal+=total
            pairs+=len(i)
            for chunk,n in chunks:
                if merge=='linear':
                    K=K+chunk
                else:
                    level=0
                    while level<len(levels) and levels[level] is not None:
                        chunk=levels[level]+chunk
                        levels[level]=None
                        level+=1
                    if level==len(levels):
                        levels.append(chunk)
                    else:
                        levels[level]=chunk
                pieces+=n
    if merge=='tree':
        for chunk in reversed(levels):
            if chunk is not None:
                K=K+chunk
        levels.clear()
    err_a=abs(cov_a-area_a);err_b=abs(cov_b-area_b)
    if (np.any(err_a>1.e-10+1.e-8*area_a) or np.any(err_b>1.e-10+1.e-8*area_b)
        or not np.isclose(cov_a.sum(),area_a.sum(),rtol=1.e-9,atol=1.e-9)
        or not np.isclose(cov_b.sum(),area_b.sum(),rtol=1.e-9,atol=1.e-9)):
        raise ValueError('Nonmatching layer coverage failed: miss or overlapping element')
    K=(K+K.T)*.5;K.eliminate_zeros()
    rows=K@np.ones(na+nb)
    row_err=float(abs(rows).max(initial=0.))
    row_scale=np.asarray(abs(K).sum(axis=1)).ravel()
    if np.any(abs(rows)>1.e-13+1.e-10*row_scale):
        raise ValueError('Uniform temperature creates a false vertical flux')
    uniform_jump=K@np.r_[np.ones(na),np.zeros(nb)]
    if not np.allclose([uniform_jump[:na].sum(),uniform_jump[na:].sum()],
                       [gtotal,-gtotal],rtol=1.e-9,atol=1.e-12):
        raise ValueError('Constant-jump flux not conservative')
    return OverlapCoupling(K,float(cov_a.sum()),gtotal,pairs,pieces,
                           float(max(err_a.max(initial=0),err_b.max(initial=0))),row_err,analytic_pairs,spatial_workers)









