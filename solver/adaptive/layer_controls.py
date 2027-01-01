"""Experimental per-layer nested controls for fixed-k, bare steady thermal.

Original physical integration and shared Galerkin assembly are untouched.
If P is the existing shared prolongation, this module constructs Q_l on
the shared temperature field. The effective fine map is P @ Q_l.
There is deliberately no production/GUI dispatch in this prototype.
"""
from dataclasses import dataclass
from time import perf_counter

import numpy as np
import scipy.sparse as sp
import shapely as s
from scipy.ndimage import minimum_filter

from .hybrid_mesh import Mesh
from .hybrid_fem import sampling
from .hybrid_fans import acceptable_stars


@dataclass
class LayerLayout:
    maps: tuple

    def __post_init__(self):
        if not self.maps:
            raise ValueError('At least one layer required')
        self.maps=tuple(p.tocsr() for p in self.maps)
        n=self.maps[0].shape[0]
        for p in self.maps:
            if p.shape[0]!=n or not p.shape[1] or not np.isfinite(p.data).all():
                raise ValueError('Invalid layer map')
            if p.data.min(initial=0)<-1.e-10 or not np.allclose(p.sum(axis=1).A1,1.,atol=1.e-10,rtol=0):
                raise ValueError('Map must preserve constants and nonnegative interpolation')
        self.n_shared=n
        self.offsets=np.r_[0,np.cumsum([p.shape[1] for p in self.maps])]
        self.Q=sp.block_diag(self.maps,format='csr')

    @property
    def counts(self):
        return np.diff(self.offsets)

    def reconstruct(self,x):
        return (self.Q @ np.asarray(x).ravel()).reshape(len(self.maps),self.n_shared)

    def project_vector(self,v):
        return self.Q.T @ np.asarray(v).ravel()

    def project(self,K,c,g,q):
        if K.shape!=(self.Q.shape[0],self.Q.shape[0]):
            raise ValueError('Physical shared matrix and maps disagree')
        R=(self.Q.T@K@self.Q).tocsr()
        R=(R+R.T)*.5
        cr=self.project_vector(c)
        gr=self.project_vector(g)
        qr=self.project_vector(q)
        # Matrix row sums should equal external sink links. Reconstruct only
        # roundoff-scale diagonal cancellation, not a physical model error.
        row=R@np.ones(R.shape[0])
        physical_row=K@np.ones(K.shape[0])
        physical_abs=np.asarray(abs(K).sum(axis=1)).ravel()
        eps=np.finfo(float).eps
        if np.any(abs(physical_row-np.asarray(g).ravel())>1.e-10+256*eps*physical_abs):
            raise ValueError('Input matrix row-sum conservation violated')
        roundoff_bound=1.e-10+512*eps*(np.asarray(abs(R).sum(axis=1)).ravel()+self.Q.T@physical_abs)
        if np.any(abs(row-gr)>roundoff_bound):
            raise ValueError('Projected row-sum conservation violated')
        R.setdiag(R.diagonal()+gr-row)
        R.eliminate_zeros()
        for name, projected, original in [('capacity',cr,c),('sink',gr,g),('power',qr,q)]:
            if not np.isclose(projected.sum(),np.asarray(original).sum(),rtol=1.e-11,atol=1.e-12):
                raise ValueError(f'{name} projection not conservative')
        return R,cr,gr,qr


def support_material(heat):
    """True if a shared control basis sees Cu and/or core on each foil.

    Count support on the original integration elements, not a guessed copper
    label on triangles of the already-reduced control mesh.
    """
    integration=heat.integration_mesh
    n=len(integration.xy)
    fill=np.asarray(heat.fill,dtype=bool)
    copper=np.zeros((len(fill),n),bool)
    resin=np.zeros_like(copper)
    start=0
    for cells in (integration.tri,integration.quad):
        m=cells.shape[1]; end=start+len(cells)
        for k in range(len(fill)):
            np.logical_or.at(copper[k],cells.ravel(),np.repeat(fill[k,start:end],m))
            np.logical_or.at(resin[k],cells.ravel(),np.repeat(~fill[k,start:end],m))
        start=end
    P=heat.prolong_xy
    if P is not None:
        if P.data.min(initial=0.) < -1.e-10:
            raise ValueError('Unexpected signed shared map')
        # Sparse support must count even tiny positive interpolation weights.
        support=P.copy()
        support.data=(support.data>0).astype(float)
        support.eliminate_zeros()
        copper=(support.T@copper.T.astype(float)).T>0
        resin=(support.T@resin.T.astype(float)).T>0
    return copper,resin


def locked_nodes(mesh):
    n=len(mesh.xy)
    locked=np.zeros(n,bool)
    locked[mesh.quad]=True
    if getattr(mesh,'curves',None) is not None:
        locked[mesh.tri[mesh.curves.cell]]=True
    if getattr(mesh,'fan_nodes',0):
        locked[-mesh.fan_nodes:]=True
    # A triangle star touching physical boundary or non-P1 cell is not
    # independently removable. Do not alter boundary/arc constraints.
    a,b=mesh.tri.ravel(),np.roll(mesh.tri,1,axis=1).ravel()
    key=np.minimum(a,b).astype(np.int64)*n+np.maximum(a,b)
    order=key.argsort()
    at=np.flatnonzero(np.r_[True,np.diff(key[order])!=0]) if len(key) else np.empty(0,int)
    if len(at):
        edge=order[at[np.diff(np.r_[at,len(key)])!=2]]
        locked[a[edge]]=locked[b[edge]]=True
    return locked


def candidate_masks(system,d,short_edge_mm=.025,uniform_interior=False):
    h,mesh=system.heat,system.heat.mesh
    cu,fr=support_material(h)
    both=cu&fr
    n=len(mesh.xy); pitch=system.pitch
    if not np.isfinite(short_edge_mm) or not 0.<short_edge_mm<=.2:
        raise ValueError('Invalid experimental short-edge limit')
    tri=mesh.tri
    a,b=tri.ravel(),np.roll(tri,-1,axis=1).ravel()
    distances=np.linalg.norm(mesh.xy[a]-mesh.xy[b],axis=1)
    shortest=np.full(n,np.inf)
    np.minimum.at(shortest,a,distances); np.minimum.at(shortest,b,distances)
    # Keep a generous but bounded local fan; never bridge a long region.
    longest=np.zeros(n)
    np.maximum.at(longest,a,distances);np.maximum.at(longest,b,distances)
    base=(~locked_nodes(mesh))&(shortest<min(short_edge_mm,.75*pitch))&(longest<=max(.35,3*pitch))
    xy=mesh.xy
    origin=np.array(system.case.bounds[:2])
    ix,iy=np.clip(np.floor((xy-origin)/pitch).astype(int),0,np.array(system.levels.shape[::-1])-1).T
    base &= minimum_filter(system.levels,size=3)[iy,ix]>=1
    protected=list(getattr(system.case,'driven',()))
    if getattr(system.case,'mesh_inputs',None):
        protected.extend(system.case.mesh_inputs[1])
    for row in d.get('probes') or ():
        _,_,x,y,w,h,*_=row
        protected.append(s.box(x-w/2,y-h/2,x+w/2,y+h/2))
    if protected:
        hit=s.STRtree(protected).query(s.points(xy[base]),predicate='dwithin',distance=max(.1,2*pitch))[0]
        base[np.flatnonzero(base)[np.unique(hit)]]=False
    holes=np.asarray([*system.case.vias,*getattr(system.case,'passive_vias',())],float)
    if len(holes) and base.any():
        indices=np.flatnonzero(base)
        guard=max(.1,pitch)
        tree=s.STRtree(s.points(holes[:,:2]))
        i,j=tree.query(s.points(xy[indices]),predicate='dwithin',distance=holes[:,2].max()/2+guard)
        near=np.linalg.norm(xy[indices[i]]-holes[j,:2],axis=1)<=holes[j,2]/2+guard
        base[indices[i[near]]]=False
    if getattr(system.case,'slot_rims',()):
        rings=[r for _,r in system.case.slot_rims]
        hit=s.STRtree(rings).query(s.points(xy[base]),predicate='dwithin',distance=max(.1,pitch))[0]
        base[np.flatnonzero(base)[np.unique(hit)]]=False
    # On the optional broader route, only consider material-uniform nodes
    # belonging to an actual acute or sub-pitch triangle, not ordinary
    # coarse lattice points.
    dense=np.zeros(n,bool)
    points=xy[tri]
    p,q=points[:,1]-points[:,0],points[:,2]-points[:,0]
    det=abs(p[:,0]*q[:,1]-p[:,1]*q[:,0])
    sides=((np.roll(points,1,axis=1)-np.roll(points,-1,axis=1))**2).sum(2)
    ss=np.sort(sides,axis=1)
    sin_angle=det/np.sqrt(np.maximum(ss[:,1]*ss[:,2],1.e-300))
    flagged=(sin_angle<np.sin(np.deg2rad(5.)))|(ss[:,0]<(0.2*pitch)**2)
    dense[tri[flagged]]=True
    masks=[]
    for k in range(len(cu)):
        foreign=both[np.arange(len(cu))!=k].any(axis=0)
        own_uniform=cu[k]^fr[k]
        candidate=base & (foreign | (dense if uniform_interior else False)) & own_uniform
        # All vertices of every incident control triangle must have the
        # same own-layer material support (including any original fine node
        # to which they contribute). Reject uncertain material transitions.
        same=(own_uniform[tri].all(axis=1)&
               ((cu[k,tri].sum(axis=1)==0)|(cu[k,tri].sum(axis=1)==3)))
        candidate[tri[~same].ravel()]=False
        masks.append(candidate)
    return tuple(masks),shortest


def contract(mesh,candidate,shortest,passes=3):
    """Build Q from shared control nodes to reduced controls in one layer.

    Independent interior P1 fans are removed only if exact per-star
    triangulation remains valid, conserves area, and passes existing
    quality checks. No new CAD, electrical, or physical material geometry.
    """
    xy=mesh.xy
    n=len(xy); tri=mesh.tri.copy()
    keep=np.ones(n,bool)
    active=candidate.copy() & ~locked_nodes(mesh)
    for _ in range(passes):
        c=np.flatnonzero(active&keep)
        if not len(c):break
        rank=np.full(n,n)
        ix,iy=xy[c].T
        order=np.lexsort((iy,ix,shortest[c]))
        rank[c[order]]=np.arange(len(c))
        if not len(tri):break
        face=np.flatnonzero((rank[tri]<n).any(axis=1))
        if not len(face):break
        around=tri[face]
        best=rank.copy()
        np.minimum.at(best,around,rank[around].min(axis=1)[:,None])
        drop=(best==rank)&(rank<n)
        rows,cols=np.nonzero(drop[around])
        if not len(rows):break
        v=around[rows,cols]; u=around[rows,(cols+1)%3]; w=around[rows,(cols+2)%3]
        angle=np.arctan2(xy[u,1]-xy[v,1],xy[u,0]-xy[v,0])
        order=np.lexsort((angle,v))
        v,u,w,rows=v[order],u[order],w[order],rows[order]
        starts=np.flatnonzero(np.r_[True,np.diff(v)!=0])
        ends=np.r_[starts[1:],len(v)]
        remove=[]; replacements=[]
        for a,b in zip(starts,ends):
            node=int(v[a]); active[node]=False
            ring=u[a:b]
            if len(ring)<4 or len(np.unique(ring))!=len(ring) or not np.array_equal(np.roll(ring,-1),w[a:b]):
                continue
            poly=s.Polygon(xy[ring])
            if not poly.is_valid or poly.area<=0:continue
            parts=s.get_parts(s.constrained_delaunay_triangles(poly))
            if len(parts)!=len(ring)-2:continue
            coords=s.get_coordinates(parts).reshape(-1,4,2)[:,:3]
            lookup={tuple(xy[k]):int(k) for k in ring}
            try:
                repl=np.array([[lookup[tuple(q)] for q in cell] for cell in coords])
            except KeyError:
                continue
            p,q=coords[:,1]-coords[:,0],coords[:,2]-coords[:,0]
            det=p[:,0]*q[:,1]-p[:,1]*q[:,0]
            if np.any(abs(det)<=1.e-12*(p*p+q*q).sum(axis=1)):continue
            repl[det<0]=repl[det<0,::-1]
            old=tri[face[rows[a:b]]]
            if not np.isclose(s.area(parts).sum(),poly.area,atol=1.e-13,rtol=1.e-10):continue
            if not acceptable_stars(xy[old],xy[repl],np.array([0]),np.array([0]))[0]:
                continue
            remove.extend(face[rows[a:b]])
            replacements.append(repl)
            keep[node]=False
        if not replacements:break
        tri=np.vstack([np.delete(tri,np.array(remove),axis=0),*replacements])
    if keep.all():
        return sp.eye(n,format='csr'),mesh
    index=np.cumsum(keep)-1
    macro=Mesh(xy[keep],index[tri],index[mesh.quad],mesh.fan_nodes)
    if mesh.curves is not None:
        from .hybrid_bores import remap_controls
        macro=remap_controls(mesh,macro,index)
    removed=np.flatnonzero(~keep)
    weights=sampling(macro,xy[removed]).tocoo()
    P=sp.csr_matrix((np.r_[np.ones(keep.sum()),weights.data],
                     (np.r_[np.flatnonzero(keep),removed[weights.row]],
                      np.r_[index[keep],weights.col])),shape=(n,len(macro.xy)))
    if P.data.min(initial=0.)< -1.e-10 or np.max(abs(P.sum(axis=1).A1-1))>1.e-10 or np.max(abs(P@macro.xy-xy))>1.e-8:
        raise ValueError('Layer map failed constant/linear consistency')
    return P,macro


def build_layout(system,d,passes=3,short_edge_mm=.025,uniform_interior=False,bare_coupled=False):
    """Offline fixed-k bare steady layout. Coupled mode is opt-in for its test."""
    electrical=bool((d.get('electrical') or {}).get('enabled'))
    nonlinear=d.get('nonlinear') or {}
    if bare_coupled:
        allowed={'enabled','tolT','tolP','maxIter','relax','tLimitC','runawayTempC','deductTimOcclusion'}
        if not electrical or set(nonlinear)-allowed:
            raise ValueError('Coupled prototype only permits temperature-dependent electrical resistance, fixed thermal operator')
    elif electrical or nonlinear.get('enabled'):
        raise ValueError('Pure thermal prototype excludes electric/nonlinear')
    if d.get('runMode')!='steady' or (d.get('environment') or {}).get('mode','bare')!='bare' or d.get('packagePaths') or d.get('heatsinkBlocks'):
        raise ValueError('P2.1 prototype is bare steady without sinks/packages')
    if not np.isnan(system.heat.cut_C).all():
        raise ValueError('P2.1 prototype requires whole-board free temperatures')
    t=perf_counter()
    masks,shortest=candidate_masks(system,d,short_edge_mm,uniform_interior)
    maps=[]; meshes=[]; detail=[]
    for k,mask in enumerate(masks):
        P,mesh=contract(system.heat.mesh,mask,shortest,passes=passes)
        maps.append(P);meshes.append(mesh)
        detail.append(dict(layer=k+1,candidates=int(mask.sum()),removed=int(P.shape[0]-P.shape[1]),
                           nodes=int(P.shape[1]),triangles=len(mesh.tri)))
    return LayerLayout(tuple(maps)),meshes,dict(layers=detail,short_edge_mm=short_edge_mm,uniform_interior=uniform_interior,planning_s=perf_counter()-t)


def enrich(layout,target,*,tol=.02,max_promote=5000):
    """Promote eliminated rows with large residual indicator; not an error bound.

    Keep every other interpolation row exactly. Newly restored temperature
    values become independent unknowns on the original shared control mesh.
    """
    maps=[]; total=0
    for p,indicator in zip(layout.maps,target):
        # Original retained nodes have explicit identity rows. Promoting an
        # interpolated row restores its own shared-node temperature unknown.
        eliminated=np.diff(p.indptr)>1
        at=np.flatnonzero(eliminated & (abs(indicator)>tol))
        if len(at)>max_promote:
            at=at[np.argsort(abs(indicator[at]))[-max_promote:]]
        if not len(at):
            maps.append(p);continue
        coo=p.tocoo()
        keep=~np.isin(coo.row,at)
        q=sp.csr_matrix((np.r_[coo.data[keep],np.ones(len(at))],
                         (np.r_[coo.row[keep],at],np.r_[coo.col[keep],p.shape[1]+np.arange(len(at))])),
                        shape=(p.shape[0],p.shape[1]+len(at)))
        maps.append(q);total+=len(at)
    return LayerLayout(tuple(maps)),total
