"""Repair exactly collinear CAD-lattice ghost triangles in straight meshes.

Never remove a positive-area triangle by aspect ratio or area tolerance.
If the zero-area triangle bridges subdivisions of a long edge, stitch all
incident real faces at the retained middle point. Quads touched by the
stitch become local triangles; neighboring physical boundaries stay put.
"""
import numpy as np
from .hybrid_mesh import Mesh,_GRID

def repair_collinear(mesh):
    if mesh.curves is not None:
        raise ValueError('Collinear repair is for straight cells only')
    xy=mesh.xy
    p=xy[mesh.tri]
    u=p[:,1]-p[:,0];v=p[:,2]-p[:,0]
    det=u[:,0]*v[:,1]-u[:,1]*v[:,0]
    # The arithmetic uncertainty also includes subtracting board coordinates.
    bound=64*np.finfo(float).eps*np.max(abs(p),axis=(1,2))*(
        np.linalg.norm(u,axis=1)+np.linalg.norm(v,axis=1))
    suspect=np.flatnonzero(abs(det)<=bound)
    zeros=[]
    for i in suspect:
        pts=p[i]
        integer=np.rint(pts/_GRID).astype(object)
        if np.max(abs(pts-np.asarray(integer,float)*_GRID))>8*np.finfo(float).eps*max(1.,abs(pts).max()):
            continue
        a,b,c=[tuple(map(int,row)) for row in integer]
        exact=(b[0]-a[0])*(c[1]-a[1])-(b[1]-a[1])*(c[0]-a[0])
        if exact==0:
            ids=mesh.tri[i]
            if len(set(ids))!=3 or len({a,b,c})!=3:raise ValueError('Repeated ghost vertex')
            axes=[a,b,c]
            ia,ic=max(((j,k) for j,k in ((0,1),(1,2),(2,0))),
                      key=lambda pair:sum((axes[pair[0]][z]-axes[pair[1]][z])**2 for z in (0,1)))
            ib=3-ia-ic
            zeros.append((int(i),int(ids[ia]),int(ids[ib]),int(ids[ic])))
        elif exact<0:
            raise ValueError('Inverted CAD-lattice triangle')
    if not zeros:return mesh,0
    def key(a,b):return (min(a,b),max(a,b))
    targets={key(a,c) for i,a,b,c in zeros}
    dropped={i for i,a,b,c in zeros}
    cells={j:tuple(map(int,c)) for j,c in enumerate(mesh.tri) if j not in dropped}
    start=len(mesh.tri)
    cells.update({start+j:tuple(map(int,c)) for j,c in enumerate(mesh.quad)})
    incidence={e:set() for e in targets}
    def edges(c):return [key(a,b) for a,b in zip(c,c[1:]+c[:1])]
    def register(j,c):
        for e in edges(c):
            if e in incidence:incidence[e].add(j)
    def unregister(j,c):
        for e in edges(c):
            if e in incidence:incidence[e].discard(j)
    for j,c in cells.items():register(j,c)
    next_id=start+len(mesh.quad)
    zeros.sort(key=lambda row:-float(np.linalg.norm(xy[row[1]]-xy[row[3]])))
    for _,a,b,c in zeros:
        long_edge=key(a,c)
        faces=list(incidence[long_edge])
        if len(faces)>2:
            raise ValueError('Nonmanifold edge during collinear stitch')
        for j in faces:
            cell=cells.pop(j)
            unregister(j,cell)
            k=edges(cell).index(long_edge)
            chain=cell[:k+1]+(b,)+cell[k+1:]
            # Use an original corner not on the long edge as fan anchor.
            anchor=cell[(k+2)%len(cell)]
            ri=chain.index(anchor)
            chain=chain[ri:]+chain[:ri]
            for u,v in zip(chain[1:-1],chain[2:]):
                new=(anchor,u,v)
                q=xy[list(new)]
                det=np.linalg.det(np.stack((q[1]-q[0],q[2]-q[0])))
                if det<=0:raise ValueError('Invalid stitched element')
                cells[next_id]=new
                register(next_id,new);next_id+=1
        if incidence[long_edge]:raise ValueError('Unstitched collinear interface')
    tri=np.array([c for c in cells.values() if len(c)==3],dtype=int).reshape(-1,3)
    quad=np.array([c for c in cells.values() if len(c)==4],dtype=int).reshape(-1,4)
    used=np.unique(np.r_[tri.ravel(),quad.ravel()])
    index=np.full(len(xy),-1,int);index[used]=np.arange(len(used))
    fan_nodes=int(np.count_nonzero(used>=len(xy)-mesh.fan_nodes)) if mesh.fan_nodes else 0
    repaired=Mesh(xy[used],index[tri],index[quad],fan_nodes)
    # Compare signed physical area with only mathematical zero-area cells removed.
    def area(m):
        total=0.
        for cell in (m.tri,m.quad):
            z=m.xy[cell];z=z-z[:,:1]
            total+=.5*np.sum(z[:,:,0]*np.roll(z[:,:,1],-1,axis=1)-z[:,:,1]*np.roll(z[:,:,0],-1,axis=1))
        return total
    np.testing.assert_allclose(area(repaired),area(mesh),rtol=1.e-12,atol=1.e-12)
    return repaired,len(zeros)


