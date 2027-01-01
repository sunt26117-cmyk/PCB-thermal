"""Optional, bounded transitions at short, shared curved copper boundaries.

Insert at most one point per side of a run within one existing material
face. Do not change CAD, electrothermal contacts, or mandatory grid cuts.
"""
import numpy as np

from .hybrid_bores import _cross
from .hybrid_fans import _shape, MIN_AREA_RATIO, MIN_ANGLE_DEG


def _cavity(xy, cells, point):
    """Local Delaunay cavity. Accept only a single visible disk."""
    a,b,c = (xy[cells]-point).transpose(1,0,2)
    det = ((a*a).sum(1)*_cross(b,c)+(b*b).sum(1)*_cross(c,a)
           +(c*c).sum(1)*_cross(a,b))
    inside = np.flatnonzero(det>0.)
    if len(inside)<2:
        return None
    tri = cells[inside]
    edges = np.stack([tri,np.roll(tri,-1,axis=1)],axis=2).reshape(-1,2)
    key = edges.min(1)*np.int64(len(xy))+edges.max(1)
    _,index,count = np.unique(key,return_index=True,return_counts=True)
    sides = edges[index[count==1]]
    if len(sides)!=len(inside)+2 or len(np.unique(sides[:,0]))!=len(sides):
        return None
    before,angles,_,lengths = _shape(xy[tri])
    vertices = np.empty((len(sides),3,2))
    vertices[:,:2] = xy[sides]
    vertices[:,2] = point
    area,new,_,widths = _shape(vertices)
    target = np.sin(np.deg2rad(MIN_ANGLE_DEG))
    if (np.any(area<=0.) or abs(area.sum()-before.sum())>1.e-10*before.sum()
            or area.min()<min(before.min(),2*MIN_AREA_RATIO*lengths[:,-1].max())
            or widths.min()<min(lengths.min(),MIN_AREA_RATIO*lengths[:,-1].max())
            or new.min()<=angles.min() or (new<target).sum()>(angles<target).sum()):
        return None
    return (int((angles<target).sum()-(new<target).sum()),float(new.min())),inside,sides


def support(mesh, face, patch, spare):
    """Try a few normal offsets. No recursion or additions proportional to CAD samples."""
    from scipy.spatial import cKDTree
    xy,tri = mesh.xy,mesh.tri
    if spare<=0 or len(patch.edges)<3 or not len(tri):
        return mesh,face
    dist,nodes = cKDTree(xy).query(patch.edges,k=2)
    ok = (dist[:,:,0]<1.e-8).all(1) & (dist[:,:,1]>2.e-8).all(1)
    ends = nodes[:,:,0]
    # Collect only faces at the requested boundaries, without making a
    # Python edge map for an entire board.
    wanted = np.zeros(len(xy),bool)
    wanted[ends[ok]] = True
    near = np.flatnonzero(wanted[tri].sum(1)>=2)
    row = {(int(i),int(j)):int(face[k]) for k in near
           for i,j in zip(tri[k],tri[k,[1,2,0]]) if wanted[i] and wanted[j]}
    spans = {}
    for k in np.flatnonzero(ok):
        a,b = ends[k]
        for edge in ((a,b),(b,a)):
            if edge in row:
                spans.setdefault((row[edge],tuple(patch.centers[k])),[]).append(k)
    chosen = {f for (f,_),ids in spans.items() if 3<=len(ids)<=24}
    if not chosen:
        return mesh,face
    selected = np.flatnonzero(np.isin(face,list(chosen)))
    groups = {}
    for i in selected:
        groups.setdefault(int(face[i]),[]).append(i)
    keep = np.ones(len(tri),bool)
    knots,cells,owners = [],[],[]
    for (f,center),ids in spans.items():
        if len(knots)>=spare:
            break
        if not 3<=len(ids)<=24 or f not in groups or len(groups[f])>128:
            continue
        rows = np.asarray(groups[f])
        # Any interrupted run belongs to several constrained features.
        run = ends[ids]
        if np.any(run[1:,0]!=run[:-1,1]):
            continue
        old = tri[rows]
        short = np.isin(old,run).sum(1)>=2
        if not short.any() or _shape(xy[old[short]])[1].min()>=np.sin(np.deg2rad(10.)):
            continue
        p,q = xy[run[0,0]],xy[run[-1,1]]
        c = np.asarray(center)
        radius = np.linalg.norm(p-c)
        radial = .5*(p+q)-c
        if np.linalg.norm(radial)<.4*radius:
            continue
        radial /= np.linalg.norm(radial)
        # Choose the side belonging to this face by the oriented first chord.
        a,b = run[0]
        exterior = (row.get((a,b))==f)==(_cross(xy[b]-xy[a],c-xy[a])<0.)
        span = np.linalg.norm(q-p)
        best = None
        for scale in ((.45,.65,.9) if exterior else (-.18,-.32,-.48)):
            point = c+(radius+scale*span)*radial
            candidate = _cavity(xy,old,point)
            if candidate is None:
                continue
            score,inside,sides = candidate
            if not short[inside].any() or (best is not None and score<=best[0]):
                continue
            best = score,point,inside,sides
        if best is None:
            continue
        _,point,inside,sides = best
        keep[rows[inside]] = False
        cells.append(np.c_[sides,np.full(len(sides),len(xy)+len(knots))])
        owners.append(np.full(len(sides),f))
        knots.append(point)
        del groups[f]
    if not knots:
        return mesh,face
    return type(mesh)(np.vstack([xy,*knots]),np.vstack([tri[keep],*cells]),
                      mesh.quad,len(knots)),np.concatenate([face[keep],*owners])
