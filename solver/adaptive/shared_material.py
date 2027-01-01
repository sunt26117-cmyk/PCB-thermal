"""Conservative strip integrals on the original foils of a common mesh.

A cut is represented by the XOR of its two polygonal outlines. Integrate the
XOR inside straight cells, then transfer the exact circular cap between the
two triangles sharing a curved edge. Geometry is never revisited by Picard.
"""
import numpy as np
import shapely as s

from .hybrid_bores import _cross
from .hybrid_mesh import _GRID
from .foil_arcs import partners


def _disk_area(g, centre, radius):
    """Area of a polygon intersecting a circle, via line and arc integrals."""
    if g is None or g.is_empty:
        return 0.
    if g.geom_type in ('MultiPolygon','GeometryCollection'):
        return sum(_disk_area(piece, centre, radius) for piece in g.geoms)
    if g.geom_type != 'Polygon':
        return 0.
    total = 0.
    for n,ring in enumerate(s.get_rings(g)):
        p = s.get_coordinates(ring)-centre
        a,b = p[:-1],p[1:]
        v = b-a
        l2 = (v*v).sum(1)
        den = np.maximum(l2,1.e-60)
        mid = -(a*v).sum(1)/den
        near = a+mid[:,None]*v
        half = np.sqrt(np.maximum(0.,(radius**2-(near*near).sum(1))/den))
        t = np.clip(np.stack((mid-half,mid+half),axis=1),0.,1.)
        q = a[:,None]+v[:,None]*t[:,:,None]
        # Inside the disk, use the segment. Outside, integrate the sector
        # between its end directions. Opposite ring windings are allowed.
        u = np.stack((a,q[:,0],q[:,1]),axis=1)
        w = np.stack((q[:,0],q[:,1],b),axis=1)
        cross = _cross(u,w)
        flux = radius**2*np.arctan2(cross,(u*w).sum(2))
        flux[:,1] = cross[:,1]
        total += (-.5 if n else .5)*abs(flux.sum())
    return total


def _copper_side(region,items):
    """Find the side of each XOR strip on the original layer.

    A collinear lead can leave a tail thinner than the rounding grid.
    Its scanline midpoint can lie on the wrong side of the source edge.
    Resolve such cases from the area of the entire connected strip.
    """
    p = s.point_on_surface(items)
    inside = s.contains_xy(region,*s.get_coordinates(p).T)
    uncertain = s.dwithin(p,s.boundary(items),_GRID)
    if uncertain.any():
        selected = items[uncertain]
        part = s.area(s.intersection(selected,region))
        whole = s.area(selected)
        if np.any(np.minimum(part,abs(whole-part))>1.e-12):
            raise ValueError('共享轮廓材料边带含有不同铜侧')
        inside[uncertain] = part>.5*whole
    return inside


def _clip(mesh, patch, fill):
    """Clip only the small strips. Do not build a board-sized polygon tree."""
    layer = np.repeat(np.arange(len(patch.strips)),[len(g) for g in patch.strips])
    items = np.concatenate(patch.strips)
    snapped = np.zeros(len(fill))
    if not len(items):
        return {},snapped
    # Classify each connected difference polygon from the original artwork.
    # An extra intersection vertex snapped to the GEOS grid can put a tiny
    # part of the strip into a cell ALREADY on the correct material side.
    # Never invert that sliver. Audit its size and sign independently.
    inside = np.zeros(len(items),bool)
    for k,region in enumerate(patch.original):
        mask = layer==k
        if mask.any():
            inside[mask] = _copper_side(region,items[mask])
    clipped = np.zeros(len(items))
    tree = s.STRtree(items)
    hits = {}
    for offset,cells in ((0,mesh.tri),(len(mesh.tri),mesh.quad)):
        for i in range(0,len(cells),16384):
            p = mesh.xy[cells[i:i+16384]]
            row,j = tree.query(s.box(*p.min(1).T,*p.max(1).T))
            if len(row):
                polygons = s.polygons(p[row])
                pieces = s.intersection(polygons,items[j])
                a = s.area(pieces)
                np.add.at(clipped,j,a)
                already = (a>0.) & (inside[j]==fill[layer[j],offset+i+row])
                if already.any():
                    part = pieces[already]
                    # Verify the actual noded cell boundary, not a global
                    # area allowance which could hide a missing strip.
                    band = s.buffer(s.boundary(polygons[already]),2.*_GRID)
                    if np.any(s.area(s.difference(part,band))>1.e-15):
                        raise ValueError('共享轮廓的铜侧与原图不符')
                    np.add.at(snapped,layer[j[already]],np.where(inside[j[already]],1.,-1.)*a[already])
                for k in np.flatnonzero((a>0.) & ~already):
                    hits.setdefault((int(layer[j[k]]),offset+i+int(row[k])),[]).append(pieces[k])
    if np.sum(abs(clipped-s.area(items))) > 1.e-10:
        raise ValueError('共享轮廓的材料边带未完整覆盖')
    return {key:(v[0] if len(v)==1 else s.union_all(v)) for key,v in hits.items()},snapped


def _pairs(mesh,patch):
    c = mesh.curves
    if c is None or c.foil is None or not len(patch.edges):
        return np.empty(0,int),np.empty(0,int)
    from scipy.spatial import cKDTree
    rows = np.flatnonzero(c.foil & (c.sweep>0.))
    sides = (c.side[rows,None]+np.arange(2))%3
    pts = mesh.xy[mesh.tri[c.cell[rows,None],sides]]
    _,candidate = cKDTree(patch.edges.mean(1)).query(pts.mean(1))
    ref = patch.edges[candidate]
    same = np.minimum(np.linalg.norm(pts-ref,axis=2).max(1),
                      np.linalg.norm(pts-ref[:,::-1],axis=2).max(1))
    rows = rows[same<2.e-8]
    return rows,partners(mesh,c.cell[rows])


def integrate(mesh,op,fill,patch):
    """Return thermal fractions and joint copper areas for adjacent foils."""
    clips,snapped = _clip(mesh,patch,fill)
    rows,partner = _pairs(mesh,patch)
    c = mesh.curves
    donor = c.cell[rows] if len(rows) else rows
    cells = np.unique(np.r_[[j for _,j in clips],donor,partner]).astype(int)
    if not len(cells):
        if np.any(abs(patch.delta-snapped)>1.e-8):
            raise ValueError('共享轮廓的铜面积修正缺失')
        return fill, None, dict(shared_integrated=0)
    loc = {int(cell):i for i,cell in enumerate(cells)}
    f = fill[:,cells].astype(float)
    sign = 1.-2.*f
    # On a chord triangle: I_old = I_mesh + (1-2 I_mesh) I_XOR.
    # Adjacent layer products also need the intersection of their XORs.
    joint = {(k,j):g.intersection(clips[k+1,j]) for (k,j),g in clips.items() if (k+1,j) in clips}
    def areas(regions,depth):
        out = np.zeros((depth,len(cells)))
        for (k,j),g in regions.items():
            out[k,loc[j]] = g.area
        return out

    def corrections(d,both,selected):
        x = sign[:,selected]*d
        y = (f[:-1,selected]*x[1:]+f[1:,selected]*x[:-1]
             +sign[1:,selected]*sign[:-1,selected]*both)
        return x,y

    delta, overlap = corrections(areas(clips,len(f)),areas(joint,len(f)-1),slice(None))
    if len(rows):
        src,dst = np.searchsorted(cells,donor),np.searchsorted(cells,partner)
        r,angle = c.radius[rows],c.sweep[rows]
        cap = .5*r*r*(angle-np.sin(angle))
        def circular(regions,depth):
            out = np.zeros((depth,len(rows)))
            for j,(row,cell) in enumerate(zip(rows,donor)):
                for k in range(depth):
                    g = regions.get((k,int(cell)))
                    if g is not None:
                        out[k,j] = _disk_area(g,c.center[row],r[j])
            return out
        x,y = corrections(circular(clips,len(f)),circular(joint,len(f)-1),src)
        cc = f[:-1]*f[1:]
        # One side loses exactly the same physical material as its neighbour
        # gains. Both may contain copper on an unrelated layer.
        delta[:,src] -= x
        delta[:,dst] += x+(f[:,src]-f[:,dst])*cap
        overlap[:,src] -= y
        overlap[:,dst] += y+(cc[:,src]-cc[:,dst])*cap
    area = op.areas[cells]
    mass = delta+f*area
    shared = overlap+f[:-1]*f[1:]*area
    # These are areas in mm². Permit roundoff of CAD-snapped chords only.
    lower = np.maximum(0.,mass[:-1]+mass[1:]-area)
    upper = np.minimum(mass[:-1],mass[1:])
    eps = 1.e-12+area*1.e-8
    if (np.any(mass < -eps) or np.any(mass > area+eps) or
            np.any(shared < lower-eps) or np.any(shared > upper+eps)):
        raise ValueError('共享圆弧的材料交叠积分越界')
    fraction = fill.astype(float)
    frac = fraction[:,cells] = np.clip(mass/area,0.,1.)
    both = np.clip(shared/area,np.maximum(0.,frac[:-1]+frac[1:]-1.),np.minimum(frac[:-1],frac[1:]))
    # Compare to original per-foil area, with prior drilled and previously
    # certified arcs left unchanged. No redistribution to distant elements.
    chord = op.areas.copy()
    if len(rows):
        chord[donor] += cap
        chord[partner] -= cap
    residual = fraction @ op.areas - (fill @ chord + patch.delta-snapped)
    if np.any(abs(residual) > 1.e-8 + 1.e-10*(fill @ chord)):
        raise ValueError('共享圆弧的分层铜面积复核未通过')
    return fraction,(cells,both),dict(shared_integrated=len(rows), shared_cut_cells=len(cells),
                                      shared_area_error_mm2=residual.tolist(),
                                      shared_snap_mm2=snapped.tolist())


def through(conductance, area, frac, joint, kz, gap, foil):
    """Parallel 00, 01, 10, 11 columns. Never average the series distance."""
    if joint is None:
        return
    ids,cc = joint
    f = frac[:,ids]
    x,y = f[:-1]-cc, f[1:]-cc
    u,v = .5*foil[:-1,None],.5*foil[1:,None]
    z = gap[:,None]
    conductance[:,ids] = area[ids]*kz[:,None]*(
        cc/z + x/(z+v) + y/(z+u) + (1.-x-y-cc)/(z+u+v))
