"""Subcell via-wall contacts by physical rim arcs on the existing PEEC grid.

Only independently verified conductor cells in the original in-layer component
are eligible. A barrel is one physical R+jwL, partitioned into parallel
angular shares. It is not extra copper or an additional barrel per joint.
"""
import math
from collections import Counter, defaultdict
import numpy as np
import shapely as s
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components


def components(grid):
    """In-layer component labels, with exactly the kernel's strip topology."""
    nx, ny = grid.node.shape
    ids = np.arange(nx*ny).reshape(nx,ny)
    xb = grid.xb & grid.node[:-1] & grid.node[1:]
    yb = grid.yb & grid.node[:,:-1] & grid.node[:,1:]
    a = np.r_[ids[:-1][xb], ids[:,:-1][yb]]
    b = np.r_[ids[1:][xb], ids[:,1:][yb]]
    g = coo_matrix((np.ones(len(a)),(a,b)),shape=(nx*ny,nx*ny))
    return connected_components(g,directed=False)[1].reshape(nx,ny)


def rim_arcs(grid, x, y, diameter):
    """Quadrature of true rim, split at every coarse cell boundary.

    The fixed angular samples resolve thermal-relief/foil intersections;
    analytic cell-edge breakpoints remove angular quantisation of cell shares.
    A 1e-5 mm offset matches the legacy physical copper contact check.
    """
    radius = diameter/2 + 1e-5
    twopi = 2*math.pi
    cuts = list(np.linspace(0,twopi,129))
    for coord,origin,fn in ((x,grid.x0,math.acos),(y,grid.y0,math.asin)):
        lo = int(math.ceil((coord-radius-origin)/grid.d-.5))
        hi = int(math.floor((coord+radius-origin)/grid.d-.5))
        for i in range(lo,hi+1):
            q = (origin+(i+.5)*grid.d-coord)/radius
            if abs(q) < 1:
                a = fn(q)
                cuts.extend((a%twopi, (-a if fn is math.acos else math.pi-a)%twopi))
    cuts = np.unique(np.r_[0., cuts, twopi])
    a = (cuts[:-1]+cuts[1:])/2
    weight = np.diff(cuts)/twopi
    px = x + radius*np.cos(a)
    py = y + radius*np.sin(a)
    return a, weight, px, py


def contacts(grid, labels, net, primary, arcs):
    """Map only actual foil-covered rim points to the cells which contain them.

    A joint never reaches into a different in-layer connected component;
    therefore additional via branches cannot conceal a failed old route.
    """
    angle, weight, px, py = arcs
    # foil mask supplied separately by the caller; no nearest foreign cell.
    ix = np.floor((px-grid.x0)/grid.d+.5).astype(int)
    iy = np.floor((py-grid.y0)/grid.d+.5).astype(int)
    valid = (ix>=0)&(ix<grid.nx)&(iy>=0)&(iy<grid.ny)
    safe_x,safe_y=np.clip(ix,0,grid.nx-1),np.clip(iy,0,grid.ny-1)
    valid &= grid.node[safe_x,safe_y] & (grid.label[safe_x,safe_y]==grid.nets.index(net))
    valid &= labels[safe_x,safe_y]==labels[primary[1:]]
    return ix,iy,valid


def _row(grid, labels, net, primary, foil, arcs, reserved):
    angle, weight, px, py = arcs
    ix,iy,valid=contacts(grid,labels,net,primary,arcs)
    valid &= s.intersects_xy(foil,px,py)
    row=[]
    for i,j,ok in zip(ix,iy,valid):
        node=(primary[0],int(i),int(j))
        row.append(node if ok and (node==primary or node not in reserved) else None)
    return row


def _complete(row, angle, primary):
    """Map unrepresented angular sectors to nearest verified contact on rim.

    The entire plated barrel exists even at a thermal relief; only its handoff
    to the foil is distributed. If there is one resolved contact, this reduces
    to the strict legacy single-point attachment. The coverage is reported.
    """
    valid=np.array([i for i,n in enumerate(row) if n is not None],int)
    if len(valid)==0:
        return [primary]*len(row)
    out=list(row)
    for i,n in enumerate(row):
        if n is None:
            d=abs(angle[valid]-angle[i])
            out[i]=row[valid[np.argmin(np.minimum(d,2*math.pi-d))]]
    return out


def plan(layers, records, reserved):
    """Generate per physical barrel segment weighted pairs.

    records: (net, index, x, y, diameter, layer indices, per-layer
    primary node, per-layer foil). Competing extra cells are excluded for
    all holes, not greedily granted by net/index order. Existing distinct
    primary contact and terminal reservations take precedence.
    """
    labels=[components(l.grid) for l in layers] if records else []
    proposals=[]
    owners=defaultdict(set)
    for net,j,x,y,diam,ks,primary,foils in records:
        arcs=rim_arcs(layers[ks[0]].grid,x,y,diam)
        raw={}
        for k in ks:
            row=_row(layers[k].grid,labels[k],net,primary[k],foils[k],arcs,reserved)
            raw[k]=row
            for node in set(row)-{None,primary[k]}:
                owners[node].add((net,j))
        proposals.append((net,j,x,y,diam,ks,primary,arcs,raw,foils))
    conflicted={n for n,own in owners.items() if len(own)>1}
    segments=[]
    joints=Counter()
    coverage=[]
    physical_fraction=[]
    mapped_contact_fraction=[]
    for net,j,x,y,diam,ks,primary,arcs,raw,foils in proposals:
        angle,weight,px,py=arcs
        rows={}
        for k in ks:
            row=[None if n in conflicted and n!=primary[k] else n for n in raw[k]]
            mapped=float(sum(w for w,n in zip(weight,row) if n is not None))
            physical=float(weight[s.intersects_xy(foils[k],px,py)].sum())
            coverage.append(mapped)
            physical_fraction.append(physical)
            mapped_contact_fraction.append(min(1.,mapped/physical) if physical else 0.)
            rows[k]=_complete(row,angle,primary[k])
            joints[len(set(rows[k]))]+=1
        for k,m in zip(ks,ks[1:]):
            shares=defaultdict(float)
            for a,b,w in zip(rows[k],rows[m],weight):
                shares[a,b]+=float(w)
            norm=math.fsum(shares.values())
            entries=[(a,b,w/norm) for (a,b),w in sorted(shares.items()) if w>0]
            segments.append((net,j,x,y,diam,k,m,entries))
    info=dict(segments=len(segments),branches=sum(len(s[-1]) for s in segments),
              layer_contacts=sum(joints.values()),multi_contacts=sum(v for k,v in joints.items() if k>1),
              max_contact_nodes=max(joints,default=0),conflicted_extra_cells=len(conflicted),
              min_represented_arc_fraction=min(coverage,default=1.),
              mean_represented_arc_fraction=float(np.mean(coverage)) if coverage else 1.,
              min_physical_contact_arc_fraction=min(physical_fraction,default=1.),
              min_mapped_contact_fraction=min(mapped_contact_fraction,default=1.),
              mean_mapped_contact_fraction=float(np.mean(mapped_contact_fraction)) if coverage else 1.,
              poorly_mapped_contacts=sum(v<.9 for v in mapped_contact_fraction))
    return segments,info


def coupling(p, stack, trace):
    """Vertical mutual at the actual CAD barrel, not diagonal snapped nodes.

    All partition branches of one barrel share the same unit-current mutual.
    They carry their own currents, so the dot-product uses their sum once.
    """
    # A tilted lead has vertical projection too. The segment mutual
    # evaluates its direction cosine; exactly horizontal links give zero.
    vert=[t for t in trace if abs(t.b[2]-t.a[2])>0]
    result=np.zeros(stack.nbr)
    cache={}
    g=stack.layers[0].grid
    for i,b in enumerate(stack.branches):
        if b.kind!='via' or not vert:
            continue
        axis=getattr(b,'cad_axis_mm',None)
        if axis is None:
            a,z=stack.pos(b.a),stack.pos(b.b)
            result[i]=sum(t.i*p.segment_mutual(t.a,t.b,a,z,b.radius) for t in vert)
            continue
        x,y,k,m=axis
        if axis not in cache:
            a=np.array([(x-g.x0)*.001,(y-g.y0)*.001,stack.zs[k]])
            z=np.array([a[0],a[1],stack.zs[m]])
            cache[axis]=sum(t.i*p.segment_mutual(t.a,t.b,a,z,b.radius) for t in vert)
        result[i]=cache[axis]
    return result


def reports(branches, values):
    """One real physical via segment per row; partition currents add signed."""
    rows=[]
    index={}
    for b,value in zip(branches,values):
        key=(b.name,b.kind)
        # Only physical partitioned vias are grouped; independent parts
        # retain their original rows even if their labels happen to agree.
        if b.kind=='via' and hasattr(b,'cad_axis_mm') and key in index:
            row=rows[index[key]]
            row['real_A']+=float(value.real)
            row['imag_A']+=float(value.imag)
        else:
            if b.kind=='via' and hasattr(b,'cad_axis_mm'):
                index[key]=len(rows)
            rows.append(dict(name=b.name,kind=b.kind,real_A=float(value.real),imag_A=float(value.imag)))
    return rows
