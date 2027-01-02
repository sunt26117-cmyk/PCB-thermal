"""CAD-anchored external closure with bounded subcell access leads.

A mesh node represents a copper cell, not an independent physical pad.
Keep the assumed overhead wire at the real pad XY instead of moving it
with the grid. An inclined local external lead joins the cell node to
the CAD pad axis just outside the foil, retaining a closed current path.
The tilted lead is a subcell approximation, not extracted contact R/L.
"""
import math
import numpy as np


def anchors(stack, contact, row, links):
    """Return CAD pad positions for eligible direct, same-outer-foil loops.

    Existing pair/harness/bridge/via closure contracts remain separate.
    A missing or ambiguous mapping must not produce invented coordinates.
    """
    if row['loop'].get('bridge') or row['loop'].get('harness') or len(links)!=2:
        return None
    pins=row['contacts'][:4]
    if len(pins)!=4 or any(c.get('via') is not None for c in pins):
        return None
    k=pins[0]['layer']
    if k not in (0,len(stack.layers)-1) or any(c['layer']!=k for c in pins):
        return None
    nets=(row['net'],row['net'],row['end_reference'],row['reference'])
    g=stack.layers[k].grid
    out={}
    for n,c in zip(nets,pins):
        node=contact(n,c)
        area=float(c.get('area_mm2',0))
        x,y=float(c['x']),float(c['y'])
        if not all(map(math.isfinite,(area,x,y))) or area<=0 or node in out:
            return None
        xy=np.array([(x-g.x0)*.001,(y-g.y0)*.001])
        actual=stack.pos(node)
        if np.max(np.abs(xy-actual[:2]))>g.d*.0005001:
            return None
        out[node]=(xy,math.sqrt(area/math.pi)*.001)
    if set(out)!={node for u,v,_ in links for node in (u,v)}:
        return None
    return out


def points(stack,u,v,top,cad):
    """Closed path; overhead wire's XY stays fixed in CAD coordinates.

    The rise of each local access transition is bounded by half the
    closure height and by the equivalent pad-contact radius plus half
    the foil thickness. It stays outside the foil rather than introducing
    another horizontal wire inside already discretized board copper.
    """
    a,b=stack.pos(u),stack.pos(v)
    def stem(node,xyz):
        xy,radius=cad[node]
        dz=top-xyz[2]
        assert dz!=0
        mid=xyz[2]+math.copysign(min(abs(dz)*.5,
                                    radius+stack.layers[node[0]].thickness/2),dz)
        # When XY is identical preserve the original single straight lead,
        # including its prior partial-inductance evaluation.
        if np.linalg.norm(xy-xyz[:2])<=1e-12:
            return [xyz,np.r_[xy,top]]
        return [xyz,np.r_[xy,mid],np.r_[xy,top]]
    return stem(u,a)+stem(v,b)[::-1]
