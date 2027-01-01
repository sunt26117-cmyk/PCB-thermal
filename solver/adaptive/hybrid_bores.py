"""Exact circular bore edges on a P1 triangulation of the chord domain.

If A,B are the clockwise ends of the arc, P the opposite vertex, then
x = P + u * (circle(t) - P), with N = [u(1-t), ut, 1-u] at A,B,P.
Straight sides keep their linear traces. Only t needs numerical quadrature.
All lengths here are mm.
"""
from dataclasses import dataclass, replace
import math

import numpy as np


@dataclass(frozen=True)
class Curves:
    cell: np.ndarray
    side: np.ndarray
    center: np.ndarray
    radius: np.ndarray
    angle: np.ndarray
    sweep: np.ndarray
    length: np.ndarray
    chord_area: np.ndarray
    foil: np.ndarray | None = None  # shared trace interface, not a drill

    def rows(self, cells):
        ids = np.searchsorted(self.cell, cells)
        if np.any(ids >= len(self.cell)) or np.any(self.cell[ids] != cells):
            raise ValueError('曲边单元索引不匹配')
        return ids


def _cross(p, q):
    return p[..., 0]*q[..., 1]-p[..., 1]*q[..., 0]


def attach_bores(mesh, rims):
    """Certify complete, non-folding circular boundaries before assembly."""
    if not rims:
        return mesh
    from scipy.spatial import cKDTree
    centers = np.asarray(list(rims), float)
    radius, count = np.asarray(list(rims.values()), float).T
    if (not np.isfinite(centers).all() or not np.isfinite(radius+count).all()
            or np.any(radius <= 0) or (count < 4).any() or (count != count.astype(int)).any()):
        raise ValueError('无效的曲边孔壁参数')
    # Associate endpoints by distance, not by nearest center (unequal holes).
    # Batch by drill radius to keep the candidate sets local.
    bore = np.full(len(mesh.xy), -1, np.int32)
    tree = cKDTree(mesh.xy)
    scale = np.frexp(radius)[1]
    for exponent in np.unique(scale):
        selected = np.flatnonzero(scale == exponent)
        hits = cKDTree(centers[selected]).sparse_distance_matrix(
            tree, radius[selected].max()+2.e-8, output_type='ndarray')
        i = selected[hits['i']]
        ok = abs(hits['v']-radius[i]) < 2.e-8
        j = hits['j'][ok]
        if len(np.unique(j)) != len(j) or np.any(bore[j] >= 0):
            raise ValueError('曲边孔壁重叠')
        bore[j] = i[ok]
    tagged = bore[mesh.tri]
    cell, side = np.nonzero((tagged >= 0) & (tagged == np.roll(tagged, -1, axis=1)))
    owner = tagged[cell, side]
    if (not np.array_equal(np.bincount(owner, minlength=len(count)), count)
            or np.any(np.diff(cell) <= 0) or np.any(np.bincount(bore[bore >= 0],
                                                                  minlength=len(count)) != count)):
        raise ValueError('曲边孔壁未完整剖分')
    ids = mesh.tri[cell[:, None], (side[:, None]+np.arange(3)) % 3]
    if not np.array_equal(np.sort(ids[:, 0]), np.sort(ids[:, 1])):
        raise ValueError('孔壁弧段未闭合')
    c, r = centers[owner], radius[owner]
    # Restore nominal radii after GEOS snap rounding. Round-off changes only
    # the positions of isolated rim vertices, never any edge connectivity.
    xy = mesh.xy.copy()
    u = xy[ids[:, 0]] - c
    xy[ids[:, 0]] = c + u*(r/np.linalg.norm(u, axis=1))[:, None]
    a, b, p = (xy[ids]-c[:, None]).transpose(1, 0, 2)
    sweep = np.arctan2(_cross(b, a), (a*b).sum(axis=1))
    if (np.any(sweep <= 0) or np.any(sweep > np.pi/2+1.e-8)
            or not np.allclose(np.bincount(owner, sweep), 2*np.pi, atol=2.e-12, rtol=0.)):
        raise ValueError('孔壁弧长或方向无效')
    # det J(t) = sweep * (P dot (circle(t)-C) - R²), with P relative
    # to C. Both endpoint tangents must see P on the material side. The
    # projection is concave throughout this short arc, so endpoints suffice.
    tangent = np.minimum((p*a).sum(axis=1), (p*b).sum(axis=1))-r*r
    if (tangent <= .01*r*np.linalg.norm(p, axis=1)).any():
        raise ValueError('曲边三角形切线交叉或退化')
    curves = Curves(cell, side, c, r, np.arctan2(a[:, 1], a[:, 0]), sweep, r*sweep,
                    .5*_cross(a-p, b-p))
    return replace(mesh, xy=xy, curves=curves)


def subset_curves(mesh, source_cells):
    """A copper mesh can use the same integration triangle on several foils."""
    c = mesh.curves
    if c is None:
        return None
    lookup = np.full(len(mesh.tri), -1, int)
    lookup[c.cell] = np.arange(len(c.cell))
    pos = lookup[source_cells]
    cell = np.flatnonzero(pos >= 0)
    if not len(cell):
        return None
    rows = pos[cell]
    return Curves(cell, *(v[rows] for v in (c.side, c.center, c.radius, c.angle, c.sweep,
                                            c.length, c.chord_area)),
                  foil=None if c.foil is None else c.foil[rows])


def remap_controls(original, controls, index):
    """Only the planar fans may be replaced. Verify every curved triangle survived."""
    c = original.curves
    target = index[original.tri[c.cell]]
    def key(t):
        return t[:, 0].astype(np.int64)*len(controls.xy)+t[:, 1]
    keys = key(controls.tri)
    order = keys.argsort()
    pos = np.searchsorted(keys[order], key(target))
    if np.any(pos >= len(order)) or not np.array_equal(controls.tri[order[pos]], target):
        raise ValueError('混合网格降阶改变了曲边单元')
    cell = order[pos]
    loc = cell.argsort()
    new = Curves(cell[loc], *(v[loc] for v in (c.side, c.center, c.radius, c.angle, c.sweep,
                                               c.length, c.chord_area)),
                 foil=None if c.foil is None else c.foil[loc])
    return replace(controls, curves=new)


def project_pixels(rims, xy, nx, ny, dx, dy):
    """For the display alone, move hole pixels radially to the true bore."""
    for (x, y), (r, _) in rims.items():
        left, right = max(0, int((x-r)/dx)), min(nx, int((x+r)/dx)+1)
        low, high = max(0, int((y-r)/dy)), min(ny, int((y+r)/dy)+1)
        ids = (np.arange(low, high)[:, None]*nx+np.arange(left, right)).ravel()
        v = xy[ids]-(x, y)
        dist = np.linalg.norm(v, axis=1)
        v[dist < 1.e-13] = (1., 0.)
        inside = dist < r
        if inside.any():
            ray = v[inside]
            xy[ids[inside]] = (x, y)+r*ray/np.linalg.norm(ray, axis=1)[:, None]


def chord_areas(mesh, areas):
    """Use only for comparing the CAD partition, never for material integrals."""
    if mesh.curves is None:
        return areas
    out = areas.copy()
    out[mesh.curves.cell] = mesh.curves.chord_area
    return out


def physical_quality(mesh, start, vertices, twice, sine, sides):
    """Replace chord metrics by physical area, arc length and end tangents."""
    c = mesh.curves
    lo, hi = np.searchsorted(c.cell, [start, start+len(vertices)])
    if lo == hi:
        return
    rows = np.arange(lo, hi)
    at = c.cell[rows]-start
    a, b, p = vertices[at[:, None], _corners(c, rows)].transpose(1, 0, 2)
    u, v = p-a, p-b
    x, y = np.linalg.norm(u, axis=1), np.linalg.norm(v, axis=1)
    r, sweep = c.radius[rows], c.sweep[rows]
    sign = np.sign(sweep)
    sine[at] = np.minimum.reduce([twice[at]/(x*y),
                                  sign*((a-c.center[rows])*u).sum(axis=1)/(r*x),
                                  sign*((b-c.center[rows])*v).sum(axis=1)/(r*y)])
    twice[at] -= r*r*(sweep-np.sin(sweep))
    sides[at] = np.sort(np.c_[x, y, c.length[rows]]**2, axis=1)


def curve_payload(mesh):
    c = mesh.curves
    if c is None:
        return {}
    data = {}
    for row, (i, side, (x, y)) in enumerate(zip(c.cell, c.side, c.center)):
        key = 'foil_arcs' if c.foil is not None and c.foil[row] else 'curved_edges'
        data.setdefault(key, []).append([int(i), int(side), float(x), float(y)])
    return data


def _corners(c, rows):
    return (c.side[rows, None]+np.arange(3)) % 3


def _map(c, rows, apex, t):
    """Return D, ∇N in A,B,P order and positive determinant in barycentric coordinates."""
    theta = c.angle[rows]-t*c.sweep[rows]
    unit = np.stack((np.cos(theta), np.sin(theta)), axis=-1)
    x = unit*c.radius[rows, None]
    speed = np.copysign(c.length[rows], c.sweep[rows])
    v = np.stack((unit[..., 1], -unit[..., 0]), axis=-1)*speed[..., None]
    d = x-(apex-c.center[rows])
    det = _cross(d, v)
    if np.any(det <= 0.):
        raise ValueError('曲边三角形映射翻转')
    da = d-t[..., None]*v
    db = da+v
    j = np.stack((db, -da, -v), axis=-2)
    grad = np.stack((j[..., 1], -j[..., 0]), axis=-1)/det[..., None, None]
    return d, grad, det


def curved_forward(mesh, cell, basis):
    """Forward map, physical gradients, det(dx/d(λ1,λ2)) for curved rows."""
    c = mesh.curves
    rows = c.rows(cell)
    col = _corners(c, rows)
    seq = np.arange(len(rows))[:, None]
    a, b, _ = np.asarray(basis)[seq, col].T
    u = a+b
    t = np.divide(b, u, out=np.full(len(u), .5), where=u > 0.)
    p = mesh.xy[mesh.tri[cell, col[:, 2]]]
    d, grad, det = _map(c, rows, p, t)
    return p+u[:, None]*d, grad[seq, np.argsort(col, axis=1)], det


def curved_samples(mesh, cell, points):
    """Invert the map by intersecting rays from the opposite vertex with the bore."""
    c = mesh.curves
    rows = c.rows(cell)
    col = _corners(c, rows)
    p = mesh.xy[mesh.tri[cell, col[:, 2]]]
    v = np.asarray(points)-p
    w = p-c.center[rows]
    k = (w*w).sum(axis=1)-c.radius[rows]**2
    dot = -(v*w).sum(axis=1)
    disc = dot*dot-k*(v*v).sum(axis=1)
    # A foil interface has two incident cells. The exterior apex sees the
    # near root and the interior apex sees the far root of the same circle.
    root = np.sqrt(np.maximum(disc, 0.))
    u = (dot+np.copysign(root, k))/k
    cancel = dot*k < 0.
    if cancel.any():
        u[cancel] = (v[cancel]**2).sum(axis=1)/(dot-np.copysign(root, k))[cancel]
    apex = np.linalg.norm(v, axis=1) <= 1.e-12
    direction = u[:, None]*w+v
    theta = np.arctan2(direction[:, 1], direction[:, 0])
    t = (c.angle[rows]-theta+np.pi) % (2*np.pi)-np.pi
    t /= c.sweep[rows]
    inside = apex | ((disc >= 0.) & (u > 0.) & (u <= 1.+1.e-8) &
                     (t >= -1.e-8) & (t <= 1.+1.e-8))
    t = np.where(apex, .5, np.clip(t, 0., 1.))
    u = np.where(apex, 0., np.clip(u, 0., 1.))
    seq = np.arange(len(rows))[:, None]
    basis = np.empty((len(rows), 3))
    basis[seq, col] = np.c_[u*(1-t), u*t, 1.-u]
    return basis, curved_forward(mesh, cell, basis)[1], inside


def _quadrature(n):
    t, w = np.polynomial.legendre.leggauss(n)
    return (t+1.)*.5, w*.5


_T, _W = _quadrature(16)


def integrate(mesh, areas, mean, local):
    """Radial integral is analytic. Check angular quadrature against exact sector areas."""
    c = mesh.curves
    for start in range(0, len(c.cell), 2048):
        i = np.arange(start, min(start+2048, len(c.cell)))
        cell = c.cell[i]
        col = _corners(c, i)
        p = mesh.xy[mesh.tri[cell, col[:, 2]]]
        _, g, det = _map(c, i[:, None], p[:, None], _T[None, :])
        weights = det*(_W*.5)
        area = c.chord_area[i]-.5*c.radius[i]**2*(c.sweep[i]-np.sin(c.sweep[i]))
        if np.any(area <= 0.) or not np.allclose(weights.sum(axis=1), area, rtol=1.e-11, atol=1.e-16):
            raise ValueError('孔壁曲边面积积分误差超限')
        areas[cell] = area
        a = (weights @ (1.-_T))*(2./3.)/area
        mean[cell[:, None], col] = np.c_[a, 2./3.-a, np.full(len(i), 1./3.)]
        gram = np.einsum('nqia,nqja,nq->nij', g, g, weights)
        # Near a tangent, 1/det varies much faster than the area integrand.
        # Regular guided rings never pay for this higher-order check.
        hard = np.flatnonzero(det.min(axis=1) < .5*det.max(axis=1))
        for n in (32, 64, 128, 256):
            if not len(hard):
                break
            t, w = _quadrature(n)
            _, dg, jac = _map(c, i[hard, None], p[hard, None], t[None, :])
            refined = np.einsum('nqia,nqja,nq->nij', dg, dg, jac*(w*.5))
            delta = abs(refined-gram[hard]).max(axis=(1, 2))
            gram[hard] = refined
            hard = hard[delta > 1.e-11*abs(refined).max(axis=(1, 2))]
        if len(hard):
            raise ValueError('孔壁曲边刚度积分未收敛')
        local[cell[:, None, None], col[:, :, None], col[:, None, :]] = (gram+gram.transpose(0, 2, 1))*.5


def clipped_integral(mesh, cell, lower, upper, *, voltage=None):
    """Integrate the three basis functions or |grad(V)|² over a rectangular clip.

    Split the angular integral at crossings with a corner ray or a circle.
    Along each ray the voltage is linear, the physical gradient constant.
    """
    from scipy.integrate import quad, quad_vec
    c = mesh.curves
    row = c.rows(np.array([cell]))[0]
    col = (c.side[row]+np.arange(3)) % 3
    nodes = mesh.tri[cell, col]
    xy = mesh.xy[nodes]
    center = c.center[row]
    r, start, sweep = c.radius[row], c.angle[row], c.sweep[row]
    apex = xy[2]-center
    lo, hi = lower-xy[2], upper-xy[2]
    # A ray from the apex changes its clipping faces only at a corner of
    # the square, or where the circular rim crosses a face. Include those
    # events explicitly so that even a narrow grazing overlap is found.
    angles = []
    k = apex @ apex-r*r
    for x, y in ((lo[0], lo[1]), (lo[0], hi[1]), (hi[0], lo[1]), (hi[0], hi[1])):
        dot = -apex[0]*x-apex[1]*y
        disc = dot*dot-k*(x*x+y*y)
        if (dot > 0. or k < 0.) and disc >= 0. and (x or y):
            root = math.copysign(math.sqrt(disc), k)
            u = k/(dot+root) if dot*k >= 0. else (dot-root)/(x*x+y*y)
            angles.append(math.atan2(apex[1]+u*y, apex[0]+u*x))
    for x in (lower[0]-center[0], upper[0]-center[0]):
        if abs(x) < r:
            theta = math.acos(x/r)
            angles.extend((theta, -theta))
    for y in (lower[1]-center[1], upper[1]-center[1]):
        if abs(y) < r:
            theta = math.asin(y/r)
            angles.extend((theta, math.pi-theta))
    cuts = ((start-np.asarray(angles)) % math.copysign(2*np.pi, sweep))/sweep
    cuts = np.unique(cuts[(cuts > 0.) & (cuts < 1.)])
    if voltage is not None:
        va, vb, vp = voltage[nodes]
        ds, base = vb-va, va-vp
    zero = np.zeros(3) if voltage is None else 0.

    def integrand(t):
        theta = start-sweep*t
        x, y = r*math.cos(theta), r*math.sin(theta)
        dx, dy = x-apex[0], y-apex[1]
        a, b = 0., 1.
        for d, low, high in ((dx, lo[0], hi[0]), (dy, lo[1], hi[1])):
            if d == 0.:
                if low > 0. or high < 0.:
                    return zero
            else:
                left, right = low/d, high/d
                a, b = max(a, min(left, right)), min(b, max(left, right))
        if a >= b:
            return zero
        tx, ty = sweep*y, -sweep*x
        if voltage is None:
            det = dx*ty-dy*tx
            area = .5*(b-a)*(b+a)*det
            first = (b-a)*(a*a+a*b+b*b)*det/3.
            return np.array([(1.-t)*first, t*first, area-first])
        # x = apex + u*d(t), V = Vp + u*(base + t*ds).
        # The gradient is constant along this ray. Integrate u du exactly.
        du = base+t*ds
        norm2 = (du*tx-ds*dx)**2 + (du*ty-ds*dy)**2
        return .5*(b-a)*(b+a)*norm2/(dx*ty-dy*tx)

    if voltage is None:
        moments = quad_vec(integrand, 0., 1., points=cuts, epsabs=1.e-18, epsrel=1.e-10)[0]
        return moments[col.argsort()]
    return quad(integrand, 0., 1., points=cuts, epsabs=0., epsrel=1.e-9)[0]
