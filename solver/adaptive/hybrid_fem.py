"""Common P1 triangle and axis-aligned Q1 rectangle operators, local XY in mm.

The sheet coefficient includes physical thickness. In two dimensions dx dy
cancels the units of the two gradients, so no mm-to-m scale enters K.
"""
from dataclasses import dataclass

import numpy as np
import scipy.sparse as sp
import shapely as s


@dataclass
class Operators:
    areas: np.ndarray
    mean: sp.csr_matrix
    blocks: tuple

    def _weighted(self, sheet):
        coeff = np.broadcast_to(np.asarray(sheet, float), self.areas.shape)
        if not np.isfinite(coeff).all() or np.any(coeff < 0):
            raise ValueError("Expected finite nonnegative sheet conductance")
        start = 0
        for nodes, local in self.blocks:
            end = start + len(nodes)
            yield nodes, local * coeff[start:end, None, None]
            start = end

    def stiffness(self, sheet):
        n = self.mean.shape[1]
        K = sp.csr_matrix((n, n))
        for nodes, local in self._weighted(sheet):
            i = np.broadcast_to(nodes[:, :, None], local.shape).ravel()
            j = np.broadcast_to(nodes[:, None, :], local.shape).ravel()
            K += sp.csr_matrix((local.ravel(), (i, j)), shape=(n, n))
        return K

    def energy(self, values, sheet):
        # Remove the common potential before forming the element quadratic form.
        # Individual off-diagonal edge terms may be positive on obtuse triangles.
        result = []
        for nodes, local in self._weighted(sheet):
            v = np.asarray(values)[nodes]
            v = v - v[:, :1]
            result.append(np.einsum('ei,eij,ej->e', v, local, v))
        return np.concatenate(result)


def operators(mesh):
    blocks, areas, means = [], [], []
    for nodes in (mesh.tri, mesh.quad):
        if not len(nodes):
            continue
        v = mesh.xy[nodes]
        p, q = v[:, 1] - v[:, 0], v[:, -1] - v[:, 0]
        det = p[:, 0]*q[:, 1] - q[:, 0]*p[:, 1]
        if not np.all(np.isfinite(det) & (det > 0)):
            raise ValueError("Invalid or inverted element")
        m = nodes.shape[1]
        weights = np.full(nodes.shape, 1./m)
        if m == 3:
            # Linear barycentric gradients, up to a common 90 degree rotation.
            b = np.stack((q-p, -q, p), axis=1)
            local = (b @ b.transpose(0, 2, 1)) / (2*det[:, None, None])
            areas.append(det/2)
            if mesh.curves is not None:
                from .hybrid_bores import integrate
                integrate(mesh, areas[-1], weights, local)
        else:
            # Exact tensor-product integral of the four bilinear basis functions.
            if (np.any(p[:, 0] <= 0) or np.any(q[:, 1] <= 0)
                    or not np.allclose(p[:, 1], 0) or not np.allclose(q[:, 0], 0)
                    or not np.allclose(v[:, 2] - v[:, 0], p+q, rtol=0, atol=1e-8)):
                raise ValueError("Expected axis-aligned CCW rectangles starting at lower left")
            x = np.array([[2,-2,-1,1], [-2,2,1,-1], [-1,1,2,-2], [1,-1,-2,2]])/6.
            y = np.roll(x, (1, 1), axis=(0, 1))
            r = (q[:, 1] / p[:, 0])[:, None, None]
            local = x*r + y/r
            areas.append(det)
        blocks.append((nodes, local))
        means.append(sp.csr_matrix((weights.ravel(), nodes.ravel(),
                                    np.arange(0, nodes.size+1, m)), shape=(len(nodes), len(mesh.xy))))
    if not blocks:
        raise ValueError("Empty local mesh")
    return Operators(np.concatenate(areas), sp.vstack(means, format='csr'), tuple(blocks))


def sampling(mesh, xy_mm):
    """Point interpolation, including boundary nodes, never across a void."""
    from .hybrid_mesh import element_geometry
    xy = np.asarray(xy_mm, float).reshape(-1, 2)
    if not np.all(np.isfinite(xy)):
        raise ValueError("Non-finite probe position")
    if not len(xy):
        return sp.csr_matrix((0, len(mesh.xy)))
    tree = s.STRtree(element_geometry(mesh))
    points = s.points(xy)
    if len(points) > 8192:
        # Interior image pixels have an exact containing element. A nearest
        # search walks many candidate CAD edges and is only needed on rims
        # where roundoff can put a point just outside the snapped polygon.
        idx = np.full(len(points), -1, dtype=np.intp)
        for start in range(0, len(points), 32768):
            row, cell = tree.query(points[start:start+32768], predicate='intersects')
            idx[start+row] = cell
        missing = idx < 0
        if missing.any():
            idx[missing] = tree.nearest(points[missing])
    else:
        idx = tree.nearest(points)
    if np.any(s.distance(tree.geometries[idx], points) > 1.e-8):
        raise ValueError("Probe outside the local domain")
    return _interpolate(mesh, xy, idx)


def _interpolate(mesh, xy, idx):
    out = sp.csr_matrix((len(xy), len(mesh.xy)))
    for tri in (True, False):
        i = np.flatnonzero((idx < len(mesh.tri)) == tri)
        if not len(i):
            continue
        nodes = mesh.tri[idx[i]] if tri else mesh.quad[idx[i]-len(mesh.tri)]
        v = mesh.xy[nodes]
        ab = np.stack((v[:, 1]-v[:, 0], v[:, -1]-v[:, 0]), axis=2)
        u, w = np.linalg.solve(ab, (xy[i]-v[:, 0])[:, :, None])[:, :, 0].T
        weights = (np.column_stack((1-u-w, u, w)) if tri else
                   np.column_stack(((1-u)*(1-w), u*(1-w), u*w, (1-u)*w)))
        if tri and mesh.curves is not None:
            from .hybrid_bores import curved_samples
            hit = np.isin(idx[i], mesh.curves.cell)
            if hit.any():
                at = i[hit]
                mapped, _, inside = curved_samples(mesh, idx[at], xy[at])
                if not inside.all() and mesh.curves.foil is not None:
                    # The chord lookup can select the neighbouring side
                    # of a curved copper interface. Invert its partner map.
                    from .foil_arcs import partners
                    swap = np.flatnonzero(~inside & mesh.curves.foil[mesh.curves.rows(idx[at])])
                    if len(swap):
                        other = partners(mesh, idx[at[swap]])
                        mapped[swap], _, inside[swap] = curved_samples(mesh, other, xy[at[swap]])
                        nodes[np.flatnonzero(hit)[swap]] = mesh.tri[other]
                if not inside.all():
                    raise ValueError('Probe inside a circular drill')
                weights[hit] = mapped
        weights = np.maximum(weights, 0.)
        weights /= weights.sum(axis=1)[:, None]
        out += sp.csr_matrix((weights.ravel(), (np.repeat(i, nodes.shape[1]), nodes.ravel())),
                             shape=out.shape)
    return out


def display_sampling(mesh, xy, active, nx, ny, width, height):
    """Sample pixel centres in element batches, using the original FE basis.

    A display grid has known strides. Visiting only pixels in each element's
    bounding box avoids a second large GEOS point overlay after meshing.
    Clipped board edges and pixels relocated onto a drill use exact sampling.
    """
    step = np.array([width/nx, height/ny])
    ids = np.full(nx*ny, -1, dtype=np.int32)
    for cells, offset in ((mesh.tri, 0), (mesh.quad, len(mesh.tri))):
        if not len(cells):
            continue
        corners = mesh.xy[cells]
        lo = np.maximum(np.ceil(corners.min(axis=1)/step-.5), 0).astype(int)
        hi = np.minimum(np.floor(corners.max(axis=1)/step-.5), [nx-1,ny-1]).astype(int)
        sizes = np.maximum(hi-lo+1, 0)
        count = sizes.prod(axis=1)
        end = count.cumsum()
        if end[-1] > 32*len(xy):
            return sampling(mesh, xy[active])
        # Even a very long, thin cell cannot inflate a batch beyond this limit.
        for start in range(0, end[-1], 65536):
            pos = np.arange(start, min(end[-1], start+65536))
            face = np.searchsorted(end, pos, side='right')
            y, x = np.divmod(pos+count[face]-end[face], sizes[face,0])
            pixel = (y+lo[face,1])*nx + x+lo[face,0]
            if cells.shape[1] == 3:
                a, b, c = corners[face].transpose(1,0,2)
                u, v, p = b-a, c-a, xy[pixel]-a
                det = u[:,0]*v[:,1] - v[:,0]*u[:,1]
                w = u[:,0]*p[:,1] - u[:,1]*p[:,0]
                z = p[:,0]*v[:,1] - p[:,1]*v[:,0]
                ok = (w >= 0) & (z >= 0) & (w+z <= det)
                pixel, face = pixel[ok], face[ok]
            ids[pixel] = offset+face
    chosen = ids[active]
    missing = chosen < 0
    if missing.any():
        pts = xy[active][missing]
        from .hybrid_mesh import element_geometry
        tree = s.STRtree(element_geometry(mesh))
        idx = tree.nearest(s.points(pts))
        if np.any(s.distance(tree.geometries[idx], s.points(pts)) > 1.e-8):
            raise ValueError("Display sample outside the local domain")
        chosen[missing] = idx
    return _interpolate(mesh, xy[active], chosen)
