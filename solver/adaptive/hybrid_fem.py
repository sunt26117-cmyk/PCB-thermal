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
        if m == 3:
            # Linear barycentric gradients, up to a common 90 degree rotation.
            b = np.stack((q-p, -q, p), axis=1)
            local = (b @ b.transpose(0, 2, 1)) / (2*det[:, None, None])
            areas.append(det/2)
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
        means.append(sp.csr_matrix((np.full(nodes.size, 1/m), nodes.ravel(),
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
        weights = np.maximum(weights, 0.)
        weights /= weights.sum(axis=1)[:, None]
        out += sp.csr_matrix((weights.ravel(), (np.repeat(i, nodes.shape[1]), nodes.ravel())),
                             shape=out.shape)
    return out
