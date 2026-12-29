"""Linear steady PCB conduction. Unknowns are temperature rises, layer-major."""
from dataclasses import dataclass
import numpy as np
import scipy.sparse as sp
from pcbthermal import fvm, geometry
from .interfaces import interfaces
from .quadtree import build
from .recovery import gradient_operators


def conductance_matrix(i, j, g, boundary):
    """Graph Laplacian plus at least one ground connection per component."""
    n = len(boundary)
    if (not np.isfinite(g).all() or np.any(g <= 0) or
            not np.isfinite(boundary).all() or np.any(boundary < 0)):
        raise ValueError('Invalid thermal conductance')
    adj = sp.csr_matrix((g, (i, j)), shape=(n, n))
    adj = adj + adj.T
    count, labels = sp.csgraph.connected_components(adj, directed=False)
    if np.any(np.bincount(labels, weights=boundary, minlength=count) <= 0):
        raise ValueError('Unanchored thermal component')
    degree = np.asarray(adj.sum(axis=1)).ravel()
    return sp.diags(degree + boundary, format='csr') - adj


def _sources(problem, mesh, shape):
    q = np.zeros(shape)
    low = mesh.origin * mesh.pitch
    high = low + mesh.size[:, None] * mesh.pitch
    for h in problem.heaters:
        poly = h.polygon
        hit = ((high > poly.min(axis=0)) & (low < poly.max(axis=0))).all(axis=1)
        ids = np.flatnonzero(hit)
        if geometry.axis_aligned_rectangle(poly):
            length = np.minimum(high[ids], poly.max(axis=0)) - np.maximum(low[ids], poly.min(axis=0))
            weights = length.prod(axis=1)
            if mesh.cover is not None:
                weights *= mesh.cover[ids]
        else:
            weights = []
            for i in ids:
                a, b = low[i]
                c, d = high[i]
                w_i = geometry.polygon_overlap_area(poly, [(a,b), (c,b), (c,d), (a,d)])
                if mesh.cover is not None:
                    w_i *= float(mesh.cover[i])
                weights.append(w_i)
        total = np.sum(weights)
        if total <= 0:
            raise ValueError('Heater outside resolved board')
        q[h.layer, ids] += np.asarray(weights) * (h.average_power()/total)
    return q


def _boundary(board, mesh, links, prescribed):
    g = np.zeros_like(links.sheet)
    fill = getattr(links, 'fill', None)
    top_fill = fill[0] if fill is not None else mesh.copper[0]
    g[0] = board.face_film_h(board.h_top, 0, top_fill) * mesh.area
    bottom = board.layers-1 if board.layers > 1 else -1
    bottom_fill = fill[board.layers-1] if fill is not None else mesh.copper[-1]
    g[bottom] += board.face_film_h(board.h_bottom, board.layers-1, bottom_fill) * mesh.area
    rhs = np.zeros_like(g)
    if prescribed is None and mesh.edge_length is not None:
        if board.h_side:
            g += board.h_side * links.slab[:, None] * mesh.edge_length[None, :]
        return g, rhs
    xy = mesh.centers
    for axis in (0, 1):
        for sign in (-1, 1):
            cell, normal, direction = links.sides.T
            ids = cell[(normal == axis) & (direction == sign)]
            if not ids.size:
                continue
            width = mesh.size[ids] * mesh.pitch[1-axis]
            half = mesh.size[ids] * mesh.pitch[axis] / 2
            face = xy[ids].copy()
            face[:, axis] += sign*half
            temp = None if prescribed is None else prescribed(axis, sign, *face.T)
            if temp is None:
                g[:, ids] += board.h_side * links.slab[:, None] * width
            else:
                film = links.sheet[:, ids] * width / half
                g[:, ids] += film
                rhs[:, ids] += film * (np.asarray(temp) - board.ambient)
    return g, rhs


@dataclass
class Result:
    temperature: np.ndarray
    flux: np.ndarray
    boundary_W: np.ndarray
    residual_W: list


class Network:
    """Steady fixed-material problem with optional prescribed side temperatures.

    side_temperature(axis, sign, x, y) receives SI face centres and returns
    degrees C or None for the board film. Heater powers enter their board layer.
    """
    def __init__(self, problem, cell_mm=4., max_level=3, halo=2, refine=(), side_temperature=None, *,
                 mesh=None, metal_area=None, artwork=None, raster_topology=None, allow_coarse_raster=False):
        if (problem.heatsinks and metal_area is None) or any(h.has_top_path() or h.power_tc for h in problem.heaters):
            raise ValueError('Adaptive steady solver requires fixed board loads without heatsinks')
        self.ambient = problem.board.ambient
        if mesh is None:
            mesh = build(problem, cell_mm, max_level, halo, refine, artwork=artwork,
                         raster_topology=raster_topology, allow_coarse_raster=allow_coarse_raster)
        self.mesh = mesh
        links = self.links = interfaces(problem, mesh, metal_area)
        self.C = links.capacity
        self.Q = _sources(problem, mesh, self.C.shape)
        self.g, self.fixed = _boundary(problem.board, mesh, links, side_temperature)
        self.rhs = (self.Q + self.fixed).ravel()
        idx = np.arange(self.C.size).reshape(self.C.shape)
        i, j, axis = mesh.faces.T
        via_i, via_j, via_g = links.vias
        upper, lower = links.layer_pairs.T
        self.start = np.r_[idx[:, i].ravel(), idx[upper].ravel(), via_i]
        self.end = np.r_[idx[:, j].ravel(), idx[lower].ravel(), via_j]
        self.G = np.r_[(links.foil + links.substrate).ravel(), links.vertical.ravel(), via_g]
        self.K = conductance_matrix(self.start, self.end, self.G, self.g.ravel())
        from stage_archive import current
        archive = current()
        if archive is not None:
            archive.assembly(self)
            self._stage_capture = True
        self.hanging = np.flatnonzero(mesh.size[i] > mesh.size[j])
        # Extrapolate coarse T to the normal through the fine centre.
        # The resulting extra temperature drop is applied only on the RHS.
        h = self.hanging
        tangential = 1-axis[h]
        xy = mesh.centers
        delta = xy[j[h], tangential] - xy[i[h], tangential]
        self.correction = sum(sp.diags(delta * (tangential == a)) @ op[i[h]]
                              for a, op in enumerate(gradient_operators(mesh))) if h.size else None

    def correction_flux(self, theta):
        extra = np.zeros_like(self.G)
        if self.correction is not None:
            shape = self.links.foil.shape
            n = self.links.foil.size
            dt = (self.correction @ theta.reshape(self.C.shape).T).T
            extra[:n].reshape(shape)[:, self.hanging] = dt
            extra *= self.G
        return extra

    def divergence(self, flux):
        return (np.bincount(self.start, flux, minlength=self.C.size)
                - np.bincount(self.end, flux, minlength=self.C.size))

    def solve(self, relax=.8, atol_W=1e-13, rtol=1e-12, max_iter=100):
        if not 0 < relax <= 1 or max_iter < 0 or min(atol_W, rtol) < 0:
            raise ValueError('Invalid correction controls')
        lu = fvm.lu_factor(self.K)
        theta = lu.solve(self.rhs)
        history = []
        limit = atol_W + rtol * np.max(abs(self.rhs))
        for iteration in range(max_iter+1):
            extra = self.correction_flux(theta)
            rhs = self.rhs - self.divergence(extra)
            residual = rhs - self.K @ theta
            history.append(float(np.max(abs(residual))))
            if history[-1] <= limit:
                flux = self.G * (theta[self.start] - theta[self.end]) + extra
                rise = theta.reshape(self.C.shape)
                return Result(rise + self.ambient, flux, self.g*rise - self.fixed, history)
            if iteration < max_iter and np.isfinite(history[-1]):
                theta += relax * lu.solve(residual)
            else:
                break
        raise RuntimeError(f'Deferred correction failed after {iteration} iterations, residual {history[-1]} W')
