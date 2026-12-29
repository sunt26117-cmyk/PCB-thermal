"""Linear steady PCB conduction. Unknowns are temperature rises, layer-major."""
from dataclasses import dataclass
import numpy as np
import scipy.sparse as sp
from pcbthermal import fvm, geometry
from .interfaces import interfaces
from .quadtree import build
from .recovery import gradient_operators


def _validate(g, boundary):
    if (not np.isfinite(g).all() or np.any(g <= 0) or
            not np.isfinite(boundary).all() or np.any(boundary < 0)):
        raise ValueError('Invalid thermal conductance')


def conductance_matrix(i, j, g, boundary):
    """Graph Laplacian plus at least one ground connection per component."""
    n = len(boundary)
    _validate(g, boundary)
    adj = sp.csr_matrix((g, (i, j)), shape=(n, n))
    adj = adj + adj.T
    count, labels = sp.csgraph.connected_components(adj, directed=False)
    if np.any(np.bincount(labels, weights=boundary, minlength=count) <= 0):
        raise ValueError('Unanchored thermal component')
    degree = np.asarray(adj.sum(axis=1)).ravel()
    return sp.diags(degree + boundary, format='csr') - adj


def _edge_arrays(links, faces):
    """Preserve horizontal, vertical, barrel order without full-size gathers."""
    layers, cells = links.capacity.shape
    vi, vj, vg = links.vias
    xy = layers*len(faces)
    via = xy + links.vertical.size
    count = via + len(vg)
    dtype = np.int32 if layers*cells <= np.iinfo(np.int32).max else np.int64
    offsets = np.arange(layers, dtype=dtype)*cells
    column = np.arange(cells, dtype=dtype)

    def endpoints(nodes, planes, vias):
        out = np.empty(count, dtype=dtype)
        np.add(nodes, offsets[:, None], out=out[:xy].reshape(layers, len(faces)))
        np.add(column, offsets[planes, None], out=out[xy:via].reshape(len(planes), cells))
        out[via:] = vias
        return out

    start = endpoints(faces[:, 0], links.layer_pairs[:, 0], vi)
    end = endpoints(faces[:, 1], links.layer_pairs[:, 1], vj)
    g = np.empty(count, dtype=np.result_type(links.foil, links.substrate, links.vertical, vg))
    np.add(links.foil, links.substrate, out=g[:xy].reshape(links.foil.shape))
    g[xy:via] = links.vertical.ravel()
    g[via:] = vg
    return start, end, g


def _parallel_via_sums(i, j, g, via, cells, blocks):
    """Recover the original directed CSR sums for repeated via endpoints.

    A footprint can visit the same pair of leaves several times. The full
    graph sums duplicate entries in each directed row before adding its
    transpose. CSR column sorting can reorder ties, so that sum depends on
    the *entire* outgoing row, including its XY and dielectric neighbours.
    """
    u, v = i[via:], j[via:]
    if not len(u):
        return None
    n = len(blocks)*cells
    keys = np.minimum(u, v).astype(np.int64)*n + np.maximum(u, v)
    pairs, counts = np.unique(keys, return_counts=True)
    repeated = pairs[counts > 1]
    if not len(repeated):
        return None
    a, b = np.divmod(repeated, n)
    del keys, pairs, counts, repeated
    source, target = np.r_[a, b], np.r_[b, a]
    values = np.empty(len(source), dtype=g.dtype)
    # Even on a dense via array, only rebuild outgoing rows of one layer.
    # Filtering preserves the original COO order and all column numbers.
    for k, (outgoing, _) in enumerate(blocks):
        first = k*cells
        hit = (source >= first) & (source < first+cells)
        if not hit.any():
            continue
        rows, local = np.unique(source[hit], return_inverse=True)
        wanted = np.zeros(cells, dtype=bool)
        wanted[rows-first] = True
        pieces = []
        for part in outgoing:
            take = wanted[i[part]-first]
            pieces.append(part.start + np.flatnonzero(take) if isinstance(part, slice) else part[take])
        keep = np.concatenate(pieces)
        row = np.searchsorted(rows, i[keep])
        directed = sp.csr_matrix((g[keep], (row, j[keep])), shape=(len(rows), n))
        values[hit] = np.asarray(directed[local, target[hit]]).ravel()
        del directed, keep, row, pieces
    return a, b, values[:len(a)] + values[len(a):]


def _stack_matrix(i, j, g, ground, links):
    """Stream one layer of CSR rows at a time, using the shared XY graph.

    Every column has the same connected chain of positive dielectric links.
    Its members therefore share an anchor. Vias from _via_links join nodes
    within a column. After contracting the columns the XY graph is exact.
    """
    layers, cells = ground.shape
    n = ground.size
    faces = links.foil.shape[1]
    via = layers*faces + links.vertical.size
    pairs = links.layer_pairs
    vi, vj, _ = links.vias
    # Keep the general assembly for shallow boards and unusual via graphs.
    if (layers < 4 or not cells or len(pairs) != layers-1 or
            (len(vi) and (np.any(vi % cells != vj % cells) or np.any(vi == vj)))):
        return conductance_matrix(i, j, g, ground.ravel())
    chain = sp.csr_matrix((np.ones(len(pairs)), pairs.T), shape=(layers, layers))
    if sp.csgraph.connected_components(chain, directed=False, return_labels=False) != 1:
        return conductance_matrix(i, j, g, ground.ravel())

    _validate(g, ground)
    xy = sp.csr_matrix((np.ones(faces), (i[:faces], j[:faces])), shape=(cells, cells))
    count, labels = sp.csgraph.connected_components(xy, directed=False)
    if np.any(np.bincount(labels, weights=ground.sum(axis=0), minlength=count) <= 0):
        raise ValueError('Unanchored thermal component')
    del xy, labels

    def edge_blocks(k):
        planar = slice(k*faces, (k+1)*faces)
        from_k = [planar]
        to_k = [planar]
        for z, (u, v) in enumerate(pairs):
            a = layers*faces + z*cells
            if u == k:
                from_k.append(slice(a, a+cells))
            if v == k:
                to_k.append(slice(a, a+cells))
        from_k.append(via + np.flatnonzero(vi//cells == k))
        to_k.append(via + np.flatnonzero(vj//cells == k))
        return from_k, to_k

    blocks = [edge_blocks(k) for k in range(layers)]
    parallel = _parallel_via_sums(i, j, g, via, cells, blocks)
    capacity = n + 2*len(g)
    dtype = np.int32 if capacity <= np.iinfo(np.int32).max else np.int64
    indices = np.empty(capacity, dtype=dtype)
    data = np.empty(capacity, dtype=g.dtype)
    indptr = np.empty(n+1, dtype=dtype)
    indptr[0] = 0
    local = np.arange(cells+1, dtype=dtype)

    def row_block(k):
        first = k*cells
        from_k, to_k = blocks[k]
        rows = np.concatenate([i[b] for b in from_k] + [j[b] for b in to_k])
        rows -= first
        cols = np.concatenate([j[b] for b in from_k] + [i[b] for b in to_k])
        values = np.concatenate([g[b] for b in from_k + to_k])
        adj = sp.csr_matrix((values, (rows, cols)), shape=(cells, n))
        del rows, cols, values
        if parallel is not None:
            # Replace only existing entries, before computing the diagonal.
            # A single via plus a dielectric link needs no special handling.
            u, v, sums = parallel
            for source, target in ((u, v), (v, u)):
                hit = (source >= first) & (source < first+cells)
                if hit.any():
                    adj[source[hit]-first, target[hit]] = sums[hit]
        degree = np.asarray(adj.sum(axis=1)).ravel()
        diag = sp.csr_matrix((degree + ground[k], first + local[:-1], local), shape=adj.shape)
        return diag - adj

    used = 0
    for k in range(layers):
        block = row_block(k)
        stop = used + block.nnz
        data[used:stop] = block.data
        indices[used:stop] = block.indices
        np.add(block.indptr[1:], used, out=indptr[k*cells+1:(k+1)*cells+1])
        used = stop
        del block
    return sp.csr_matrix((data[:used], indices[:used], indptr), shape=(n, n))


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


def _correction_operator(mesh, hanging):
    """Extrapolate each coarse temperature to the fine centre's normal."""
    if not len(hanging):
        return None
    i, j, axis = mesh.faces[hanging].T
    tangential = 1-axis
    xy = mesh.centers
    delta = xy[j, tangential] - xy[i, tangential]
    del xy
    return sum(sp.diags(delta * (tangential == a)) @ op
               for a, op in enumerate(gradient_operators(mesh, rows=i)))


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
        i, j, _ = mesh.faces.T
        self.start, self.end, self.G = _edge_arrays(links, mesh.faces)
        self.K = _stack_matrix(self.start, self.end, self.G, self.g, links)
        from stage_archive import current
        archive = current()
        if archive is not None:
            archive.assembly(self)
            self._stage_capture = True
        self.hanging = np.flatnonzero(mesh.size[i] > mesh.size[j])
        # The resulting extra temperature drop is applied only on the RHS.
        self.correction = _correction_operator(mesh, self.hanging)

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
