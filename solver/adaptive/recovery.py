"""Least-squares gradients and bottom-up, cell-centred display fields."""
import numpy as np
import scipy.sparse as sp


def gradient_operators(mesh, rows=None):
    """Face-neighbour fits for all leaves or just the requested leaf IDs.

    Each operator maps n leaf values to len(rows) derivatives. Repeated IDs
    share one fit and are returned in request order. Keep global columns and
    the original directed face order so both reductions match the full CSR.
    """
    i, j, _ = mesh.faces.T
    xy = mesh.centers
    n = len(xy)
    if rows is None:
        m = n
        source, cols = np.r_[i, j], np.r_[j, i]
        local = source
    else:
        ids = np.asarray(rows)
        if ids.ndim != 1 or (ids.size and ids.dtype.kind not in 'iu'):
            raise ValueError('Expected a vector of gradient leaf IDs')
        if not ids.size:
            return tuple(sp.csr_matrix((0, n)) for _ in range(2))
        if ids.min() < 0 or ids.max() >= n:
            raise IndexError('Gradient leaf outside mesh')
        selected, inverse = np.unique(ids, return_inverse=True)
        m = len(selected)
        lookup = np.full(n, -1, dtype=np.int32 if n <= np.iinfo(np.int32).max else np.intp)
        lookup[selected] = np.arange(m, dtype=lookup.dtype)
        left, right = lookup[i] >= 0, lookup[j] >= 0
        source = np.r_[i[left], j[right]]
        cols = np.r_[j[left], i[right]]
        local = lookup[source]
        del lookup, left, right
    d = xy[cols] - xy[source]
    weighted = d / (d*d).sum(axis=1, keepdims=True)
    normal = np.zeros((m, 2, 2))
    np.add.at(normal, local, weighted[:, :, None] * d[:, None, :])
    # Pseudoinverse recovers the resolved direction on one-cell-wide strips.
    coef = np.einsum('nij,nj->ni', np.linalg.pinv(normal)[local], weighted)
    del normal, weighted, d, xy
    operators = tuple(sp.csr_matrix((np.r_[v, -v], (np.r_[local, local], np.r_[cols, source])),
                                    shape=(m, n)) for v in coef.T)
    if rows is None or np.array_equal(ids, selected):
        return operators
    return tuple(op[inverse] for op in operators)


def gradients(mesh, values):
    fields = np.asarray(values).reshape(-1, len(mesh.size))
    return np.stack([(op @ fields.T).T for op in gradient_operators(mesh)], axis=-1)


def resample(mesh, values, shape=None, linear=False):
    """Return (layers, ny, nx) at pixel centres. Outside the active mask is NaN."""
    fields = np.asarray(values).reshape(-1, len(mesh.size))
    ny, nx = mesh.shape if shape is None else shape
    out = np.full((len(fields), ny, nx), np.nan)
    x = (np.arange(nx)+.5) * mesh.shape[1] / nx
    y = (np.arange(ny)+.5) * mesh.shape[0] / ny
    if linear:
        grad = gradients(mesh, fields)
    for i, ((a, b), size) in enumerate(zip(mesh.origin, mesh.size)):
        sx = slice(*np.searchsorted(x, [a, a+size]))
        sy = slice(*np.searchsorted(y, [b, b+size]))
        out[:, sy, sx] = fields[:, i, None, None]
        if linear:
            dx = (x[sx]-a-size/2) * mesh.pitch[0]
            dy = (y[sy]-b-size/2) * mesh.pitch[1]
            out[:, sy, sx] += (grad[:, i, 0, None, None] * dx +
                               grad[:, i, 1, None, None] * dy[:, None])
    return out


def display_field(net, state):
    """Area-average onto the requested display grid, preserving layer/case order."""
    if net.display is None:
        from .projection import _overlap
        ny, nx = net.ny, net.nx
        y, x = np.divmod(np.arange(ny*nx), nx)
        mesh = net.mesh
        step = np.array(mesh.shape[::-1]) / [nx, ny]
        pixels = np.column_stack((x, y))
        low, high = pixels*step, (pixels+1)*step
        chunks = list(_overlap(mesh, low, high))
        rows, cols, area = (np.concatenate(v) for v in zip(*chunks))
        del chunks, pixels, x, y
        if mesh.cover is not None:
            area = area * mesh.cover[cols]
        total = np.bincount(rows, area, minlength=nx*ny)
        area /= total[rows]
        shape = (ny*nx, len(mesh.size))
        display = sp.csr_matrix((area, (rows, cols)), shape=shape)

        # Integrate each leaf's linear reconstruction at intersection centroids.
        # Whole leaves have zero first moment, so aligned coarse grids need
        # neither gradients nor any extra sparse storage.
        split = np.flatnonzero(np.bincount(cols, minlength=shape[1])[cols] > 1)
        if split.size:
            r, c = rows[split], cols[split]
            weight = area[split]
            del rows, cols, area, split
            for axis, gradient in enumerate(gradient_operators(mesh)):
                origin = mesh.origin[c, axis]
                size = mesh.size[c]
                left = np.maximum(low[r, axis] - origin, 0.)
                right = np.minimum(high[r, axis] - origin, size)
                delta = (left + right - size) * (.5 * mesh.pitch[axis])
                moment = sp.csr_matrix((weight * delta, (r, c)), shape=shape)
                moment.eliminate_zeros()
                display = display + moment @ gradient
        net.display = display
    layers = net.problem.board.layers
    values = state.T.reshape(-1, len(net.mesh.size))
    return (net.display @ values.T).T.reshape(-1, layers, net.ny, net.nx).astype(np.float32)
