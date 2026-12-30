"""Balanced dyadic reduction of a fine thermal window.

The tree covers the intervals between FVM centres. Its vertices are retained
temperature DOFs. P interpolates the missing midpoints (including hanging
ones) bilinearly. P.T restricts powers. P @ 1 = 1 preserves total heat and
capacity, while P.T @ A @ P stays SPD for an anchored SPD interior. Use the
same map on every layer, never condense a cut strip or a component node.
"""
import numpy as np
import scipy.sparse as sp
from scipy.ndimage import binary_dilation

from pcbthermal import memory


def _changes(mask, data):
    for axis in (0, 1):
        dest = mask if axis == 0 else mask.T
        field = data if axis == 0 else data.T
        jump = field[:-1] != field[1:]
        dest[:-1] |= jump
        dest[1:] |= jump


def _protected(sub):
    net = sub['net']
    ny, nx = net.ny, net.nx
    protected = (net.cover < 1.) | sub['is_real_edge_cell']
    protected[[0, -1], :] = True
    protected[:, [0, -1]] = True
    # The same mask/face integration as the full solve is retained, even
    # when a trace or an air gap is narrower than a thermal cell.
    for layer in net.fill:
        protected |= (layer > 0.) & (layer < 1.)
        _changes(protected, layer)
    if net.drop is not None:
        for layer in net.drop:
            _changes(protected, layer)
    if net.aperture is not None:
        ax, ay = net.aperture
        protected[:, :-1] |= ax < 1.
        protected[:, 1:] |= ax < 1.
        protected[:-1, :] |= ay < 1.
        protected[1:, :] |= ay < 1.
    for r, c, *_ in net.via_blocks:
        protected[r, c] = True
    if net.gz_via.size:
        protected |= np.any(net.gz_via > 0., axis=0)
    loads = sub['Q_unit_board']
    protected |= np.any(loads.reshape(net.nl, ny, nx, loads.shape[1]) != 0., axis=(0, 3))
    protected.ravel()[sub['W_board'].indices % (ny * nx)] = True
    d = sub['d']
    pads = list(d['pads'])
    for block in d['heatsinkBlocks']:
        pads.extend(block.get('pads') or [])
    for _, x, y, w, h, *_ in pads:
        i, j = (x-w/2)/d['width'], (y-h/2)/d['height']
        right, top = (x+w/2)/d['width'], (y+h/2)/d['height']
        protected[max(0, int(j*ny)):int(np.ceil(top*ny)),
                  max(0, int(i*nx)):int(np.ceil(right*nx))] = True
    return binary_dilation(protected, iterations=2)


def _interpolation(protected):
    from adaptive.quadtree import _split_pyramid
    ny, nx = protected.shape
    locked = (protected[:-1, :-1] | protected[1:, :-1] |
              protected[:-1, 1:] | protected[1:, 1:])
    levels, _ = _split_pyramid(np.where(locked, 1, 4).astype(np.uint8), 4, None)
    n = nx * ny
    indices = np.arange(n)
    P = sp.eye(n, format='csr')
    keep = np.ones(n, dtype=bool)
    # Compose the two independent midpoint constraints, fine to coarse.
    # Shared edge midpoints get the same interpolation from either parent.
    for level, (_, split) in enumerate(levels[1:], 1):
        r, c = np.nonzero(~split)
        if not r.size:
            break
        stride = 1 << (level - 1)
        corner = 2 * stride * (r * nx + c)
        offsets = stride * np.array([1, nx, nx+1, nx+2, 2*nx+1])
        mid = np.unique((corner[:, None] + offsets).ravel())
        keep[mid] = False
        dy = ((mid // nx // stride) % 2) * nx * stride
        dx = ((mid % nx // stride) % 2) * stride
        adj = np.stack([mid-dy-dx, mid-dy+dx, mid+dy-dx, mid+dy+dx], axis=1)
        fixed = np.ones(n, dtype=float)
        fixed[mid] = 0
        weight = sp.csr_matrix((np.full(adj.size, .25), (np.repeat(mid, 4), adj.ravel())), shape=(n, n))
        P = P @ (sp.diags(fixed) + weight)
    return P[:, keep]


def projection(sub, interior, stats):
    n = len(interior)
    stats.update(mode='uniform', leaves=n, reference=n, reason='')
    if (sub['d'].get('submodel') or {}).get('smart_mesh') is not True:
        return None
    net = sub['net']
    if min(net.nx, net.ny) < 9:
        stats['reason'] = '细窗过窄，保留全部切面'
        return None
    required = memory.process_rss_bytes() + 1024 * net.K.shape[0] + (32 << 20)
    if not memory.check_desktop_budget('window_projection', required)[0]:
        stats['reason'] = '投影临时内存预算不足'
        return None
    mask = _protected(sub)
    xy = _interpolation(mask)
    nn = net.ny * net.nx
    # Interior is sorted by layer, followed by the local auxiliary nodes.
    parts = []
    bounds = np.searchsorted(interior, np.arange(net.nl + 1) * nn)
    for k in range(net.nl):
        rows = interior[bounds[k]:bounds[k+1]] - k * nn
        part = xy[rows]
        used = np.bincount(part.indices, minlength=xy.shape[1]) > 0
        parts.append(part[:, used])
    if bounds[-1] < n:
        parts.append(sp.eye(n - bounds[-1], format='csr'))
    m = sum(a.shape[1] for a in parts)
    if m >= .85 * n:
        stats['reason'] = '切面、铜边及热源保护后自由度节省不足 15%'
        return None
    P = sp.block_diag(parts, format='csr')
    if not np.all(P @ np.ones(m) == 1.):
        raise ValueError('细窗投影未保持常温场')
    stats.update(mode='smart', leaves=m, protected=int(mask.sum()))
    return P


class ProjectedFactor:
    def __init__(self, P, matrix, direct):
        self.P = P
        self.R = P.T.tocsr()
        reduced = (self.R @ (matrix @ P)).tocsc()
        self.reduced = reduced
        self.factor = direct(reduced)
        self.residual = 0.

    def solve(self, rhs):
        restricted = self.R @ rhs
        solution = self.factor.solve(restricted)
        self.residual = max(self.residual, float(np.max(abs(self.reduced @ solution - restricted))))
        return self.P @ solution
