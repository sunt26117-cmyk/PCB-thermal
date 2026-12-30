"""Transfer regular global temperatures to a native leaf window and audit its cut."""
from types import SimpleNamespace

import numpy as np

from submodel import (SlimBoundaryStripRecorder, _build_bilinear_stencil,
                      _build_layer_map_info, _eval_bilinear_on_3d)


_SIDES = ('left', 'right', 'bottom', 'top')


def _strip(net, info):
    """The mesh contains only active columns. Every artificial edge is one pixel wide."""
    mesh = net.mesh
    if mesh.shape != (net.ny, net.nx):
        raise ValueError('Window lattice and display dimensions must match')
    x, y = mesh.origin.T
    left, right, bottom, top = (bool(info['cut_edges'][s]) for s in _SIDES)
    mask = ((left & (x == 0)) | (right & (x + mesh.size == net.nx))
            | (bottom & (y == 0)) | (top & (y + mesh.size == net.ny)))
    if np.any(mesh.size[mask] != 1):
        raise ValueError('Artificial window boundary must be resolved at unit pitch')
    return mask


def cut_indices(net, info):
    """Return all Dirichlet board rows, including dielectric layers, in native order."""
    leaf = np.flatnonzero(_strip(net, info))
    nodes = np.arange(net.nl)[:, None] * len(net.mesh.size) + leaf
    drop = getattr(net, 'window_drop', None)
    return nodes.ravel() if drop is None else nodes[~drop[:, leaf]]


def _layer_map(net_f, net_g):
    # interfaces() allocates the same gap-major internal layers as regular FVM.
    # A pair starting on a physical copper layer starts a new gap. The final
    # destination on a single-sided board is its dielectric back surface.
    pairs = net_f.window_pairs if hasattr(net_f, 'window_pairs') else net_f.links.layer_pairs
    starts = np.flatnonzero(pairs[:, 0] < net_f.problem.board.layers)
    plans = [SimpleNamespace(gap=int(pairs[k, 0]), n=int(n))
             for k, n in zip(starts, np.diff(np.r_[starts, len(pairs)]))]
    ladder = SimpleNamespace(plans=plans, bottom_layer=net_f.nl - 1)
    view = SimpleNamespace(problem=net_f.problem, nl=net_f.nl, ladder=ladder)
    return _build_layer_map_info(view, net_g)


class _WindowRecorder(SlimBoundaryStripRecorder):
    """Keep segment histories on the cut alone, with one native initial field."""

    def __init__(self, net_g, info, idx_B_cut, net_f, aux_map_g, shared_names):
        self.nl_g, self.ny_g, self.nx_g = net_g.nl, net_g.ny, net_g.nx
        self.nl_f, self.ny_f, self.nx_f = net_f.nl, net_f.ny, net_f.nx
        self.win_info = info
        self.aux_map_g = aux_map_g
        self.shared_names = list(shared_names)
        self.layer_map = _layer_map(net_f, net_g)
        self.active_g = net_g.active
        self.mesh = net_f.mesh
        self.drop = getattr(net_f, 'window_drop', None)
        self.islands = getattr(net_f, 'islands', None)
        self.b_layers, nodes = np.divmod(idx_B_cut, len(self.mesh.size))
        leaves, self.inv_idx = np.unique(nodes, return_inverse=True)
        self.stencil_B = self._stencil(self.mesh.origin[leaves] + .5)
        self.theta_init_fine = None
        self.segments = []

    def _stencil(self, xy):
        info = self.win_info
        return _build_bilinear_stencil(
            info['sub_x0'] + xy[:, 0]*info['dx_f'], info['sub_y0'] + xy[:, 1]*info['dy_f'],
            info['dx_g'], info['dy_g'], self.nx_g, self.ny_g, self.active_g)

    def _interpolate(self, state, display):
        """Build temporary stencils in batches, never retaining an all-pixel stencil."""
        shape = (self.nl_g, self.ny_g, self.nx_g)
        field = state[:self.nl_g*self.ny_g*self.nx_g].reshape(shape)
        count = self.ny_f*self.nx_f if display else len(self.mesh.size)
        out = np.empty((self.nl_f, count))
        for start in range(0, count, 16384):
            stop = min(start + 16384, count)
            if display:
                y, x = np.divmod(np.arange(start, stop), self.nx_f)
                xy = np.column_stack((x, y)) + .5
            else:
                xy = self.mesh.origin[start:stop] + .5*self.mesh.size[start:stop, None]
            out[:, start:stop] = _eval_bilinear_on_3d(field, self._stencil(xy), self.layer_map)
        if not display and self.drop is not None:
            out[self.drop] = 0.
        return out

    def start_segment(self, t0, theta_global_full, q_cut_g):
        if self.theta_init_fine is None:
            initial = self._interpolate(theta_global_full, display=False).ravel()
            self.theta_init_fine = (initial if self.islands is None else
                                    np.r_[initial, initial[self.islands.extra]])
        super().start_segment(t0, theta_global_full, q_cut_g)

    def seam_values(self, state, rows, cols, layers):
        """Sample only the selected display positions on the first interior ring."""
        xy = np.column_stack((cols, rows)) + .5
        shape = (self.nl_g, self.ny_g, self.nx_g)
        field = state[:self.nl_g*self.ny_g*self.nx_g].reshape(shape)
        if layers <= self.layer_map['L']:
            copper = dict(L=layers, nl_f=layers, lam_interp={}, drop=None)
            return _eval_bilinear_on_3d(field[:layers], self._stencil(xy), copper)
        return _eval_bilinear_on_3d(field, self._stencil(xy), self.layer_map)[:layers]

    def extract_init_fine(self, theta_global_full):
        """Compatibility view on the full display lattice, built only on request."""
        return self._interpolate(theta_global_full, display=True).reshape(
            self.nl_f, self.ny_f, self.nx_f)


def window_recorder(net_g, info, idx_B_cut, net_f, aux_map_g, shared_names):
    return _WindowRecorder(net_g, info, idx_B_cut, net_f, aux_map_g, shared_names)


def _crossings(net, info):
    """Cache just the edges of the immutable graph crossing from I to B."""
    key = tuple(info['cut_edges'][s] for s in _SIDES)
    cached = getattr(net, '_window_crossings', None)
    if cached is not None and cached.key == key:
        return cached
    boundary = _strip(net, info)
    mesh = net.mesh
    a, b, _ = mesh.faces.T
    faces = np.flatnonzero(boundary[a] != boundary[b])
    i, j, axis = mesh.faces[faces].T
    # Orient flux from I to B even when the coarse-first face ordering is reversed.
    sign = np.where(boundary[i], -1, 1)
    direction = sign * (mesh.origin[j, axis] - mesh.origin[i, axis])
    side = 2*axis + (direction > 0)
    _, columns, rows = np.intersect1d(faces, net.hanging, assume_unique=True, return_indices=True)
    correction = net.correction[rows] if len(rows) else None

    # Ordinary vertical links stay in one column. Include any cross-column
    # barrel links once, preserving their individual signed and gross terms.
    u, v, g = net.links.vias
    bu, bv = boundary[u % len(boundary)], boundary[v % len(boundary)]
    cross = bu != bv
    drop = getattr(net, 'window_drop', None)
    inactive = None
    if drop is not None:
        inactive = drop[:, i] | drop[:, j]
        cross &= ~(drop.ravel()[u] | drop.ravel()[v])
    cached = SimpleNamespace(key=key, faces=faces, i=i, j=j, sign=sign, side=side,
                             inactive=inactive,
                             columns=columns, correction=correction, u=u[cross], v=v[cross],
                             via_g=np.where(bu[cross], -g[cross], g[cross]))
    net._window_crossings = cached
    return cached


def _copper_subset(net, faces, law):
    """Restrict the immutable copper geometry to edges crossing the cut once."""
    mesh = net.mesh
    subset = mesh.faces[faces]
    leaves, inverse = np.unique(subset[:, :2].ravel(), return_inverse=True)
    subset[:, :2] = inverse.reshape(-1, 2)
    # The first columns of contacts and corners carry leaf IDs. All other
    # columns are scalar or per-face geometry (including 4-by-N ray data).
    position = np.full(len(mesh.faces), -1, dtype=np.intp)
    position[faces] = np.arange(len(faces))

    def restrict(entries, node_columns=0):
        for layer, ids, *data in entries:
            local = position[ids]
            take = local >= 0
            if not take.any():
                continue
            values = [v[..., take] if np.ndim(v) else v for v in data]
            for k in range(node_columns):
                values[k] = np.searchsorted(leaves, values[k])
            yield (layer, local[take], *values)

    return SimpleNamespace(
        leaves=leaves, faces=subset, pitch=mesh.pitch, size=mesh.size[leaves],
        copper=mesh.copper[:, leaves],
        face_aperture=None if mesh.face_aperture is None else mesh.face_aperture[faces],
        rays=tuple(restrict(law.rays)), exact_width=tuple(restrict(law.exact_width)),
        contacts=tuple(restrict(law.contacts, 1)), corners=tuple(restrict(law.corners, 2)))


def retain_fixed_cut(net, info):
    """Keep cut coefficients before retiring the private full face tables."""
    if net.boundary.variable or net.boundary.law is not None:
        return
    cut = _crossings(net, info)
    links = net.links
    cut.conductance = net.G[:links.foil.size].reshape(links.foil.shape)[:, cut.faces]
    cut.direct = links.foil_copper[:, cut.faces]
    net._retain_mapped_faces()


def compute_q_cut(net_f, theta_board_f, info):
    """Signed conductive watts leaving I, excluding B-B corner and physical faces."""
    cut = _crossings(net_f, info)
    islands = getattr(net_f, 'islands', None)
    state = np.asarray(theta_board_f, dtype=float)
    if islands is not None:
        t = (islands.avg @ state).reshape(net_f.window_drop.shape)
    else:
        t = state.reshape(net_f.C.shape)
    jump = t[:, cut.i] - t[:, cut.j]
    if cut.correction is not None:
        jump[:, cut.columns] += (cut.correction @ t.T).T
    if cut.inactive is not None:
        jump[cut.inactive] = 0.
    jump *= cut.sign
    links = net_f.links
    layers = net_f.problem.board.layers
    if hasattr(cut, 'conductance'):
        conductance, direct = cut.conductance, cut.direct
    else:
        conductance = net_f.G[:links.foil.size].reshape(links.foil.shape)[:, cut.faces]
        direct = links.foil_copper[:, cut.faces]
    law = getattr(getattr(net_f, 'boundary', None), 'law', None)
    if law is not None and len(cut.faces):
        if not hasattr(cut, 'subset'):
            cut.subset = _copper_subset(net_f, cut.faces, law)
        foil = law.foil_conductance(t, subset=cut.subset, direct=direct[:layers])
        conductance[:layers] = foil + links.substrate[:layers, cut.faces]
        direct[:layers] *= links.copper_width[:, cut.faces] > 0.
    q = jump * conductance
    copper = jump * direct
    sides = {name: float(q[:, cut.side == k].sum()) for k, name in enumerate(_SIDES)}
    split_q = split_cu = 0.
    if islands is not None:
        for a, b, total, cu, side, sign in islands.cut:
            dt = sign * (state[a]-state[b])
            face = float(dt @ total)
            sides[_SIDES[side]] += face
            split_q += face
            split_cu += float(dt @ cu)
    via = cut.via_g * (t.ravel()[cut.u] - t.ravel()[cut.v])
    return dict(total_W=sum(sides.values()) + float(via.sum()), via_W=float(via.sum()),
                via_abs_terms_W=float(np.abs(via).sum()), sides=sides,
                by_node_layer=dict(copper_layers_W=float(q[:layers].sum()) + split_q,
                                   laminate_layers_W=float(q[layers:].sum())),
                by_medium=dict(copper_W=float(copper.sum()) + split_cu,
                               dielectric_W=float((q-copper).sum()) + split_q - split_cu))
