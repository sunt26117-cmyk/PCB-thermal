"""Native, layer-major local thermal windows. Only the display is on the fine lattice."""
import numpy as np
from physics_nonlinear import active_config
from pcbthermal import copper
from .boundaries import contacts
from .coupled import CoupledNetwork, _ports
from .recovery import gradient_operators
from .window_mesh import build_window
from .window_laminate import adapt
from .window_islands import split


class WindowNetwork(CoupledNetwork):
    """Retain integer ownership rather than a full fine thermal operator."""

    def __init__(self, problem, mesh):
        super().__init__(problem, mesh, False, mesh.shape)
        self.owner = np.full(mesh.shape, -1, np.int32)
        for width in np.unique(mesh.size):
            ids = np.flatnonzero(mesh.size == width)
            x, y = mesh.origin[ids].T
            for j in range(width):
                for i in range(width):
                    self.owner[y+j, x+i] = ids
        self.active = self.owner >= 0
        self._reconstruction = None

    def layer_values(self, state):
        if hasattr(self, 'islands'):
            state = self.islands.avg @ state[:self.C.size]
        return state[:self.board_size].reshape(-1, len(self.mesh.size))

    def correction_rhs(self, state, hanging=None):
        if not hasattr(self, 'islands'):
            return super().correction_rhs(state, hanging)
        if self.correction is None:
            return np.zeros(self.C.size)
        # The protective halo puts every split terminal away from hanging
        # faces. Gradients still sample one cell average per physical site.
        t = (self.islands.avg @ state[:self.C.size]).reshape(self.window_drop.shape)
        jump = (self.correction @ t.T).T
        if self._mapped_faces is None:
            edges = self.hanging + np.arange(self.nl)[:, None]*self.links.foil.shape[1]
            a, b, g = self.start[edges].ravel(), self.end[edges].ravel(), self.G[edges]
        else:
            a, b, g = self._mapped_faces
        flux = (jump*g).ravel()
        return np.bincount(b, flux, minlength=self.C.size) - np.bincount(a, flux, minlength=self.C.size)

    def window_field(self, state):
        """Conservative linear reconstruction inside whole coarse leaves only."""
        mesh = self.mesh
        u = self.layer_values(state)
        out = u[:, self.owner]
        out[:, ~self.active] = 0.
        if self._reconstruction is None:
            rows = np.flatnonzero(mesh.size > 1)
            self._reconstruction = rows, gradient_operators(mesh, rows)
        rows, (gx, gy) = self._reconstruction
        dx = (gx @ u.T).T * mesh.pitch[0]
        dy = (gy @ u.T).T * mesh.pitch[1]
        for width in np.unique(mesh.size[rows]):
            ids = np.flatnonzero(mesh.size[rows] == width)
            x, y = mesh.origin[rows[ids]].T
            mid = (width-1)*.5
            for j in range(width):
                for i in range(width):
                    out[:, y+j, x+i] += dx[:, ids]*(i-mid) + dy[:, ids]*(j-mid)
        return out


def prepare(problem, data, info, master, budget, limit, face_workers):
    """Return a complete native context, or a specific reason to retain the L4 path."""
    if data.get('ecu') or problem.board.plated_slots:
        return None, '分布式箱体或镀槽侧壁需使用规则细窗物理模型'
    if problem.imported and (active_config(data).get('copperK') or {}).get('enabled'):
        return None, '温变铜导热需逐轮更新 Gerber 像素热导'
    mesh, meta = build_window(problem, data, info)
    if mesh is None:
        return None, meta['reason']
    try:
        budget(problem.board.layers, len(mesh.size))
        net = WindowNetwork(problem, mesh)
        if net.C.size > limit:
            raise ValueError('含介质的四叉树节点数超过局部上限')
        groups = mesh.island_groups
        extra = sum(int(group.max())-1 for group in groups.values())
        if net.C.size+extra > limit:
            raise ValueError('含独立铜岛的四叉树节点数超过局部上限')
        estimate = budget(net.nl, len(mesh.size)+(extra+net.nl-1)//net.nl)
        workers = face_workers(estimate)
        with copper.face_workers(workers):
            adapt(net, info)
        del mesh.island_groups
        from .window_cut import cut_indices, retain_fixed_cut
        active = int(np.count_nonzero(~net.window_drop)) - len(cut_indices(net, info))
        if not groups and 100 * active > 85 * net.window_reference:
            return None, '计入介质分层后局部自由度节省不足 15%'
        net.attach_boundary(dict(data, nonlinear=active_config(data)),
                            list(contacts(data, problem.board)))
        # Natural convection uses the characteristic length of the physical board.
        net.boundary.master = master
        ports = dict(w=data['width'], h=data['height'], notes=[])
        unit, probes = _ports(net, data, ports)
        if groups:
            unit, probes = split(net, info, groups, unit, probes, data, ports['ports'], meta)
            meta['reduction_bypassed'] = 100*(active+meta['island_nodes']) > 85*net.window_reference
        net.window_pairs = net.links.layer_pairs
        retain_fixed_cut(net, info)
        net.mesh.raster_topology = None
        del net.window_slab
    except (ValueError, MemoryError) as exc:
        return None, f'原生细窗装配不适用（{exc}）'
    meta.update(mode='native', xy_leaves=meta['leaves'], xy_reference=meta['reference'])
    return dict(net=net, estimated_bytes=estimate, Q_unit_board=unit, W_board=probes,
                native_mesh=meta, face_workers=workers), ''


class WindowOperator:
    """Eliminate prescribed board and shared nodes AFTER updating the full operator.

    The artificial boundary and two interior rings are unit leaves. Every deferred
    flux pair is entirely in I, so the algebraic cut and the energy audit agree.
    The same SPD factor is shared by all correction sweeps at a given stage.
    """

    def __init__(self, net, interior, boundary, matrix, ground, ii, ib, factor, stats):
        self.net, self.i, self.b = net, interior, boundary
        self.base, self.ground = matrix, ground
        self.ii, self.ib = ii, ib
        self.fixed = not net.boundary.variable and net.boundary.law is None
        self.factor, self.stats = factor, stats
        self.last_matrix = self.lu = self.hanging = None
        self.board = interior[interior < net.C.size]
        self.state = np.zeros(net.C.size)
        self.cut = boundary[boundary < net.C.size]
        # Missing dielectric rows cannot enter the gradient fit as 0 K rise.
        # Only neighbours of hanging stencils need a vertical interpolant.
        self.missing = []
        if net.correction is not None and net.window_drop.any():
            touched = np.unique(net.correction.indices)
            # layer_pairs keeps each gap in chain order.
            pairs = net.window_pairs
            starts = np.flatnonzero(pairs[:, 0] < net.problem.board.layers)
            for start, stop in zip(starts, np.r_[starts[1:], len(pairs)]):
                a, z = pairs[start, 0], pairs[stop-1, 1]
                for j in range(start, stop-1):
                    layer = pairs[j, 1]
                    ids = touched[net.window_drop[layer, touched]]
                    if len(ids):
                        self.missing.append((layer, a, z, (j+1-start)/(stop-start), ids))
        if net.hanging.size:
            endpoints = net.mesh.faces[net.hanging, :2]
            if np.isin(endpoints, self.cut % len(net.mesh.size)).any():
                raise ValueError('悬挂面不能接触局部定温边界')

    def blocks(self, state):
        matrix, ground, film, self.hanging, _ = self.net.boundary.system(
            self.base, self.ground, state)
        if not self.fixed:
            rows = matrix.tocsr()[self.i]
            self.ii, self.ib = rows[:, self.i].tocsc(), rows[:, self.b]
        return self.ii, self.ib, ground, film

    def correction(self, x, b):
        self.state[self.board] = x[:len(self.board)]
        self.state[self.cut] = b[:len(self.cut)]
        if self.missing:
            t = self.state[:self.net.window_drop.size].reshape(self.net.window_drop.shape)
            for layer, a, z, fraction, ids in self.missing:
                t[layer, ids] = (1.-fraction)*t[a, ids] + fraction*t[z, ids]
        return self.net.correction_rhs(self.state, self.hanging)[self.board]

    def solve(self, matrix, rhs, b, *, before=None, weight=1., initial=None, scale=1.):
        # Solve A z = r + scale*F(u_old + weight*z, b), with u_old = 0 at steady
        # state. F is a signed pairwise flux, never added to the SPD matrix.
        if self.last_matrix is not matrix:
            if self.last_matrix is None or (self.last_matrix != matrix).nnz:
                self.lu = None
                self.lu = self.factor(matrix)
            self.last_matrix = matrix
        if not self.net.hanging.size:
            return self.lu.solve(rhs), rhs
        old = 0. if before is None else before
        guess = np.zeros_like(rhs) if initial is None else initial
        correction = scale*self.correction(old + weight*guess, b)
        load = rhs.copy()
        previous = np.inf
        for it in range(1, 61):
            load[:len(correction)] = rhs[:len(correction)] + correction
            candidate = self.lu.solve(load)
            updated = scale*self.correction(old + weight*candidate, b)
            change = float(np.max(np.abs(updated - correction)))
            if not np.isfinite(change):
                break
            if change <= 2e-11:
                load[:len(updated)] = rhs[:len(updated)] + updated
                residual = float(np.max(abs(matrix @ candidate - load)))
                self.stats['max_correction_iterations'] = max(
                    self.stats.get('max_correction_iterations', 0), it)
                self.stats['max_corrected_residual_W'] = max(
                    self.stats.get('max_corrected_residual_W', 0.), residual)
                return candidate, load
            relax = .55 if change >= previous else 1.
            correction += relax*(updated - correction)
            previous = change
        raise ValueError('局部四叉树非正交热流修正未收敛，请关闭智能加密或缩小窗口')

    def linear_step(self, a, old, q, first, b0, bm, b1):
        """Two half BE starts or one midpoint CN step, all in increment form."""
        worst = 0.
        x = old
        for b in ((bm, b1) if first else (.5*(b0+b1),)):
            scale = .5 if first else 1.
            rhs = scale * (q - self.ii @ x - self.ib @ b)
            # Half BE and CN share A = C/dt + K/2. Scale both the heat
            # load and the deferred flux by 1/2 on each startup half-step.
            delta, load = self.solve(a, rhs, b, before=x, weight=1. if first else .5, scale=scale)
            worst = max(worst, float(np.max(np.abs(a @ delta - load))) / scale)
            audit, x = x, x + delta
        return x, audit, worst
