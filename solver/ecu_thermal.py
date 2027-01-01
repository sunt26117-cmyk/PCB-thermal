"""Sparse, reciprocal board / enclosure model. All assembled values are SI.

Cell centres at t/4 and 3t/4 retain transverse and in-plane spreading.
Unresolved tray walls are separate from the panel. The single shared air
temperature is the only dense border, always last. Geometry is built once.
"""
import numpy as np
from scipy import sparse as sp

from ecu_mesh import layout, board_cells, intersect, require


def laplacian(n, edges):
    if not edges:
        return sp.csc_matrix((n, n))
    i, j, g = (np.concatenate(col) for col in zip(*edges))
    off = sp.coo_matrix((-g, (i, j)), shape=(n, n)).tocsc()
    diag = np.bincount(i, g, minlength=n)+np.bincount(j, g, minlength=n)
    return off + off.T + sp.diags(diag, format='csc')


def branch(i, j, g):
    a, b, c = np.broadcast_arrays(i, j, g)
    return a.ravel().astype(np.intp, copy=False), b.ravel().astype(np.intp, copy=False), c.ravel()


def film_delta(n, conv, rad, targets, existing_diagonal=False):
    edges = []
    for g, target in ((conv, None), (rad, targets)):
        ids = np.flatnonzero(g)
        if ids.size:
            edges.append(branch(ids, n-1 if target is None else target[ids], g[ids]))
    delta = laplacian(n, edges)
    if existing_diagonal:
        # The PCB FVM already counted each outgoing film on its diagonal.
        delta -= sp.diags(np.pad(conv+rad, (0, n-len(conv))), format='csc')
    return delta


class Wall:
    def __init__(self, part, start, edges, cfg):
        self.part = p = part
        self.start = start
        self.shape = np.array([p.nx, p.ny])
        self.delta = (p.high-p.low)[:2]/self.shape
        self.grid = (p.low[:2], self.delta, self.shape)
        dx, dy = self.delta*.001
        t = p.thickness
        # Side parts are single equivalent wall patches. A tray additionally
        # keeps its side material and heat capacity in a distinct perimeter ring.
        face = min(p.volume/t, dx*dy*p.count) if p.role != 'side' else p.volume/t
        residual = max(0., p.volume/t-face)
        if residual <= 1.e-10*face:
            face = p.volume/t
            residual = 0.
        self.area = np.full(p.count, face/p.count)
        if residual:
            self.area = np.r_[self.area, residual]
        self.open = self.area.copy()
        self.inner = start+np.arange(len(self.area))
        self.outer = self.inner+len(self.area)
        self.cap = np.tile(self.area*t*p.cp*p.density/2, 2)
        require(np.isclose(self.cap.sum(), p.mass*p.cp, rtol=1.e-11, atol=1.e-12), '壳体热容不守恒')
        edges.append(branch(self.inner, self.outer, self.area*2*p.k/t))
        self.half_r = .25*t/p.k
        self.ext = self.area/(1/cfg['outside']+self.half_r)
        if p.role == 'bottom':
            self.ext += self.area/self.area.sum()*cfg['base_W_K']
        if p.role == 'side':
            self.rim = self.inner
            return
        sheet_k = p.k*t*.5 * face/(dx*dy*p.count)
        for plane in (self.inner, self.outer):
            grid = plane[:p.count].reshape(p.ny, p.nx)
            edges.append(branch(grid[:, :-1], grid[:, 1:], sheet_k*dy/dx))
            edges.append(branch(grid[:-1, :], grid[1:, :], sheet_k*dx/dy))
            rim = np.r_[grid[0, :], grid[:, -1], grid[-1, ::-1], grid[::-1, 0]]
            if residual:
                # One lumped ring per depth. Match each panel edge once.
                run = 2*(p.nx*dx+p.ny*dy)
                widths = np.tile(np.r_[np.full(p.nx, dx), np.full(p.ny, dy)], 2)
                reach = (residual/run + dx*dy/widths)*.5
                edges.append(branch(rim, plane[-1], sheet_k*widths/reach))
            if plane is self.inner:
                self.rim = plane[-1:] if residual else np.roll(rim, -p.rim_start)

    def project(self, xy):
        if self.part.axes is not None:
            xy = xy @ self.part.axes
        ij = np.floor((xy-self.grid[0])/self.delta).astype(np.intp)
        ij = np.clip(ij, 0, self.shape-1)
        return self.inner[ij[:, 0]+self.shape[0]*ij[:, 1]]


class Network:
    def __init__(self, net, d, start, dynamic):
        from adaptive.boundaries import contacts
        cfg = d['ecu']
        self.start = start
        self.parts = []
        edges = []
        pos = start
        for p in layout(d, net.problem.board):
            wall = Wall(p, pos, edges, cfg)
            self.parts.append(wall)
            pos += len(wall.cap)
        self.air = pos
        self.cap = np.r_[np.concatenate([w.cap for w in self.parts]), cfg['air_cm3']*.0012]
        self.ground = np.zeros(pos+1-start)
        plates = {w.part.role:w for w in self.parts if w.part.role != 'side'}
        self._seams(plates, edges, cfg['seam_W_K'])
        mixed = hasattr(net, 'mixed_backend')
        projection = None
        if mixed:
            ncell = len(net.mesh.xy)
        else:
            lo, hi, areas = board_cells(net)
            ncell = len(areas)
        self.radiation = None
        nl = d.get('nonlinear') or {}
        if nl.get('convectionInputMode') == 'conv_only' and (nl.get('radiation') or {}).get('enabled'):
            # View approximation: each surface sees its facing wall tile.
            xy = net.mesh.xy if mixed else .5*(lo+hi)
            top, bot = (plates[key].project(xy) for key in ('top', 'bottom'))
            layers = net.problem.board.layers
            self.radiation = np.empty(net.C.size, dtype=np.intp)
            for j, row in enumerate(self.radiation.reshape(-1, ncell)):
                row[:] = top if j < layers/2 else bot
        self.contacts = []
        mapped = 0
        total_area = {i:sum(p[3]*p[4] for p in b['pads']) for i, (_, b) in dynamic.items()}
        for owner, layer, x, y, w, h, film in contacts(d, net.problem.board):
            wall = plates['bottom' if layer else 'top']
            if mixed:
                if projection is None:
                    from ecu_mesh import MixedContacts
                    projection = MixedContacts(net.system.heat)
                cells, tiles, mm2 = projection.project((x, y, w, h), wall.grid, wall.part.axes)
            else:
                cells, tiles, mm2 = intersect(lo, hi, areas, (x, y, w, h), wall.grid, wall.part.axes)
            mapped += len(cells)
            require(mapped <= 2000000, '导热垫与壳网格累计映射超过上限，请调粗壳体网格')
            a = mm2*1.e-6
            ids = layer*ncell+cells
            target = wall.inner[tiles]
            np.subtract.at(wall.open, tiles, a)
            if owner is None:
                # Contact and last quarter of the wall thickness in series.
                term = branch(ids, target, a/(1/film+wall.half_r))
                edges.append(term)
                wall_term = term
            else:
                idx, block = dynamic[owner]
                r = float(block.get('r_sink_K_W', .2))
                require(np.isfinite(r) and r > 0., '动态散热块到壳体热阻必须为正数')
                term = branch(ids, idx, a*film)
                edges.append(term)
                # One total K/W for the block, including all of its pads.
                wall_term = branch(idx, target, a/(r*total_area[owner]*1.e-6 + wall.half_r))
                edges.append(wall_term)
            self.contacts.append((wall.part, w*h, owner, term, wall_term))
        for wall in self.parts:
            require(np.min(wall.open) >= -1.e-12, '等效壳体接触面积不足，请核对壁厚或接触范围')
            g = np.maximum(wall.open, 0.)/(1/cfg['inside']+wall.half_r)
            edges.append(branch(wall.inner, self.air, g))
            self.ground[wall.outer-start] = wall.ext
        self.links = laplacian(self.air+1, edges) + sp.diags(np.pad(self.ground, (start, 0)), format='csc')
        self.weights = np.concatenate([w.area for w in self.parts])
        self.weights /= self.weights.sum()
        self.inside = np.concatenate([w.inner for w in self.parts])

    def _seams(self, plates, edges, total):
        if not total:
            return
        # A seam is a specified total W/K, not a conductance per cell.
        a, b = plates['top'].rim, plates['bottom'].rim
        sides = [w for w in self.parts if w.part.role == 'side']
        if sides:
            size = sum(w.area[0] for w in sides)
            for s in sides:
                for rim in (a, b):
                    edges.append(branch(rim, s.inner[0], 2*total*s.area[0]/size/len(rim)))
        else:
            # Split the normalized perimeter wherever either rim changes tile.
            u = np.union1d(np.linspace(0., 1., len(a)+1), np.linspace(0., 1., len(b)+1))
            mid = .5*(u[1:]+u[:-1])
            edges.append(branch(a[(mid*len(a)).astype(int)], b[(mid*len(b)).astype(int)], total*np.diff(u)))

    def mean_inside(self, state):
        return float(state[self.inside] @ self.weights)

    @staticmethod
    def flow(state, term):
        i, j, g = term
        return float(g @ (state[i]-state[j]))

    def sink(self, state):
        # Board balance counts the board port only. The block may store
        # energy or transfer heat between different contact locations.
        return sum(self.flow(state, term) for _, _, _, term, _ in self.contacts)

    def report(self, state, ambient, balance=None):
        parts = []
        for wall in self.parts:
            p = wall.part
            t = state[wall.start:wall.start+len(wall.cap)]
            parts.append(dict(id=p.id, name=p.name, role=p.role, mass_g=p.mass*1000.,
                              capacity_J_K=p.mass*p.cp, peak_C=ambient+float(t.max()),
                              mean_C=ambient+float(t @ wall.cap/wall.cap.sum()),
                              ambient_W=float(state[wall.outer] @ wall.ext)))
        contacts = [dict(part_id=p.id, side=p.role, area_mm2=area, block_index=owner,
                         heat_W=self.flow(state, term), wall_heat_W=self.flow(state, wall_term))
                    for p, area, owner, term, wall_term in self.contacts]
        return dict(model='等效分区薄壁 · 双层热网格', nodes=len(self.cap),
                    air_C=ambient+float(state[self.air]), parts=parts, contacts=contacts,
                    balance_W=balance)

    def assemble(self, net, base):
        if hasattr(net, 'mesh'):
            air, rad = net.boundary.air.ravel(), net.boundary.radiation.ravel()
            net.boundary.ecu = self
        else:
            air = (net.g_top + net.g_bottom + net.g_side).ravel()
            rad = getattr(net, 'g_rad_shell', np.zeros_like(net.g_top)).ravel()
        # Remove the old (sampled, ambient-referenced) pad diagonal and
        # replace it with the exact conservative board-to-tile couplings.
        pad = np.pad(net.g_heatsink.ravel(), (0, len(self.cap)+self.start-net.C.size))
        matrix = sp.block_diag((base, sp.csc_matrix((len(self.cap), len(self.cap)))), format='csc')
        matrix += self.links-sp.diags(pad, format='csc')
        matrix += film_delta(matrix.shape[0], air, rad, self.radiation, True)
        return matrix.tocsc()
