"""Thermal mesh selection and adapters for the shared electrothermal engine."""
import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import cg
from pcbthermal import fvm, memory, laminate, copper
from .assembly import Network
from .boundaries import Boundary, contacts
from .projection import copper_area, rectangle_area, _squares
from .quadtree import build


class JacobiCG:
    """SuperLU-compatible solve interface for memory-limited SPD systems."""

    def __init__(self, matrix, preconditioner=None):
        self.matrix = matrix.tocsr()
        diag = self.matrix.diagonal()
        if not np.all(np.isfinite(diag) & (diag > 0)):
            raise ValueError('CG 需要正对角元')
        self.preconditioner = sp.diags(1./diag) if preconditioner is None else preconditioner
        self.iterations = 0
        self.residual = 0.

    def _count(self, _):
        self.iterations += 1

    def solve(self, rhs, initial=None):
        if rhs.ndim == 2:
            return np.column_stack([self.solve(b, None if initial is None else initial[:, i])
                                    for i, b in enumerate(rhs.T)])
        x, status = cg(self.matrix, rhs, x0=initial, M=self.preconditioner, atol=1e-14, rtol=1e-11,
                       maxiter=5000, callback=self._count)
        residual = float(np.linalg.norm(rhs-self.matrix @ x))
        self.residual = max(self.residual, residual)
        if status or not np.isfinite(residual) or residual > 1e-10*(1+np.linalg.norm(rhs)):
            raise ValueError(f'热矩阵 CG 未收敛 ({status})')
        return x


class CoupledNetwork(Network):
    """Leaf DOFs remain distinct from the regular display dimensions."""

    def __init__(self, problem, mesh, iterative, display_shape):
        self.metal_area = copper_area(problem, mesh)
        super().__init__(problem, mesh=mesh, metal_area=self.metal_area)
        self.problem = problem
        self.iterative = iterative
        self.factor = JacobiCG if iterative else fvm.lu_factor
        self.nl = len(self.C)
        self.ny, self.nx = display_shape
        board = problem.board
        self.dx, self.dy = board.width/self.nx, board.height/self.ny
        self.board_size = board.layers * len(mesh.size)
        self.g_amb = self.g
        if not np.all(np.isfinite(self.C) & (self.C > 0)):
            raise ValueError('四叉树热容无效')
        self.display = None

    def correction_rhs(self, state, hanging=None):
        if self.correction is None:
            return np.zeros(self.C.size)
        # Touch hanging faces only, without a full horizontal and vertical flux buffer.
        t = state[:self.C.size].reshape(self.C.shape)
        jump = (self.correction @ t.T).T
        edges = self.hanging + np.arange(self.nl)[:, None]*self.links.foil.shape[1]
        flux = (jump*(self.G[edges] if hanging is None else hanging)).ravel()
        return (np.bincount(self.end[edges].ravel(), flux, minlength=self.C.size)
                - np.bincount(self.start[edges].ravel(), flux, minlength=self.C.size))

    def location(self, idx, barrels=()):
        layer, leaf = divmod(int(idx), len(self.mesh.size))
        lo = self.mesh.origin[leaf]*self.mesh.pitch
        hi = lo + self.mesh.size[leaf]*self.mesh.pitch
        x, y = (lo+hi)*500
        vias = [k for k, v, _ in barrels if lo[0] <= v.x < hi[0] and lo[1] <= v.y < hi[1]]
        return dict(kind='board', layer=layer+1, x_mm=float(x), y_mm=float(y),
                    via_indices_in_cell=vias)

    def attach_boundary(self, data, pads):
        self.boundary = Boundary(self, data, pads)
        self.g_heatsink = self.boundary.sink
        self.g_amb = self.boundary.ground
        self.K += sp.diags((self.g_amb-self.g).ravel(), format='csr')
        self.g = self.g_amb


def _ports(net, d, info):
    mesh = net.mesh
    info['ports'] = []
    unit = np.zeros((net.C.size, len(d['sources'])))
    probes = sp.lil_matrix((len(d['probes']), net.C.size))
    for role, rows in [('source', d['sources']), ('probe', d['probes'])]:
        for j, (name, layer, x, y, w, h, *power) in enumerate(rows):
            k = int(layer)-1
            area = rectangle_area(mesh, x, y, w, h)
            if area.sum() < .99*w*h*1e-6:
                raise ValueError(name+' 区域超出有效板框')
            weighted = area * net.metal_area[k]/mesh.area
            fill = float(weighted.sum()/area.sum())
            copper_only = bool(d.get('copperOnly') and role == 'source' and fill > .01)
            if copper_only:
                area = weighted
            idx = np.flatnonzero(area)
            ids = k*len(mesh.size)+idx
            if role == 'source':
                unit[ids, j] = area[idx]/area.sum()
            else:
                probes[j, ids] = area[idx]/area.sum()
            info['ports'].append(dict(role=role, name=name, layer=int(layer), area_mm2=w*h,
                power_W=power[0] if power else None, cells=int(idx.size), fill=fill, raw=fill,
                copperOnly=copper_only, warnings=[], via_count=sum(
                    abs(v.x*1000-x) <= w/2 and abs(v.y*1000-y) <= h/2 for v in net.problem.vias)))
    return unit, probes.tocsr()


def _hotspots(circuit, ambient, fine):
    """Unit current preserves relative Joule density across the entire network."""
    heat = circuit.solve(1., ambient)['heat'][:circuit.foil_count]
    density = heat / circuit.side**2
    # Ignore uniform tracks. Combine coincident seeds from different layers.
    threshold = max(4*heat.sum()/np.sum(circuit.side**2), .5*density.max())
    hot = density >= threshold
    if not hot.any():
        return ()
    _, low, high = _squares(circuit)
    centers = .5*(low[hot]+high[hot])
    _, keep = np.unique(np.floor(centers/fine), axis=0, return_index=True)
    return centers[keep]*1e-3


def prepare(problem, d, circuit, info, artwork):
    """Return an engine context or a reason for a budget-checked fine solve."""
    cfg = d['adaptive_mesh']
    level = cfg.get('max_level', 2)
    if not isinstance(level, int) or not 0 <= level <= 8:
        raise ValueError('max_level 应为 0 到 8 的整数')
    fine = max(.1, d['cell'] / (1 << level))
    source = copper.resolve(None, problem)
    if source is not None:
        # Match the native mask pitch down to the regular solver's 0.1 mm floor.
        fine = min(fine, max(.1, source.pix*1000))
    meta = dict(mode='full_fine', fine_cell_mm=fine, max_level=level)
    nl = d['nonlinear']
    enclosed = (d.get('environment') or {}).get('mode', 'bare') != 'bare'
    board = problem.board
    available = memory.available_bytes(include_commit=True)
    limit = min(memory.limit_bytes(), (available or 8e9)*.8)
    if np.dtype(np.intp).itemsize == 4:
        limit = min(limit, 1_600_000_000)
    overhead = memory.copper_run_bytes(problem) + circuit.size*2400 + circuit.mask.size*24
    if d.get('fields') is not False and not d.get('checkOnly'):
        overhead += info['nx']*info['ny']*board.layers*48
    per_node = 1152 + 24*len(d['sources'])
    if (nl.get('copperK') or {}).get('enabled'):
        per_node += 512  # copper link work arrays and sparse Laplacian
    layers = board.layers + sum(laminate.n_for_gap(dz, *laminate.parameters())-1
                                for dz in board.gap_thicknesses())
    if board.layers == 1:
        layers += laminate.n_for_gap(board.total_thickness()-board.copper_thickness[0],
                                     *laminate.parameters())
    max_leaves = int((limit-overhead-memory.baseline_bytes()) / (per_node*layers+1024))
    if max_leaves <= 0:
        raise ValueError('电热网络超出可用内存')
    radius = float(cfg.get('refine_radius_mm', fine))
    if not np.isfinite(radius) or radius < 0:
        raise ValueError('加密半径必须为非负有限数')
    pads = list(contacts(d, board))
    boxes = [(np.array([x-w/2, y-h/2])*1e-3, np.array([x+w/2, y+h/2])*1e-3)
             for _, _, x, y, w, h, _ in pads]
    seeds = _hotspots(circuit, board.ambient, fine)
    meta.update(hotspot_seeds=len(seeds), refine_radius_mm=radius)
    mesh = build(problem, fine*(1 << level), level, cfg.get('halo', 2), seeds,
                 max_leaves=max_leaves, refine_radius=radius*1e-3, contact_boxes=boxes)
    cells = len(mesh.size)
    n = cells * layers
    ref_cells = max(2, round(info['w']/fine))*max(2, round(info['h']/fine))
    coverage = float(mesh.area[mesh.size < mesh.root_size].sum()/mesh.area.sum())
    ratio = cells / ref_cells
    factor = 1.3 if d['runMode'] == 'pulse' else 1.
    via_cells = memory.via_cells(problem, float(mesh.pitch.min()*1000))
    direct = memory.estimate_bytes('fvm', n, cells, factor=factor,
                                   via_footprint_cells=via_cells) + overhead + n*per_node
    direct += 24*n*(3*enclosed + len({owner for owner, *_ in pads if owner is not None}))
    baseline = memory.estimate_bytes('fvm', ref_cells*layers, ref_cells,
                                     factor=factor, via_footprint_cells=memory.via_cells(problem, fine))
    baseline += overhead + ref_cells*layers*(24*len(d['sources'])+36)
    meta.update(refined_coverage=coverage, dof_ratio=ratio, candidate_nodes=n,
                reference_nodes=ref_cells*layers, estimated_direct_bytes=int(direct),
                estimated_full_bytes=int(baseline))
    if (baseline < limit and ref_cells*board.layers < 650000 and
            (ratio >= .9 or (coverage >= .8 and ratio >= .7 and direct >= baseline))):
        meta['reason'] = 'dense_refinement'
        return None, meta
    solver = cfg.get('solver', 'auto')
    if solver not in ('auto', 'cg', 'direct'):
        raise ValueError('未知自适应线性求解器')
    iterative = solver == 'cg' or direct >= limit
    estimate = (memory.baseline_bytes()+overhead+n*per_node+1024*cells if iterative else direct)
    if estimate >= limit:
        raise ValueError('四叉树矩阵超出内存预算')
    meta.update(mode='quadtree', solver='cg' if iterative else 'direct',
                minimum_pitch_mm=(mesh.pitch*1000).tolist(), reason=None)
    net = CoupledNetwork(problem, mesh, iterative, (info['ny'], info['nx']))
    net.attach_boundary(d, pads)
    unit, probes = _ports(net, d, info)
    meta.update(candidate_nodes=net.C.size, dof_ratio=net.C.size/meta["reference_nodes"])
    info.update(nodes=net.C.size, estimated_bytes=int(estimate), adaptive_mesh=meta)
    return dict(prob=problem, net=net, info=info, notes=info['notes'], w=info['w'], h=info['h'],
                nx=net.nx, ny=net.ny, Q_unit_board=unit, W_board=probes,
                estimate=int(estimate), base_state=None, **artwork), meta
