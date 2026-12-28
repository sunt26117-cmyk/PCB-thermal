"""Thermal mesh selection and adapters for the shared electrothermal engine."""
import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import cg
from pcbthermal import blocks, fvm, geometry, memory, laminate, copper
from .assembly import Network
from .boundaries import Boundary, contacts
from .projection import copper_area, rectangle_area, _squares
from .quadtree import build, residual_tier_check


class CGNotConverged(ValueError):
    """CG exhausted its iteration budget or failed true-residual validation."""


class JacobiCG:
    """SuperLU-compatible solve interface for memory-limited SPD systems."""

    def __init__(self, matrix, preconditioner=None, on_iteration=None, maxiter=5000):
        self.matrix = matrix.tocsr()
        self.maxiter = maxiter
        diag = self.matrix.diagonal()
        if not np.all(np.isfinite(diag) & (diag > 0)):
            raise ValueError('CG 需要正对角元')
        self.preconditioner = sp.diags(1./diag) if preconditioner is None else preconditioner
        self.iterations = 0
        self.residual = 0.
        self.on_iteration = on_iteration

    def _count(self, xk):
        self.iterations += 1
        if self.on_iteration is not None:
            self.on_iteration(self.iterations, xk)

    def solve(self, rhs, initial=None):
        if rhs.ndim == 2:
            return np.column_stack([self.solve(b, None if initial is None else initial[:, i])
                                    for i, b in enumerate(rhs.T)])
        x, status = cg(self.matrix, rhs, x0=initial, M=self.preconditioner, atol=1e-14, rtol=1e-11,
                       maxiter=self.maxiter, callback=self._count)
        residual = float(np.linalg.norm(rhs-self.matrix @ x))
        self.residual = max(self.residual, residual)
        if status or not np.isfinite(residual) or residual > 1e-10*(1+np.linalg.norm(rhs)):
            raise CGNotConverged(f'热矩阵 CG 未收敛 ({status})')
        return x


def raster_fine_cells(problem, cell_mm, level, max_extra_level=2, *, coarse=True):
    """Return (adaptive base cell, full-fine reference cell) in mm.

    The reference stays at the native raster pixel (or the requested fine cell
    when that is finer).  The adaptive base may be coarser by up to the number
    of local-dive levels, so R1-R4 can refine only the cells that need it.
    """
    base = max(.1, float(cell_mm) / (1 << int(level)))
    source = copper.resolve(None, problem)
    if source is None:
        return base, base
    reference = min(base, max(.1, source.pix * 1000.0))
    extra = max(0, int(max_extra_level))
    adaptive = min(base, max(.1, source.pix * 1000.0 * (1 << extra))) if coarse and extra > 0 else reference
    return adaptive, reference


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


def exact_regular_dof(problem, fine_cell_mm):
    """Analytically compute regular fine-grid DOFs (zero sparse matrix assembly)."""
    board = problem.board
    nx = max(int(round(board.width * 1000.0 / fine_cell_mm)), 2)
    ny = max(int(round(board.height * 1000.0 / fine_cell_mm)), 2)
    dx, dy = board.width / nx, board.height / ny
    active = board.cover(nx, ny, dx, dy) > 0
    active_cells = int(active.sum())
    if laminate.uses_rule(problem):
        fill = geometry.zone_fill(problem.zones, board.layers, nx, ny, dx, dy, samples=4)
        src = copper.resolve(None, problem)
        copper.override_fill(fill, src, ny, nx, board.width, board.height)
        for layer, cell_fill in copper.drawn_layer_cuts(problem, nx, ny).items():
            fill[layer] = cell_fill
        if board.h_side:
            if board.mesh_rings:
                edge = geometry.rings_edge_lengths(board.mesh_rings, nx, ny, dx, dy, active)
            else:
                edge = laminate.edge_lengths(board, nx, ny, dx, dy, active)
        else:
            edge = None
        plans = laminate.plan_gaps(board, fill, dx, active, edge=edge)
        one = board.layers == 1
        nl = board.layers + (1 if one else 0) + sum(p.n - 1 for p in plans)
        flagged_total = sum((p.n - 1) * int(p.flagged.sum()) for p in plans)
        active_dof = (board.layers + (1 if one else 0)) * active_cells + flagged_total
        solved_dof = (board.layers + (1 if one else 0)) * (nx * ny) + flagged_total
        dense_dof = nl * nx * ny
    else:
        lam = laminate.nodes(board)
        block_faces = blocks.block_faces(problem)
        n_blk = len(block_faces)
        nl = board.layers + (lam.count if lam is not None else 0) + n_blk
        dense_dof = solved_dof = nl * nx * ny
        block_active = 0
        if n_blk:
            board_cover = board.cover(nx, ny, dx, dy)
            outline = board.outline if board.has_outline() else None
            by_face = {}
            for sink in problem.heatsinks:
                if not sink.is_block():
                    continue
                face = 0 if (sink.layer == 0 or board.layers == 1) else 1
                if face not in by_face:
                    by_face[face] = np.zeros(active.shape, dtype=bool)
                by_face[face] |= (blocks.block_cover(
                    sink.polygon, outline, nx, ny, dx, dy, board_cover=board_cover) > 0.0)
            block_active = int(sum(np.count_nonzero(cov & active) for cov in by_face.values()))
        active_dof = (board.layers + (lam.count if lam is not None else 0)) * active_cells + block_active
    return dict(
        active_dof=int(active_dof),
        solved_dof=int(solved_dof),
        dense_dof=int(dense_dof),
        layers=int(nl),
        nx=int(nx),
        ny=int(ny),
        active_cells=int(active_cells),
    )


def prepare(problem, d, circuit, info, artwork):
    """Return an engine context or a reason for a budget-checked fine solve."""
    cfg = d['adaptive_mesh']
    level = cfg.get('max_level', 2)
    if not isinstance(level, int) or not 0 <= level <= 8:
        raise ValueError('max_level 应为 0 到 8 的整数')
    max_extra = int(cfg.get('max_extra_level', 2))
    if not 0 <= max_extra <= 2:
        raise ValueError('max_extra_level 应为 0 到 2 的整数')
    fine, reference_fine = raster_fine_cells(
        problem, d['cell'], level, max_extra, coarse=bool(cfg.get('coarse_raster', True))
    )
    meta = dict(mode='full_fine', fine_cell_mm=reference_fine,
                base_fine_cell_mm=fine, max_level=level, max_extra_level=max_extra)
    nl = d['nonlinear']
    enclosed = (d.get('environment') or {}).get('mode', 'bare') != 'bare'
    board = problem.board
    budget_checks = []
    limit = memory.desktop_budget_bytes(safety=0.80)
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
    # Guard 1: pre-mesh / copper preprocessing memory check.
    ok_mesh, info_mesh = memory.check_desktop_budget('pre_mesh', overhead + memory.baseline_bytes())
    budget_checks.append(info_mesh)
    max_leaves = int((limit-overhead-memory.baseline_bytes()) / (per_node*layers+1024))
    if not ok_mesh or max_leaves <= 0:
        raise ValueError('电热网络超出可用内存')
    radius = float(cfg.get('refine_radius_mm', fine))
    if not np.isfinite(radius) or radius < 0:
        raise ValueError('加密半径必须为非负有限数')
    pads = list(contacts(d, board))
    boxes = [(np.array([x-w/2, y-h/2])*1e-3, np.array([x+w/2, y+h/2])*1e-3)
             for _, _, x, y, w, h, _ in pads]
    if 'region_mm' in cfg:
        import shapely
        region = cfg['region_mm']
        if level < 1 or not isinstance(region, (list, tuple)) or len(region) != 4 or not all(
                type(v) in (int, float) and np.isfinite(v) for v in region):
            raise ValueError('电热加密矩形需要有效的中心、宽高和至少一级加密')
        x, y, w, h = region
        lo = np.array([x-w/2, y-h/2])*1e-3
        hi = np.array([x+w/2, y+h/2])*1e-3
        if w <= 0 or h <= 0 or np.any(lo < 0) or np.any(hi > [board.width+1e-12, board.height+1e-12]):
            raise ValueError('电热加密矩形宽高须为正且不能超出板面范围')
        rings = board.rings()
        if rings and geometry.board_region(rings).intersection(shapely.box(*lo, *hi)).area <= 0:
            raise ValueError('电热加密矩形未覆盖有效板材')
        # Mesh seeds only. Never add the user's selection to boundary contacts.
        boxes.append((lo, hi))
        meta['region_mm'] = list(region)
    seeds = _hotspots(circuit, board.ambient, fine)
    meta.update(hotspot_seeds=len(seeds), refine_radius_mm=radius)
    shared_topology = getattr(getattr(circuit, 'topology', None), 'raster_topology', None)
    mesh = build(problem, fine*(1 << level), level, cfg.get('halo', 2), seeds,
                 max_leaves=max_leaves, refine_radius=radius*1e-3, contact_boxes=boxes,
                 artwork=artwork, raster_topology=shared_topology,
                 max_extra_level=max_extra, allow_coarse_raster=bool(copper.resolve(None, problem)))
    residual_message = residual_tier_check(mesh, getattr(circuit, 'net_tier', 'power'))
    if residual_message:
        info.setdefault('notes', []).append(residual_message)
    cells = len(mesh.size)
    n = cells * layers
    ref_dof = exact_regular_dof(problem, reference_fine)
    ref_cells = ref_dof['active_cells']
    ref_nodes = ref_dof['active_dof']
    coverage = float(mesh.area[mesh.size < mesh.root_size].sum()/mesh.area.sum())
    ratio = n / ref_nodes if ref_nodes > 0 else 1.0
    factor = 1.3 if d['runMode'] == 'pulse' else 1.
    via_cells = memory.via_cells(problem, float(mesh.pitch.min()*1000))
    direct = memory.estimate_bytes('fvm', n, cells, factor=factor,
                                   via_footprint_cells=via_cells) + overhead + n*per_node
    direct += 24*n*(3*enclosed + len({owner for owner, *_ in pads if owner is not None}))
    # The regular Network stores dense node layers; only the unused laminate
    # rows are dropped at factorisation time.  Budget the dense arrays that are
    # built first, exactly as the non-adaptive engine does after Network.__init__.
    baseline = memory.estimate_bytes('fvm', ref_dof['dense_dof'], max(1, ref_cells),
                                     factor=factor, via_footprint_cells=memory.via_cells(problem, reference_fine))
    baseline += overhead + ref_dof['dense_dof']*(24*len(d['sources'])+36)
    meta.update(refined_coverage=coverage, dof_ratio=ratio, candidate_nodes=n,
                reference_nodes=ref_nodes, reference_solved_nodes=ref_dof['solved_dof'],
                reference_dense_nodes=ref_dof['dense_dof'],
                estimated_direct_bytes=int(direct),
                estimated_full_bytes=int(baseline))
    # Guard 2: pre-full-fine fallback memory check + calibrated 0.85 / 0.70 threshold.
    ok_full, info_full = memory.check_desktop_budget('pre_full_fine', baseline)
    budget_checks.append(info_full)
    if (ok_full and ref_dof['nx']*ref_dof['ny']*board.layers < 650000 and
            (ratio >= .85 or (coverage >= .70 and ratio >= .70 and direct >= baseline))):
        meta.update(reason='dense_refinement', budget_checks=budget_checks)
        return None, meta
    solver = cfg.get('solver', 'auto')
    if solver not in ('auto', 'cg', 'direct'):
        raise ValueError('未知自适应线性求解器')
    # Guard 3: pre-direct-factorization memory check; auto-fallback to CG on pressure.
    ok_dir, info_dir = memory.check_desktop_budget('pre_direct_factor', direct)
    budget_checks.append(info_dir)
    cg_est = memory.baseline_bytes()+overhead+n*per_node+1024*cells
    iterative = solver == 'cg' or not ok_dir
    budget_fallback = 'cg' if (not ok_dir and solver != 'cg' and cg_est < limit) else None
    estimate = cg_est if iterative else direct
    if estimate >= limit:
        raise ValueError('四叉树矩阵超出内存预算')
    meta.update(mode='quadtree', solver='cg' if iterative else 'direct',
                minimum_pitch_mm=(mesh.pitch*1000).tolist(), reason=None,
                budget_fallback=budget_fallback, budget_checks=budget_checks)
    net = CoupledNetwork(problem, mesh, iterative, (info['ny'], info['nx']))
    net.attach_boundary(d, pads)
    unit, probes = _ports(net, d, info)
    meta.update(candidate_nodes=net.C.size, dof_ratio=net.C.size/meta["reference_nodes"])
    info.update(nodes=net.C.size, estimated_bytes=int(estimate), adaptive_mesh=meta)
    return dict(prob=problem, net=net, info=info, notes=info['notes'], w=info['w'], h=info['h'],
                nx=net.nx, ny=net.ny, Q_unit_board=unit, W_board=probes,
                estimate=int(estimate), base_state=None, **artwork), meta
