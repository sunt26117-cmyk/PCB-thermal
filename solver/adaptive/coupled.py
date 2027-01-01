"""Thermal mesh selection and adapters for the shared electrothermal engine."""
from time import perf_counter
import numpy as np
import progress
import scipy.sparse as sp
from scipy.sparse.linalg import cg
from pcbthermal import blocks, fvm, geometry, memory, laminate, copper
from .assembly import Network
from source_pads import apply_pads, path_nodes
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
            raise CGNotConverged(f'CG 未收敛（状态 {status}，真残差 {residual:.3g}）')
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
        self._fixed_faces = None
        self._mapped_faces = None
        self.aggregate_steady = False

    def finalize_fixed_pulse(self):
        """Retain just the hanging-face data for a single, already mapped pulse.

        Called after board assembly, port mapping and barrel projection.
        This private net is never remapped or used for a k(T) update.
        K and the correction operator are identical for native and CPU fallback.
        """
        # This marker also opts into the native bordered-pulse memory checks.
        self._retain_mapped_faces()
        self._fixed_faces = self._mapped_faces

    def finalize_fixed_steady(self):
        """Keep K and the projected loads for all current trials on this board."""
        self._retain_mapped_faces()
        if self._mapped_faces is None:
            return False
        # On a bare, fixed-film board, g_amb already contains both films.
        # Shell and ECU extensions still route them to separate nodes.
        if not self.boundary.enclosed:
            self.boundary.air = self.boundary.radiation = None
        # The board-only PCG path consumes the original CSR on every trial.
        # All other callers still use the CSC produced by thermal_ports.extend.
        if self.aggregate_steady:
            self.K = self.K.tocsr()
            self.K.sort_indices()
        else:
            self.K = self.K.tocsc()
        # Only the new private thermal copy is retired. The original DC
        # topology remains owned by the circuit through all Picard trials.
        if hasattr(self.mesh, 'patch_status'):
            self.mesh.patch_status['topology_signature'] = self.mesh.raster_topology.signature
            self.mesh.raster_topology = None
            self.mesh.contact_parent = None
        return True

    def _retain_mapped_faces(self):
        if self._mapped_faces is not None or self.boundary.law is not None or self.boundary.variable:
            return
        # Lateral edges are layer-major and precede vertical and via links.
        # Take along the face axis to avoid a full (layers, hanging) index map.
        shape = self.links.foil.shape
        count = self.links.foil.size

        def retain(values):
            return np.take(values[:count].reshape(shape), self.hanging, axis=1)

        try:
            self._mapped_faces = (retain(self.start).ravel(), retain(self.end).ravel(), retain(self.G))
        except MemoryError:
            return  # The original tables are still usable.
        # CoupledNetwork uses unit columns from _ports and the independent
        # barrel projection. The assembly tables are no longer needed.
        self.start = self.end = self.G = None
        self.metal_area = self.Q = self.fixed = self.rhs = None
        self.links = None
        # Private, already mapped mesh. Never clear shared raster topology.
        for key in ('_copper_area_cache', '_copper_width_cache', '_island_cache'):
            if getattr(self.mesh, key, None) is not None:
                setattr(self.mesh, key, None)

    def correction_rhs(self, state, hanging=None):
        if self.correction is None:
            return np.zeros(self.C.size)
        # Touch hanging faces only, without a full horizontal and vertical flux buffer.
        t = state[:self.C.size].reshape(self.C.shape)
        jump = (self.correction @ t.T).T
        if self._mapped_faces is not None:
            source, target, conductance = self._mapped_faces
            flux = (jump*conductance).ravel()
            return (np.bincount(target, flux, minlength=self.C.size)
                    - np.bincount(source, flux, minlength=self.C.size))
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
        # The assembled links already passed the per-component anchor test.
        # Only a finite nonnegative diagonal addition preserves that proof.
        # A reduced contact or an external thermal port still needs a rescan.
        self.anchors_preserved = bool(self.aggregate_steady and np.isfinite(self.g_amb).all()
                                      and np.all(self.g_amb >= self.g))
        if self.aggregate_steady and not self.anchors_preserved:
            # When a film weakens, positive vertical links through a connected
            # stack and a positive ground per column give a cheaper proof.
            layers = self.C.shape[0]
            pairs = self.links.layer_pairs
            graph = sp.csr_matrix((np.ones(len(pairs)), pairs.T), shape=(layers, layers))
            self.anchors_preserved = bool(
                np.isfinite(self.g_amb).all() and np.all(self.g_amb >= 0)
                and np.all(self.g_amb.sum(axis=0) > 0) and np.all(self.links.vertical > 0)
                and sp.csgraph.connected_components(graph, directed=False, return_labels=False) == 1)
        if self.aggregate_steady:
            # The private pre-mapping Laplacian owns a positive diagonal.
            # Updating existing slots saves a full CSR copy on large boards.
            diagonal = self.K.diagonal()
            if not np.all(diagonal > 0) or not np.isfinite(diagonal).all():
                raise ValueError('聚合稳态热矩阵缺少正对角元')
            diagonal += (self.g_amb-self.g).ravel()
            self.K.setdiag(diagonal)
        else:
            self.K += sp.diags((self.g_amb-self.g).ravel(), format='csr')
        self.g = self.g_amb


def _ports(net, d, info):
    mesh = net.mesh
    imported = copper.resolve(None, net.problem) if d.get('copperOnly') and d['sources'] else None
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
            # Imported rectangular copper contacts are integrated in apply_pads.
            # Leave the footprint as the fallback if the actual contact is empty.
            if copper_only and not (imported is not None and k in imported.layers):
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
    apply_pads(net, d['sources'], d, unit, info)
    return unit, probes.tocsr()


def _hotspots(circuit, ambient, fine, power=None, patch_hot=None):
    """Unit current preserves relative Joule density across the entire network."""
    if hasattr(circuit, 'members'):
        groups = [_hotspots(c, ambient, fine, power) for c in circuit.members]
        active = [g for g in groups if len(g)]
        return np.unique(np.vstack(active), axis=0) if active else ()
    heat = circuit.solve(1., ambient)['heat'][:circuit.foil_count]
    density = heat / circuit.side**2
    if power is not None:
        power.append((circuit, density))
    # Ignore uniform tracks. Combine coincident seeds from different layers.
    threshold = max(4*heat.sum()/np.sum(circuit.side**2), .5*density.max())
    hot = density >= threshold
    if not hot.any():
        return ()
    layers, low, high = _squares(circuit)
    centers = .5*(low[hot]+high[hot])
    if patch_hot is not None and density.max() > 0.:
        # Group adjoining bottlenecks on each actual foil layer. These
        # rectangles are mesh seeds only and never enter the source vector.
        ids = np.flatnonzero(hot)
        bins = np.column_stack((layers[ids], np.floor(centers/(4*fine)))).astype(np.int64)
        groups, inverse = np.unique(bins, axis=0, return_inverse=True)
        lo = np.full((len(groups), 2), np.inf)
        hi = np.zeros_like(lo)
        np.minimum.at(lo, inverse.ravel(), low[ids])
        np.maximum.at(hi, inverse.ravel(), high[ids])
        for (k, _, _), xy, wh in zip(groups, (lo+hi)/2, np.maximum(hi-lo, fine)):
            patch_hot.append(('Joule', int(k)+1, *xy, *wh, 1.))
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


def _via_targets(cfg, vias, max_extra, meta):
    ids = cfg.get('via_refine_indices', [])
    if (not isinstance(ids, list) or len(ids) > 4
            or any(type(i) is not int or not 0 <= i < len(vias) for i in ids)
            or len(set(ids)) != len(ids)):
        raise ValueError('过孔局部加密需指定最多 4 个不重复的有效过孔编号（从 0 开始）')
    if not ids:
        return ()
    if not max_extra:
        raise ValueError('过孔局部加密需要至少一级额外加密')
    radius = cfg.get('via_refine_radius_mm', 1.)
    if type(radius) not in (int, float) or not 0 < radius <= 5:
        raise ValueError('过孔局部加密半径须大于 0 且不超过 5 mm')
    meta.update(via_refine_indices=list(ids), via_refine_radius_mm=radius,
                via_refine_level=None, via_refine_pitch_mm=None)
    return tuple((vias[i].x, vias[i].y, radius * 1e-3) for i in ids)


def aggregate_eligible(problem, d):
    """A fixed, bare, board-only steady load with a shared 64-bit CSR."""
    el = d.get('electrical') or {}
    cfg = d.get('adaptive_mesh') or el.get('adaptive_mesh') or {}
    nl = d.get('nonlinear') or {}
    supported = (cfg.get('aggregate_steady') is True and cfg.get('solver') == 'cg'
            and np.dtype(np.intp).itemsize == 8 and d.get('mode') == 'load'
            and d.get('runMode') == 'steady' and d.get('fields') is False
            and el.get('thermal_mode') == 'smart' and el.get('action') in ('coupled', 'ampacity')
            and (d.get('environment') or {}).get('mode', 'bare') == 'bare'
            and not any(d.get(k) for k in ('packages', 'packagePaths', 'heatsinkBlocks', 'pads', 'ecu'))
            and not el.get('save_stage_data') and not cfg.get('source_patch_detail')
            and not nl.get('autoNaturalConv') and not (nl.get('radiation') or {}).get('enabled')
            and not (nl.get('copperK') or {}).get('enabled')
            and not problem.board.mesh_rings and problem.board.h_top + problem.board.h_bottom > 0)
    if not supported:
        return False
    from .aggregation import aligned_rectangle
    level, extra = cfg.get('max_level', 2), cfg.get('max_extra_level', 2)
    if not isinstance(level, int) or not 0 <= level <= 8 or extra not in (0, 1, 2):
        return False
    fine, _ = raster_fine_cells(problem, d['cell'], level, extra, coarse=cfg.get('coarse_raster', True))
    extent = np.array([problem.board.width, problem.board.height])
    base = np.maximum(1, np.ceil(extent/(fine*.001) - 1e-10).astype(np.int64))
    return bool(aligned_rectangle(tuple(base[::-1]), extent/base, 1 << level))


def mesh_costs(problem, d, circuit, info):
    """Use the same pre-assembly accounting for V24 and the live solver."""
    board = problem.board
    nl = d['nonlinear']
    overhead = memory.copper_run_bytes(problem)
    if circuit is not None:
        overhead += circuit.budget_bytes
    elif problem.imported:
        # No DC topology is resident. Reserve space for the masks, labels,
        # blocked faces and working arrays of the thermal raster topology.
        overhead += 24*sum(int(np.prod(layer['mask']['shape']))
                           for layer in problem.imported.layers if copper.has_mask(layer))
    path_count = path_nodes(d)
    if d.get('ecu'):
        from ecu_mesh import layout, estimated_nodes
        count = estimated_nodes(layout(d, board))
        path_count += count
        overhead += count*1536
    if d.get('fields') is not False and not d.get('checkOnly'):
        overhead += info['nx']*info['ny']*board.layers*48
    per_node = 1152 + 24*len(d['sources'])
    if aggregate_eligible(problem, d):
        # Stage estimate for one CSR and one unit array. This path avoids
        # the CSC/CG copies, level-zero AMG copy and boxed heat capacities.
        # Per node, allow 3 x 128 B for the graph, diagonal update and
        # sparse assembly, 256 B for links, 256 B for thermal vectors.
        # Mesh, copper and circuit reservations are unchanged. Check actual
        # process RSS again before constructing and using the coarse solver.
        per_node = 3*128 + 256 + 256 + 8*len(d['sources'])
    if (nl.get('copperK') or {}).get('enabled'):
        per_node += 512  # copper link work arrays and sparse Laplacian
    layers = board.layers + sum(laminate.n_for_gap(dz, *laminate.parameters())-1
                                for dz in board.gap_thicknesses())
    if board.layers == 1:
        layers += laminate.n_for_gap(board.total_thickness()-board.copper_thickness[0],
                                     *laminate.parameters())
    return layers, per_node, path_count, overhead


def _choose_fast(d, net, meta, matrix, border, cg_ok):
    from .auto_solver import choose
    plan = choose(d, net, matrix, border, cg_ok=cg_ok, direct_ok=not net.iterative)
    meta['auto_plan'] = plan
    if not plan['routes']:
        return False
    first = plan['routes'][0]
    net.auto_cudss = first == 'cudss'
    net.auto_gpu_backup = 'cudss' in plan['routes'][1:]
    net.auto_diagonal = 'diagonal_omp' in plan['routes']
    net.auto_native = net.auto_diagonal or any(route in ('amgcl', 'schur', 'block_pcg') for route in plan['routes'])
    net.auto_direct_retry = first == 'direct' and cg_ok
    if net.auto_direct_retry:
        net.auto_solver_meta = meta
    if plan.get('cpu_skip'):
        meta['auto_cpu_skip'] = plan['cpu_skip']
    else:
        meta.pop('auto_cpu_skip', None)
    net.auto_cpu_skip = meta.get('auto_cpu_skip')
    if first in ('direct', 'cpu_cg'):
        return False
    net.iterative, net.factor = True, JacobiCG
    meta.update(solver='cg', auto_reason='auto_' + first)
    return True


def select_enclosure_cpu(d, context, matrix, border):
    """Finish an auto decision deferred until enclosure rows have been assembled."""
    net = context['net']
    if getattr(net, 'auto_pending', False):
        net.auto_pending = False
        meta = context['info']['adaptive_mesh']
        if not _choose_fast(d, net, meta, matrix, border, True):
            return False
        context['info']['estimated_bytes'] = context['estimate'] = meta['estimated_cg_bytes']
        return True
    if (getattr(net, 'auto_cpu_skip', None) != 'macro_nodes' or net.iterative
            or not border or not (net.boundary.variable or net.boundary.law is not None)):
        return False
    from .bordered_amg import variable_border, supported_size
    from .native_amg import prefer_large_pulse
    if border != variable_border(d, net.K):
        return False  # Opt out, unsupported dynamic blocks or ambiguous trailing nodes.
    meta = context['info']['adaptive_mesh']
    if not supported_size(matrix, border, large=True):
        meta['auto_cpu_skip'] = net.auto_cpu_skip = 'large_operator_size'
        return False
    if not prefer_large_pulse(d, matrix, detail=meta, block_border=border):
        net.auto_cpu_skip = meta.get('auto_cpu_skip', 'macro_nodes')
        return False
    net.iterative, net.factor = True, JacobiCG
    net.auto_cpu_skip = None
    context['info']['estimated_bytes'] = context['estimate'] = meta['estimated_cg_bytes']
    meta.update(solver='cg', auto_reason='large_pulse_amgcl', auto_block_border=int(border))
    return True


def prepare(problem, d, circuit, info, artwork):
    """Return an engine context or a reason for a budget-checked fine solve."""
    cfg = d['adaptive_mesh']
    level = cfg.get('max_level', 2)
    if not isinstance(level, int) or not 0 <= level <= 8:
        raise ValueError('max_level 应为 0 到 8 的整数')
    max_extra = int(cfg.get('max_extra_level', 2))
    if not 0 <= max_extra <= 2:
        raise ValueError('max_extra_level 应为 0 到 2 的整数')
    if circuit is None:
        # Thermal windows specify a fine cell, not an electrical root cell.
        # Compare with that same reference after local topology refinement.
        fine = reference_fine = d['cell']
    else:
        fine, reference_fine = raster_fine_cells(
            problem, d['cell'], level, max_extra, coarse=bool(cfg.get('coarse_raster', True))
        )
    meta = dict(mode='full_fine', fine_cell_mm=reference_fine,
                base_fine_cell_mm=fine, max_level=level, max_extra_level=max_extra)
    via_targets = _via_targets(cfg, problem.vias, max_extra, meta)
    enclosed = (d.get('environment') or {}).get('mode', 'bare') != 'bare'
    board = problem.board
    budget_checks = []
    limit = memory.desktop_budget_bytes(safety=0.80)
    layers, per_node, path_count, overhead = mesh_costs(problem, d, circuit, info)
    # Guard 1: pre-mesh / copper preprocessing memory check.
    ok_mesh, info_mesh = memory.check_desktop_budget('pre_mesh', overhead + memory.baseline_bytes())
    budget_checks.append(info_mesh)
    max_leaves = int((limit-overhead-memory.baseline_bytes()) / (per_node*layers+1024))
    if not ok_mesh or max_leaves <= 0:
        need = overhead + memory.baseline_bytes() + per_node*layers + 1024
        raise memory.MemoryGuardError(f'电热网络超出可用内存，至少 {need/1e9:.3f} GB，预算 {limit/1e9:.3f} GB')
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
    phases = meta['prepare_seconds'] = {}
    tick = perf_counter()
    def stage(name, message):
        nonlocal tick
        now = perf_counter()
        if name:
            phases[name] = now - tick
        tick = now
        if message and progress.is_active():
            progress.emit_now(message=message)

    stage(None, '定位电流热点' if circuit is not None else '定位热源与测点')
    el = d.get('electrical') or {}
    protect = cfg.get('protect_high_loss') is True
    if protect:
        protection = meta['protect_high_loss'] = dict(active=False)
        if (el.get('action', 'coupled') != 'coupled' or el.get('thermal_mode') != 'smart'
                or d['runMode'] not in ('pulse', 'steady') or el.get('transient_backend') != 'cpu'):
            protection.update(reason='高铜耗区保护仅支持智能电热耦合的 CPU 脉冲或稳态')
        elif cfg.get('source_patch_detail') is True:
            protection.update(reason='热源局部重采样会更换铜图，无法保护原始高铜耗区')
        elif level == 0:
            protection.update(reason='普通细化等级为零，整板已不粗于基础格')
        protect = 'reason' not in protection
    merge = cfg.get('net_coarsen') is True
    if merge:
        merge_status = meta['net_coarsen'] = dict(active=False)
        if not (d.get('files') and el.get('action', 'coupled') == 'coupled'
                and el.get('thermal_mode') == 'smart' and el.get('transient_backend', 'cpu') == 'cpu'
                and d['runMode'] in ('steady', 'pulse') and level == max_extra == 2):
            merge_status.update(reason='铜边合并仅支持标准双级 CPU 智能电热耦合及 Gerber')
        elif (via_targets or cfg.get('load_focus') or cfg.get('balanced_focus')
                or cfg.get('source_patch_detail') or cfg.get('aggregate_steady')
                or cfg.get('region_mm') or (d.get('ecu') or {}).get('enabled')
                or radius > 4*fine):
            merge_status.update(reason='保留手动、局部细化或其他网格策略')
        merge = 'reason' not in merge_status
    power = [] if cfg.get('load_focus') is True or protect or merge else None
    patch_hot = []
    if circuit is None:
        # build() already marks the actual heater polygons. Also resolve the
        # probes at the fine pitch, without adding any load or contact.
        seeds = ()
        boxes.extend((np.array([x-w/2, y-h/2])*1e-3, np.array([x+w/2, y+h/2])*1e-3)
                     for _, _, x, y, w, h in d['probes'])
    elif cfg.get('source_patch_detail') is True and not hasattr(circuit, 'members'):
        seeds = _hotspots(circuit, board.ambient, fine, power, patch_hot)
    else:
        seeds = (_hotspots(circuit, board.ambient, fine, power) if power is not None
                 else _hotspots(circuit, board.ambient, fine))
    meta.update(hotspot_seeds=len(seeds), refine_radius_mm=radius)
    if (d.get('electrical') or {}).get('save_stage_data') is True:
        from stage_archive import current as active_archive
        archive = active_archive()
        if archive is not None:
            archive.electrical(circuit, board.ambient, float(d['electrical']['current_A']))
    shared_topology = getattr(getattr(circuit, 'topology', None), 'raster_topology', None)
    # The offline dual-raster check builds a separate, board-aligned thermal
    # topology. Its electrical mask must never be indexed at the thermal pitch.
    shared_topology = getattr(circuit, '_verification_thermal_topology', shared_topology)
    focus = None
    if cfg.get('load_focus') is True:
        status = meta['load_focus'] = dict(active=False)
        from electrical.transient_backend import extended_quadtree_requested
        electrical = d.get('electrical') or {}
        steady = d['runMode'] == 'steady'
        if (d['runMode'] in ('steady', 'pulse') and electrical.get('action','coupled') == 'coupled'
                and electrical.get('thermal_mode') == 'smart'
                and (steady or electrical.get('transient_backend') != 'gpu' or extended_quadtree_requested(d))
                and level >= 1 and not via_targets and radius <= 4*fine):
            focus = (circuit, status, power, d)
        else:
            status['reason'] = '工况分区仅用于智能电热耦合，GPU 脉冲需开启四叉树扩展。手动孔细化及超大半径沿用原网格'
    stage('hotspots', '构建四叉树、平衡网格并检查铜岛')
    kernels = None
    if ((el.get('large_board_cpu') is True or
         (d.get('runMode') == 'pulse' and el.get('transient_backend') == 'cpu' and el.get('fast_pulse_cpu') is True))
            and el.get('thermal_mode') == 'smart' and d.get('runMode') in ('pulse', 'steady')
            and el.get('action', 'coupled') == 'coupled' and shared_topology is not None):
        from pcbthermal.native_raster import desktop_kernels
        kernels = desktop_kernels()
        meta['raster_cpu'] = kernels.log if kernels is not None else {'fallback': 'not_available'}
    detail = {'source_edge_detail': True} if cfg.get('source_edge_detail') is True else {}
    if protect:
        detail['protect_high_loss'] = (power, protection)
    mesh = build(problem, fine*(1 << level), level, cfg.get('halo', 2), seeds,
                 max_leaves=max_leaves, refine_radius=radius*1e-3, contact_boxes=boxes,
                 artwork=artwork, raster_topology=shared_topology, via_targets=via_targets,
                 max_extra_level=max_extra, allow_coarse_raster=bool(copper.resolve(None, problem)),
                 load_focus=focus, raster_kernels=kernels, **detail)
    if cfg.get('source_patch_detail') is True:
        from .source_patch import upgrade, PatchUnavailable
        status = meta['source_patch_detail'] = dict(active=False)

        def patch_budget(extra):
            return int((limit-overhead-extra-memory.baseline_bytes()-path_count*per_node)
                       / (per_node*layers+1024))

        try:
            problem, mesh, extra = upgrade(problem, d, mesh, circuit, artwork, patch_budget, status, patch_hot)
            overhead += extra
        except (ValueError, MemoryError) as exc:
            if not isinstance(exc, (PatchUnavailable, MemoryError)) and '内存预算' not in str(exc):
                raise
            reason = str(exc) or '局部细化可用内存不足'
            status.update(active=False, reason=reason)
            info.setdefault('notes', []).append('热源局部重采样未启用，沿用原网格。'+reason)
    if 'source_edge_detail' in detail:
        meta['source_edge_detail'] = mesh.source_edge_detail
    aggregate = aggregate_eligible(problem, d)
    if aggregate:
        from .aggregation import aligned_rectangle
        if (not aligned_rectangle(mesh.shape, mesh.pitch, mesh.root_size)
                or mesh.cover is not None or mesh.face_aperture is not None
                or (mesh.omitted_faces is not None and np.size(mesh.omitted_faces))
                or mesh.residual_multi_island):
            raise ValueError('聚合稳态要求方形像素、完整矩形板域和无残余铜岛的对齐网格')
    stage('tree', '统计整板参考自由度')
    residual_message = residual_tier_check(mesh, getattr(circuit, 'net_tier', 'power'))
    if residual_message:
        info.setdefault('notes', []).append(residual_message)
    cells = len(mesh.size)
    n = cells * layers
    ref_dof = exact_regular_dof(problem, reference_fine)
    stage('reference_dof', '核对网格规模和内存预算')
    ref_cells = ref_dof['active_cells']
    ref_nodes = ref_dof['active_dof']
    coverage = float(mesh.area[mesh.size < mesh.root_size].sum()/mesh.area.sum())
    ratio = n / ref_nodes if ref_nodes > 0 else 1.0
    factor = 1.3 if d['runMode'] == 'pulse' else 1.
    via_cells = memory.via_cells(problem, float(mesh.pitch.min()*1000))
    dynamic_blocks = len({owner for owner, *_ in pads if owner is not None})

    def direct_estimate(rows, leaves):
        return (memory.estimate_bytes('fvm', rows+path_count, leaves, factor=factor,
                                      via_footprint_cells=via_cells) + overhead + rows*per_node
                + 24*rows*(3*enclosed + dynamic_blocks))

    direct = direct_estimate(n, cells)
    # The regular Network stores dense node layers; only the unused laminate
    # rows are dropped at factorisation time.  Budget the dense arrays that are
    # built first, exactly as the non-adaptive engine does after Network.__init__.
    baseline = memory.estimate_bytes('fvm', ref_dof['dense_dof']+path_count, max(1, ref_cells),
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
    solver = cfg.get('solver', 'auto')
    if solver not in ('auto', 'cg', 'direct'):
        raise ValueError('未知自适应线性求解器')
    cg_est = memory.baseline_bytes()+overhead+(n+path_count)*per_node+1024*cells
    # A locally resampled thermal mosaic has no equivalent regular raster.
    # Its original, coarser reference is useful for cost reporting only.
    # Retain all admission, assembly and factorisation memory checks.
    if (ok_full and not hasattr(mesh, 'patch_scale')
            and ref_dof['nx']*ref_dof['ny']*board.layers < 650000 and
            (ratio >= .85 or (coverage >= .70 and ratio >= .70 and direct >= baseline))):
        # The regular solver's 650k limit counts XY copper cells, not all
        # thermal rows. A fallback can cost more DOF and discard auto stepping.
        from .native_amg import keep_pulse_grid
        if cg_est < limit and keep_pulse_grid(d, solver, n, ref_nodes):
            meta['retained_auto_time_step'] = True
            info.setdefault('notes', []).append('大板智能网格热节点少于规则细网格，保留自动时间步')
        else:
            meta.update(reason='dense_refinement', budget_checks=budget_checks)
            if merge:
                merge_status.update(reason='加密区域过密，已回退至整板细网格')
            for feature in ('load_focus', 'source_edge_detail', 'source_patch_detail', 'protect_high_loss'):
                if meta.get(feature, {}).get('active'):
                    meta[feature].update(active=False, reason='加密区域过密，已回退至整板细网格')
            return None, meta
    # Keep the existing tree vs. regular-grid decision independent of this
    # option. Only reprice the successfully contracted tree for factorization.
    if merge:
        from .net_coarsen import coarsen
        start_merge = perf_counter()
        try:
            mesh = coarsen(problem, mesh, circuit, d, artwork, boxes, seeds, power, merge_status)
        except (ValueError, MemoryError) as exc:
            merge_status.update(active=False, reason=str(exc) or '铜边合并预算不足，保留原网格')
        merge_status['elapsed_s'] = perf_counter()-start_merge
        if merge_status['active']:
            cells = len(mesh.size)
            n = cells*layers
            direct = direct_estimate(n, cells)
            cg_est = memory.baseline_bytes()+overhead+(n+path_count)*per_node+1024*cells
            meta.update(candidate_nodes=n, dof_ratio=n/ref_nodes if ref_nodes else 1., estimated_direct_bytes=int(direct))
        stage('net_coarsen', '核对合并后的热网格与内存预算')
    # Guard 3: pre-direct-factorization memory check; auto-fallback to CG on pressure.
    ok_dir, info_dir = memory.check_desktop_budget('pre_direct_factor', direct)
    budget_checks.append(info_dir)
    iterative = solver == 'cg' or not ok_dir
    budget_fallback = 'cg' if (not ok_dir and solver != 'cg' and cg_est < limit) else None
    estimate = cg_est if iterative else direct
    if estimate >= limit:
        raise memory.MemoryGuardError(f'四叉树矩阵超出内存预算，预计 {estimate/1e9:.3f} GB，预算 {limit/1e9:.3f} GB')
    meta.update(mode='quadtree', solver='cg' if iterative else 'direct',
                estimated_cg_bytes=int(cg_est),
                minimum_pitch_mm=(mesh.pitch*1000).tolist(), reason=None,
                budget_fallback=budget_fallback, budget_checks=budget_checks)
    if via_targets:
        meta.update(via_refine_level=mesh.extra_level,
                    via_refine_pitch_mm=meta['minimum_pitch_mm'])
        if mesh.extra_level < max_extra:
            info.setdefault('notes', []).append(f'内存预算限制，过孔局部加密实际额外等级为 {mesh.extra_level}')
    stage('budget', '计算共享边铜宽并装配热矩阵')
    net = CoupledNetwork(problem, mesh, iterative, (info['ny'], info['nx']))
    if cfg.get('aggregate_steady') is True:
        net.aggregate_steady = aggregate
        meta['aggregate_steady'] = net.aggregate_steady
        if not net.aggregate_steady:
            meta['aggregation_reason'] = 'requires_fixed_bare_steady_cg'
    from .auto_solver import requested as auto_requested
    automatic = auto_requested(d)
    if automatic:
        # Air, wall and package rows do not exist yet. Do not select a GPU
        # or a bordered preconditioner from the board-only dimensions.
        net.auto_pending = (cg_est < limit and d['runMode'] == 'pulse' and enclosed and not dynamic_blocks)
        if net.auto_pending:
            meta['auto_cpu_skip'] = 'macro_nodes'
    elif (not iterative and solver == 'auto' and cg_est < limit and el.get('large_board_cpu') is True
            and not enclosed and not path_count and not dynamic_blocks):
        # Restored CPU projects need not have the older fast_pulse_cpu switch
        # set. Prefer the reusable native hierarchy only after the real matrix
        # and its memory budget are known. The solver probe uses this path too.
        from .native_amg import prefer_large_pulse
        if prefer_large_pulse(d, net.K, detail=meta):
            net.iterative, net.factor = True, JacobiCG
            estimate = cg_est
            meta.update(solver='cg', auto_reason='large_pulse_amgcl')
    elif (not iterative and solver == 'auto' and el.get('large_board_cpu') is True
          and d.get('runMode') == 'pulse' and el.get('transient_backend', 'cpu') == 'cpu'):
        from .native_amg import large_requested
        if large_requested(d, net.K):
            meta['auto_cpu_skip'] = 'memory_budget' if cg_est >= limit else 'macro_nodes'
    if 'auto_cpu_skip' in meta:
        net.auto_cpu_skip = meta['auto_cpu_skip']
    stage('assembly', '映射边界与器件热源')
    net.attach_boundary(d, pads)
    if automatic and not enclosed and not path_count and not d.get('packages') and not dynamic_blocks:
        if _choose_fast(d, net, meta, net.K, 0, cg_est < limit):
            estimate = cg_est
    if net.aggregate_steady:
        meta['anchors_preserved'] = net.anchors_preserved
        if net.boundary.enclosed or net.boundary.variable or net.boundary.law is not None:
            raise ValueError('聚合稳态仅支持固定裸板热导和边界')
    unit, probes = _ports(net, d, info)
    stage('ports', '映射电网络功耗' if circuit is not None else '核对整板热源与测点')
    meta.update(candidate_nodes=net.C.size, dof_ratio=net.C.size/meta["reference_nodes"])
    info.update(nodes=net.C.size, estimated_bytes=int(estimate), adaptive_mesh=meta)
    return dict(prob=problem, net=net, info=info, notes=info['notes'], w=info['w'], h=info['h'],
                nx=net.nx, ny=net.ny, Q_unit_board=unit, W_board=probes,
                estimate=int(estimate), base_state=None, **artwork), meta
