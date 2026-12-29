"""Research-only full-board nested rectangular FVM pair. Never certifies V24.

Use the audited --formal --rated-only --checkpoints directory as --pilot.
Pilot temperatures only select regions. Each nested grid solves from ambient
using the full-board electrical network and all thermal layers. The subcell
pair and the original 0.5 mm sampling both appear in the report.
"""
import argparse
from contextlib import closing
import gc
import json
from pathlib import Path
import sys
import time
from types import SimpleNamespace as NS

import numpy as np
from scipy import ndimage, sparse

import engine
from adaptive.assembly import _edge_arrays, _stack_matrix
from adaptive.recovery import gradient_operators
from electrical.barrel import BarrelModel
from electrical.multinet import build_circuit
from electrical.topology import Topology
from nonlinear_step import solve_steady_picard
from pcbthermal import copper, laminate, memory, viawell
import verify_v24_accuracy as v24
from verify_v24_accuracy import require, GATES
from verify_v24_ampacity import request

UM = 25.e-6
STEPS = {'coarse': 20, 'fine': 10}
REGIONS = {'A+': 10, 'A': 5, 'B': 3, 'C': 2, 'outer': 1}


def marks(coarse, fine, *, high=2., low=.8, joule=.001, density=False):
    """Fixed 0.5 mm physical regions shared by the two independent runs."""
    shape = coarse['rise_K'].shape
    restrict = v24.restrict_uniform
    error = abs(coarse['rise_K'] - restrict(fine['rise_K'], shape)).max(axis=0)
    power = restrict(fine['joule_W'], shape, extensive=True).sum(axis=0)
    device = (coarse['mos_W'] > 0).any(axis=0)

    def ring(m):
        return ndimage.binary_dilation(m, np.ones((3, 3), bool))

    a = ring(device | (error > high) | (power > joule))
    b = ring(a) & ~a
    c = (ring(b) | ring(error > low)) & ~(a | b)
    inner = ((device | (error > high)) & ndimage.binary_erosion(a, np.ones((3, 3), bool))) if density else np.zeros_like(a)
    labels = np.select([inner, a, b, c], [10, 5, 3, 2], default=1).astype(np.int32)
    regions = {}
    for name, count in REGIONS.items():
        ids = labels == count
        regions[name] = dict(macros=int(ids.sum()), baseline_max_K=float(error[ids].max(initial=0)),
                             outside_gate=int((ids & (error > GATES['maximum_K'])).sum()),
                             joule_W=float(power[ids].sum()))
    info = dict(threshold_K=[high, low], threshold_W=joule, density=density,
                regions=regions, mask_sha256=v24.fingerprint(labels))
    return labels, info


def rectangle_grid(labels, kind):
    """Tile by integer thermal pixels with neither overlaps nor cut pixels."""
    require(labels.ndim == 2 and labels.size > 0 and np.isin(labels, list(REGIONS.values())).all(),
            'Expected a rectangular array of block levels')
    h = STEPS[kind]
    r = 20 // h
    layout = labels.repeat(r, axis=0).repeat(r, axis=1)
    ny, nx = layout.shape
    n = int((layout**2).sum())
    # A single shared int32 owner table on the source lattice for all planes.
    owner = np.empty((ny, h, nx, h), dtype=np.int32)
    bounds = np.empty((n, 4), dtype=np.int32)
    parent = np.empty(n, dtype=np.int32)
    offset = 0
    for w in ([h], [h//2]*2, [3*h//10, 4*h//10, 3*h//10], [h//5]*5, [h//10]*10):
        iy, ix = np.nonzero(layout == len(w))
        # The outer 6-8-6 transition divides into 3-3-4 and 4-3-3.
        # This nests every subcell, including across the 0.25 mm boundary.
        split = len(w) == 3 and h == 10
        for py, px in np.ndindex((2, 2) if split else (1, 1)):
            sel = ((iy % 2 == py) & (ix % 2 == px)) if split else slice(None)
            y, x = iy[sel], ix[sel]
            if not len(x):
                continue
            wx, wy = (([4, 3, 3] if phase else [3, 3, 4]) for phase in (px, py)) if split else (w, w)
            x0, y0 = np.r_[0, np.cumsum(wx)], np.r_[0, np.cumsum(wy)]
            count = len(w)**2
            indices = np.arange(offset, offset+count*len(x), dtype=np.int32).reshape(-1, count)
            parent[offset:offset+indices.size] = np.repeat(y*nx+x, count)
            selected = bounds[offset:offset+indices.size].reshape(-1, count, 4)
            for idx, (jy, jx) in enumerate(np.ndindex(len(w), len(w))):
                selected[:, idx, 0] = x*h+x0[jx]
                selected[:, idx, 1] = y*h+y0[jy]
                selected[:, idx, 2:] = selected[:, idx, :2]+[wx[jx], wy[jy]]
                owner[y, y0[jy]:y0[jy+1], x, x0[jx]:x0[jx+1]] = indices[:, idx, None, None]
            offset += indices.size
    require(offset == n, 'Invalid block label')
    owner = owner.reshape(ny*h, nx*h)
    delta = bounds[:, 2:]-bounds[:, :2]
    sizes = np.prod(delta, axis=1)
    require(sizes.sum() == owner.size and int(sizes.min()) > 0, 'Incomplete area')
    faces = []
    for axis, cells in enumerate((owner, owner.T)):
        left, right = cells[:, :-1], cells[:, 1:]
        for start in range(0, len(left), 256):
            a, b = left[start:start+256], right[start:start+256]
            changed = a != b
            j = max(start, 1)
            changed[j-start:] &= ((a[j-start:] != left[j-1:start+len(a)-1]) |
                                   (b[j-start:] != right[j-1:start+len(a)-1]))
            i, j = a[changed], b[changed]
            faces.append(np.column_stack((i, j, np.full_like(i, axis))))
    faces = np.vstack(faces)
    i, j, axis = faces.T
    tangent = 1-axis
    require((bounds[i, axis+2] == bounds[j, axis]).all(), 'Non-adjacent face')
    lo = np.maximum(bounds[i, tangent], bounds[j, tangent])
    hi = np.minimum(bounds[i, tangent+2], bounds[j, tangent+2])
    require((hi > lo).all(), 'Empty face')
    ratio = np.maximum(delta[i], delta[j]) / np.minimum(delta[i], delta[j])
    require(float(ratio.max()) <= 2., 'Unbalanced rectangular blocks')
    exposed = ((bounds[:, :2] == 0).astype(int)+(bounds[:, 2:] == owner.shape[::-1]).astype(int))
    closed = np.bincount(np.r_[i, j], np.tile(hi-lo, 2), minlength=n)
    require(np.array_equal(closed+(exposed*delta[:, ::-1]).sum(axis=1), 2*delta.sum(axis=1)), 'Face gap')
    return NS(owner=owner, parent=parent, bounds=bounds, area=sizes*UM**2, delta=delta,
              centers=(bounds[:, :2]+bounds[:, 2:])*.5, faces=faces, width=hi-lo, exposed=exposed,
              tangent_center=.5*(hi+lo), shape=layout.shape, n=n, h=h, max_ratio=float(ratio.max()))


def copper_fill(mesh, src, layers):
    n = mesh.n
    coverage = np.zeros((layers, n))
    for k in range(layers):
        mask = src.raster(k)[::-1]
        require(mask.shape == mesh.owner.shape, 'Copper extent differs from block domain')
        for j in range(0, len(mask), 128):
            ids = mesh.owner[j:j+128].ravel()
            coverage[k] += np.bincount(ids, weights=mask[j:j+128].ravel(), minlength=n)
        require(coverage[k].sum() == mask.sum(dtype=np.uint64), 'Lost copper area')
    return coverage / (255*mesh.delta.prod(axis=1))


def laminate_stack(problem, mesh, fill, *, pitch_m=UM):
    """Use the original laminate model, splitting each thick gap in every column."""
    b = problem.board
    k, rho = b.layer_laminate()
    slab = b.slab_thicknesses()
    tc = np.asarray(b.copper_thickness)
    g = b.gap_thicknesses()
    kz = b.gap_properties()[0]
    a = mesh.area[None, :]
    metal = fill*tc[:, None]
    dielectric = slab[:, None]-metal
    s = metal*b.materials.k_copper + dielectric*k[:, None]
    cap = (metal*b.materials.rho_copper*b.materials.cp_copper+dielectric*rho[:, None])*a
    reference = float(cap.sum())
    gz = (kz/g)[:, None, None]*a
    active = np.ones_like(a, dtype=bool)
    plans = [laminate.GapPlan(j, d, laminate.n_for_gap(d, *laminate.parameters()), active)
             for j, d in enumerate(g)]
    for plan in plans:
        if plan.n == 1:
            plan.flagged = np.zeros_like(active)
    z = np.zeros((b.layers, 1, mesh.n))
    res = laminate.build(b, fill[:, None], a, np.ones_like(a), active, np.ones_like(a),
                         s[:, None], cap[:, None], gz, z, b.h_side*slab[:, None, None]*np.ones_like(a), plans)
    def stack(attr):
        return np.vstack([getattr(res, attr)[:, 0]]+[new[attr] for new in res.layers])
    sheet = stack('S')
    capacity = stack('C')
    require(np.all(capacity > 0) and abs(capacity.sum()/reference-1) < 1.e-12, 'Invalid heat capacity')
    film = stack('g_side')
    ground = np.zeros_like(capacity)
    for axis in range(2):
        for sign in range(2):
            side = np.flatnonzero(mesh.bounds[:, axis+sign*2] == sign*mesh.owner.shape[1-axis])
            dist = .5*mesh.delta[side, axis]*pitch_m
            ground[:, side] += (film[:, side]*(mesh.delta[side, 1-axis]*pitch_m) /
                                (1+dist*film[:, side]/sheet[:, side]))
    ground[0] += b.face_film_h(b.h_top, 0, fill[0])*mesh.area
    ground[b.layers-1] += b.face_film_h(b.h_bottom, b.layers-1, fill[-1])*mesh.area
    links = res.links + [(k, k+1, term) for k, term in enumerate(res.gz) if term.any()]
    return NS(sheet=sheet, full=s, capacity=capacity, ground=ground,
              layer_pairs=np.asarray([(u, v) for u, v, _ in links], dtype=np.int32),
              vertical=np.vstack([w for _, _, w in links]), added=tc*(b.materials.k_copper-k))


class WellTable:
    """Supply the existing FVM barrel reduction with the true pixel lattice."""
    def __init__(self, mesh, sheet):
        self.shape = mesh.owner.shape
        self.owner = mesh.owner
        self.sheet = sheet

    def __getitem__(self, key):
        if len(key) == 2:
            return 1.
        layer, i, j = key
        return self.sheet[layer, self.owner[i, j]]


def wells(problem, mesh, stack):
    grid = WellTable(mesh, stack.full)
    records = {}
    parts, _ = viawell.build(problem, problem.board.gap_thicknesses(), grid, grid, UM, UM,
                             *grid.shape[::-1], 0., point_map=False, records=records)
    require(len(parts) == len(records) == len(problem.vias), 'A via footprint missed the board')
    blocks = []
    for key, (r, c, weights, G) in zip(records, parts):
        ids, inverse = np.unique(mesh.owner[r, c], return_inverse=True)
        weights = np.bincount(inverse, weights)
        require(abs(weights.sum()-1.) < 1.e-12, 'Via footprint transfer failed')
        blocks.append((ids, np.zeros_like(ids), weights, G))
        records[key] = ((ids, None, weights), *records[key][1:])
    # Same rank-one footprint energy as pcbthermal.fvm.Network._assemble.
    # Each layer pair contributes four dense footprint products. Bound the
    # temporary triplets and CSR conversion before expanding those products.
    terms = sum(4*len(ids)**2*int(np.count_nonzero(np.triu(G, 1) > 0))
                for ids, _, _, G in blocks)
    v24.check_room('v24_block_wells', 64*terms + 16*stack.capacity.size)
    idx = np.arange(stack.capacity.size, dtype=np.int32).reshape(-1, mesh.n, 1)
    rows, cols, values = viawell.matrix_entries(blocks, idx)
    shape = (idx.size, idx.size)
    via = sparse.csr_matrix((np.concatenate(values), (np.concatenate(rows), np.concatenate(cols))),
                            shape=shape) if rows else sparse.csr_matrix(shape)
    return via, records


def lateral_links(mesh, stack, fill, src, report):
    from verify_v24_block_faces import conductance
    layers = len(fill)
    n = len(mesh.faces)
    stack.foil = np.empty((len(stack.capacity), n))
    stack.substrate = 0.
    i, j, axis = mesh.faces.T
    report['faces_by_layer'] = details = []
    for k, sheet in enumerate(stack.sheet):
        if k < layers:
            bare = sheet - stack.added[k]*fill[k]
            require(np.ptp(bare) < 1.e-15, 'Unexpected variable retained laminate thickness')
            bare.fill(bare.mean())
            details.append({})
            stack.foil[k] = conductance(src.raster(k), mesh.bounds*2, mesh.faces,
                                        bare, stack.added[k], report=details[-1])
        else:
            stack.foil[k] = 2.*mesh.width / (mesh.delta[i, axis]/sheet[i] + mesh.delta[j, axis]/sheet[j])
    report.update(n_faces=n, minimum_W_K=float(stack.foil.min()), maximum_W_K=float(stack.foil.max()))


def deferred_flux(mesh, conductance):
    """One flux per nonorthogonal face, added to its two owners with opposite signs."""
    i, j, axis = mesh.faces.T
    da = mesh.tangent_center-mesh.centers[i, 1-axis]
    db = mesh.tangent_center-mesh.centers[j, 1-axis]
    take = np.flatnonzero((da != 0) | (db != 0))
    i, j, axis = i[take], j[take], axis[take]
    if not len(i):
        return lambda state: np.zeros_like(state)
    G = conductance[:, take].copy()
    op = sparse.csr_matrix((len(i), mesh.n))
    for cell, delta in ((i, da[take]), (j, -db[take])):
        for direction, gradient in enumerate(gradient_operators(mesh, rows=cell)):
            op += sparse.diags(delta*(axis != direction)) @ gradient
    require(abs(op @ np.ones(mesh.n)).max() < 1.e-12, 'Tangential correction changes constants')
    n = mesh.n
    incidence = sparse.csr_matrix((np.r_[-np.ones(len(i)), np.ones(len(i))],
                                     (np.r_[i, j], np.tile(np.arange(len(i)), 2))), shape=(n, len(i)))

    def correction(state):
        field = state.reshape(-1, n)
        jumps = op @ field.T
        return (incidence @ (G.T*jumps)).T.ravel()

    return correction


def assemble(problem, mesh, src, report):
    fill = copper_fill(mesh, src, problem.board.layers)
    stack = laminate_stack(problem, mesh, fill)
    via, records = wells(problem, mesh, stack)
    lateral_links(mesh, stack, fill, src, report)
    correction = deferred_flux(mesh, stack.foil)
    # Keep the full FVM rank-one footprint, adding it after the sparse XY and Z graph.
    stack.vias = tuple(np.empty(0, dtype=t) for t in (np.int32, np.int32, float))
    edge_arrays = _edge_arrays(stack, mesh.faces)
    matrix = _stack_matrix(*edge_arrays, stack.ground, stack)
    del edge_arrays
    matrix = matrix + via
    del via
    matrix.sort_indices()
    report.update(capacity_J_K=float(stack.capacity.sum()), n_vias=len(records),
                  copper_area_mm2=(fill @ mesh.area*1.e6).tolist(),
                  rows=int(matrix.shape[0]), nnz=int(matrix.nnz))
    # The XY/Z graph is SPD by the assembly anchor check. Each extra barrel
    # term g uu^T is positive semidefinite and has zero net flux.
    ratio = float(abs(matrix-matrix.T).max()/matrix.diagonal().max())
    ground = stack.ground.ravel()
    defect = float(abs(matrix@np.ones_like(ground)-ground).max())
    require(ratio < 1.e-12 and defect < 1.e-12 and matrix.diagonal().min() > 0,
            'Invalid symmetry, row sums or diagonal')
    report.update(symmetry=ratio, constant_defect_W=defect)
    return NS(K=matrix, ground=ground, correction=correction, records=records,
              nl=len(stack.capacity), n_board=problem.board.layers)


def map_electrical(circuit, problem, mesh, net, report):
    """Scatter each DC pixel equally over its four original thermal pixels."""
    t = circuit.topology
    require(not circuit.slot_walls and circuit.mask.shape[1:] == (mesh.owner.shape[0]//2, mesh.owner.shape[1]//2)
            and np.allclose(t.x, (np.arange(t.nx)+.5)*.05, atol=1.e-9, rtol=0.)
            and np.allclose(t.y, (np.arange(t.ny)+.5)*.05, atol=1.e-9, rtol=0.), 'Misaligned DC lattice')
    pieces = []
    cursor = 0
    counts = np.bincount(circuit.pixel_node)
    require(np.all(counts > 0), 'Unmapped foil node')
    for layer, plane in enumerate(circuit.mask):
        # Limit the working COO triplets to a single plane.
        y, x = np.nonzero(plane)
        col = circuit.pixel_node[cursor:cursor+len(y)]
        cursor += len(y)
        block = sparse.csr_matrix((mesh.n, circuit.size))
        for dy, dx in np.ndindex(2, 2):
            ids = mesh.owner[2*y+dy, 2*x+dx]
            block += sparse.csr_matrix((.25/counts[col], (ids, col)), shape=block.shape)
        pieces.append(block)
    require(cursor == len(circuit.pixel_node), 'DC occupancy mismatch')
    if net.nl > net.n_board:
        pieces.append(sparse.csr_matrix(((net.nl-net.n_board)*mesh.n, circuit.size)))
    matrix = sparse.vstack(pieces, format='csr')
    if circuit.barrels:
        rows, cols = [], []
        for _, via, ids in circuit.barrels:
            cell = mesh.owner[int(via.y/UM), int(via.x/UM)]
            rows.extend(cell+mesh.n*np.arange(len(ids)))
            cols.extend(ids)
        matrix += sparse.csr_matrix((np.ones(len(rows)), (rows, cols)), shape=matrix.shape)
    circuit.mapping = matrix
    if circuit.barrels:
        mapped = NS(mesh=NS(size=mesh.area), links=NS(via_records=net.records), problem=problem)
        circuit.wall = BarrelModel(circuit, mapped)
    matrix = circuit.mapping
    err = float(abs(np.asarray(matrix.sum(axis=0)).ravel()-1).max())
    require(err < 1.e-12 and matrix.data.min() >= 0, 'Nonconservative DC projection')
    report.update(mapping_nnz=int(matrix.nnz), mapping_error=err)


def ports(mesh, net, rows):
    entries = []
    low, high = mesh.bounds[:, :2]*UM*1000, mesh.bounds[:, 2:]*UM*1000
    for name, layer, x, y, w, h, *_ in rows:
        length = np.minimum(high, [x+w/2, y+h/2])-np.maximum(low, [x-w/2, y-h/2])
        ids = np.flatnonzero(length.min(axis=1) > 1.e-12)
        overlap = length[ids].prod(axis=1)
        require(abs(overlap.sum()-w*h) < 1.e-9, f'Incomplete rectangle {name}')
        entries.append(sparse.csr_matrix((overlap/overlap.sum(), (ids+(layer-1)*mesh.n, np.zeros_like(ids))),
                                         shape=(net.K.shape[0], 1)))
    result = sparse.hstack(entries, format='csc')
    require(abs(np.asarray(result.sum(axis=0))-1).max() <= 1.e-12, 'Unnormalized sources or probes')
    return result


def board_and_circuit(d, report):
    study = v24.Audit(d, report, iterative=True)
    thermal = dict(d, cell=d['electrical']['fine_cell_mm'])
    cfg = d['electrical']
    dc_artwork, artwork = {}, {}
    dc, _ = engine.board(study.dc_input(thermal), artwork=dc_artwork)
    circuit = build_circuit(Topology(dc, dc_artwork, cfg), dict(cfg, _sources=d['sources']))
    p, _ = engine.board(thermal, artwork=artwork)
    study.before_mesh(thermal, circuit, thermal_board=(p, artwork), topology_only=True)
    src = copper.CopperSource.of(p)
    require(abs(src.pix-UM) < 1.e-14 and not p.board.mesh_rings and not p.board.plated_slots
            and not d['copperOnly'] and not p.heatsinks, 'Unsupported thermal fixture')
    report.update(thermal_sha256=v24.fingerprint(*(src.raster(k) for k in range(p.board.layers))),
                  thermal_pixel_mm=.025, conditions=v24.conditions(d), sources_W=sum(r[-1] for r in d['sources']))
    return p, src, circuit


def solve_trial(d, circuit, mesh, net, report):
    """Cold-start Picard on the entire board, with guarded correction and load feedback."""
    from verify_v24_block_cg import BlockCG
    ambient = d['ambient']
    current = d['electrical']['current_A']
    cfg = d['nonlinear']
    powers = np.array([row[-1] for row in d['sources']])
    source = ports(mesh, net, d['sources']) @ powers
    probes = ports(mesh, net, d['probes'])
    require(abs(source.sum()-powers.sum()) < GATES['projection_W'], 'Incorrect MOS input')
    owner = (np.arange(net.nl, dtype=np.int32)[:, None]*int(np.prod(mesh.shape)) + mesh.parent).ravel()
    cg = report['linear'] = {}
    report.update(max_projection_error_W=0., projections=0, max_unbalanced_flux_W=0.)
    gs = net.ground

    def heat(state):
        q, watts = circuit.load(current, state, ambient)
        error = abs(float(q.sum()-watts))
        require(error <= GATES['projection_W'], 'Joule heat projection failed')
        report['max_projection_error_W'] = max(error, report['max_projection_error_W'])
        report['projections'] += 1
        return q, float(watts)

    def iterate(state, iteration):
        q, watts = heat(state)
        flux = net.correction(state)
        err = abs(float(flux.sum()))
        require(err <= GATES['projection_W'], 'Unbalanced hanging-face correction')
        report['max_unbalanced_flux_W'] = max(err, report['max_unbalanced_flux_W'])
        rhs = source+q+flux
        candidate = solver.solve(rhs, state)
        residual = float(np.linalg.norm(net.K @ candidate-rhs))
        require(residual <= 1.e-10*(1.+np.linalg.norm(rhs)), 'Invalid linear trial')
        if mesh.n > 50000:
            print(f"  {iteration}: {watts:.9f} W, peak {candidate.max()+ambient:.6f} C, "
                  f"max change {abs(state-candidate).max():.3g} K, CG {cg['iterations']}", flush=True)
        return dict(theta_new=candidate, powers=np.r_[powers, watts], deferred=flux)

    def converged(state, power, dt, dp, info):
        if dt > cfg['tolT'] or dp > cfg['tolP']:
            return False
        return (abs(gs @ state-power.sum()) <= GATES['balance_W'] and
                abs(net.correction(state)-info['deferred']).max() <= GATES['balance_W'])

    gc.collect()
    report['rss_before_cg_bytes'] = memory.process_rss_bytes()
    with closing(BlockCG(net.K, owner, report=cg)) as solver:
        result = solve_steady_picard(np.zeros_like(gs), np.r_[powers, 0.], cfg, ambient, iterate, converged)
    require(result['converged'], f"Picard did not converge: {result['status']}")
    theta = result['theta']
    q, watts = heat(theta)
    final_flux = net.correction(theta)
    delta = abs(final_flux-result['info']['deferred']).max()
    residual = abs(net.K @ theta-source-q-final_flux).max()
    balance = abs(gs @ theta-powers.sum()-watts)
    require(max(balance, residual, delta) <= GATES['balance_W'], 'Final heat balance or deferred residual failed')
    raw = theta.reshape(net.nl, -1)[:net.n_board]
    layer, cell = np.unravel_index(raw.argmax(), raw.shape)
    location = mesh.centers[cell]*UM*1000
    report.update(iterations=result['iterations'], max_dT_K=result['max_dT_K'], rel_dP=result['rel_dP'],
                  current_A=current, status=result['status'], limit_C=cfg['tLimitC'], peak_C=float(raw.max()+ambient),
                  hot=dict(layer=int(layer+1), x_mm=float(location[0]), y_mm=float(location[1])),
                  probes_K=(probes.T @ theta).tolist(), copper_W=watts, drop_mV=float(circuit.drop_mv(current)),
                  balance_W=float(balance), residual_W=float(residual), deferred_change_W=float(delta),
                  layers=[dict(index=k+1, mos_W=float(a.sum()), joule_W=float(b.sum()), ambient_W=float(c.sum()))
                          for k, (a, b, c) in enumerate(zip(*(u.reshape(net.nl, -1) for u in (source, q, gs*theta))))])
    return raw.copy(), q.reshape(net.nl, -1)[:net.n_board].copy()


def pilot(directory, tiny=False, **thresholds):
    """Read independently audited uniform 10 A fields only to place block boundaries."""
    from verify_v24_reference import read_case, identity
    from verify_v24_ampacity import check_summary
    rows, fields = {}, {}
    for k in STEPS:
        path = directory / (k+'.npz')
        d = request(k, rated=True, tiny=tiny)
        # An earlier uniform solver may provide indicators for refinement.
        # Its digest is kept in the report. No response enters either solve.
        with np.load(path, allow_pickle=False) as file:
            digest = json.loads(file['metadata'].tobytes())['identity']['solver_sha256']
        expected = identity(k, d, digest)
        rows[k], fields[k] = read_case(path, expected, d, check_summary)
    require(rows['coarse']['identity']['solver_sha256'] == rows['fine']['identity']['solver_sha256'],
            'Pilot pair came from different solvers')
    labels, meta = marks(fields['coarse'], fields['fine'], **thresholds)
    meta.update(pilot_solver_sha256=digest,
                comparison=v24.compare(rows['coarse'], rows['fine'], fields['coarse']['rise_K'], fields['fine']['rise_K']))
    return labels, rows, meta


def one_level(labels, baseline, kind, tiny=False):
    d = request(kind, rated=True, tiny=tiny)
    start = time.perf_counter()
    report = dict(level=kind, macro_mm=STEPS[kind]*.025, requested_mesh=kind,
                  cell_mm=[STEPS[kind]*.025]*2)
    p, src, circuit = board_and_circuit(d, report)
    for key in ('conditions', 'dc_sha256', 'thermal_sha256', 'thermal_topology', 'sources_W'):
        require(report[key] == baseline[key], f'Changed input {key}')
    report['import_s'] = time.perf_counter()-start
    count = int((labels**2).sum())*(20//STEPS[kind])**2
    report['assembly_budget'] = v24.check_room('v24_block_assembly', count*7*850+128*1024**2)
    mesh = rectangle_grid(labels, kind)
    report.update(control_volumes=mesh.n, max_neighbor_ratio=mesh.max_ratio)
    print(kind, 'import', round(report['import_s'], 2), 's, assembling', mesh.n, 'cells', flush=True)
    net = assemble(p, mesh, src, report)
    require(abs(report['capacity_J_K']/baseline['capacity_J_K']-1.) < GATES['capacity_relative'],
            'Heat capacity changed relative to uniform calibration')
    map_electrical(circuit, p, mesh, net, report)
    del src, p, mesh.owner, mesh.faces, mesh.tangent_center, mesh.width, mesh.delta, mesh.exposed
    report['assembly_s'] = time.perf_counter()-start-report['import_s']
    print(kind, report['rows'], 'rows,', report['nnz'], 'nnz', flush=True)
    state, watts = solve_trial(d, circuit, mesh, net, report)
    report.update(seconds=time.perf_counter()-start, peak_rss_bytes=memory.peak_rss_bytes())
    return dict(bounds=mesh.bounds, parent=mesh.parent, rise_K=state, joule_W=watts), report


def aligned(values, shape):
    """Area-average a block field onto its original macro grid."""
    bounds = values['bounds']
    weight = (bounds[:, 2:]-bounds[:, :2]).prod(axis=1)
    owner = values['parent']
    areas = np.bincount(owner, weights=weight)
    require(len(areas) == np.prod(shape) and np.all(areas == areas[0]) and areas[0] > 0,
            'Incomplete macro area')
    return np.stack([(np.bincount(owner, weights=plane*weight)/areas).reshape(shape)
                     for plane in values['rise_K']])


def nested_metrics(labels, coarse, fine):
    # Check nesting by matching the four expected child rectangles, including B.
    a, b = coarse['bounds'], fine['bounds']
    middle = (a[:, :2]+a[:, 2:])//2
    expected = np.empty((4, len(a), 4), dtype=np.int32)
    for i, corner in enumerate(np.ndindex((2, 2))):
        expected[i, :, :2] = np.where(corner, middle, a[:, :2])
        expected[i, :, 2:] = np.where(corner, a[:, 2:], middle)
    expected = expected.reshape(-1, 4)
    order1 = np.lexsort(expected[:, :2].T)
    order2 = np.lexsort(b[:, :2].T)
    require(np.array_equal(expected[order1], b[order2]), 'Fine partition does not nest')
    ids = np.empty_like(order1)
    ids[order1] = order2
    field = coarse['rise_K']
    delta = field-fine['rise_K'][:, ids].reshape(len(field), 4, len(a)).mean(axis=1)
    magnitude = abs(delta)
    k, cell = np.unravel_index(magnitude.argmax(), magnitude.shape)
    widths = (a[:, 2:]-a[:, :2])
    weights = np.tile(widths.prod(axis=1), len(field))
    order = magnitude.ravel().argsort()
    idx = np.searchsorted(weights[order].cumsum(), .95*weights.sum())
    report = dict(samples=magnitude.size, maximum_K=float(magnitude.max()), signed_K=float(delta[k, cell]),
                  worst_at=dict(layer=int(k+1), x_mm=float(middle[cell, 0]*.025),
                                y_mm=float(middle[cell, 1]*.025), size_mm=(widths[cell]*.025).tolist()),
                  area_p95_K=float(magnitude.ravel()[order[idx]]), regions={})
    for name, code in REGIONS.items():
        local = magnitude[:, labels.ravel()[coarse['parent']] == code]
        report['regions'][name] = dict(samples=local.size, maximum_K=float(local.max(initial=0)),
                                       outside_gate=int((local > GATES['maximum_K']).sum()))
    return report


def compare(labels, cases, values):
    coarse, fine = values['coarse'], values['fine']
    shape = labels.shape
    macro = v24.compare(cases['coarse'], cases['fine'], aligned(coarse, shape),
                        aligned(fine, (shape[0]*2, shape[1]*2)))
    # v24.compare's optional spatial helper treats every sample as a native cell.
    # On a block grid the exact peak and hotspot are reported in each case.
    macro['spatial']['macro_hotspot'] = macro['spatial'].pop('native_hotspot')
    macro['spatial']['displacement'] = 'Macro cell centres only. See level hot for native peaks.'
    nested = nested_metrics(labels, coarse, fine)
    return dict(macro=macro, nested=nested,
                within_thresholds=all(macro[k] <= GATES[k] for k in ('maximum_K', 'native_peak_K', 'capacity_relative'))
                and nested['maximum_K'] <= GATES['maximum_K'])


def checked_stage(path, labels, expected, d):
    with np.load(path, allow_pickle=False) as data:
        fields = {k: data[k] for k in ('rise_K', 'joule_W', 'bounds', 'parent')}
        metadata = data['metadata']
        row = json.loads(metadata.tobytes())
        require(v24.fingerprint(metadata, *(fields[k] for k in sorted(fields))) == data['digest'].item(),
                'Damaged block checkpoint')
    kind = expected['kind']
    count = int((labels**2).sum())*(20//STEPS[kind])**2
    require(row['identity'] == expected and row['level'] == kind and row['status'] == 'converged'
            and row['conditions'] == v24.conditions(d) and row['current_A'] == 10.
            and row['limit_C'] == d['nonlinear']['tLimitC'] and row['peak_C'] < row['limit_C'],
            'Stale or failed nested-block trial')
    require(fields['bounds'].shape == (count, 4) and fields['parent'].shape == (count,)
            and all(fields[k].shape == (len(d['cu']), count) and fields[k].dtype == np.float64
                    and np.isfinite(fields[k]).all() for k in ('rise_K', 'joule_W'))
            and row['peak_C'] == float(fields['rise_K'].max()+d['ambient'])
            and abs(float(fields['joule_W'].sum())-row['copper_W']) <= GATES['projection_W'],
            'Incorrect block trial fields')
    require(row['mapping_error'] <= 1.e-12 and row['symmetry'] <= 1.e-12
            and row['max_neighbor_ratio'] <= 2. and row['max_projection_error_W'] <= GATES['projection_W']
            and max(row[k] for k in ('balance_W', 'residual_W', 'deferred_change_W')) <= GATES['balance_W']
            and row['max_dT_K'] <= d['nonlinear']['tolT'] and row['rel_dP'] <= d['nonlinear']['tolP']
            and row['linear']['solves'] == row['iterations'] == len(row['linear']['history']) and all(
                item['status'] == 0 and item['residual_W'] <= item['limit_W'] for item in row['linear']['history']),
            'Block energy or convergence audit failed')
    return fields, row


def study(folder, uniform, report, *, grid=None, tiny=False, **thresholds):
    from verify_v24_reference import identity, write_case
    import tempfile
    digest = v24.solver_digest()
    labels, baseline, info = pilot(uniform, tiny=tiny, **thresholds)
    report.update(status='unverified', formal_pass=False, solver_sha256=digest, pilot=info,
                  method='Nested rectangular blocks. Research-only 10 A diagnostic.', levels={})
    folder.mkdir(parents=True, exist_ok=True)
    values = {}
    for kind in ((grid,) if grid else STEPS):
        report['stage'] = kind
        path = folder / ('blocks-'+kind+'.npz')
        d = request(kind, tiny=tiny, rated=True)
        expected = dict(identity(kind, d, digest), mask_sha256=info['mask_sha256'],
                        pilot_solver_sha256=info['pilot_solver_sha256'])
        existing = path.is_file()
        if not existing:
            with tempfile.TemporaryDirectory(dir=folder) as tmp:
                candidate = Path(tmp) / path.name
                fields, row = one_level(labels, baseline[kind], kind, tiny)
                require(v24.solver_digest() == digest, 'Solver changed during trial')
                row.update(identity=expected)
                write_case(candidate, row, fields)
                del fields
                checked_stage(candidate, labels, expected, d)
                require(not path.exists(), 'Checkpoint appeared during trial')
                candidate.rename(path)
        values[kind], row = checked_stage(path, labels, expected, d)
        require(all(row[key] == baseline[kind][key] for key in
                    ('thermal_sha256', 'thermal_topology', 'dc_sha256', 'dc_topology', 'sources_W'))
                and abs(row['capacity_J_K']/baseline[kind]['capacity_J_K']-1.) <= GATES['capacity_relative'],
                'Checkpoint geometry, loads or heat capacity differ from the uniform pilot')
        report['levels'][kind] = dict(row, resumed=existing)
        gc.collect()
    if not grid:
        report['comparison'] = compare(labels, report['levels'], values)
    require(v24.solver_digest() == digest, 'Solver changed during block study')
    report.update(status='diagnostic_only', stage='complete')


def check_flux():
    """Exact affine patch test across every allowed transition in both axes."""
    from pcbthermal import fvm
    widths = np.array([1, 2, 3, 5, 10, 10, 5, 3, 2, 1], dtype=np.int32)
    labels = np.minimum(widths[:, None], widths[None, :])
    for kind in STEPS:
        mesh = rectangle_grid(labels, kind)
        i, j, axis = mesh.faces.T
        g = 2.*mesh.width/(mesh.delta[i, axis]+mesh.delta[j, axis])
        correction = deferred_flux(mesh, g[None, :])
        K = sparse.csr_matrix((np.r_[g, g, -g, -g], (np.r_[i, j, i, j], np.r_[i, j, j, i])),
                              shape=(mesh.n, mesh.n))
        for a in range(2):
            field = mesh.centers[:, a]
            positive = mesh.bounds[:, a+2] == mesh.owner.shape[1-a]
            negative = mesh.bounds[:, a] == 0
            expected = mesh.delta[:, 1-a]*(positive.astype(int)-negative.astype(int))
            np.testing.assert_allclose(K @ field-correction(field), expected, atol=1.e-11, rtol=0.)
        # With no transitions and no barrels, the original two-layer strip
        # and the block method retain the same laminate and face resistances.
        d = request(kind, rated=True, tiny=True)
        problem, _ = engine.board(d, artwork={})
        problem.vias = []
        uniform = rectangle_grid(np.ones((8, 16), dtype=np.int32), kind)
        original = fvm.Network(problem, *uniform.shape[::-1])
        report = {}
        block = assemble(problem, uniform, copper.CopperSource.of(problem), report)
        require(abs(original.K-block.K).max() <= 1.e-8*abs(original.K).max(),
                'Regular no-via assembly changed')
        np.testing.assert_allclose(original.g_amb.ravel(), block.ground, rtol=1.e-12, atol=1.e-15)
        np.testing.assert_allclose(original.C.sum(), report['capacity_J_K'], rtol=1.e-12, atol=0.)


def self_test():
    import tempfile
    from verify_v24_ampacity import solve
    from verify_v24_reference import identity, write_case
    check_flux()
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        for kind in STEPS:
            d = request(kind, rated=True, tiny=True)
            row = dict(identity=identity(kind, d, v24.solver_digest()))
            values = {}
            values['rise_K'] = solve(d, kind, row, components=values)
            row['status'] = 'complete'
            write_case(root / (kind+'.npz'), row, values)
        out = {}
        study(root, root, out, tiny=True)
        fine, coarse = out['levels']['fine'], out['levels']['coarse']
        require(fine['n_vias'] == coarse['n_vias'] == 2 and coarse['iterations'] > 1
                and coarse['control_volumes']*4 == fine['control_volumes']
                and out['status'] == 'diagnostic_only' and not out['formal_pass']
                and out['comparison']['macro']['maximum_K'] < out['pilot']['comparison']['maximum_K']
                and out['comparison']['macro']['native_peak_K'] < out['pilot']['comparison']['native_peak_K'],
                'No measured benefit on the two-via board')
        study(root, root, out, tiny=True)
        require(all(row['resumed'] for row in out['levels'].values()), 'No stage reuse')
        try:
            study(root, root, {}, tiny=True, density=True)
        except v24.Unverified as exc:
            require('Stale' in str(exc), 'Unexpected checkpoint failure')
        else:
            raise AssertionError('Changed block map accepted old trial')
        print('Tiny coupled nested-block pair and stage protection passed', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--pilot', type=Path, help='Audited uniform 10 A checkpoints from verify_v24_ampacity.py')
    parser.add_argument('--stages', type=Path, help='Store or reuse audited block trials in this directory')
    parser.add_argument('--grid', choices=STEPS)
    parser.add_argument('--density', action='store_true', help='Extra split on selected source and high-error blocks')
    parser.add_argument('--report', type=Path)
    parser.add_argument('--self-test', action='store_true')
    args = parser.parse_args()
    if args.self_test or len(sys.argv) == 1:
        self_test()
    else:
        if not (args.pilot and args.stages and args.report):
            parser.error('--pilot, --stages and --report are required')
        out = {}
        with args.report.open('x', encoding='utf-8') as stream:
            try:
                study(args.stages, args.pilot, out, grid=args.grid, density=args.density)
            except (v24.Unverified, memory.MemoryGuardError, MemoryError) as exc:
                out.update(status='unverified', formal_pass=False,
                           budget_refused=isinstance(exc, (memory.MemoryGuardError, MemoryError)),
                           reason=str(exc) or type(exc).__name__)
                print(out['reason'], file=sys.stderr)
                sys.exit(2)
            except Exception as exc:
                out.update(status='unverified', formal_pass=False, reason=str(exc))
                raise
            finally:
                json.dump(out, stream, indent=2, allow_nan=False, ensure_ascii=False)
