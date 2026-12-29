"""Uniform whole-board control for the independent V24 block discretization.

    python -B solver/verify_v24_uniform.py --pitch-um 125 --current-A 35 --out DIR
    python -B solver/verify_v24_uniform.py --self-test

Each new directory contains report.json, fields.npz and SHA256SUMS.txt.
A trial starts at ambient for 0 A, 10 A and optionally one more fixed current.
All thermal control volumes have exactly the same size. The original 25 um
artwork and 50 um DC network remain fixed, including at the odd 5-pixel pitch.
The full dielectric stack, barrel reduction and face integration use the block
operator. This is diagnostic evidence only, with no current search or V24 pass.
"""
import argparse
from contextlib import closing
import gc
import hashlib
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from types import SimpleNamespace as NS

import numpy as np
from scipy import sparse

from pcbthermal import memory, viawell
from source_pads import mark_envelopes
import verify_v24_accuracy as v24
import verify_v24_blocks as blocks
from verify_v24_accuracy import GATES, require
from verify_v24_ampacity import request, check_summary
from verify_v24_block_cg import BlockCG
from verify_v24_block_search import EndpointLoad, tracked_network
from verify_v24_reference import identity


# Number of pieces along one side of the indicated macro cell.
LAYOUT = {250: (2, 'coarse'), 125: (2, 'fine'), 100: (5, 'coarse'), 50: (5, 'fine')}
FIELDS = ('bounds', 'parent', 'mos_W', 'rise_K', 'joule_W')
SCHEMA = 'v24-uniform-1'


def currents(current):
    values = [0., 10.]
    if current is not None:
        require(math.isfinite(current) and 0. <= current <= 100., 'Fixed current must be in [0, 100] A')
        if current not in values:
            values.append(float(current))
    return values


def dimensions(d, pitch):
    require(pitch in LAYOUT, 'Unsupported uniform pitch')
    shape = [round(d[k]*1000/pitch) for k in ('height', 'width')]
    require(all(n % 2 == 0 and n*pitch == d[k]*1000 for n, k in zip(shape, ('height', 'width'))),
            'Uniform cells or PCG aggregates do not tile the board')
    return shape


def physical_audit(d, p, src, report):
    """Check heat capacity from raw copper totals, independent of FVM tiling."""
    b = p.board
    require(not p.heaters and not d.get('sourcePads') and len(d['sources']) == 6
            and b.layers == len(d['cu']) and len(p.vias) == (307 if d['width'] == 100. else 2)
            and np.allclose([b.width, b.height], [d['width']*.001, d['height']*.001], atol=1e-11, rtol=0),
            'Unexpected board geometry or sources')
    fill = np.array([src.raster(k).mean()/255. for k in range(b.layers)])
    copper = np.asarray(b.copper_thickness)*fill
    resin = b.slab_thicknesses()-copper
    capacity = (copper*b.materials.rho_copper*b.materials.cp_copper+resin*b.layer_laminate()[1]).sum()
    report.update(raw_capacity_J_K=float(capacity*b.width*b.height),
                  via_geometry_sha256=v24.fingerprint(np.array([(v.x, v.y, v.diameter) for v in p.vias])))

    # engine.prepare registers heaters for the via contact test. Injection
    # itself is exclusively through blocks.ports and is counted once.
    masks = viawell.rim_masks(p)

    def contacts():
        zones = viawell._zone_index(p, b.layers, masks)
        return np.array([viawell.rim_copper_shares(p, v, b.layers, zones, masks) for v in p.vias])

    bare = contacts()
    for name, layer, x, y, w, h, _ in d['sources']:
        p.add_heater(int(layer), 1, rect=(x-w/2, y-h/2, x+w/2, y+h/2), name=name)
    mark_envelopes(p, d)
    actual = contacts()
    report.update(via_rim_sha256=v24.fingerprint(actual), block_rim_sha256=v24.fingerprint(bare),
                  heater_rim_changes=int(np.count_nonzero(actual != bare)))


def compact_barrels(bare, parts, n, report):
    """Apply each g (w_i - w_j)(w_i - w_j)^T without expanding dense footprints."""
    from verify_v24_uniform_cg import CompactK
    cols, data, ptr = [], [], [0]
    expanded = 0
    for ids, _, weights, G in parts:
        require(ids.size and ids.min() >= 0 and ids.max() < n
                and (weights >= 0.).all() and abs(weights.sum()-1.) < 1.e-12
                and np.isfinite(G).all(), 'Invalid barrel contact')
        for i, j in zip(*np.nonzero(np.triu(G, 1) > 0)):
            cols.extend([ids+int(i)*n, ids+int(j)*n])
            v = math.sqrt(G[i, j])*weights
            data.extend([v, -v])
            ptr.append(ptr[-1]+2*len(ids))
            expanded += 4*len(ids)**2
    touched, local = np.unique(np.concatenate(cols).astype(np.int32), return_inverse=True)
    U = sparse.csr_matrix((np.concatenate(data), local.ravel().astype(np.int32), np.array(ptr, np.int32)),
                          shape=(len(ptr)-1, len(touched)))
    require(U.has_canonical_format and np.max(abs(U @ np.ones(len(touched)))) < 1.e-12,
            'Barrel matrix must preserve a constant field')
    report.update(base_nnz=int(bare.nnz), barrel_rows=U.shape[0], barrel_columns=U.shape[1],
                  barrel_nnz=int(U.nnz), expanded_barrel_terms=expanded,
                  nnz_definition='stored entries in XY/Z CSR plus compressed barrel factors')
    return CompactK(bare, touched, U)


def check_contacts(net, report):
    require(sorted(net.records) == list(range(report['n_vias'])), 'Missing contact records')
    actual = np.array([net.records[k][3] for k in range(report['n_vias'])])
    require(v24.fingerprint(actual) == report['via_rim_sha256'], 'Assembled contacts differ from the audit')


def compact_grid(d, p, src, circuit, report, start):
    """Same 50 um equations as the rectangular FVM. Only the storage and PCG change."""
    from verify_v24_uniform_grid import grid
    mesh, bare, ground, sheet = grid(p, src, 2, report)
    parts, records = blocks.well_footprints(p, mesh, sheet)
    del sheet
    ny, nx = report['shape']
    require((ny, nx) == mesh.shape and nx % 5 == 0 and ny % 5 == 0 and mesh.n == ny*nx
            and bare.shape[0] % mesh.n == 0 and bare.shape == (ground.size, ground.size)
            and ground.ndim == 1, 'Unsupported compact stack')
    K = compact_barrels(bare, parts, mesh.n, report)
    zero = np.broadcast_to(0., ground.shape)
    net = NS(K=K, ground=ground, correction=lambda state: zero, records=records,
             nl=K.shape[0]//mesh.n, n_board=p.board.layers)
    report.update(rows=int(K.shape[0]), nnz=int(K.nnz), n_vias=len(records))
    check_contacts(net, report)
    require(abs(report['capacity_J_K']/report['raw_capacity_J_K']-1.) < GATES['capacity_relative'],
            'Compact grid capacity differs from the raw copper and laminate')
    report['projection_budget'] = v24.check_room('uniform_50_projection', 32*K.shape[0]+96*1024**2)
    blocks.map_electrical(circuit, p, mesh, net, report)
    del mesh.owner
    # The 5x5 projection only defines a preconditioner. The physical equation
    # and the DC temperature feedback both operate on the full resolution.
    mesh.shape = (ny//5, nx//5)
    x = np.arange(nx, dtype=np.int32)//5
    y = np.arange(ny, dtype=np.int32)//5
    mesh.parent = (y[:, None]*mesh.shape[1]+x).ravel()
    fixed = blocks.fixed_inputs(d, mesh, net)
    report.update(control_volumes=mesh.n, max_neighbor_ratio=1., aggregation='5x5',
                  groups_per_layer=mesh.n//25, layers=net.n_board, stack_layers=net.nl,
                  assembly_s=perf_counter()-start-report['import_s'])
    print(report['rows'], 'rows,', report['nnz'], 'stored entries', flush=True)
    return circuit, mesh, net, fixed, slice(None)


def prepare(d, pitch, report, *, expanded_test=False):
    start = perf_counter()
    p, src, circuit = blocks.board_and_circuit(d, report)
    physical_audit(d, p, src, report)
    report['import_s'] = perf_counter()-start
    ny, nx = report['shape']
    count = ny*nx
    require(not expanded_test or count <= 20000, 'Expanded validation is restricted to the tiny board')
    if pitch == 50 and not expanded_test:
        return compact_grid(d, p, src, circuit, report, start)
    code, level = LAYOUT[pitch]
    labels = np.full((round(d['height']*2), round(d['width']*2)), code, dtype=np.int32)
    require(blocks.grid_size(labels, level) == (count, 1), 'Incorrect macro tiling')
    # Same conservative assembly guard as the nested solver. No change to
    # production grid admission or to the input cell used by the importers.
    report['assembly_budget'] = v24.check_room('v24_block_assembly', count*7*850+128*1024**2)
    print('Assembling', pitch, 'um,', count, 'uniform control volumes per layer', flush=True)
    mesh = blocks.rectangle_grid(labels, level)
    step = pitch//25
    require(mesh.n == count and mesh.scale == 1 and mesh.max_ratio == 1.
            and np.all(mesh.delta == step) and len(mesh.faces) == 2*count-ny-nx,
            'Nonuniform, incomplete or mis-scaled reference mesh')
    net = blocks.assemble(p, mesh, src, report)
    check_contacts(net, report)
    require(abs(report['capacity_J_K']/report['raw_capacity_J_K']-1.) < GATES['capacity_relative'],
            'Capacity differs from the input copper and laminate')
    blocks.map_electrical(circuit, p, mesh, net, report)
    order = mesh.owner[::step, ::step].flatten()
    del src, p, mesh.owner, mesh.faces, mesh.tangent_center, mesh.width, mesh.delta, mesh.exposed
    # PCG only. Pair across macro edges when a 0.5 mm macro has an odd
    # number of cells. This reduces the 100 um AMG setup to 1.75 M rows.
    report['parent_budget'] = v24.check_room('block_search_parents', count*144+32*1024**2)
    groups = count//4
    x, y = mesh.bounds[:, :2].T
    mesh.parent = (y//(2*step))*(nx//2)+x//(2*step)
    mesh.shape = (ny//2, nx//2)
    require(np.all(np.bincount(mesh.parent, minlength=groups) == 4), 'Incorrect 2x2 aggregation')
    fixed = blocks.fixed_inputs(d, mesh, net)
    report.update(control_volumes=count, max_neighbor_ratio=mesh.max_ratio,
                  aggregation='2x2', groups_per_layer=groups, layers=net.n_board, stack_layers=net.nl,
                  assembly_s=perf_counter()-start-report['import_s'])
    print(report['rows'], 'rows,', report['nnz'], 'nonzeros', flush=True)
    return circuit, mesh, net, fixed, order


def solve(d, pitch, report, values, *, expanded_test=False):
    prepared = prepare(d, pitch, report, expanded_test=expanded_test)
    return solve_prepared(d, report, values, *prepared, compact=pitch == 50 and not expanded_test)


def solve_prepared(d, report, values, circuit, mesh, net, fixed, order, *, compact=False, parent=None):
    """Run the same cold trials and endpoint audits for each independently prepared grid."""
    tracker = tracked_network(mesh, net, circuit)
    size = (len(values), net.n_board, mesh.n)
    # Hold all saved copper fields in FP64. No history vectors are recycled.
    report['output_budget'] = v24.check_room(
        'v24_uniform_fields', 16*math.prod(size)+8*net.n_board*mesh.n+24*mesh.n+32*1024**2)

    def board(a):
        return a.reshape(net.nl, -1)[:net.n_board]

    bounds = mesh.bounds[order]
    if parent is None:
        parent = (bounds[:, 1]//20)*round(d['width']*2)+bounds[:, 0]//20
    else:
        require(parent.shape == (mesh.n,), 'Invalid nested parent count')
        parent = parent[order]
    fields = dict(bounds=bounds, parent=parent, mos_W=np.ascontiguousarray(board(fixed.source)[:, order]),
                  rise_K=np.empty(size), joule_W=np.empty(size))
    linear = report['linear'] = {}
    gc.collect()
    report['rss_before_cg_bytes'] = memory.process_rss_bytes()
    if compact:
        from verify_v24_uniform_cg import CompactCG as solver_class
    else:
        solver_class = BlockCG
    with closing(solver_class(net.K, fixed.owner, report=linear)) as solver:
        for i, current in enumerate(values):
            start = perf_counter()
            first = linear['solves']
            niter = linear['iterations']
            row = {}
            load = EndpointLoad(circuit, dict(net=tracker), d, current, event_refine=False)
            theta, q = blocks.cold_trial(d, circuit, mesh, net, row, fixed, solver, current, endpoint=load)
            summary = load.summary(dict(nonlinear_log=dict(converged=True, status=row['status'])))
            check_summary(summary, d['nonlinear']['tLimitC'], d['width'], d['height'], net.n_board)
            require(row['peak_C'] == summary['peak_C'] and row['drop_mV'] == load.last_drop
                    and all(row['hot'][k] == summary['thermal_hotspot'][k] for k in row['hot']),
                    'Accepted hotspot or voltage differs from the endpoint')
            row.update(summary, seconds=perf_counter()-start, source_powers_W=fixed.powers.tolist(),
                       linear_solves=linear['solves']-first, linear_iterations=linear['iterations']-niter,
                       endpoint_projection_W=float(abs(q.sum()-load.last_power)))
            for name, state in (('rise_K', theta), ('joule_W', q)):
                for k, plane in enumerate(board(state)):
                    fields[name][i, k] = plane[order]
            report['trials'].append(row)
            print(f"{current:g} A, {row['peak_C']:.8f} C, {row['copper_W']:.9f} W copper, "
                  f"{row['linear_iterations']} CG iterations", flush=True)
            del load, theta, q, state, plane
    return fields


def audit_trial(d, report, fields, i, first, *, nested=False):
    row = report['trials'][i]
    cfg = d['nonlinear']
    check_summary(row, cfg['tLimitC'], d['width'], d['height'], len(d['cu']))
    rise, q = fields['rise_K'][i], fields['joule_W'][i]
    current, copper = row['current_A'], row['copper_W']
    hot = row['hot']
    if nested:
        # The nested field remains in native cell order. The trial also
        # selects the first maximum in that order, including exact ties.
        layer, cell = np.unravel_index(rise.argmax(), rise.shape)
        box = fields['bounds'][cell]
        x, y = (box[:2]+box[2:])*(.5*report['bounds_unit_mm'])
        require(layer+1 == hot['layer'], 'Wrong nested hotspot layer')
    else:
        pitch = report['pitch_um']/1000
        ix, iy = [int(hot[k]/pitch) for k in ('x_mm', 'y_mm')]
        ny, nx = report['shape']
        require(0 <= ix < nx and 0 <= iy < ny, 'Uniform hotspot outside board')
        x, y, cell = (ix+.5)*pitch, (iy+.5)*pitch, iy*nx+ix
    require(all(hot[k] == row['thermal_hotspot'][k] for k in hot)
            and math.isclose(hot['x_mm'], x, abs_tol=1.e-10, rel_tol=0)
            and math.isclose(hot['y_mm'], y, abs_tol=1.e-10, rel_tol=0)
            and rise[hot['layer']-1, cell] == rise.max()
            and row['peak_C'] == float(rise.max()+d['ambient']), 'Wrong native peak or location')
    require(0. <= row['max_dT_K'] <= cfg['tolT'] and 0. <= row['rel_dP'] <= cfg['tolP']
            and 0 < row['iterations'] == row['linear_solves'] <= cfg['maxIter']
            and row['projections'] == row['iterations']+1
            and 0. <= row['deferred_change_W'] <= (GATES['balance_W'] if nested else 0.)
            and 0. <= row['max_unbalanced_flux_W'] <= (GATES['projection_W'] if nested else 0.)
            and all(0. <= row[k] <= GATES['balance_W'] for k in ('balance_W', 'residual_W'))
            and all(0. <= row[k] <= GATES['projection_W'] for k in ('max_projection_error_W', 'endpoint_projection_W')),
            'Nonlinear, conservation or projection checks failed')
    stop = first+row['linear_solves']
    history = report['linear']['history'][first:stop]
    require(len(history) == row['linear_solves'] and row['linear_iterations'] == sum(h['iterations'] for h in history)
            and all(h['status'] == 0 and 0. <= h['residual_W'] <= h['limit_W'] for h in history),
            'Invalid linear solve or CG residual')
    require(row['source_powers_W'] == [s[-1] for s in d['sources']]
            and copper >= 0. and abs(q.sum()-copper) <= GATES['projection_W']
            and row['drop_mV'] == row['max_drop_mV']
            and math.isclose(copper, current*row['drop_mV']/1000, abs_tol=1.e-12, rel_tol=1.e-7)
            and (current != 0. or copper == row['drop_mV'] == 0.), 'Wrong power or voltage')
    layers = row['layers']
    require(len(layers) == report['stack_layers']
            and abs(sum(r['ambient_W'] for r in layers)-report['sources_W']-copper) <= GATES['balance_W'],
            'Unbalanced stack heat loss')
    for name, a in (('mos_W', fields['mos_W']), ('joule_W', q)):
        plane = np.array([r[name] for r in layers])
        require(np.allclose(plane[:len(a)], a.sum(axis=1), atol=GATES['projection_W'], rtol=0.)
                and not plane[len(a):].any(), 'Incorrect power distribution across the stack')
    return stop


def validate(d, pitch, report, fields, *, tiny):
    ny, nx = dimensions(d, pitch)
    n, layers = ny*nx, len(d['cu'])
    values = [t['current_A'] for t in report['trials']]
    require(values == currents(report['extra_current_A']) and report['schema'] == SCHEMA
            and report['status'] == 'complete' and report['formal_pass'] is False
            and report['ampacity_verified'] is False and report['tiny'] is tiny
            and report['pitch_um'] == pitch and report['shape'] == [ny, nx]
            and report['bounds_unit_mm'] == report['thermal_pixel_mm'] == d['rasterMM'] == .025
            and report['dc_pixel_mm'] == v24.DC_MM and report['cell_mm'] == [pitch*.001]*2
            and report['gates'] == GATES and report['request_sha256'] == v24.request_digest(d)
            and report['board_sha256'] == (None if tiny else v24.BOARD_SHA)
            and report['solver_sha256'] == v24.solver_digest() and report['conditions'] == v24.conditions(d),
            'Stale or incompatible uniform reference')
    require(report['n_vias'] == (2 if tiny else 307) and report['connectivity']['scale'] == 2
            and report['layers'] == layers and report['control_volumes'] == n
            and report['max_neighbor_ratio'] == 1. and report['stack_layers'] == (2 if tiny else 7)
            and report['rows'] == n*report['stack_layers'] and report['n_faces'] == 2*n-ny-nx
            and 0. < report['minimum_W_K'] <= report['maximum_W_K']
            and all(0. <= report[k] <= 1.e-12 for k in (
                'mapping_error', 'symmetry', 'constant_defect_W', 'copper_area_error_fraction'))
            and report['raw_capacity_J_K'] > 0.
            and abs(report['capacity_J_K']/report['raw_capacity_J_K']-1.) < GATES['capacity_relative'],
            'Unexpected thermal stack, conductance, capacity or mapping')
    linear = report['linear']
    factor = 5 if pitch == 50 else 2
    method = 'jacobi_pcg' if report['rows'] < 4096 else 'block_amg_pcg'
    if pitch == 50:
        method = 'compact_amg_pcg'
        require(report['nnz'] == report['base_nnz']+report['barrel_nnz']
                and report['barrel_rows'] > 0 and report['barrel_columns'] > 0
                and 0 < report['barrel_nnz'] <= report['expanded_barrel_terms'],
                'Invalid compressed barrel storage')
    require(linear['rows'] == report['rows'] and linear['nnz'] == report['nnz']
            and linear['coarse_rows']*factor**2 == report['rows']
            and report['aggregation'] == f'{factor}x{factor}'
            and linear['method'] == method
            and linear['iterations'] == sum(t['linear_iterations'] for t in report['trials']),
            'Invalid PCG setup or history')
    bounds, parent = fields['bounds'], fields['parent']
    require(bounds.shape == (n, 4) and parent.shape == (n,) and bounds.dtype == parent.dtype == np.int32,
            'Incorrect bounds or parent layout')
    y, x = np.divmod(np.arange(n, dtype=np.int32), nx)
    span = pitch//25
    require(np.all(bounds[:, 0] == x*span) and np.all(bounds[:, 1] == y*span)
            and np.all(bounds[:, 2:] == bounds[:, :2]+span)
            and np.all(parent == y*span//20*round(d['width']*2)+x*span//20),
            'Missing, overlapping or misordered cells')
    for key in ('mos_W', 'rise_K', 'joule_W'):
        shape = (layers, n) if key == 'mos_W' else (len(values), layers, n)
        a = fields[key]
        require(a.dtype == np.float64 and a.shape == shape and np.isfinite(a).all() and a.min() >= 0.,
                f'Invalid {key} precision, dimensions or values')
    require(abs(fields['mos_W'].sum()-report['sources_W']) <= GATES['projection_W']
            and report['sources_W'] == sum(r[-1] for r in d['sources']), 'Wrong fixed device input')
    first = 0
    for i in range(len(values)):
        first = audit_trial(d, report, fields, i, first)
    require(first == linear['solves'] == len(linear['history']), 'Unexpected additional CG solves')


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024**2), b''):
            h.update(chunk)
    return h.hexdigest()


def checksums(folder):
    return ''.join(f'{digest(folder/name)}  {name}\n' for name in ('report.json', 'fields.npz'))


def read_case(directory, pitch, *, tiny=False):
    """Read a single lane from this exact solver revision. Never trust pickled data."""
    from zipfile import ZipFile
    folder = Path(directory)
    d = request('fine', rated=True, tiny=tiny)
    ny, nx = dimensions(d, pitch)
    require((folder/'SHA256SUMS.txt').read_text(encoding='ascii') == checksums(folder),
            'Uniform output file checksum mismatch')
    report = json.loads((folder/'report.json').read_text(encoding='utf-8'))
    path = folder/'fields.npz'
    require(report['fields_sha256'] == digest(path), 'Report refers to another field archive')
    size = nx*ny*(20+8*len(d['cu'])*(1+2*len(currents(report['extra_current_A']))))
    v24.check_room('v24_uniform_read', 2*size+32*1024**2)
    with ZipFile(path) as z:
        require(sorted(z.namelist()) == sorted(k+'.npy' for k in FIELDS)
                and sum(info.file_size for info in z.infolist()) <= size+4096, 'Incorrect archive layout')
    with np.load(path, allow_pickle=False) as data:
        fields = {k: data[k] for k in FIELDS}
    validate(d, pitch, report, fields, tiny=tiny)
    return report, fields


def run(directory, pitch, *, current=None, tiny=False):
    """Solve and verify one uniform grid. Refuse to overwrite any directory."""
    values = currents(current)
    d = request('fine', rated=True, tiny=tiny)
    shape = dimensions(d, pitch)
    folder = Path(directory)
    folder.mkdir(parents=True, exist_ok=False)
    start = perf_counter()
    report = identity('uniform', d, v24.solver_digest())
    if tiny:
        report['board_sha256'] = None
    report.update(schema=SCHEMA, tiny=tiny, pitch_um=pitch, shape=shape, cell_mm=[pitch*.001]*2,
                  bounds_unit_mm=.025, extra_current_A=current, formal_pass=False, ampacity_verified=False,
                  model='block_fvm_uniform', parent_pitch_mm=.5, order='trial,layer,y-up,x-fast',
                  method='ambient_cold_start', budget_bytes=int(memory.desktop_budget_bytes()))
    fields = solve(d, pitch, report, values)
    gc.collect()
    report.update(seconds=perf_counter()-start, peak_rss_bytes=memory.peak_rss_bytes(), status='complete')
    validate(d, pitch, report, fields, tiny=tiny)
    with (folder/'fields.npz').open('xb') as stream:
        np.savez_compressed(stream, **fields)
    del fields
    report.update(fields_sha256=digest(folder/'fields.npz'))
    (folder/'report.json').write_text(json.dumps(report, ensure_ascii=False, allow_nan=False, indent=2)+'\n',
                                      encoding='utf-8')
    (folder/'SHA256SUMS.txt').write_bytes(checksums(folder).encode('ascii'))
    return read_case(folder, pitch, tiny=tiny)


def self_test():
    from verify_v24_block_faces import conductance

    # A 125 um cell spans five artwork pixels. Two half pixels close the
    # centre-to-centre strip. The exact series sum distinguishes a shift.
    raw = np.tile(np.array([0, 0, 255, 0, 128, 192, 255, 16, 0, 0], dtype='u1'), (5, 1))
    bounds = np.array([[0, 0, 10, 10], [10, 0, 20, 10]])
    actual, = conductance(raw, bounds, np.array([[0, 1, 0]]), [.005, .005], .02)
    expected = 5./np.sum(np.array([.5, 1., 1., 1., 1., .5])/(.005+.02*raw[0, 2:8]/255))
    require(math.isclose(actual, expected, rel_tol=1.e-12), 'Clipped 125 um face shifted or resampled')
    require(currents(None) == currents(0.) == currents(10.) == [0., 10.], 'Duplicated or missing current')
    capacities, fingerprints = [], set()
    with TemporaryDirectory(prefix='v24-uniform-') as temp:
        for pitch in LAYOUT:
            path = Path(temp)/str(pitch)
            report, fields = run(path, pitch, tiny=True, current=35.)
            capacities.append(report['capacity_J_K'])
            fingerprints.add(tuple(report[k] for k in (
                'solver_sha256', 'request_sha256', 'dc_sha256', 'thermal_sha256', 'via_rim_sha256')))
            require(report['trials'][0]['exceeded'] is False and report['trials'][-1]['exceeded'] is True
                    and not fields['joule_W'][0].any(), 'Incorrect test fixture, background or limit')
            require(all(face['partial_windows' if pitch == 125 else 'whole_windows'] > 0
                        for face in report['faces_by_layer']), 'Missing mixed-face exercise')
        require(len(fingerprints) == 1 and np.ptp(capacities)/capacities[0] < GATES['capacity_relative'],
                'Changed physical inputs between uniform grids')
        # Check the full coupled solution against the expanded via stamps,
        # alternate ordering and 2x2 aggregates on the same 50 um fixture.
        d = request('fine', tiny=True, rated=True)
        expanded = dict(trials=[], shape=dimensions(d, 50))
        reference = solve(d, 50, expanded, currents(35.), expanded_test=True)
        for key, tol in dict(bounds=0., parent=0., mos_W=1.e-14, rise_K=1.e-6, joule_W=1.e-10).items():
            np.testing.assert_allclose(reference[key], fields[key], rtol=0., atol=tol)
        require(expanded['via_rim_sha256'] == report['via_rim_sha256']
                and expanded['nnz'] > report['nnz'], 'Expected identical contacts and reduced storage')
        fields['bounds'][0, 0] += 1
        try:
            validate(request('fine', tiny=True, rated=True), pitch, report, fields, tiny=True)
        except v24.Unverified as exc:
            require('misordered' in str(exc), 'Unexpected validation failure')
        else:
            raise AssertionError('Changed control volume was accepted')
        with (path/'fields.npz').open('ab') as stream:
            stream.write(b'!')
        try:
            read_case(path, pitch, tiny=True)
        except v24.Unverified as exc:
            require('checksum' in str(exc), 'Unexpected validation failure')
        else:
            raise AssertionError('Changed archive was accepted')
    print('V24 uniform self-test passed on four generated two-layer grids.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--self-test', action='store_true', help='Run the small generated-board checks only')
    parser.add_argument('--pitch-um', type=int, choices=tuple(LAYOUT))
    parser.add_argument('--current-A', type=float, help='Optional fixed current in [0, 100] A, appended to 0 and 10 A')
    parser.add_argument('--out', type=Path, help='New output directory for this pitch')
    args = parser.parse_args()
    if args.pitch_um is None and args.out is None and args.current_A is None:
        self_test()
        return
    if args.self_test or args.pitch_um is None or args.out is None:
        parser.error('Use --self-test alone or specify both --pitch-um and --out')
    if args.current_A is not None and not 0. <= args.current_A <= 100.:
        parser.error('--current-A must be in [0, 100] A')
    report, _ = run(args.out, args.pitch_um, current=args.current_A)
    print(json.dumps({k: report[k] for k in (
        'pitch_um', 'rows', 'nnz', 'capacity_J_K', 'heater_rim_changes', 'seconds', 'peak_rss_bytes',
        'fields_sha256', 'formal_pass', 'ampacity_verified')}, allow_nan=False), flush=True)


if __name__ == '__main__':
    main()
