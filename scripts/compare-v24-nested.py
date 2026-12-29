"""Read-only comparison of matched 10 A fields and independent BLDC brackets.

The smart archive contains a conservative 0.25 mm field and native extrema,
but no per-leaf field, geometry or Joule array. No solver is run here.
"""
import argparse
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import sys
import tempfile

import numpy as np

MATCHED_RUN = 52581032856
# The audit at f72264600ee03ab437882f15d719c0f53ef5a697, LF or Windows checkout.
AUDITS = {'8f2f1d87e6b4f8e4f1eaa5102bfbc92e26e5195c8cbe70b9fda3df524abe61ce',
          '95bea490625f2bdf349ce1d1d8068bdb3d5f179214340a432cee059950c71bd2'}
KINDS = ('coarse', 'fine')
SHAPE = (4, 400, 400)
GRAPHS = ('dc_pixel_mm', 'dc_sha256', 'dc_topology', 'dc_nodes', 'dc_branches',
          'connectivity', 'thermal_pixel_mm', 'thermal_sha256', 'thermal_topology', 'sources_W')


def check(condition, message):
    if not condition:
        raise ValueError(message)


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def setup(root):
    global cold, amp, blocks, ref, v24, gates
    path = Path(__file__).with_name('verify-v24-cold.py')
    check(sha(path) in AUDITS, 'Unexpected audit script')
    spec = importlib.util.spec_from_file_location('original_cold', path)
    cold = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cold)
    cold.pin(root.resolve())
    import verify_v24_ampacity as amp
    import verify_v24_accuracy as v24
    import verify_v24_reference as ref
    import verify_v24_blocks as blocks
    gates = v24.GATES
    cold.np, cold.blocks, cold.v24 = np, blocks, v24
    check(v24.solver_digest() == cold.SOLVER, 'Wrong imported solver')


def load(path, digest=None):
    def unique(pairs):
        result = dict(pairs)
        check(len(result) == len(pairs), f'Duplicate key in {path.name}')
        return result

    raw = path.read_bytes()
    check(digest is None or hashlib.sha256(raw).hexdigest() == digest, f'Bad SHA256 for {path.name}')
    obj = json.loads(raw, object_pairs_hook=unique)
    json.dumps(obj, allow_nan=False)
    return obj


def close(a, b):
    return math.isclose(a, b, rel_tol=1.e-12, abs_tol=1.e-12)


def common_input(row, baseline):
    for key in GRAPHS:
        check(row[key] == baseline[key], f'Changed {key}')
    check(row['connectivity'] == dict(matched_islands=47, scale=2, selected_vias=21)
          and row['thermal_pixel_mm'] == .025 and row['dc_pixel_mm'] == .05
          and row['sources_W'] == 6. and row['capacity_J_K'] > 0
          and abs(row['capacity_J_K']/baseline['capacity_J_K']-1) <= gates['capacity_relative'],
          'Wrong topology, raster, load or capacity')
    check(len(row['probes_K']) == 6 and np.isfinite(row['probes_K']).all()
          and 0 <= row['mapping_error'] <= 1.e-10
          and 0 <= row['max_projection_error_W'] <= gates['projection_W'],
          'Missing probes or non-conservative power projection')


def check_power(t, *, nested):
    current, w, drop = t['current_A'], t['copper_W'], t['drop_mV']
    check(t['source_powers_W'] == [1.]*6 and t['projections'] > 0 and t['iterations'] > 0
          and max(abs(t[k]) for k in ('balance_W', 'residual_W', 'deferred_change_W')) <= gates['balance_W']
          and 0 <= t['max_projection_error_W'] <= gates['projection_W']
          and math.isclose(w, current*drop/1000., abs_tol=1.e-12, rel_tol=1.e-7)
          and (w == drop == 0. if current == 0. else w > 0. and drop > 0.),
          f'Failed thermal or circuit balance at {current} A')
    if nested:
        check(t['projections'] == t['iterations']+1 and 0 <= t['max_dT_K'] <= 1.e-6
              and 0 <= t['rel_dP'] <= 1.e-8 and 0 <= t['max_unbalanced_flux_W'] <= gates['projection_W']
              and abs(sum(layer['ambient_W'] for layer in t['layers'])-6.-w) <= gates['balance_W']
              and abs(sum(layer['joule_W'] for layer in t['layers'])-w) <= gates['projection_W']
              and abs(sum(layer['mos_W'] for layer in t['layers'])-6.) <= gates['projection_W'],
              f'Failed nested convergence or layer balance at {current} A')
    else:
        check(abs(t['input_W']-6.-w) <= gates['balance_W'], 'Incorrect total input')


def audit_trials(row, *, nested, prefix=False):
    trials = row['trials']
    check([t['current_A'] for t in trials[:2]] == [0., 10.] and len(trials) <= 32,
          'Missing 0 or 10 A trial')
    for t in trials:
        amp.check_summary(t, 150., 100., 100., 4)
        check_power(t, nested=nested)
        if nested:
            check(t['linear_solves'] == t['iterations']
                  and 0 <= t['endpoint_projection_W'] <= gates['projection_W']
                  and all(t['hot'][k] == t['thermal_hotspot'][k] for k in ('layer', 'x_mm', 'y_mm')),
                  'Nested endpoint or hotspot mismatch')
        elif row['requested_mesh'] == 'smart':
            info = t['preconditioner']
            check(info['method'] == 'amg' and info['smoother'] == 'aggregation'
                  and info['aggregation']['rows'] == row['thermal_rows'] and not info.get('fallback'),
                  'Unexpected smart preconditioner')
    if nested:
        cold.audit_linear(row['linear'], trials)
        check(abs(row['fixed_device_W']-6.) <= gates['projection_W'] and row['history_enabled'] is True
              and row['limit_C'] == 150. and row['settings'] == dict(max_A=100., max_trials=32, tolerance_A=.01),
              'Wrong search settings')
    else:
        rated = trials[1]
        check(row['search_trials'] == len(trials) and row['hotspot'] == rated['thermal_hotspot']
              and all(row[k] == rated[k] for k in ('copper_W', 'drop_mV', 'peak_C'))
              and row['projections'] == sum(t['projections'] for t in trials)
              and row['max_projection_error_W'] == max(t['max_projection_error_W'] for t in trials),
              'Inconsistent trial count, 10 A measurement or projections')
    if prefix:
        check(len(trials) == 2, 'Expected exactly the cold prefix')
        return
    interval = row['ampacity']
    bounds = dict(status=row['search_status'], trials=trials, lower_A=interval['lower_A'],
                  upper_A=interval['upper_A'], allowable_A=interval['lower_A'],
                  first_exceeded=interval['upper_event'], reason='archive')
    check(amp.checked_interval(bounds) == interval, 'Mismatched search endpoints')


def matched_field(path, digest, shape=SHAPE):
    with path.open('rb') as stream:
        a = np.load(stream, allow_pickle=False)
        check(not stream.read(1) and a.shape == shape and a.dtype == np.float64
              and np.isfinite(a).all() and v24.fingerprint(a) == digest, 'Wrong 10 A field or checksum')
    return a


def read_matched(folder, fields, hashes):
    comparison = load(folder/'comparison.json')
    check(comparison['status'] == 'diagnostic_only' and comparison['formal_pass'] is False
          and comparison['ampacity_verified'] is False and comparison['solver_sha256'] == cold.SOLVER
          and comparison['gates'] == gates and comparison['rated_only'] is False
          and comparison['independent_reference_stable'] is None, 'Invalid matched report')
    hashes['comparison.json'] = sha(folder/'comparison.json')
    rows, values = {}, {}
    for key in ('smart', 'fine'):
        path, npy = folder/f'{key}.json', fields/f'{key}.npy'
        meta = load(path)
        hashes[path.name], hashes[npy.name] = sha(path), sha(npy)
        d = amp.request(key)
        if key == 'smart':
            d['electrical']['adaptive_mesh']['aggregate_steady'] = True
        check(meta == comparison['cases'][key] and meta['grid'] == key and meta['status'] == 'complete'
              and meta['formal_pass'] is False and meta['rated_only'] is False
              and meta['solver_sha256'] == cold.SOLVER and meta['request_sha256'] == v24.request_digest(d),
              f'Wrong {key} solver, study or request')
        row = rows[key] = meta['case']
        a = values[key] = matched_field(npy, meta['field_sha256'])
        check(row['conditions'] == v24.conditions(d) and row['requested_mesh'] == key
              and row['requested_adaptive'] == d['electrical']['adaptive_mesh']
              and row['status'] == 'complete' and row['peak_C'] >= a.max()+d['ambient']-1.e-10,
              'Missing physical input or inconsistent native peak')
        audit_trials(row, nested=False)
        if key == 'smart':
            mesh = row['adaptive']
            check(row['mesh'] == 'quadtree' and row['unresolved_islands'] == 0
                  and row['extra_level'] >= row['required_extra_level'] and not mesh.get('budget_fallback')
                  and all(mesh[k] for k in ('compact_steady', 'aggregate_steady', 'anchors_preserved'))
                  and row['preconditioner'] == row['trials'][-1]['preconditioner'],
                  'Smart mesh or solver changed')
        else:
            check(row['mesh'] == 'full_fine' and row['cell_mm'] == [.25]*2 and row['shape'] == [400, 400]
                  and row['peak_C'] == float(a.max()+d['ambient']), 'Unexpected matched uniform grid')
    common_input(rows['smart'], rows['fine'])
    metrics = v24.compare(rows['smart'], rows['fine'], values['smart'], values['fine'])
    keys = ('maximum_K', 'native_peak_K', 'capacity_relative', 'current_worst_relative')
    check(comparison['criteria'] == {k: metrics[k] <= gates[k] for k in keys}
          and all((close(v, comparison['comparison'][k]) if isinstance(v, float)
                   else comparison['comparison'][k] == v) for k, v in metrics.items()),
          'Matched arrays do not reproduce the reported comparison')
    return rows, values


def evidence(folder, name, hashes):
    index = folder/f'sha-{name}.json'
    listing = load(index)
    hashes[folder.name] = {index.name: sha(index), **listing}
    check(set(listing) == {p.name for p in folder.glob('*.json') if p != index}
          and all(isinstance(s, str) and len(s) == 64 for s in listing.values()),
          f'Incomplete JSON set in {folder.name}')
    return {file: load(folder/file, digest) for file, digest in listing.items()}


def audit_cold(result, phase, grid, index):
    check(result['status'] == 'diagnostic_only' and result['formal_pass'] is False
          and result['ampacity_verified'] is False and result['phase'] == phase
          and result['source_run'] == cold.RUN and result['board_sha256'] == cold.BOARD
          and result['solver'] == cold.SOLVER and result['commit'] == cold.PIN
          and result['gates'] == gates and result['audit'] == index['audit']
          and result['target'] == index['target'] and result['grid'] == grid, 'Wrong COLD evidence')


def audit_replay(result, rated, values, *, prefix):
    check(result['original_field_sha256'] == cold.field_digest(values), 'Wrong native field')
    audit_trials(result, nested=True, prefix=prefix)
    t = result['trials'][1]
    replay = result['rated_check']
    check(replay['exact_bounds'] is replay['exact_parent'] is replay['same_hotspot'] is True
          and replay['native_samples'] == values['rise_K'].size
          and replay['rated_hot'] == replay['replay_hot'] == rated['hot'] == t['hot']
          and replay['tolT_K'] == 1.e-6 and replay['joule_rtol'] == 1.e-8
          and replay['joule_atol_W'] == gates['projection_W']
          and abs(rated['peak_C']-t['peak_C']) == replay['peak_difference_K'] <= replay['tolT_K']
          and all(math.isclose(rated[key], t[key], rel_tol=1.e-8, abs_tol=1.e-12)
                  for key in ('drop_mV', 'copper_W')), 'Failed 10 A prefix')
    layers = replay['layers']
    check([layer['layer'] for layer in layers] == [1, 2, 3, 4]
          and replay['maximum_K'] == max(r['maximum_K'] for r in layers)
          and replay['max_joule_difference_W'] == max(r['maximum_W'] for r in layers)
          and all(0 <= r['maximum_K'] <= replay['tolT_K']
                  and 0 <= r['maximum_W'] <= replay['joule_atol_W']+replay['joule_rtol']*abs(q).max()
                  for r, q in zip(layers, values['joule_W'], strict=True)),
          'Incomplete four-layer prefix validation')


def archives(folder, output):
    hashes = output['sha256']
    root = folder/'cold-public-checkpoints'
    r4, added = root/'r4', root/'added'
    first = cold.manifest(r4)
    index = load(added/'manifest.json')
    target = index['target']
    check(target in (5, 6) and index['commit'] == cold.PIN and index['solver'] == cold.SOLVER
          and index['audit'] in AUDITS and index['source_run'] == cold.RUN
          and index['original'] == sha(r4/'manifest.json')
          and index['sha256'] == cold.extra_files(added, target)
          and set(index['sha256']) == {p.relative_to(added).as_posix() for p in added.rglob('*.npz')},
          'Incomplete or mismatched additional checkpoints')
    hashes['r4'] = {'manifest.json': index['original'], **first['sha256']}
    hashes['added'] = {'manifest.json': sha(added/'manifest.json'), **index['sha256']}
    prepare = evidence(folder/'cold-json-prepare', 'prepare', hashes)
    report = prepare['prepare.json']
    audit_cold(report, 'prepare', None, index)
    check(report['additional'] == index, 'Different checkpoint manifest')
    output.update(target=target, audit_sha256=index['audit'])

    # Offline inspection never reuses a solved state. Require one consistent
    # Windows producer environment across *all* NPZ identities. Local readers
    # need no MKL/Pardiso. All other identity fields come from the pinned source.
    with np.load(r4/'uniform/coarse.npz', allow_pickle=False) as data:
        versions = json.loads(data['metadata'].tobytes())['identity']['versions']
    check(set(versions) == {'numpy', 'scipy', 'pyamg', 'pypardiso', 'mkl'}
          and versions['pyamg'] == '5.4.1' and versions['pypardiso'] == '0.4.7'
          and versions['mkl'] == '2025.3.1' and np.lib.NumpyVersion(versions['numpy']) >= '1.26.0'
          and np.lib.NumpyVersion(versions['scipy']) >= '1.11.0', 'Wrong Windows dependencies')
    requests = {k: amp.request(k, rated=True) for k in KINDS}
    identities = {k: ref.identity(k, d, cold.SOLVER) for k, d in requests.items()}
    output.update(producer_packages=versions, reader_packages=identities['coarse']['versions'])
    pilot, initial = {}, {}
    for k, d in requests.items():
        identities[k]['versions'] = versions
        pilot[k], initial[k] = ref.read_case(r4/'uniform'/f'{k}.npz', identities[k], d, amp.check_summary)
    labels, info = blocks.marks(initial['coarse'], initial['fine'])
    split = previous = None
    for number, directory in enumerate(cold.paths(r4, added, target), 1):
        rows, values = {}, {}
        for k in KINDS:
            expected = dict(identities[k], pilot_solver_sha256=cold.SOLVER, mask_sha256=info['mask_sha256'])
            if previous is not None:
                expected.update(refinement=previous, mask_sha256=previous['mask_sha256'])
            values[k], rows[k] = blocks.checked_stage(directory/f'blocks-{k}.npz', labels, expected,
                                                      requests[k], split)
            blocks.check_fixture(rows[k], pilot[k])
        if number >= 4:
            pair = blocks.compare(labels, rows, values)
            saved = report['rounds'][str(number)]
            check(saved['peaks_C'] == [rows[k]['peak_C'] for k in KINDS]
                  and pair['within_thresholds'] is saved['comparison']['within_thresholds']
                  and pair['within_thresholds'] is (number == target)
                  and all(close(pair[s]['maximum_K'], saved['comparison'][s]['maximum_K'])
                          for s in ('macro', 'nested')), 'Invalid reference gate or stopping round')
        if number == target:
            break
        labels, split, _, detail = blocks.refine_regions(labels, values, threshold=.8, existing=split)
        if number >= 4:
            plan = saved['next']
            check(plan['actual_refinement'] is True and plan['mask_sha256'] == detail['mask_sha256']
                  and plan['split_sha256'] == detail['split_sha256']
                  and plan['expected_fine_rows'] == 7*blocks.grid_size(labels, 'fine', split)[0],
                  'Refinement plan differs from actual geometry')
        if previous is None:
            detail.update(first_solver_sha256=cold.SOLVER, first_mask_sha256=info['mask_sha256'])
        else:
            detail.update(previous=previous, previous_solver_sha256=cold.SOLVER,
                          close_gaps=True, extra_collar=1, split_all_above_K=gates['maximum_K'])
        previous = detail
    # The fine rectangles are checked as the exact four children by blocks.compare.
    # Rebuild only the coarse *geometry* to rule out overlaps with cancelling area.
    mesh = blocks.rectangle_grid(labels, 'coarse', split)
    check(all(np.array_equal(getattr(mesh, key), values['coarse'][key]) for key in ('bounds', 'parent')),
          'Wrong coarse partition')
    del mesh
    for k in KINDS:
        row, field = rows[k], values[k]
        layer, i = np.unravel_index(field['rise_K'].argmax(), field['rise_K'].shape)
        b = field['bounds'][i]
        x, y = (b[:2]+b[2:])*(.5*row['bounds_unit_mm'])
        check(row['n_vias'] == 307 and row['hot']['layer'] == layer+1 and close(x, row['hot']['x_mm'])
              and close(y, row['hot']['y_mm']) and abs(row['max_unbalanced_flux_W']) <= gates['projection_W'],
              'Incorrect via count, native hotspot or flux')
        prefix = prepare[f'prefix-{k}.json']
        search = evidence(folder/f'cold-json-search-{k}', k, hashes)[f'search-{k}.json']
        for phase, record in (('prefix', prefix), ('search', search)):
            audit_cold(record, phase, k, index)
            audit_replay(record, row, field, prefix=phase == 'prefix')
        row['ampacity'] = search['ampacity']
        row['search_trials'] = len(search['trials'])
    return rows, values, pilot['fine'], initial['fine']['rise_K'], pair


def project(values, unit, macro, shape=SHAPE):
    """Intersect exact integer rectangles with a 250 um square target lattice."""
    b, parent, rise = (values[k] for k in ('bounds', 'parent', 'rise_K'))
    layers, ny, nx = shape
    step, stride = round(.25/unit), round(macro/unit)
    check(b.dtype == parent.dtype == np.int32 and b.shape == (len(parent), 4)
          and rise.shape == (layers, len(b)) and rise.dtype == np.float64 and np.isfinite(rise).all()
          and unit in (.025, .0125) and macro in (.5, .25) and not nx*step % stride
          and not ny*step % stride and np.all(b[:, 2:] > b[:, :2]) and np.all(b[:, :2] >= 0)
          and np.all(b[:, 2:] <= [nx*step, ny*step]), 'Invalid block field or grid')
    x0, y0, x1, y1 = b.T
    check(np.array_equal(parent, y0//stride*(nx*step//stride)+x0//stride)
          and np.all(x0//stride == (x1-1)//stride) and np.all(y0//stride == (y1-1)//stride),
          'Control volume crosses assigned macro cell')
    area = (x1-x0)*(y1-y0)
    weights = np.zeros_like(area)
    cover = np.zeros(nx*ny)
    sums = np.zeros((layers, nx*ny))
    for dx, dy in np.ndindex((stride//step, stride//step)):
        x, y = x0//step+dx, y0//step+dy
        w = np.minimum((x+1)*step, x1)-np.maximum(x*step, x0)
        h = np.minimum((y+1)*step, y1)-np.maximum(y*step, y0)
        mask = (w > 0) & (h > 0)
        idx, fraction = (y*nx+x)[mask], (w*h)[mask]
        weights[mask] += fraction
        cover += np.bincount(idx, weights=fraction, minlength=nx*ny)
        for dest, plane in zip(sums, rise, strict=True):
            dest += np.bincount(idx, weights=plane[mask]*fraction, minlength=nx*ny)
    check(np.array_equal(weights, area) and np.all(cover == step**2)
          and np.allclose(sums.sum(axis=1), rise@area, atol=1.e-10, rtol=1.e-12),
          'Projection loses source area, target coverage or field integral')
    fine = (sums/cover).reshape(shape)
    coarse = v24.restrict_uniform(fine, (layers, ny//2, nx//2))
    actual = coarse if macro == .5 else fine
    check(np.allclose(actual, blocks.aligned(values, actual.shape[1:]), atol=1.e-11, rtol=0),
          'Projection disagrees with the archived parent partition')
    return fine


def area_metrics(a, b, pitch):
    check(a.shape == b.shape and np.isfinite(a).all() and np.isfinite(b).all(), 'Invalid temperature fields')
    error = a-b
    mag = abs(error)
    k, y, x = (int(j) for j in np.unravel_index(mag.argmax(), mag.shape))
    return dict(cell_mm=pitch, samples=mag.size, maximum_K=float(mag.max()), p95_K=float(np.percentile(mag, 95)),
                mean_absolute_K=float(mag.mean()), signed_K=float(error[k, y, x]),
                outside_gate=int((mag > gates['maximum_K']).sum()),
                outside_gate_xy=int((mag.max(axis=0) > gates['maximum_K']).sum()),
                worst_at=dict(layer=k+1, x_mm=(x+.5)*pitch, y_mm=(y+.5)*pitch,
                              left_rise_K=float(a[k, y, x]), right_rise_K=float(b[k, y, x])))


def summary(row):
    hot = row['hot'] if 'hot' in row else row['hotspot']
    return dict(hot={k: hot[k] for k in ('layer', 'x_mm', 'y_mm')},
                **{k: row[k] for k in ('peak_C', 'probes_K', 'capacity_J_K', 'copper_W', 'drop_mV',
                                       'mapping_error', 'max_projection_error_W', 'ampacity', 'search_trials')})


def compare(left, right, rows, arrays):
    a, b = rows[left], rows[right]
    result = dict(left=left, right=right, at_025=area_metrics(arrays[left], arrays[right], .25),
                  at_050=area_metrics(*(v24.restrict_uniform(arrays[label], (4, 200, 200))
                                       for label in (left, right)), .5))
    x, y = a['hot'], b['hot']
    lo, hi = a['ampacity'], b['ampacity']
    result.update(native_peak_K=abs(a['peak_C']-b['peak_C']), signed_peak_K=a['peak_C']-b['peak_C'],
                  hotspot_xy_mm=math.hypot(x['x_mm']-y['x_mm'], x['y_mm']-y['y_mm']),
                  hotspot_same_layer=x['layer'] == y['layer'],
                  probe_max_K=float(abs(np.subtract(a['probes_K'], b['probes_K'])).max()),
                  capacity_relative=abs(a['capacity_J_K']/b['capacity_J_K']-1.),
                  copper_relative=abs(a['copper_W']/b['copper_W']-1.),
                  drop_relative=abs(a['drop_mV']/b['drop_mV']-1.),
                  current_difference_range_A=[lo['lower_A']-hi['upper_A'], lo['upper_A']-hi['lower_A']],
                  current_worst_relative=v24.current_error(lo, hi))
    result['criteria'] = dict(at_025=result['at_025']['maximum_K'] <= gates['maximum_K'],
                              at_050=result['at_050']['maximum_K'] <= gates['maximum_K'],
                              **{k: result[k] <= gates[k]
                                 for k in ('native_peak_K', 'capacity_relative', 'current_worst_relative')})
    return result


def execute(args, output):
    output.update(provenance=dict(expected_matched_run=MATCHED_RUN, declared_cold_run=args.cold_run_id,
                                  expected_r4_run=cold.RUN, github_origin_verified=False,
                                  checks='Local file digests, audit and pinned requests only'),
                  solver_sha256=cold.SOLVER, commit=cold.PIN, board_sha256=cold.BOARD, gates=gates,
                  sha256={'matched': {}}, current_A=10., limit_C=150.,
                  limitations=['No native smart leaf rectangles, temperature field or Joule field in the archive.',
                               'Native smart peak and hotspot come from the archived solver audit.',
                               '0.25 mm areas can subdivide a larger piecewise constant coarse volume.',
                               'The original uniform convergence requirement remains in force.'])
    matched, saved = read_matched(args.matched, args.fields, output['sha256']['matched'])
    cases, fields, pilot, uniform, pair = archives(args.cold, output)
    fine = matched['fine']
    smart = matched['smart']
    # Matched runs use action=ampacity. Rated checkpoints use coupled.
    physical = dict(smart['conditions'], electrical=dict(smart['conditions']['electrical'], action='coupled'))
    check(smart['conditions']['electrical']['action'] == 'ampacity'
          and all(r['conditions'] == physical for r in (pilot, *cases.values())), 'Different physical inputs')
    for candidate in (smart, fine):
        for reference in (pilot, *cases.values()):
            common_input(candidate, reference)
    replay = area_metrics(saved['fine'], uniform, .25)
    check(replay['maximum_K'] <= physical['nonlinear']['tolT']
          and all(fine['hotspot'][key] == pilot['hotspot'][key] for key in ('layer', 'x_mm', 'y_mm'))
          and math.isclose(fine['copper_W'], pilot['copper_W'], rel_tol=1.e-8, abs_tol=1.e-12),
          'The two independent 0.25 mm uniform 10 A trials disagree')
    arrays = {'smart': saved['smart']}
    for k in KINDS:
        arrays[k] = project(fields[k], cases[k]['bounds_unit_mm'], cases[k]['macro_mm'])
    rows = {name: summary(row) for name, row in dict(smart=smart, **cases).items()}
    checks = [compare(a, b, rows, arrays)
              for a, b in (('coarse', 'fine'), ('smart', 'coarse'), ('smart', 'fine'))]
    check(close(checks[0]['at_050']['maximum_K'], pair['macro']['maximum_K']),
          'Mismatch against native block macro comparison')
    output.update(status='diagnostic_only', rows=rows, comparisons=checks,
                  matched_uniform_10A_replay=replay, reference_native=pair['nested'],
                  common_input={key: smart[key] for key in GRAPHS},
                  ambient_C=physical['ambient'], physical_conditions_sha256=v24.request_digest(physical),
                  smart_mesh_sha256=smart['mesh_sha256'], smart_rows=smart['thermal_rows'],
                  nested_rows={k: cases[k]['rows'] for k in KINDS},
                  outside_criteria=[dict(left=c['left'], right=c['right'], criterion=k)
                                    for c in checks for k, ok in c['criteria'].items() if not ok])
    for c in checks:
        print(c['left'], 'vs', c['right'], '0.25 / 0.50 / native peak K',
              *(round(c[k]['maximum_K'], 7) for k in ('at_025', 'at_050')),
              round(c['native_peak_K'], 7), 'worst relative current', c['current_worst_relative'])
    return 1 if output['outside_criteria'] else 0


def self_test():
    def reject(fn):
        try:
            fn()
        except (ValueError, v24.Unverified):
            return
        raise AssertionError('Corrupt input accepted')

    labels = np.tile(np.array([1, 2, 3, 5, 10, 10, 5, 3, 2, 1], np.int32), (4, 1))
    split = np.array([[42, 22], [46, 24]], np.int32)
    shape = (4, 8, 20)
    fields = {}
    for name in KINDS:
        grid = blocks.rectangle_grid(labels, name, split)
        values = fields[name] = dict(bounds=grid.bounds, parent=grid.parent)
        x, y = grid.centers.T/grid.scale
        rise = values['rise_K'] = np.stack((x*x, x+2*y, y*y, np.full_like(x, 17.)))
        unit, macro = .025/grid.scale, blocks.STEPS[name]*.025
        field = project(values, unit, macro, shape)
        # Independent brute-force integration over a non-square image.
        step = round(.25/unit)
        pixels = np.full((4, shape[1]*step, shape[2]*step), np.nan)
        for (x0, y0, x1, y1), cell in zip(grid.bounds, rise.T, strict=True):
            pixels[:, y0:y1, x0:x1] = cell[:, None, None]
        direct = pixels.reshape(4, shape[1], step, shape[2], step).mean(axis=(2, 4))
        check(np.allclose(field, direct, atol=1.e-11, rtol=0) and np.all(field[-1] == 17.),
              'Mismatch with direct integer tiling')
        broken = grid.bounds.copy()
        broken[0, 2] -= 1
        reject(lambda: project(dict(values, bounds=broken), unit, macro, shape))
        reject(lambda: project(dict(values, parent=np.roll(grid.parent, 1)), unit, macro, shape))
    blocks.nested_delta(**fields)
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder)/'test.npy'
        np.save(path, field)
        matched_field(path, v24.fingerprint(field), shape)
        reject(lambda: matched_field(path, v24.fingerprint(field[:, ::-1]), shape))
        report = path.with_suffix('.json')
        report.write_text('{"sample": 1}', encoding='utf8')
        index = report.with_name('sha-test.json')
        index.write_text(json.dumps({report.name: sha(report)}), encoding='utf8')
        evidence(report.parent, 'test', {})
        report.write_text('{"sample": 2}', encoding='utf8')
        reject(lambda: evidence(report.parent, 'test', {}))
        check(area_metrics(field, field, .25)['maximum_K'] == 0, 'Identical fields differ')
        changed = field.copy()
        changed[1, 2, 3] += 2.
        row = area_metrics(field, changed, .25)
        check(row['signed_K'] == -2. and row['outside_gate'] == 1
              and row['worst_at']['layer'] == 2 and row['worst_at']['y_mm'] == .625
              and row['worst_at']['x_mm'] == .875, 'Incorrect coordinate or sign')
    trial_test(reject)
    print('Synthetic projection, archive, coordinate, energy and bracket tests passed')


def trial_test(reject):
    trials = []
    for current, peak in ((0., 95.), (10., 100.), (35., 149.99), (35.005, 150.01)):
        hot = dict(layer=2, x_mm=.125, y_mm=.625)
        site = dict(hot, kind='board', temperature_C=peak, time_s=None)
        event = dict(site, constraint='temperature', method='steady', limit_C=150.) if peak > 150. else None
        w = current**2/1000.
        trials.append(dict(thermal_hotspot=site, hot=hot, peak_C=peak, board_peak_C=peak,
                           limit_C=150., margin_K=150.-peak, status='limit_exceeded' if event else 'converged',
                           resolved=True, first_exceeded=event, exceeded=peak > 150., max_drop_mV=current,
                           copper_W=w, drop_mV=current, input_W=w+6., source_powers_W=[1.]*6,
                           current_A=current, projections=2, iterations=1, max_projection_error_W=0.,
                           balance_W=0., residual_W=0., deferred_change_W=0., max_unbalanced_flux_W=0.,
                           rel_dP=0., max_dT_K=0., endpoint_projection_W=0., linear_solves=1,
                           layers=[dict(ambient_W=w+6., mos_W=6., joule_W=w)]))
    bounds = dict(trials=trials, status='bracketed', lower_A=35., upper_A=35.005, allowable_A=35.,
                  reason='', first_exceeded=trials[-1]['first_exceeded'])
    row = dict(trials=trials, search_trials=4, search_status='bracketed', requested_mesh='fine',
               hotspot=trials[1]['thermal_hotspot'], peak_C=100., copper_W=.1, drop_mV=10.,
               projections=8, max_projection_error_W=0., ampacity=amp.checked_interval(bounds))
    audit_trials(row, nested=False)
    row.update(limit_C=150., history_enabled=True, fixed_device_W=6.,
               settings=dict(max_A=100., max_trials=32, tolerance_A=.01),
               linear=dict(solves=4, history=[dict(status=0, residual_W=0., limit_W=1.e-10)]*4))
    audit_trials(row, nested=True)
    reject(lambda: audit_trials(dict(row, ampacity=dict(row['ampacity'], upper_A=35.02)), nested=True))
    reject(lambda: audit_trials(dict(row, fixed_device_W=5.), nested=True))
    trials[2]['balance_W'] = 2.e-6
    reject(lambda: audit_trials(row, nested=False))
    trials[2]['balance_W'] = 0.
    trials[2]['max_projection_error_W'] = 2.e-12
    reject(lambda: audit_trials(row, nested=True))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--self-test', action='store_true')
    parser.add_argument('--artifacts', type=Path, help='Root of separately extracted artifact directories')
    parser.add_argument('--matched', type=Path, help='Directory containing smart.json, fine.json, comparison.json')
    parser.add_argument('--fields', type=Path, help='Directory containing smart.npy and fine.npy')
    parser.add_argument('--cold', type=Path, help='Parent of cold-public-checkpoints and cold-json-*')
    parser.add_argument('--cold-run-id', type=int, help='User-supplied run identifier, not authenticated here')
    parser.add_argument('--report', type=Path, help='New JSON file')
    args = parser.parse_args()
    if args.self_test:
        setup(args.source)
        self_test()
        return 0
    if args.artifacts:
        args.matched = args.matched or args.artifacts/'v24-matched'
        args.fields = args.fields or args.artifacts/'v24-matched-fields'
        args.cold = args.cold or args.artifacts
    if not (args.matched and args.fields and args.cold and args.report
            and args.cold_run_id and args.cold_run_id > MATCHED_RUN):
        parser.error('Supply --artifacts or all three input paths, --cold-run-id and a new --report')
    if args.report.exists() or not args.report.parent.is_dir():
        parser.error('Choose a new --report path')
    output = dict(status='unverified', formal_pass=False, ampacity_verified=False)
    try:
        setup(args.source)
        status = execute(args, output)
        check(v24.solver_digest() == cold.SOLVER, 'Pinned solver changed')
    except Exception as exc:
        detail = str(exc)
        if isinstance(exc, OSError) and exc.filename:
            detail = f'{Path(exc.filename).name} ({exc.strerror})'
        output = dict(status='unverified', formal_pass=False, ampacity_verified=False,
                      reason=f'{type(exc).__name__}: {detail}')
        status = 2
        print(output['reason'], file=sys.stderr)
    raw = json.dumps(output, allow_nan=False, ensure_ascii=False, indent=2)
    with args.report.open('x', encoding='utf8') as stream:
        stream.write(raw+'\n')
    print(args.report.name, output['status'], 'SHA256', sha(args.report))
    return status


if __name__ == '__main__':
    sys.exit(main())
