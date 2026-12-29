"""Independent holdout and 150 C searches on one frozen, converged R6 or R7 pair.

--source pinned --prior replay --grid coarse --out coarse
--source pinned --prior replay --grid fine --out fine
--source pinned --prior replay --compare coarse fine --out validation.json

The prior is read-only. No holdout or search result can change its geometry.
"""
import argparse
import gc
import hashlib
import importlib.util
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from zipfile import ZipFile

import numpy as np

HOLDOUT = [20., 36.]
FILES = ('holdout.json', 'holdout.npz', 'search.json')
REFINER = Path(__file__).with_name('refine-v24-registered.py')
spec = importlib.util.spec_from_file_location('registered', REFINER)
ref = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ref)
check = ref.check


def load(path):
    return json.loads(path.read_bytes())


def frozen(root, grid):
    """Check the final pair from its FP64 fields before looking at any new trial."""
    path = root/'comparison.json'
    result = load(path)
    check(result.get('thermal_within_gates') is True,
          'Refusing validation: the prior 0/10/35 A thermal gates were not met')
    target = result['target']
    if target > 7:
        resume = Path(__file__).with_name('continue-v24-registered.py')
        code = resume.read_bytes().replace(b'\r\n', b'\n')
        check(result.get('resumed_run') == 52611879309
              and result.get('resumed_sha256') == '29dad7de03c9d096af2bc2d25c35217cca983cb75e75120ee19c17515558d6e4'
              and result.get('continuation_sha256') in [hashlib.sha256(s).hexdigest() for s in
                                                         (code, code.replace(b'\n', b'\r\n'))],
              'Unverified R7 checkpoint or changed continuation')
        for previous in range(6, target):
            folder = root/f'r{previous}'
            check(result['rounds'][str(previous)] == {
                name: digest(folder/name) for name in ('plan.json', 'geometry.npz', 'compare.json')
            }, 'Changed previous grid')
            parent = load(folder/'compare.json')
            child = load(root/f'r{previous+1}'/'plan.json')
            check(not parent['thermal_within_gates'] and parent['digests'] == child['lineage']['previous'],
                  'Unexpected parent for the refinement')
    code = REFINER.read_bytes().replace(b'\r\n', b'\n')
    check(target in (6, 7, 8, 9) and result['status'] == 'diagnostic_only'
          and result['formal_pass'] is result['ampacity_verified'] is False
          and result['gates'] == ref.v24.GATES and result['solver_sha256'] == ref.SOLVER
          and result['source_run'] == ref.RUN and result['commit'] == ref.PIN
          and result['board_sha256'] == ref.v24.BOARD_SHA
          and result['script_sha256'] in [hashlib.sha256(s).hexdigest() for s in
                                          (code, code.replace(b'\n', b'\r\n'))], 'Unexpected replay source')
    stage = root/f'r{target}'
    files = {k: digest(stage/k) for k in ('plan.json', 'geometry.npz', 'compare.json')}
    check(result['rounds'][str(target)] == files, 'Final replay files changed')
    plan, saved = load(stage/'plan.json'), load(stage/'compare.json')
    lineage = plan['lineage']
    check(lineage == saved['lineage'] and lineage['round'] == target
          and all(lineage[k] == result[k] for k in ('commit', 'source_run', 'solver_sha256',
                                                    'script_sha256', 'board_sha256'))
          and lineage['geometry_sha256'] == files['geometry.npz'] and plan['changed'] is True
          and plan['policy'] == ref.POLICY and plan['threshold_K'] == .8
          and plan['halo_50um'] == 2 and plan['currents_A'] == ref.AMPS
          and saved['thermal_within_gates'] is True and saved['comparisons'] == result['comparisons'],
          'Inconsistent final plan or comparison')
    with np.load(stage/'geometry.npz', allow_pickle=False) as archive:
        labels, split = archive['labels'], archive['split']
    base, previous = ref.contact.read_template()
    check(labels.dtype == split.dtype == np.int32 and labels.shape == base.shape
          and split.shape == (plan['split_50um'], 2) and np.all(labels >= base)
          and set(map(tuple, previous)).issubset(map(tuple, split))
          and all(plan[k] == v for k, v in ref.contact.fingerprints(labels, split).items()),
          'Changed refinement geometry')
    fields, hashes, comparisons = ref.read_pair(stage, labels, split, lineage=lineage)
    check(hashes == saved['digests'] and all(c['within_thresholds'] and all(c[k] == old[k] for k in c)
          for c, old in zip(comparisons, saved['comparisons'], strict=True)), 'Prior cold fields fail revalidation')
    cases = {}
    for kind in ref.GRIDS:
        lane = stage/('registered-'+kind)
        cases[kind] = load(lane/'report.json')
        check(digest(lane/'report.json') == hashes[kind]['report'], 'Changed prior report')
        del fields[kind]['joule_W']
        if kind != grid:
            del fields[kind]['rise_K']
    if grid:
        fields = {grid: fields[grid]}
    binding = dict(target=target, comparison_sha256=digest(path), prior_digests=hashes,
                   script_sha256=digest(Path(__file__)), holdout_A=HOLDOUT)
    return SimpleNamespace(stage=stage, labels=labels, split=split, cases=cases, fields=fields,
                           binding=binding, tiny=False)


def prepare(p, kind, search):
    d = pair.request(kind, rated=not search, tiny=p.tiny)
    row = ref.contact.metadata(d, kind, p.labels, p.split, p.tiny, False)
    row.update(frozen=p.binding, schema='registered-search-1' if search else 'registered-holdout-1')
    circuit, mesh, net = ref.contact.prepare(d, kind, p.labels, p.split, row)
    check(np.array_equal(mesh.bounds, p.fields[kind]['bounds'])
          and np.array_equal(mesh.parent, p.fields[kind]['parent']), 'Native grid changed')
    return d, row, circuit, mesh, net


def audit_holdout(p, kind, row, fields):
    d = pair.request(kind, rated=True, tiny=p.tiny)
    old = p.cases[kind]
    keys = (*ref.contact.PHYSICAL, 'grid', 'conditions', 'thermal_topology', 'dc_topology', 'connectivity',
            'board_sha256', 'versions', 'gates', 'solver_sha256', 'request_sha256', 'mask_sha256', 'split_sha256',
            'control_volumes', 'bounds_unit_mm', 'layers', 'stack_layers', 'aggregation', 'rows', 'nnz',
            'capacity_J_K', 'mapping_error', 'sources_W', 'method')
    check(row['schema'] == 'registered-holdout-1' and row['status'] == 'diagnostic_only'
          and row['formal_pass'] is row['ampacity_verified'] is False and row['frozen'] == p.binding
          and all(row[k] == old[k] for k in keys)
          and [t['current_A'] for t in row['trials']] == HOLDOUT, 'Holdout grid, loads or provenance changed')
    shape = len(HOLDOUT), row['layers'], row['control_volumes']
    for k in ('rise_K', 'joule_W'):
        a = fields[k]
        check(a.shape == shape and a.dtype == np.float64 and np.isfinite(a).all() and a.min() >= 0.,
              'Invalid native '+k)
    first = 0
    for i in range(len(HOLDOUT)):
        first = ref.uniform.audit_trial(d, row, fields, i, first, nested=True)
    linear = row['linear']
    check(first == linear['solves'] == len(linear['history'])
          and linear['iterations'] == sum(t['linear_iterations'] for t in row['trials'])
          and all(linear[k] == old['linear'][k] for k in ('rows', 'nnz', 'coarse_rows', 'method')),
          'Wrong holdout PCG operator or history')


def holdout(p, kind, out):
    d, row, circuit, mesh, net = prepare(p, kind, False)
    fixed = ref.blocks.fixed_inputs(d, mesh, net, labels=p.labels, report=row)
    fields = ref.uniform.solve_prepared(d, row, HOLDOUT, circuit, mesh, net, fixed, slice(None), parent=mesh.parent)
    check(np.array_equal(fields['mos_W'], p.fields[kind]['mos_W']), 'Changed fixed-source projection')
    row['status'] = 'diagnostic_only'
    audit_holdout(p, kind, row, fields)
    # The geometry and fixed powers are already covered by the prior hashes.
    with (out/'holdout.npz').open('xb') as stream:
        np.savez_compressed(stream, rise_K=fields['rise_K'], joule_W=fields['joule_W'])
    row['fields_sha256'] = digest(out/'holdout.npz')
    ref.write(out/'holdout.json', row)


def checksums(path):
    return ''.join(f'{digest(path/k)}  {k}\n' for k in FILES)


def run(p, kind, out):
    out.mkdir(parents=True)
    holdout(p, kind, out)
    gc.collect()
    # Fresh assembly. The search sees neither holdout states nor their currents.
    d, record, circuit, mesh, net = prepare(p, kind, True)
    prior = p.stage/('registered-'+kind)
    record.update(status='pending', repeat_max_K=[], fixed_sha256=digest(prior/'report.json'))

    def save():
        tmp = out/'search.pending'
        tmp.write_text(json.dumps(record, allow_nan=False), encoding='utf-8')
        tmp.replace(out/'search-progress.json')

    def inspect(state):
        i = len(record['trials'])
        if i < 2:
            board = state.reshape(net.nl, mesh.n)[:net.n_board]
            delta = float(abs(board-p.fields[kind]['rise_K'][i]).max())
            check(delta <= d['nonlinear']['tolT'], 'Search differs from the prior 0/10 A native field')
            record['repeat_max_K'].append(delta)

    pair.run_search(d, circuit, mesh, net, record, save, history=True, inspect=inspect, labels=p.labels)
    record.update(status='diagnostic_only')
    pair.audit(d, record, p.cases[kind], prior)
    ref.write(out/'search.json', record)
    (out/'SHA256SUMS.txt').write_bytes(checksums(out).encode('ascii'))
    (out/'search-progress.json').unlink()
    print(kind, record['ampacity'], flush=True)


def compare(p, folders):
    rows, arrays, intervals, repeats, hashes = {}, {}, {}, {}, {}
    for k, path in zip(ref.GRIDS, folders, strict=True):
        check((path/'SHA256SUMS.txt').read_text('ascii') == checksums(path), 'Changed holdout or search files')
        hashes[k] = {name: digest(path/name) for name in FILES}
        row = rows[k] = load(path/'holdout.json')
        check(row['fields_sha256'] == hashes[k]['holdout.npz'], 'Wrong holdout field digest')
        archive = path/'holdout.npz'
        prior = p.cases[k]
        size = 16*len(HOLDOUT)*prior['control_volumes']*prior['layers']
        ref.v24.check_room('registered_holdout_read', 2*size+32*1024**2)
        with ZipFile(archive) as z:
            check(sorted(z.namelist()) == ['joule_W.npy', 'rise_K.npy']
                  and sum(m.file_size for m in z.infolist()) <= size+2048, 'Unexpected holdout layout')
        with np.load(archive, allow_pickle=False) as data:
            arrays[k] = dict(p.fields[k], rise_K=data['rise_K'], joule_W=data['joule_W'])
        audit_holdout(p, k, row, arrays[k])
        search = load(path/'search.json')
        check(search['frozen'] == p.binding, 'Different frozen pair used for search')
        pair.audit(pair.request(k, tiny=p.tiny), search, prior, p.stage/('registered-'+k))
        repeats[k] = search['repeat_max_K']
        interval = intervals[k] = search['ampacity']
        for trial in row['trials']:
            check(trial['current_A'] > interval['lower_A'] if trial['exceeded'] else
                  trial['current_A'] < interval['upper_A'], 'Holdout contradicts the independent bracket')
    comparisons = []
    for i, current in enumerate(HOLDOUT):
        cases = {k: dict(r, **r['trials'][i]) for k, r in rows.items()}
        planes = {k: dict(a, rise_K=a['rise_K'][i], joule_W=a['joule_W'][i]) for k, a in arrays.items()}
        summary = {k: {n: row[n] for n in ('peak_C', 'hot', 'copper_W', 'drop_mV', 'exceeded')}
                   for k, row in cases.items()}
        comparisons.append(dict(current_A=current, cases=summary, **ref.blocks.compare(p.labels, cases, planes)))
    error = ref.v24.current_error(intervals['coarse'], intervals['fine'])
    return dict(status='diagnostic_only', formal_pass=False, ampacity_verified=False,
                frozen=p.binding, gates=ref.v24.GATES, digests=hashes, comparisons=comparisons,
                intervals=intervals, current_worst_relative=error, repeat_max_K=repeats,
                thermal_within_gates=all(c['within_thresholds'] for c in comparisons),
                current_within_gate=error <= ref.v24.GATES['current_worst_relative'])


def self_test():
    # Exercise the admission failure and the numerical kernels separately.
    # This tiny generated board has its own 40 C limit and no R6 claim.
    with TemporaryDirectory(prefix='holdout-') as folder:
        root = Path(folder)
        ref.write(root/'comparison.json', dict(thermal_within_gates=False))
        try:
            frozen(root, None)
        except ValueError as exc:
            check('thermal gates' in str(exc), 'Unexpected admission error')
        else:
            raise AssertionError('Accepted a failed precondition')
        labels = np.full((8, 16), 5, dtype=np.int32)
        split = np.empty((0, 2), dtype=np.int32)
        paths = [root/k for k in ref.GRIDS]
        p = SimpleNamespace(stage=root, labels=labels, split=split, cases={}, fields={},
                            tiny=True, binding=dict(test=True))
        for k in ref.GRIDS:
            ref.solve_lane(root/('registered-'+k), k, labels, split, {}, True)
            p.cases[k] = load(root/('registered-'+k)/'report.json')
        p.fields, _, _ = ref.read_pair(root, labels, split, lineage={}, tiny=True)
        for k, path in zip(ref.GRIDS, paths):
            run(p, k, path)
        result = compare(p, paths)
        check([r['current_A'] for r in result['comparisons']] == HOLDOUT and not result['formal_pass'],
              'Missing holdout results')
        path = paths[0]
        bad = load(path/'search.json')
        bad['trials'][1]['endpoint_projection_W'] = 1.
        (path/'search.json').write_text(json.dumps(bad), encoding='utf-8')
        (path/'SHA256SUMS.txt').write_bytes(checksums(path).encode('ascii'))
        try:
            compare(p, paths)
        except ref.v24.Unverified:
            print('PASS admission refusal, cold holdouts, search brackets and damaged endpoint rejection')
            return
        raise AssertionError('Accepted a changed endpoint power')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--prior', type=Path)
    parser.add_argument('--out', type=Path)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--self-test', action='store_true')
    mode.add_argument('--grid', choices=ref.GRIDS)
    mode.add_argument('--compare', type=Path, nargs=2, metavar=('COARSE', 'FINE'))
    args = parser.parse_args()
    if args.self_test:
        if args.prior or args.out:
            parser.error('Use only --source and --self-test')
    elif not args.prior or not args.out or args.out.exists():
        parser.error('Use --prior and a new --out path')
    ref.pin(args.source.resolve())
    global pair, digest
    import verify_v24_contact_pair as pair
    digest = ref.uniform.digest
    if args.self_test:
        return self_test()
    p = frozen(args.prior, args.grid)
    if args.grid:
        run(p, args.grid, args.out)
    else:
        result = compare(p, args.compare)
        ref.write(args.out, result)
        print('Holdout temperature gates', result['thermal_within_gates'],
              'worst relative current error', result['current_worst_relative'])


if __name__ == '__main__':
    main()
