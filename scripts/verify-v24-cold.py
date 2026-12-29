"""Standalone audit of the public BLDC run. Never certifies an ampacity.

Use the exact original checkout for all solver imports. A fresh replay of
the search prefix (0 and 10 A) supplies native fields unavailable in the
archived search JSON. Fixed-current trials start independently at ambient.
"""
import argparse
from contextlib import closing
import hashlib
import json
import math
from pathlib import Path
import subprocess
import sys

PIN = '2692d46f693acec899604283724f75b424f4861c'
SOLVER = 'a4991e06b190ddcf43e7a9f748b6961654d97f7086a3d00b26982c561445e651'
BOARD = 'cc2ffb404d876df493a10e06c10501db216d11221bfc951b9cc5c7ebd105cb8d'
RUN = 52581037998
KINDS = ('coarse', 'fine')


def check(condition, message):
    if not condition:
        raise ValueError(message)


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def pin(root):
    """Check the revision and bytes independently before importing any solver module."""
    git = ['git', '-C', str(root)]
    rev = subprocess.check_output([*git, 'rev-parse', 'HEAD'], text=True).strip()
    check(rev == PIN, 'Unexpected source commit')
    dirty = subprocess.check_output([*git, 'status', '--porcelain', '--untracked-files=all', '--', 'solver'])
    check(not dirty, 'Uncommitted changes in pinned solver directory')
    digest = hashlib.sha256()
    for path in sorted((root/'solver').rglob('*.py')):
        digest.update(path.relative_to(root).as_posix().encode())
        digest.update(path.read_bytes().replace(b'\r\n', b'\n'))
    check(digest.hexdigest() == SOLVER, 'Unexpected solver source digest')
    check(sha(root/'fixtures/gerber/Gerber_无刷驱动_2026-12-25.zip') == BOARD, 'Unexpected BLDC fixture')
    sys.path.insert(0, str(root/'solver'))


def manifest(root):
    names = {f'uniform/{grid}.npz' for grid in KINDS}
    names |= {f'b{r}/blocks-{grid}.npz' for r in range(1, 5) for grid in KINDS}
    m = json.loads((root/'manifest.json').read_bytes())
    check(m['commit'] == PIN and m['target'] == 4 and set(m['sha256']) == names,
          'Expected the original set of ten R4 files')
    check({path.relative_to(root).as_posix() for path in root.rglob('*.npz')} == names,
          'Missing or unexpected checkpoints')
    for name in sorted(names):
        path = root/name
        check(path.resolve().is_relative_to(root.resolve()) and sha(path) == m['sha256'][name],
              f'Changed checkpoint {name}')
        with np.load(path, allow_pickle=False) as f:
            header = json.loads(f['metadata'].tobytes())
        check(header['identity']['solver_sha256'] == SOLVER and header['identity']['board_sha256'] == BOARD,
              f'Incompatible source in {name}')
    return m


def extra_files(levels, target):
    return {f'b{r}/blocks-{kind}.npz': sha(levels/f'b{r}/blocks-{kind}.npz')
            for r in range(5, target+1) for kind in KINDS}


def verify_levels(root, levels):
    index = json.loads((levels/'manifest.json').read_bytes())
    target = index['target']
    check(target in (5, 6) and index['commit'] == PIN and index['solver'] == SOLVER
          and index['audit'] == sha(Path(__file__)) and index['source_run'] == RUN
          and index['original'] == sha(root/'manifest.json')
          and index['sha256'] == extra_files(levels, target), 'Invalid additional checkpoint set')
    return target


def paths(root, levels, target):
    return [root/f'b{n}' if n <= 4 else levels/f'b{n}' for n in range(1, target+1)]


def fixture(root, generated, target):
    """Replay all marking decisions. Check the actual geometry and the audited R4 pair."""
    manifest(root)
    labels, baseline, info = blocks.pilot(root/'uniform')
    previous = paths(root, generated, target-1)
    for directory in previous[4:]:
        for k in KINDS:
            with np.load(directory/f'blocks-{k}.npz', allow_pickle=False) as f:
                check(json.loads(f['metadata'].tobytes())['identity']['solver_sha256'] == SOLVER,
                      'Mismatched additional checkpoint solver')
    levels, split, _, detail = blocks.refinement(previous, labels, baseline, info, False, .8)
    cases, fields = {}, {}
    for kind in KINDS:
        d = amp.request(kind, rated=True)
        expected = dict(ref.identity(kind, d, SOLVER), mask_sha256=detail['mask_sha256'],
                        pilot_solver_sha256=SOLVER, refinement=detail)
        path = paths(root, generated, target)[-1]/f'blocks-{kind}.npz'
        fields[kind], cases[kind] = blocks.checked_stage(path, levels, expected, d, split)
        blocks.check_fixture(cases[kind], baseline[kind])
    metrics = blocks.compare(levels, cases, fields)
    print(f'R{target} 10 A macro and native K', metrics['macro']['maximum_K'], metrics['nested']['maximum_K'])
    return levels, split, baseline, cases, fields, metrics


def compare_mesh(mesh, row, old, rated):
    for name in ('bounds', 'parent'):
        check(np.array_equal(getattr(mesh, name), old[name]), f'Changed {name}')
    for name in ('thermal_sha256', 'thermal_topology', 'dc_sha256', 'dc_topology', 'mapping_nnz',
                 'sources_W', 'rows', 'nnz', 'control_volumes', 'minimum_spacing_mm', 'bounds_unit_mm'):
        check(row[name] == rated[name], f'Changed {name}')
    check(abs(row['capacity_J_K']/rated['capacity_J_K']-1.) <= gates['capacity_relative'],
          'Changed heat capacity')


def audit_linear(linear, trials):
    check(linear['solves'] == len(linear['history']) == sum(t['iterations'] for t in trials)
          and all(h['status'] == 0 and 0 <= h['residual_W'] <= h['limit_W'] for h in linear['history']),
          'Linear trial was not independently converged')


def audit_state(d, mesh, case, trial, arrays, amps):
    """Reconstruct the physical hotspot from the original four native planes."""
    cfg = d['nonlinear']
    ambient = d['ambient']
    field, q = arrays['rise_K'], arrays['joule_W']
    check(all(a.shape == (len(d['cu']), mesh.n) and a.dtype == np.float64
              and np.isfinite(a).all() for a in (field, q)), 'Wrong native field or precision')
    k, i = np.unravel_index(field.argmax(), field.shape)
    x, y = mesh.centers[i]*mesh.pitch*1000
    check(trial['current_A'] == amps and trial['limit_C'] == cfg['tLimitC']
          and trial['peak_C'] == float(field.max()+ambient)
          and trial['hot'] == dict(layer=int(k+1), x_mm=float(x), y_mm=float(y)),
          'Wrong native temperature or hotspot')
    amp.check_summary(trial, cfg['tLimitC'], d['width'], d['height'], len(d['cu']))
    check(trial['max_dT_K'] <= cfg['tolT'] and trial['rel_dP'] <= cfg['tolP']
          and max(abs(trial[key]) for key in ('balance_W', 'residual_W', 'deferred_change_W')) <= gates['balance_W']
          and trial['projections'] == trial['iterations']+1
          and max(trial['max_projection_error_W'], trial['max_unbalanced_flux_W'],
                  abs(float(q.sum())-trial['copper_W'])) <= gates['projection_W']
          and trial['source_powers_W'] == [s[-1] for s in d['sources']]
          and math.isclose(amps*trial['drop_mV']/1000., trial['copper_W'], rel_tol=1.e-7, abs_tol=1.e-12)
          and case['mapping_error'] <= 1.e-12, 'Nonlinear, projection, power or balance audit failed')


def arrays_for(mesh, net, state, q):
    shape = net.nl, mesh.n
    return dict(bounds=mesh.bounds, parent=mesh.parent,
                rise_K=state.reshape(shape)[:net.n_board].copy(),
                joule_W=q.reshape(shape)[:net.n_board].copy())


def field_errors(d, old, new, rated, trial):
    """Check every point, including those near zero. Never average away the extrema."""
    dt = abs(old['rise_K']-new['rise_K'])
    dq = abs(old['joule_W']-new['joule_W'])
    tol = d['nonlinear']
    q_limit = gates['projection_W'] + tol['tolP']*abs(old['joule_W'])
    check(np.all(dt <= tol['tolT']) and np.all(dq <= q_limit),
          f'10 A replay differs from the rated field: {dt.max():g} K, {dq.max():g} W')
    check(abs(rated['peak_C']-trial['peak_C']) <= tol['tolT']
          and math.isclose(rated['copper_W'], trial['copper_W'], rel_tol=tol['tolP'], abs_tol=gates['projection_W'])
          and math.isclose(rated['drop_mV'], trial['drop_mV'], rel_tol=tol['tolP'], abs_tol=1.e-12),
          '10 A peak or circuit power changed')
    same = rated['hot'] == trial['hot']
    if d['width'] == 100.:
        check(same, 'The 10 A BLDC peak moved')
    elif not same:
        # The synthetic fixture has mirror-symmetric maximizers.
        a, b = old['rise_K'].ravel(), new['rise_K'].ravel()
        check(max(a.max()-a[b.argmax()], b.max()-b[a.argmax()]) <= tol['tolT'],
              'Distinct maxima on the synthetic board')
    return dict(native_samples=dt.size, exact_bounds=True, exact_parent=True,
                rated_hot=rated['hot'], replay_hot=trial['hot'], same_hotspot=same,
                peak_difference_K=abs(rated['peak_C']-trial['peak_C']),
                maximum_K=float(dt.max()), max_joule_difference_W=float(dq.max()),
                tolT_K=tol['tolT'], joule_atol_W=gates['projection_W'], joule_rtol=tol['tolP'],
                layers=[dict(layer=k+1, maximum_K=float(a.max()), maximum_W=float(b.max()))
                        for k, (a, b) in enumerate(zip(dt, dq))])


def replay(kind, levels, split, base, rated, old, result, save, *, full=False, tiny=False):
    d, circuit, mesh, net, case = blocks.prepare_level(levels, base, kind, tiny, split, search=True)
    compare_mesh(mesh, case, old, rated)
    last = {}
    load = circuit.load

    class PrefixComplete(Exception):
        pass

    def scatter(current, state, ambient):
        q, watts = load(current, state, ambient)
        if current == 10.:
            last['q'] = q
        return q, watts

    def capture(state):
        if result.get('checking_current_A') == 10.:
            last['state'] = state

    def stop():
        # run_search saves once before a trial and again after full acceptance.
        if 'checking_current_A' not in result and len(result['trials']) == 2:
            check([t['current_A'] for t in result['trials']] == [0., 10.]
                  and result['trials'][0]['copper_W'] == 0. and result['trials'][0]['drop_mV'] == 0.,
                  'Missing independent background trial')
            audit_linear(result['linear'], result['trials'])
            trial = result['trials'][1]
            fields = arrays_for(mesh, net, last.pop('state'), last.pop('q'))
            audit_state(d, mesh, case, trial, fields, 10.)
            result['rated_check'] = field_errors(d, old, fields, rated, trial)
            print('10 A native replay', kind, result['rated_check'])
            save()
            if not full:
                raise PrefixComplete
        else:
            save()

    circuit.load = scatter
    try:
        search.run_search(d, circuit, mesh, net, result, stop, history=True, inspect=capture, labels=levels)
    except PrefixComplete:
        pass
    finally:
        circuit.load = load
    check('rated_check' in result, 'No accepted 10 A search trial')
    audit_linear(result['linear'], result['trials'])
    if full:
        check(result['search_status'] == 'bracketed', 'No current interval')
        print('Endpoint bracket', kind, result['ampacity'])


def fixed(kind, levels, split, base, rated, old, amps=35., *, tiny=False):
    d, circuit, mesh, net, row = blocks.prepare_level(levels, base, kind, tiny, split)
    compare_mesh(mesh, row, old, rated)
    d = dict(d, electrical=dict(d['electrical'], current_A=amps))
    row.update(conditions=v24.conditions(d), request_sha256=v24.request_digest(d), linear={})
    inputs = blocks.fixed_inputs(d, mesh, net, labels=levels, report=row)
    tracker = search.tracked_network(mesh, net, circuit)
    endpoint = search.EndpointLoad(circuit, dict(net=tracker), d, amps, event_refine=False)
    with closing(search.BlockCG(net.K, inputs.owner, report=row['linear'])) as cg:
        state, q = blocks.cold_trial(d, circuit, mesh, net, row, inputs, cg, amps, endpoint=endpoint)
    row.update(endpoint.summary(dict(nonlinear_log=dict(converged=True, status=row['status']))),
               source_powers_W=inputs.powers.tolist())
    check(row['status'] in ('converged', 'limit_exceeded'), 'Unresolved fixed-current state')
    fields = arrays_for(mesh, net, state, q)
    audit_linear(row['linear'], [row])
    audit_state(d, mesh, row, row, fields, amps)
    return row, fields


def next_grid(labels, split, fields):
    """Do not repeat the same worst control volume at the same resolution."""
    delta, _, _, _ = blocks.nested_delta(**fields)
    _, cell = np.unravel_index(abs(delta).argmax(), delta.shape)
    x0, y0, x1, y1 = map(int, fields['coarse']['bounds'][cell])
    new, divided, _, details = blocks.refine_regions(labels, fields, existing=split)
    # Except for a previous A+ split, all third-and-later coarse bounds lie
    # on 25 um pixels. This test checks actual coverage by selected 50 um boxes.
    required = {(x, y) for x in range(x0//2, (x1+1)//2) for y in range(y0//2, (y1+1)//2)}
    covered = required.issubset(set(map(tuple, divided)))
    changed = (x1-x0 > 1 and y1-y0 > 1 and covered and new[y0//20, x0//20] == 10)
    return dict(actual_refinement=bool(changed), original_bounds_25um=[x0, y0, x1, y1],
                mask_sha256=details['mask_sha256'], split_sha256=details['split_sha256'],
                expected_fine_rows=7*blocks.grid_size(new, 'fine', divided)[0])


def power_comparison(labels, rows, fields):
    stats = blocks.compare(labels, rows, fields)
    coarse, fine = (fields[k] for k in KINDS)
    def power(field, mult):
        arr = np.stack([np.bincount(field['parent'], weights=q) for q in field['joule_W']])
        return arr.reshape(len(arr), *(mult*np.asarray(labels.shape)))
    q0, q1 = power(coarse, 1), power(fine, 2)
    macro = q0-v24.restrict_uniform(q1, q0.shape, extensive=True)
    # nested_delta takes the mean of the four equal-area children. Scale
    # fine powers by 4 so this compares the two integrals in watts.
    native = blocks.nested_delta(dict(coarse, rise_K=coarse['joule_W']),
                                 dict(fine, rise_K=fine['joule_W']*4))[0]
    stats['joule'] = dict(native_maximum_W=float(abs(native).max()),
                          macro_maximum_W=float(abs(macro).max()),
                          copper_difference_W=abs(rows['coarse']['copper_W']-rows['fine']['copper_W']),
                          layers=[dict(layer=i+1, coarse_W=float(a.sum()), fine_W=float(b.sum()))
                                  for i, (a, b) in enumerate(zip(q0, q1))])
    return stats


def prepare(args, report, save):
    root, added = args.checkpoints, args.levels
    added.mkdir(parents=True, exist_ok=True)
    report['rounds'] = {}
    for r in (4, 5, 6):
        if r > 4:
            folder = added/f'b{r}'
            command = [sys.executable, '-B', '-X', 'utf8', str(args.source/'solver/verify_v24_blocks.py'),
                       '--pilot', str(root/'uniform'), '--refine-from', *map(str, paths(root, added, r-1)),
                       '--stages', str(folder)]
            for grid in (*KINDS, 'pair'):
                output = args.out/f'b{r}-{grid}.json'
                cmd = command+['--report', str(output)]
                if grid in KINDS:
                    cmd.extend(['--grid', grid])
                subprocess.run(cmd, check=True)
                result = json.loads(output.read_bytes())
                check(result['solver_sha256'] == SOLVER and result['status'] == 'diagnostic_only'
                      and not result['formal_pass'], 'Unexpected block solver result')
        labels, split, _, rows, fields, metrics = fixture(root, added, r)
        if r > 4:
            predicted = report['rounds'][str(r-1)]['next']
            check(predicted['mask_sha256'] == v24.fingerprint(labels)
                  and predicted['split_sha256'] == v24.fingerprint(split.ravel())
                  and predicted['expected_fine_rows'] == rows['fine']['rows'],
                  'Actual refinement differs from the audited plan')
        entry = dict(comparison=metrics, peaks_C=[rows[k]['peak_C'] for k in KINDS])
        report['rounds'][str(r)] = entry
        save()
        if r > 4 and metrics['within_thresholds']:
            report['target'] = r
            break
        if r == 6:
            raise ValueError('R6 did not pass the native and macro 10 A gates')
        entry['next'] = next_grid(labels, split, fields)
        print('Next grid', entry['next'])
        save()
        check(entry['next']['actual_refinement'], 'Cannot resolve the worst native cell any further')
    index = dict(commit=PIN, solver=SOLVER, audit=sha(Path(__file__)), source_run=RUN, target=r,
                 original=sha(root/'manifest.json'), sha256=extra_files(added, r))
    (added/'manifest.json').write_text(json.dumps(index, indent=2), encoding='utf8')
    report['additional'] = index


def field_digest(fields):
    return v24.fingerprint(*(fields[k] for k in ('bounds', 'parent', 'rise_K', 'joule_W')))


def load_result(path):
    row = json.loads(path.read_bytes())
    check(row['status'] == 'diagnostic_only' and row['audit'] == sha(Path(__file__))
          and row['solver'] == SOLVER and row['commit'] == PIN and not row['formal_pass'],
          'Mismatched diagnostic output')
    return row


def pair(args, labels, old, target, report):
    results = {k: load_result(args.out/f'search-{k}.json') for k in KINDS}
    fixed_rows, fixed_fields = {}, {}
    for kind in KINDS:
        previous = results[kind]
        expected = field_digest(old[kind])
        check(previous['target'] == target and previous['original_field_sha256'] == expected
              and previous['grid'] == kind and previous['search_status'] == 'bracketed'
              and previous['rated_check']['same_hotspot'], 'Wrong search trial archive')
        checked = load_result(args.out/f'fixed-{kind}.json')
        check(checked['target'] == target and checked['original_field_sha256'] == expected
              and checked['grid'] == kind and checked['fixed']['current_A'] == 35., 'Wrong 35 A trial archive')
        fixed_rows[kind] = checked['fixed']
        path = args.levels/f'fixed-{kind}.npz'
        check(sha(path) == checked['field_file_sha256'], 'Damaged local 35 A result')
        with np.load(path, allow_pickle=False) as data:
            fields = {name:data[name] for name in ('bounds','parent','rise_K','joule_W')}
        check(all(np.array_equal(fields[key], old[kind][key]) for key in ('bounds','parent')),
              'High-current trial changed the grid')
        fixed_fields[kind] = fields
    report['comparison_35A'] = power_comparison(labels, fixed_rows, fixed_fields)
    report['brackets'] = {k: results[k]['ampacity'] for k in KINDS}
    report['current_worst_relative'] = v24.current_error(*report['brackets'].values())
    report['current_within_two_percent'] = report['current_worst_relative'] <= gates['current_worst_relative']
    print('35 A', report['comparison_35A']['macro']['maximum_K'], 'K macro,',
          report['comparison_35A']['nested']['maximum_K'], 'K native')
    print('Brackets', report['brackets'], report['current_worst_relative'])


def execute(args):
    root, out = args.checkpoints, args.out
    out.mkdir(parents=True, exist_ok=True)
    report = dict(commit=PIN, source_run=RUN, solver=SOLVER, audit=sha(Path(__file__)), board_sha256=BOARD,
                  phase=args.phase, grid=args.grid, gates=gates, status='unverified',
                  formal_pass=False, ampacity_verified=False)
    suffix = '-'+args.grid if args.grid else ''
    path = out/(args.phase+suffix+'.json')
    check(not path.exists(), 'Choose a new output path')

    def save():
        raw = json.dumps(report, ensure_ascii=False, allow_nan=False, indent=2)
        partial = path.with_suffix('.partial')
        partial.write_text(raw+'\n', encoding='utf8')
        partial.replace(path)

    save()
    try:
        if args.phase == 'prepare':
            prepare(args, report, save)
        else:
            target = report['target'] = verify_levels(root, args.levels)
            labels, split, base, rows, fields, metrics = fixture(root, args.levels, target)
            check(metrics['within_thresholds'], 'Cannot use an unstable reference')
            kind = args.grid
            if args.phase == 'compare':
                pair(args, labels, fields, target, report)
            else:
                report['original_field_sha256'] = field_digest(fields[kind])
                if args.phase in ('prefix', 'search'):
                    replay(kind, labels, split, base[kind], rows[kind], fields[kind], report, save,
                           full=args.phase == 'search')
                else:
                    row, values = fixed(kind, labels, split, base[kind], rows[kind], fields[kind])
                    field_path = args.levels/f'fixed-{kind}.npz'
                    with field_path.open('xb') as stream:
                        np.savez(stream, **values)
                    report.update(fixed=row, field_file_sha256=sha(field_path))
                    print('35 A', kind, row['peak_C'], 'C', row['copper_W'], 'W', row['status'])
        check(v24.solver_digest() == SOLVER, 'Pinned sources changed during verification')
        report.update(status='diagnostic_only')
    except Exception as exc:
        report['reason'] = str(exc) or type(exc).__name__
        raise
    finally:
        save()
        print(path.name, report['status'], 'SHA256', sha(path))


def self_test():
    """Two-layer synthetic strip at 40 C. Fixed 11 A exercises an over-limit result."""
    labels = np.ones((8, 16), dtype=np.int32)
    labels[2:6, 2:6] = 2
    labels[3:5, 3:5] = 3
    rows, fields = {}, {}
    for kind in KINDS:
        d = amp.request(kind, tiny=True, rated=True)
        base = {}
        amp.solve(d, kind, base)
        old, rated = blocks.one_level(labels, base, kind, tiny=True, local_groups=True)
        output = {}
        replay(kind, labels, None, base, rated, old, output, lambda: None, tiny=True)
        check(len(output['trials']) == 2, 'Prefix did not stop after the accepted 10 A state')
        if kind == 'coarse':
            full = {}
            replay(kind, labels, None, base, rated, old, full, lambda: None, full=True, tiny=True)
            check(full['ampacity']['width_A'] <= .01 and len(full['trials']) > 2, 'Search did not resume')
            json.dumps(full, allow_nan=False)
        rows[kind], fields[kind] = fixed(kind, labels, None, base, rated, old, 11., tiny=True)
        for key in ('rise_K','joule_W'):
            invalid = dict(old)
            invalid[key] = old[key].copy()
            invalid[key][0,0] += .01
            try:
                field_errors(d, old, invalid, rated, rated)
            except ValueError:
                pass
            else:
                raise AssertionError('Damaged field was accepted')
    stats = power_comparison(labels, rows, fields)
    check(all(rows[k]['exceeded'] for k in KINDS), 'Expected a verified high-current event')
    json.dumps(stats, allow_nan=False)
    print('Tiny 10 A replay and 11 A independent spatial/power comparison passed')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--self-test', action='store_true')
    parser.add_argument('--phase', choices=('prepare', 'prefix', 'search', 'fixed', 'compare'))
    parser.add_argument('--grid', choices=KINDS)
    parser.add_argument('--checkpoints', type=Path)
    parser.add_argument('--levels', type=Path)
    parser.add_argument('--out', type=Path)
    args = parser.parse_args()
    if not args.self_test and (not all((args.phase, args.checkpoints, args.levels, args.out))
                               or bool(args.grid) != (args.phase in ('prefix', 'search', 'fixed'))):
        parser.error('Expected --phase, --checkpoints, --levels, --out and --grid for single-grid trials')
    args.source = args.source.resolve()
    pin(args.source)
    # Defer solver imports until the checkout and full source digest are verified.
    global np, blocks, search, amp, ref, v24, gates
    import numpy as np
    import verify_v24_blocks as blocks
    import verify_v24_block_search as search
    import verify_v24_ampacity as amp
    import verify_v24_reference as ref
    import verify_v24_accuracy as v24
    check(v24.solver_digest() == SOLVER and v24.BOARD_SHA == BOARD, 'Imported different solver sources')
    gates = v24.GATES
    if args.self_test:
        self_test()
    else:
        execute(args)


if __name__ == '__main__':
    main()
