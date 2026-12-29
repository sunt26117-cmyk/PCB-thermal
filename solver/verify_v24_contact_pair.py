"""Cross-check the registered R5 fixed-current fields and two independent searches.

Use --grid coarse|fine --out <new-directory> in separate processes, followed
by --compare <coarse-directory> <fine-directory> --out <new-report.json>.
No previous temperature, bracketing result or measured limit is imported.
"""
import argparse
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from verify_v24_accuracy import GATES, Unverified, conditions, current_error, request_digest, require, solver_digest
from verify_v24_ampacity import checked_interval, request
from verify_v24_block_search import run_search
import verify_v24_contact as contact
from verify_v24_uniform import digest

GRIDS = ('coarse', 'fine')


def audit(d, record, fixed, path):
    """Recheck the actual accepted trials, including raw linear residuals."""
    cfg = d['nonlinear']
    require(record['schema'] == 'registered-search-1' and record['gates'] == GATES
            and record['status'] == 'diagnostic_only' and record['formal_pass'] is False
            and record['ampacity_verified'] is False and record['solver_sha256'] == solver_digest()
            and record['conditions'] == conditions(d) and record['grid'] == fixed['grid']
            and record['fixed_sha256'] == digest(path/'report.json')
            and record['request_sha256'] == request_digest(d)
            and record['limit_C'] == cfg['tLimitC'] and record['settings'] == d['electrical']['search']
            and record['history_enabled'] is True and fixed['rated_only'] is False,
            'Incompatible registered search')
    for name in (*contact.PHYSICAL, 'mask_sha256', 'split_sha256', 'board_sha256', 'layers', 'stack_layers',
                 'control_volumes', 'capacity_J_K', 'bounds_unit_mm', 'rows', 'nnz', 'mapping_error', 'sources_W'):
        require(record[name] == fixed[name], f'Fixed-current and search inputs differ at {name}')
    trials, interval = record['trials'], record['ampacity']
    require(len(trials) <= record['settings']['max_trials']
            and abs(record['fixed_device_W']-fixed['sources_W']) <= GATES['projection_W']
            and len(record['repeat_max_K']) == 2 and all(0. <= e <= cfg['tolT'] for e in record['repeat_max_K']),
            'Missing or changed fixed-current repeats')
    linear = record['linear']
    start = 0
    for i, t in enumerate(trials):
        current = t['current_A']
        require(t['source_powers_W'] == [s[-1] for s in d['sources']]
                and all(t['thermal_hotspot'][k] == t['hot'][k] for k in ('layer', 'x_mm', 'y_mm'))
                and 0. <= t['max_dT_K'] <= cfg['tolT'] and 0. <= t['rel_dP'] <= cfg['tolP']
                and t['projections'] == t['iterations']+1
                and 0 < t['iterations'] == t['linear_solves'] <= cfg['maxIter']
                and all(0 <= t[k] <= GATES['projection_W'] for k in (
                    'max_projection_error_W', 'endpoint_projection_W', 'max_unbalanced_flux_W'))
                and all(0 <= t[k] <= GATES['balance_W'] for k in ('residual_W', 'balance_W', 'deferred_change_W'))
                and math.isclose(current*t['drop_mV']/1000., t['copper_W'], rel_tol=1.e-7, abs_tol=1.e-12)
                and abs(sum(x['ambient_W'] for x in t['layers'])-t['copper_W']-fixed['sources_W'])
                    <= GATES['balance_W'], 'Invalid registered electrothermal search trial')
        if i < 2:
            other = fixed['trials'][i]
            require(current == other['current_A'] and t['exceeded'] is other['exceeded']
                    and abs(t['peak_C']-other['peak_C']) <= record['repeat_max_K'][i]+1.e-12,
                    'Cold trial and search repeat differ')
        stop = start+t['linear_solves']
        solves = linear['history'][start:stop]
        require(len(solves) == t['linear_solves'] and t['linear_iterations'] == sum(x['iterations'] for x in solves)
                and all(x['status'] == 0 and 0 <= x['residual_W'] <= x['limit_W'] for x in solves),
                'Invalid linear history')
        start = stop
    require(start == len(linear['history']) == linear['solves']
            and sum(t['linear_iterations'] for t in trials) == linear['iterations'], 'Unexpected PCG calls')
    bounds = dict(status=record['search_status'], trials=trials, lower_A=interval['lower_A'],
                  upper_A=interval['upper_A'], allowable_A=interval['lower_A'],
                  first_exceeded=interval['upper_event'], reason='verified endpoints')
    require(interval == checked_interval(bounds, cfg['tLimitC'], d['width'], d['height'], len(d['cu'])),
            'Unverified current interval')


def write(path, data):
    with path.open('x', encoding='utf-8') as stream:
        json.dump(data, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write('\n')


def run(kind, path, *, tiny=False):
    fixed, fields = contact.run(path, kind, tiny=tiny)
    rises = fields['rise_K']
    del fields
    d = request(kind, tiny=tiny)
    labels, split = contact.geometry(contact.TEMPLATE, tiny)
    record = contact.metadata(d, kind, labels, split, tiny, False)
    record.update(schema='registered-search-1', fixed_sha256=digest(path/'report.json'),
                  status='pending', repeat_max_K=[])
    circuit, mesh, net = contact.prepare(d, kind, labels, split, record)

    def save():
        pending = path/'search.pending'
        pending.write_text(json.dumps(record, allow_nan=False), encoding='utf-8')
        pending.replace(path/'search-progress.json')

    def inspect(state):
        i = len(record['trials'])
        if i < 2:
            native = state.reshape(net.nl, mesh.n)[:net.n_board]
            record['repeat_max_K'].append(float(np.max(abs(native-rises[i]))))

    run_search(d, circuit, mesh, net, record, save, history=True, inspect=inspect, labels=labels)
    record.update(status='diagnostic_only')
    audit(d, record, fixed, path)
    write(path/'search.json', record)
    (path/'search-progress.json').unlink()
    print(kind, record['ampacity'], 'repeat deltas', record['repeat_max_K'], flush=True)


def compare(folders, *, tiny=False):
    reports, fields, searches, hashes = {}, {}, {}, {}
    for k, path in zip(GRIDS, folders, strict=True):
        reports[k], fields[k] = contact.read_case(path, k, tiny=tiny)
        hashes[k] = {n: digest(path/n) for n in ('report.json', 'search.json', 'fields.npz')}
        row = searches[k] = json.loads((path/'search.json').read_bytes())
        audit(request(k, tiny=tiny), row, reports[k], path)
    labels, _ = contact.geometry(contact.TEMPLATE, tiny)
    comparisons = contact.compare_cases(reports, fields, labels)
    intervals = {k: row['ampacity'] for k, row in searches.items()}
    error = current_error(intervals['coarse'], intervals['fine'])
    return dict(status='diagnostic_only', formal_pass=False, ampacity_verified=False,
                solver_sha256=solver_digest(), digests=hashes, gates=GATES,
                scope='Two R5 block grids with heater contacts. Uniform convergence remains independent.',
                thermal_within_gates=all(t['within_thresholds'] for t in comparisons),
                comparisons=comparisons, intervals=intervals, current_worst_relative=error,
                current_within_gate=error <= GATES['current_worst_relative'],
                repeat_max_K={k: row['repeat_max_K'] for k, row in searches.items()})


def self_test():
    with TemporaryDirectory() as folder:
        paths = [Path(folder)/k for k in GRIDS]
        for kind, path in zip(GRIDS, paths):
            run(kind, path, tiny=True)
        result = compare(paths, tiny=True)
        require(len(result['comparisons']) == 3 and not result['formal_pass'], 'Incomplete comparison')
        meta = paths[0]/'search.json'
        row = json.loads(meta.read_bytes())
        row['trials'][1]['endpoint_projection_W'] = 1.
        meta.write_text(json.dumps(row), encoding='utf-8')
        try:
            compare(paths, tiny=True)
        except Unverified:
            print('PASS registered searches, repeats and detection of changed endpoint power')
            return
        raise AssertionError('Changed power was accepted')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument('--self-test', action='store_true')
    source.add_argument('--grid', choices=GRIDS)
    source.add_argument('--compare', type=Path, nargs=2, metavar=('COARSE', 'FINE'))
    parser.add_argument('--out', type=Path)
    args = parser.parse_args()
    if args.self_test:
        if args.out:
            parser.error('--self-test takes no output path')
        return self_test()
    if not args.out or args.out.exists():
        parser.error('Supply a new --out path')
    if args.grid:
        run(args.grid, args.out)
    else:
        result = compare(args.compare)
        write(args.out, result)
        print(result['status'], result['current_worst_relative'])


if __name__ == '__main__':
    main()
