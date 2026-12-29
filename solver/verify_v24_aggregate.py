"""Compare the full split-raster V24 smart board with the 0.25 mm FVM.

The linear preconditioner is the only change to the smart problem. Each
grid runs in an independent process. This is a diagnostic, regardless of
the paired errors: it cannot establish convergence of the uniform grid.
"""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import time

import numpy as np

from pcbthermal import memory
import verify_v24_accuracy as reference
from verify_v24_accuracy import GATES, Unverified, require
from verify_v24_ampacity import request, solve


def _save(path, report):
    raw = json.dumps(report, allow_nan=False, ensure_ascii=False, indent=2)
    tmp = path.with_name(path.name + '.tmp')
    with tmp.open('x', encoding='utf-8') as out:
        out.write(raw + '\n')
    tmp.replace(path)


def _case(name, folder, *, rated_only=False, tiny=False):
    smart = name == 'smart'
    data = request(name, rated=rated_only, tiny=tiny)
    if smart:
        data['electrical']['adaptive_mesh']['aggregate_steady'] = True
    started = time.monotonic()
    report = dict(status='running', formal_pass=False, solver_sha256=reference.solver_digest(),
                  request_sha256=reference.request_digest(data), rated_only=rated_only, grid=name)
    result = folder / f'{name}.json'
    row = report['case'] = {}

    def progress():
        report.update(seconds=time.monotonic()-started, peak_rss_bytes=memory.peak_rss_bytes())
        _save(result, report)

    progress()
    try:
        field = solve(data, name, row, on_trial=progress)
        require(reference.solver_digest() == report['solver_sha256'], 'Source changed while solving')
        if smart:
            mesh = row['adaptive']
            require(mesh['compact_steady'] and mesh['aggregate_steady'] and mesh['anchors_preserved'],
                    'Board-only anchored CSR path was not used')
            info = row['preconditioner']
            require(info['method'] == 'amg' and info['smoother'] == 'aggregation'
                    and info['aggregation']['rows'] == row['thermal_rows']
                    and not info.get('fallback'), 'Expected the actual aggregated SPD preconditioner')
        if not rated_only:
            require(row['search_status'] == 'bracketed' and any(t['current_A'] == 0 for t in row['trials']),
                    'No electrical zero and temperature bracket')
        with (folder / f'{name}.npy').open('xb') as stream:
            np.save(stream, field, allow_pickle=False)
        report.update(status='complete', field_sha256=reference.fingerprint(field))
    except (ValueError, Unverified, MemoryError) as exc:
        report.update(status='unverified', reason=str(exc),
                      budget_refused=isinstance(exc, MemoryError) or reference.budget_refusal(exc))
        raise
    finally:
        progress()
        print(name, report['status'], 'RSS', report['peak_rss_bytes'], 'seconds', round(report['seconds'], 2),
              row.get('thermal_rows'), row.get('peak_C'), row.get('ampacity'), flush=True)


def _compare(folder, cases, digest, *, rated_only=False):
    fields = {}
    for name in ('fine', 'smart'):
        row = cases[name]
        require(row['solver_sha256'] == digest and row['grid'] == name and row['status'] == 'complete'
                and row['rated_only'] is rated_only, 'Incomplete or mismatched V24 study')
        field = np.load(folder / f'{name}.npy', allow_pickle=False)
        require(reference.fingerprint(field) == row['field_sha256'], 'Stale V24 field')
        fields[name] = field
    metrics = reference.compare(cases['smart']['case'], cases['fine']['case'], fields['smart'], fields['fine'])
    checks = ['maximum_K', 'native_peak_K', 'capacity_relative']
    if not rated_only:
        checks.append('current_worst_relative')
    return metrics, {key: metrics[key] <= GATES[key] for key in checks}


def run(folder, *, rated_only=False, tiny=False):
    report = dict(status='running', formal_pass=False, ampacity_verified=False,
                  solver_sha256=reference.solver_digest(), rated_only=rated_only, gates=GATES,
                  independent_reference_stable=None, cases={})
    result = folder / 'comparison.json'
    for name in ('smart', 'fine'):
        command = [sys.executable, '-B', str(Path(__file__).resolve()),
                   '--child', name, '--output', str(folder)]
        if rated_only:
            command.append('--rated-only')
        if tiny:
            command.append('--tiny')
        status = subprocess.call(command)
        path = folder / f'{name}.json'
        if path.exists():
            report['cases'][name] = json.loads(path.read_bytes())
        if status != 0:
            report.update(status='unverified', stopped_at=name, child_exit=status)
            _save(result, report)
            return 2
        _save(result, report)
    metrics, criteria = _compare(folder, report['cases'], report['solver_sha256'], rated_only=rated_only)
    report.update(status='self_test' if tiny else 'diagnostic_only',
                  criteria=criteria, comparison=metrics,
                  reason='Pairwise comparison only. A uniform convergence study is required for acceptance.')
    _save(result, report)
    print('V24 aggregate vs uniform', metrics, 'diagnostic criteria', criteria, flush=True)
    return 0


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, help='New output directory, including both audited grids')
    parser.add_argument('--rated-only', action='store_true', help='Solve 10 A without the current search')
    parser.add_argument('--self-test', action='store_true', help='Run the generated, small two-grid case')
    parser.add_argument('--child', choices=('smart', 'fine'), help=argparse.SUPPRESS)
    parser.add_argument('--tiny', action='store_true', help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.self_test:
        if args.output or args.child or args.tiny:
            parser.error('Self-test uses a private temporary directory')
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            result = run(folder, rated_only=args.rated_only, tiny=True)
            if not result:
                values = json.loads((folder/'comparison.json').read_bytes())
                assert all(values['criteria'].values()) and not values['formal_pass']
                child = values['cases']['smart']
                child['field_sha256'] = 'wrong'
                try:
                    _compare(folder, values['cases'], values['solver_sha256'], rated_only=args.rated_only)
                except Unverified:
                    pass
                else:
                    raise AssertionError('Stale field was accepted')
            sys.exit(result)
    if not args.output:
        parser.error('Specify a new output directory or --self-test')
    if args.child:
        if not args.output.is_dir() or any((args.output/f'{args.child}.{ext}').exists() for ext in ('npy','json')):
            parser.error('Child case output exists or directory missing')
        _case(args.child, args.output, rated_only=args.rated_only, tiny=args.tiny)
    else:
        if args.tiny:
            parser.error('Use --self-test for small cases')
        args.output.mkdir()
        sys.exit(run(args.output, rated_only=args.rated_only))
