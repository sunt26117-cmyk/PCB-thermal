"""Independent V24 pin-4 contact assumption. Never certifies the original case.

--dry-run                   read Gerber/paste and check requests, no thermal solve
--self-test                 small generated two-layer strip, all five stages
--output NEW [--rated-only] 10 A uniform pair, then gated searches unless rated only
"""
import argparse
import json
import multiprocessing
from pathlib import Path
import tempfile
import time

import numpy as np

from pcbthermal import memory
import verify_v24_accuracy as v24
import verify_v24_ampacity as amp
import verify_v24_reference as reference
from verify_v24_accuracy import GATES, Unverified, require
from verify_v24_aggregate import _save
from verify_v24_pad_audit import audit


MODEL = 'bldc-top-pin4-uniform-1W-v1'
REFS = ('coarse', 'fine')


def contacts():
    """Read unrounded copper/paste flash rectangles on electrically verified nets."""
    evidence = audit()
    pins = {ref: evidence['sources'][ref]['pins']['4'] for ref in v24.MOS}
    require(evidence['board_sha256'] == v24.BOARD_SHA and evidence['datum_mm'] == [0., 0.]
            and [p['net'] for p in pins.values()] == ['VIN', 'U', 'VIN', 'V', 'VIN', 'W']
            and all(len({p[key] for p in pins.values()}) == 6 for key in ('copper_op', 'paste_op')),
            'Wrong fixture, pad network or duplicate pin-4 flash')
    for ref, p in pins.items():
        x, y = p['center_mm']
        w, h = p['size_mm']
        require(np.allclose([w, h], [7.18053, 10.56640], rtol=0, atol=1.e-10)
                and abs(w*h-p['area_mm2']) < 1.e-8 and w/2 < x < 100.-w/2 and h/2 < y < 100.-h/2,
                f'{ref}: invalid rectangular footprint')
    return dict(top=evidence['top'], paste=evidence['paste'], pins=pins)


def request(kind, pads, *, rated=False, tiny=False):
    """Keep the original probes, stack, artwork, DC terminals and search settings."""
    d = amp.request(kind, rated=rated, tiny=tiny)
    cfg = d['electrical']
    if not tiny:
        require(d['ambient'] == 25. and d['cu'] == [35]*4 and d['copperOnly'] is False
                and d['rasterMM'] == .025 and cfg['pixel_mm'] == .05 and cfg['current_A'] == 10.
                and d['nonlinear']['tLimitC'] == 150. and cfg['ports'] == v24.ports('VIN')
                and [s[0] for s in d['sources']] == list(v24.MOS)
                and all(s[1] == 1 and s[4:] == [4.5, 4., 1.] for s in d['sources']),
                'Unexpected original V24 fixture')
    sources = []
    for ref, layer, x, y, w, h, power in d['sources']:
        if tiny:
            box = [x+.08, y-.03, .61, .55]
        else:
            pin = pads['pins'][ref]
            box = [*pin['center_mm'], *pin['size_mm']]
        sources.append([ref, layer, *box, power])
    d['sources'] = sources
    if kind == 'smart':
        cfg['adaptive_mesh']['aggregate_steady'] = True
    return d


def check_deposit(d, observed):
    """Independent analytic rectangle overlaps, including every partially covered cell."""
    expected = np.zeros_like(observed)
    _, ny, nx = expected.shape
    x, y = np.linspace(0., d['width'], nx+1), np.linspace(0., d['height'], ny+1)
    for _, layer, cx, cy, w, h, watts in d['sources']:
        wx = np.maximum(0., np.minimum(x[1:], cx+w/2)-np.maximum(x[:-1], cx-w/2))
        wy = np.maximum(0., np.minimum(y[1:], cy+h/2)-np.maximum(y[:-1], cy-h/2))
        expected[layer-1] += np.outer(wy, wx)*(watts/(w*h))
    error = float(abs(expected-observed).max())
    require(error <= GATES['projection_W']
            and abs(float(observed.sum())-sum(s[-1] for s in d['sources'])) <= GATES['projection_W'],
            'Applied MOS power differs from the geometric pad overlap')
    return error


def worker(folder, stage, d, identity, rated):
    """One solver process per grid. The parent only accepts completed artifacts."""
    kind = identity['kind']
    start = time.monotonic()
    row = dict(identity=identity, status='running')

    def save():
        row.update(seconds=time.monotonic()-start, peak_rss_bytes=memory.peak_rss_bytes())
        _save(folder/(stage+'.json'), row)

    save()
    try:
        fields = {} if rated else None
        rise = amp.solve(d, kind, row, components=fields, on_trial=save)
        require(v24.solver_digest() == identity['solver_sha256'], 'Solver changed during stage')
        if kind == 'smart':
            mesh, info = row['adaptive'], row['preconditioner']
            require(mesh['aggregate_steady'] and mesh['compact_steady'] and mesh['anchors_preserved']
                    and info['aggregation']['rows'] == row['thermal_rows'] and not info.get('fallback'),
                    'Smart thermal solver or anchoring changed')
        row['field_sha256'] = v24.fingerprint(rise)
        if rated:
            row['pad_deposit_max_error_W'] = check_deposit(d, fields['mos_W'])
            fields['rise_K'] = rise
            reference.write_case(folder/(stage+'.npz'), row, fields)
        else:
            with (folder/(stage+'.npy')).open('xb') as stream:
                np.save(stream, rise, allow_pickle=False)
    except Exception as exc:
        row.update(status='incomplete', reason=str(exc) or type(exc).__name__,
                   budget_refused=isinstance(exc, MemoryError) or v24.budget_refusal(exc))
        raise
    finally:
        save()


def run_case(folder, report, kind, *, rated, tiny):
    stage = ('rated_' if rated else 'search_')+kind
    d = request(kind, report['contacts'], rated=rated, tiny=tiny)
    expected = reference.identity(kind, d, report['solver_sha256'])
    expected.update(model=report['model'], board_sha256=report['board_sha256'])
    args = folder, stage, d, expected, rated
    report['stage'] = stage
    _save(folder/'comparison.json', report)
    print('Starting', stage, flush=True)
    child = multiprocessing.get_context('spawn').Process(target=worker, args=args)
    child.start()
    child.join()
    path = folder/(stage+'.json')
    require(path.is_file(), f'{stage}: missing results, worker exit {child.exitcode}')
    row = json.loads(path.read_bytes())
    report['rated_cases' if rated else 'cases'][kind] = row
    if row.get('budget_refused'):
        raise memory.MemoryGuardError(row['reason'])
    require(v24.solver_digest() == report['solver_sha256'], f'{stage}: solver changed during the study')
    require(child.exitcode == 0 and row['status'] == 'complete' and row['identity'] == expected
            and row['conditions'] == v24.conditions(d) and row['requested_mesh'] == kind,
            f"{stage}: {row.get('reason', 'incomplete or inconsistent result')}")
    if rated:
        saved, fields = reference.read_case(folder/(stage+'.npz'), expected, d, amp.check_summary)
        require(saved['field_sha256'] == row['field_sha256'] == v24.fingerprint(fields['rise_K']),
                'Mismatched 10 A field and report')
        return fields
    field = np.load(folder/(stage+'.npy'), allow_pickle=False)
    require(v24.fingerprint(field) == row['field_sha256'] and row['search_status'] == 'bracketed'
            and row['search_trials'] == len(row['trials']), 'Missing search trial or altered result')
    return field


def pair(cases, fields, test, *, rated=False):
    values = v24.compare(cases[test], cases['fine'], fields[test], fields['fine'])
    keys = ['maximum_K', 'native_peak_K', 'capacity_relative']
    if not rated:
        keys.append('current_worst_relative')
    checks = {k: values[k] <= GATES[k] for k in keys}
    return dict(metrics=values, checks=checks, within_thresholds=all(checks.values()))


def repeat(rated, case, initial, repeated):
    """The search repeats 10 A after 0 A. Require the same physical board and grid."""
    for key in ('dc_sha256', 'thermal_sha256', 'dc_topology', 'thermal_topology', 'cell_mm', 'thermal_rows'):
        require(rated[key] == case[key], f'Different {key} in 10 A repeat')
    require(initial.shape == repeated.shape, 'Wrong 10 A repeat shape')
    errors = dict(maximum_K=float(abs(initial-repeated).max()),
                  native_peak_K=abs(rated['peak_C']-case['peak_C']),
                  capacity_relative=abs(rated['capacity_J_K']/case['capacity_J_K']-1.))
    require(all(v <= GATES[k] for k, v in errors.items()), 'Inconsistent 10 A repeat')
    return errors


def study(folder, report, *, rated_only=False, tiny=False):
    rated = {k: run_case(folder, report, k, rated=True, tiny=tiny) for k in REFS}
    rated_fields = {k: r['rise_K'] for k, r in rated.items()}
    rated_pair = report['rated'] = pair(report['rated_cases'], rated_fields, 'coarse', rated=True)
    attr = rated_pair['attribution'] = reference.attribution(rated)
    require(attr['mos']['max_input_difference_W'] <= GATES['projection_W'],
            'Pin-4 powers do not match under restriction')
    del rated
    print('10 A reference', rated_pair['checks'], rated_pair['metrics']['maximum_K'], 'K', flush=True)
    if not rated_pair['within_thresholds']:
        report.update(reference_stable=False, reason='10 A uniform references disagree. Searches skipped.')
        return 'diagnostic_only'
    if rated_only:
        report.update(reason='10 A only. No current intervals or smart comparison.')
        return 'diagnostic_only'
    cases = report['cases']
    fields = {}
    for k in REFS:
        fields[k] = run_case(folder, report, k, rated=False, tiny=tiny)
        cases[k]['repeat_10A'] = repeat(report['rated_cases'][k], cases[k], rated_fields[k], fields[k])
    del rated_fields
    uniform = report['reference_sensitivity'] = pair(cases, fields, 'coarse')
    report['reference_stable'] = uniform['within_thresholds']
    if not report['reference_stable']:
        report.update(reason='Independent uniform searches disagree. Smart search skipped.')
        return 'diagnostic_only'
    fields['smart'] = run_case(folder, report, 'smart', rated=False, tiny=tiny)
    smart = report['smart_vs_fine'] = pair(cases, fields, 'smart')
    if not smart['within_thresholds']:
        report.update(reason='Smart and uniform fine disagree under the pin-4 assumption.')
        return 'diagnostic_only'
    return 'self_test' if tiny else 'pad_model_pass'


def run(folder, *, rated_only=False, tiny=False):
    folder.mkdir()
    report = dict(model='synthetic-strip' if tiny else MODEL,
                  board_sha256=None if tiny else v24.BOARD_SHA, solver_sha256=v24.solver_digest(),
                  gates=GATES, limit_C=40. if tiny else 150., rated_only=rated_only,
                  formal_pass=False, ampacity_verified=False, pad_model_pass=False, reference_stable=None,
                  status='running', stage='geometry', rated_cases={}, cases={})
    result = folder/'comparison.json'
    _save(result, report)
    try:
        report['contacts'] = None if tiny else contacts()
        status = study(folder, report, rated_only=rated_only, tiny=tiny)
        report.update(status=status, pad_model_pass=status == 'pad_model_pass')
    except Exception as exc:
        report.update(status='unverified', reason=str(exc) or type(exc).__name__,
                      budget_refused=isinstance(exc, MemoryError) or v24.budget_refusal(exc))
        raise
    finally:
        _save(result, report)
    print(report['status'], report.get('reason', ''), result, flush=True)
    return report


def dry_run():
    pads = contacts()
    checks = {}
    for rated, kinds in ((True, REFS), (False, (*REFS, 'smart'))):
        physical = None
        for kind in kinds:
            d = request(kind, pads, rated=rated)
            if physical is None:
                physical = v24.conditions(d)
            require(physical == v24.conditions(d), 'Inconsistent pad-model requests')
            checks[('rated_' if rated else 'search_')+kind] = v24.request_digest(d)
    print(json.dumps(dict(model=MODEL, board_sha256=v24.BOARD_SHA, contacts=pads,
                          sources=d['sources'], request_sha256=checks,
                          thermal_solve=False, formal_pass=False, pad_model_pass=False),
                     ensure_ascii=False, allow_nan=False, indent=2))


def self_test():
    from unittest.mock import patch
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)/'strip'
        result = run(folder, tiny=True)
        assert result['status'] == 'self_test' and result['reference_stable']
        assert not any(result[k] for k in ('formal_pass', 'ampacity_verified', 'pad_model_pass'))
        assert result['smart_vs_fine']['within_thresholds'] and len(result['cases']) == 3

        # Inject a local temperature error without any additional nonlinear solves.
        def bad_case(folder, report, kind, *, rated, tiny):
            assert rated and tiny
            with np.load(folder/('rated_'+kind+'.npz'), allow_pickle=False) as data:
                fields = {k: data[k] for k in ('rise_K', 'mos_K', 'mos_W', 'joule_W')}
            if kind == 'coarse':
                fields['rise_K'][0, 0, 0] += 5.
            return fields

        result['cases'] = {}
        with patch(__name__+'.run_case', bad_case):
            assert study(folder, result, tiny=True) == 'diagnostic_only'
        assert result['reference_stable'] is False and not result['cases']
    print('Pin-4 independent study and early-stop checks passed')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--output', type=Path, help='New directory for all stage files')
    mode.add_argument('--self-test', action='store_true')
    mode.add_argument('--dry-run', action='store_true')
    parser.add_argument('--rated-only', action='store_true')
    args = parser.parse_args()
    if args.rated_only and not args.output:
        parser.error('--rated-only needs --output')
    if args.self_test:
        self_test()
    elif args.dry_run:
        dry_run()
    else:
        run(args.output, rated_only=args.rated_only)
