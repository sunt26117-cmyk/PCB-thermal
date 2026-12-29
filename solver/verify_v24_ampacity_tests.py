"""Fast V24 ampacity controls. No full-size PCB solver is invoked."""
from copy import deepcopy
from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

import verify_v24_ampacity as a


def rejects(call):
    try:
        call()
    except a.Unverified:
        return
    raise AssertionError('Invalid comparison accepted')


def history():
    folder = Path(__file__).resolve().parents[1]/'docs'/'handoff'/'desktop'
    path = folder/'ampacity-150C.json'
    report = {}
    status = a.archive(path, report)
    assert status == 'diagnostic_only'
    bounds = json.loads(path.read_bytes())['ampacity']
    assert report['trial_count'] == 15 and .008 < report['ampacity']['width_A'] <= .01
    rejects(lambda: a.archive(folder/'ampacity-edge-check.json', {}))
    for bad in (dict(resolved=False), dict(limit_C=149.), dict(peak_C=100.), dict(exceeded=True)):
        edited = deepcopy(bounds)
        edited['trials'][3].update(bad)
        rejects(lambda: a.checked_interval(edited))
    edited = deepcopy(bounds)
    edited['trials'][3]['thermal_hotspot']['x_mm'] = -1.
    rejects(lambda: a.checked_interval(edited))
    rejects(lambda: a.checked_interval(dict(bounds, status='undetermined')))
    rejects(lambda: a.checked_interval(dict(bounds, lower_A=10., allowable_A=10.)))
    edited = deepcopy(bounds)
    edited['first_exceeded']['constraint'] = 'drop'
    rejects(lambda: a.checked_interval(edited))
    # Equal lower endpoints cannot establish the 2% gate on their own.
    interval = dict(lower_A=.25, upper_A=.26, limit_C=150.)
    assert a.v24.current_error(interval, interval) > .02


def refusal():
    with TemporaryDirectory() as tmp:
        args = SimpleNamespace(report=Path(tmp)/'budget.json', archive=None,
                               engineering=False, candidate='edge', preflight=False,
                               rated_only=False, checkpoints=None, grid=None)
        with (redirect_stdout(StringIO()), patch.object(a, 'request', return_value={}),
              patch.object(a.reference, 'preflight', side_effect=ValueError('电路网络组装超出桌面内存预算')),
              patch.object(a, 'solve') as solve):
            code = a.execute(args)
            assert code == 2
            solve.assert_not_called()
        report = json.loads(args.report.read_bytes())
        assert report['budget_refused'] and report['status'] == 'unverified' and not report['formal_pass']

    # Force a pointwise error on the 10 A reference. No search should start.
    original = a.solve

    def perturb(d, kind, out, **kwargs):
        assert d['electrical']['action'] == 'coupled'
        field = original(d, kind, out, **kwargs)
        if kind == 'coarse':
            field[0, 0, 0] += 5.
        return field

    report = {}
    with patch.object(a, 'solve', perturb):
        rejects(lambda: a.study(report, lambda: None, tiny=True))
    assert not report['cases'] and report['reference_stable'] is False


def stages():
    # A rejected smart mesh must not suppress the independent 10 A check.
    def smart_blocked(d, out, iterative):
        out['smart_minimum'] = dict(min_estimated_bytes=2, budget_bytes=1)

    blocked = {}
    with patch.object(a.v24, 'preflight', smart_blocked):
        try:
            a.study(blocked, lambda: None, tiny=True)
        except a.memory.MemoryGuardError:
            pass
        else:
            raise AssertionError('Blocked adaptive mesh allowed a search')
    assert blocked['smart_budget_refused'] and blocked['reference_stable'] and not blocked['cases']
    assert set(blocked['rated_cases']) == {'coarse', 'fine'}
    attr = blocked['rated']['attribution']
    assert attr['mos']['max_input_difference_W'] < 1e-12
    np.testing.assert_allclose(attr['mos']['signed_at_worst_K']+attr['joule']['signed_at_worst_K'],
                               blocked['rated']['reference_sensitivity']['signed_K'], atol=1e-12)
    with patch.object(a.v24, 'preflight', side_effect=AssertionError('Unexpected preflight')):
        partial = {}
        assert a.study(partial, lambda: None, tiny=True, rated_only=True, grid='coarse') == 'diagnostic_only'
        assert partial['reference_stable'] is None and set(partial['rated_cases']) == {'coarse'}

    # Use a real two-layer trial to exercise checkpoint identity and integrity.
    with TemporaryDirectory() as tmp:
        folder = Path(tmp)
        path = folder/'coarse.npz'
        d = a.request('coarse', tiny=True, rated=True)
        expected = a.reference.identity('coarse', d, 'test')
        original = a.request
        with (patch.object(a.reference, '_launch', a.reference.worker),
              patch.object(a.v24, 'solver_digest', return_value='test'),
              patch.object(a, 'request', lambda *args, **kwargs: original(*args, tiny=True, **kwargs))):
            preflight = {}
            a.reference.preflight(a.request('fine'), preflight, 'test')
            assert preflight['connectivity']['selected_vias'] == 2 and 'smart_minimum' in preflight
            row, fields = a.reference.run_case('coarse', d, 'test', folder, a.check_summary)
            assert not row['resumed'] and row['thermal_topology'] == preflight['thermal_topology']
        with patch.object(a.reference.subprocess, 'run', side_effect=AssertionError('Unexpected rerun')):
            loaded, values = a.reference.run_case('coarse', d, 'test', folder, a.check_summary)
            assert loaded['resumed'] and loaded['status'] == 'complete'
            for key, value in fields.items():
                np.testing.assert_array_equal(value, values[key])
            changed = deepcopy(d)
            changed['nonlinear']['tLimitC'] = 39.
            rejects(lambda: a.reference.run_case('coarse', changed, 'test', folder, a.check_summary))
            rejects(lambda: a.reference.run_case('coarse', d, 'old', folder, a.check_summary))
            with patch.dict(a.GATES, maximum_K=2.):
                rejects(lambda: a.reference.run_case('coarse', d, 'test', folder, a.check_summary))
        with np.load(path, allow_pickle=False) as archive:
            contents = dict(archive)
        contents['mos_K'][0, 0, 0] += 1.
        np.savez(path, **contents)
        rejects(lambda: a.reference.read_case(path, expected, d, a.check_summary))
        # Even a correctly checksummed but unresolved trial must not be reused.
        path.unlink()
        row['trials'][0]['resolved'] = False
        a.reference.write_case(path, row, fields)
        rejects(lambda: a.reference.read_case(path, expected, d, a.check_summary))
        path.write_bytes(b'partial')
        rejects(lambda: a.reference.read_case(path, expected, d, a.check_summary))


def engineering_grid(include_patch=False):
    grids = ('coarse', 'fine', 'edge', 'patch') if include_patch else ('coarse', 'fine', 'edge')
    for name in grids:
        progress, row = [], {}

        def save():
            json.dumps(row, allow_nan=False)
            progress.append(len(row['cases'][name].get('trials', [])))

        status = a.single_search(name, row, save, tiny=True)
        assert status == 'diagnostic_only' and not row['formal_pass'] and not row['ampacity_verified']
        assert row['reference_stable'] is None and list(row['cases']) == [name]
        case = row['cases'][name]
        assert progress == [0, *range(1, len(case['trials'])+1), len(case['trials'])]
        assert case['ampacity']['lower_C'] <= 40. < case['ampacity']['upper_C']
        assert case['ampacity']['width_A'] <= .01 and case['status'] == 'complete'
        assert case['dc_pixel_mm'] == (.05 if name in ('coarse', 'fine') else .1)
        assert case['trials'][0]['copper_W'] == 0.
        assert all(abs(t['balance_W']) < 1.e-6 and t['max_projection_error_W'] < 1.e-12
                   and t['resolved'] for t in case['trials'])


def self_test(include_patch=False):
    history()
    refusal()
    stages()
    engineering_grid(include_patch)
    formal, engineering = {}, {}
    status = a.study(formal, lambda: None, tiny=True)
    assert status == 'self_test'
    assert formal['reference_stable'] and formal['smart_vs_fine']['current_worst_relative'] <= .02
    status = a.study(engineering, lambda: None, engineering=True, tiny=True)
    assert status == 'diagnostic_only'
    assert engineering['reference_stable'] is None
    for report in (formal, engineering):
        json.dumps(report, allow_nan=False)
        for row in report['cases'].values():
            assert abs(row['trials'][0]['input_W']-row['sources_W']) < 1e-12
            assert row['trials'][0]['copper_W'] == 0
            assert all(t['resolved'] and t['projections'] and t['thermal_hotspot']['kind'] == 'board'
                       and t['balance_W'] <= 1e-6 and t['max_projection_error_W'] <= 1e-12
                       for t in row['trials'])
            interval = row['ampacity']
            assert interval['lower_C'] <= 40. < interval['upper_C'] and interval['width_A'] <= .01
    if include_patch:
        mixed = {}
        status = a.study(mixed, lambda: None, engineering=True, candidate='patch', tiny=True)
        assert status == 'diagnostic_only'
        assert mixed['engineering_pass']
        json.dumps(mixed, allow_nan=False)
        for case in mixed['cases'].values():
            assert case['patch']['registration']['scale'] == 4
            print('16 mm strip, 40 °C', case['requested_mesh'], case['thermal_rows'], case['ampacity'])
        print('Mixed-raster metrics', mixed['candidate_vs_baseline'])
        mixed['cases']['smart']['patch']['artwork_sha256'] = 'changed'
        rejects(lambda: a.engineering_metrics(mixed['cases'], {}, 'patch'))
    print('V24 ampacity archive, budget, reference stability and small-board checks passed')


if __name__ == '__main__':
    self_test()
