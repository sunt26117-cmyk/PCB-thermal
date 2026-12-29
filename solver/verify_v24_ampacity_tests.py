"""Fast V24 ampacity controls. No full-size PCB solver is invoked."""
from copy import deepcopy
from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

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
                               engineering=False, candidate='edge', preflight=False)
        with (redirect_stdout(StringIO()), patch.object(a, 'request', return_value={}),
              patch.object(a.v24, 'preflight', side_effect=ValueError('电路网络组装超出桌面内存预算')),
              patch.object(a, 'solve') as solve):
            code = a.execute(args)
            assert code == 2
            solve.assert_not_called()
        report = json.loads(args.report.read_bytes())
        assert report['budget_refused'] and report['status'] == 'unverified' and not report['formal_pass']

    # Force a pointwise error on the 10 A reference. No search should start.
    original = a.solve

    def perturb(d, kind, out):
        assert d['electrical']['action'] == 'coupled'
        field = original(d, kind, out)
        if kind == 'coarse':
            field[0, 0, 0] += 5.
        return field

    report = {}
    with patch.object(a, 'solve', perturb):
        rejects(lambda: a.study(report, lambda: None, tiny=True))
    assert not report['cases'] and report['reference_stable'] is False


def self_test(include_patch=False):
    history()
    refusal()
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
