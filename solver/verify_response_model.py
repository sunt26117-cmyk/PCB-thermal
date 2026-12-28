"""Ampacity proposal checks against full solves and independent bisection."""
import json
from types import SimpleNamespace
from unittest.mock import patch

import engine
from electrical import ampacity, coupling
from pcbthermal import memory
from verify_electrical import fixture
from verify_multinet import rails


TOL = .05


def certified(bounds, tol):
    trials = bounds['trials']
    by_current = {t['current_A']: t for t in trials}
    assert len(by_current) == len(trials)
    if 'response_model' in bounds:
        model = bounds['response_model']
        assert model['attempted_trials'] == len(trials)
        assert model['verified_trials'] == sum(bool(t['resolved']) for t in trials)
    for proposal in bounds.get('response_model', {}).get('proposals', []):
        assert all(value in by_current for value in proposal['tested_A'])
    if bounds['status'] == 'bracketed':
        lo, hi = bounds['lower_A'], bounds['upper_A']
        assert bounds['allowable_A'] == lo and 0 < hi-lo <= tol
        assert by_current[lo]['resolved'] and not by_current[lo]['exceeded']
        assert by_current[hi]['resolved'] and by_current[hi]['exceeded']
        assert bounds['first_exceeded'] == by_current[hi]['first_exceeded']
    else:
        assert bounds['allowable_A'] is None
    json.dumps(bounds, allow_nan=False)


def full(d, enabled):
    cfg = d['electrical']
    settings = cfg['search']
    settings['response_model'] = enabled
    result = engine.run(d)['electrical']
    perf, bounds = result['performance'], result['ampacity']
    # The solve counter is independent of the proposal list. Every trial
    # must have run the thermal solver at the exact reported current.
    assert perf['trial_count'] == len(bounds['trials']) <= settings['max_trials']
    assert [row['current_A'] for row in perf['trials']] == [row['current_A'] for row in bounds['trials']]
    for row in perf['trials']:
        assert row['steady_iterations'] > 0
        if d['runMode'] == 'pulse':
            assert row['accepted_steps'] > 0 and row['transient_iterations'] >= row['accepted_steps']
    assert ('response_model' in bounds) == (enabled is True)
    certified(bounds, settings['tolerance_A'])
    return bounds


def independent(evaluate, settings, rated, **kwargs):
    # Same prepared physical problem, no I² seeding, no production search.
    # Count solves to the requested tolerance and then refine 100x further.
    count = coarse_count = 0

    def failed(current):
        nonlocal count
        count += 1
        trial = evaluate(current)
        assert trial['resolved']
        return trial['exceeded']

    lo, hi = 0., rated
    assert not failed(lo) and failed(hi)
    tol = settings['tolerance_A']
    while hi-lo > tol/100:
        mid = (lo+hi)/2
        if failed(mid):
            hi = mid
        else:
            lo = mid
        if not coarse_count and hi-lo <= tol:
            coarse_count = count
    return dict(lower_A=lo, upper_A=hi, bisection=coarse_count, refined=count)


def board(mode, alpha, rise, drop=None, rated=10.):
    d, e = fixture()
    d.update(runMode=mode, heat=.12, cool=.035, fields=False)
    e.update(action='ampacity', alpha_per_K=alpha, current_A=rated, rise_limit_K=rise,
             search=dict(max_A=24., tolerance_A=TOL, max_trials=20))
    if drop is not None:
        e.update(drop_limit_mV=drop)
    return d


def compare(label, d, constraint):
    base = full(d, False)
    accelerated = full(d, True)
    with patch.object(coupling, 'search', independent):
        ref = engine.run(d)['electrical']['ampacity']
    for result in (base, accelerated):
        assert result['status'] == 'bracketed' and result['first_exceeded']['constraint'] == constraint
        assert result['lower_A'] <= ref['upper_A'] and result['upper_A'] >= ref['lower_A']
    model = accelerated['response_model']
    assert model['eligible'] and model['proposals'][0]['constraint'] == constraint
    assert len(accelerated['trials']) <= len(base['trials'])
    lo, hi = accelerated['lower_A'], accelerated['upper_A']
    print(label, 'production', len(base['trials']), 'bisection', ref['bisection'],
          'model', len(accelerated['trials']), 'verified_A', (lo, hi), 'fine reference', ref,
          'midpoint difference A', abs(lo+hi-ref['lower_A']-ref['upper_A'])/2, flush=True)
    return accelerated


def physical():
    linear = compare('DC resistance, drop', board('steady', 0., 75., 24.50542857), 'drop')
    assert linear['lower_A'] <= 5. <= linear['upper_A']
    compare('DC resistance, rise', board('steady', 0., 20.), 'temperature')
    compare('temperature dependent resistance', board('steady', .00393, 20.), 'temperature')
    d = board('steady', .00393, 20., rated=5.)
    d['nonlinear'] = dict(enabled=True, autoNaturalConv=True, copperK=dict(enabled=True),
                          radiation=dict(enabled=True), convectionInputMode='conv_only')
    compare('k(T), radiation, natural convection', d, 'temperature')
    d = board('pulse', .00393, 1.8)
    coarse = compare('pulse, temperature', d, 'temperature')
    d['steps'] = 12
    refined = full(d, True)
    assert refined['status'] == 'bracketed'
    for case, count in ((coarse, 30), (refined, 86)):
        assert all(t['substeps_accepted'] == count for t in case['trials'])
        assert abs(case['first_exceeded']['time_s'] - d['heat']) < 1.e-12
    delta = abs(coarse['allowable_A'] - refined['allowable_A'])
    assert delta < .001
    print('pulse 30 vs 86 accepted substeps, lower_A difference', delta)
    compare('pulse, drop', board('pulse', .00393, 20., 32.), 'drop')

    d, cfg = rails()
    d.update(runMode='pulse', heat=.05, cool=.01, fields=False)
    cfg.update(action='ampacity', thermal_mode='board', drop_limit_mV=30.,
               search=dict(fixed_ratio=True, max_A=6., tolerance_A=TOL, max_trials=20))
    cfg['additional_networks'][0]['current_profile'] = [dict(time_s=0., scale=0.),
                                                        dict(time_s=.023, scale=1.)]
    joint = compare('two rails 1:2, switching', d, 'drop')
    assert joint['first_exceeded']['time_s'] == .023
    for key in ('lower_A', 'upper_A', 'allowable_A'):
        assert joint['networks'][1][key] == 2*joint[key]

    d = board('steady', 0., 20.)
    d['sources'] = [['IC', 1, 10, 5, 2, 2, .02]]
    base, excluded = full(d, False), full(d, True)
    assert not excluded['response_model']['eligible'] and not excluded['response_model']['proposals']
    assert excluded['response_model']['fallback_reason'] == 'device_sources'
    assert [r['current_A'] for r in base['trials']] == [r['current_A'] for r in excluded['trials']]
    d['packages'] = {'IC': [[2., .05]]}
    d['electrical']['tj_limits_C'] = dict(IC=30.)
    excluded = full(d, True)
    assert not excluded['response_model']['eligible'] and not excluded['response_model']['proposals']
    d['sources'][0][-1] = 1.
    assert full(d, True)['status'] == 'background_exceeded'
    assert 'response_model' not in full(board('steady', 0., 20.), 'true')


def synthetic():
    def row(i, peak=None):
        peak = 25. + i*i if peak is None else peak
        fail = peak > 50.
        return dict(peak_C=peak, limit_C=50., max_drop_mV=2*i, resolved=True, exceeded=fail,
                    first_exceeded=dict(sample_A=i) if fail else None)

    def run(fn=row, rated=2., maximum=10., budget=16, drop=None):
        seen = []

        def evaluate(i):
            assert 0. <= i <= maximum and i not in seen
            seen.append(i)
            return fn(i)

        result = ampacity.search(evaluate, dict(response_model=True, max_trials=budget,
                                 max_A=maximum, tolerance_A=TOL), rated,
                                 circuit=SimpleNamespace(cfg=dict(drop_limit_mV=drop)), allow_response=True)
        certified(result, TOL)
        assert len(seen) <= budget and seen == [r['current_A'] for r in result['trials']]
        return result

    assert run(maximum=4.)['status'] == 'ceiling_reached'
    assert run(maximum=5.)['status'] == 'ceiling_reached'
    limited = run(budget=3)
    assert limited['status'] == 'undetermined'
    assert len(limited['response_model']['proposals'][0]['tested_A']) == 1
    assert run(lambda i: row(i, 51.))['status'] == 'background_exceeded'
    assert run(lambda i: dict(resolved=False, exceeded=None))['status'] == 'undetermined'
    assert not run(lambda i: row(i, 25.))['response_model']['proposals']
    assert not run(drop=0.)['response_model']['proposals']
    # A failed first proposal cannot serve as the upper bound or allow its
    # paired proposal to bypass the solver's suspect-current guard.
    fail = run(lambda i: dict(resolved=False, exceeded=None) if 4.9 < i < 5. else row(i))
    assert fail['status'] == 'undetermined' and fail['upper_A'] is None
    assert fail['response_model']['fallback_reason'] == 'unresolved'
    assert len(fail['response_model']['proposals'][0]['tested_A']) == 1
    # The third full solve reverses one response without reversing its pass
    # verdict. The pending fourth proposal must be discarded immediately.
    for key in ('peak_C', 'max_drop_mV'):
        def backwards(i):
            trial = row(i)
            if 4.97 < i < 4.98:
                trial[key] = 26. if key == 'peak_C' else 1.
            return trial

        reverse = run(backwards, drop=90.)
        model = reverse['response_model']
        assert model['fallback_reason'] == 'nonmonotone_response'
        assert len(model['proposals']) == len(model['proposals'][0]['tested_A']) == 1
        assert reverse['status'] == 'bracketed' and reverse['lower_A'] <= 5. < reverse['upper_A']
    # Decreasing and nearly flat response data cannot define a safe secant.
    for peak in (26., 29., 29.+1.e-14):
        trials = [dict(current_A=i, **row(i, value)) for i, value in [(0., 25.), (2., 29.), (3., peak)]]
        assert ampacity._predict(trials, None) is None
    # Both initial proposals miss on the same side for a quartic rise.
    miss = run(lambda i: row(i, 25.+i**4/25.), rated=8., budget=20)
    assert miss['status'] == 'bracketed' and miss['lower_A'] <= 5. < miss['upper_A']
    print('synthetic guards OK', flush=True)


if __name__ == '__main__':
    synthetic()
    physical()
    print('response model OK, peak RSS bytes', memory.peak_rss_bytes())
