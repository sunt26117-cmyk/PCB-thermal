"""Exercise the 150 °C coarsening guard with real two-layer coupled solves.

Run python -B -X utf8 solver/verify_net_limit_guard.py [--out report.json].
Currents bracket the numerical limit of verify_net_coarsen.fixture() at 25 °C.
The narrow split case tests verdict selection, not physical current accuracy.
"""
import argparse
from copy import deepcopy
import json
import os
from pathlib import Path
from unittest.mock import patch

if __name__ == '__main__':
    for name in ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OMP_NUM_THREADS'):
        os.environ[name] = '1'

import numpy as np

import engine
from electrical import coupling
from verify_net_coarsen import fixture


LIMIT_C = 150.


def solve(project):
    """Observe actual solver calls and the last native board state, including cooldown."""
    calls = []
    endpoint = {}
    capture = coupling.JouleLoad.capture
    impl = coupling._run_electrical_impl

    def record(load, state, time, aux, powered):
        capture(load, state, time, aux, powered)
        endpoint.update(end_s=time, end_board_max_C=float(state[:load.net.board_size].max() + load.ambient))

    def observe(request, **kwargs):
        endpoint.clear()
        flags = request['electrical']['adaptive_mesh']
        result = impl(request, **kwargs)
        e = result['electrical']
        fields = ('resolved', 'exceeded', 'status', 'peak_C', 'margin_K', 'thermal_hotspot',
                  'first_exceeded', 'sample_s', 'max_drop_mV', 'drop_mV', 'effective_mOhm',
                  'copper_W', 'projected_W', 'power_error_W', 'kcl_error_A', 'substeps_accepted')
        row = {key: e[key] for key in fields}
        row.update(endpoint, verdict=result['verdict'], thermal_nodes=e['performance']['thermal_nodes'],
                   electrical_nodes=e['nodes'], steady_balance_W=result['balance'],
                   transient_balance_W=result['transient_balance_W'] if request['runMode'] == 'pulse' else None,
                   requested=flags['net_coarsen'], merge=e['adaptive_mesh'].get('net_coarsen'))
        calls.append(deepcopy(row))
        if len(calls) == 2:
            assert all(flags.get(k) is False for k in ('load_focus', 'balanced_focus', 'net_coarsen'))
        assert e['resolved'] and e['limit_C'] == LIMIT_C
        assert result['verdict'] == ('exceeded' if e['peak_C'] > LIMIT_C else 'pass')
        assert e['exceeded'] == (e['first_exceeded'] is not None) == (e['margin_K'] < 0.)
        assert abs(LIMIT_C - e['peak_C'] - e['margin_K']) < 1e-9
        assert abs(result['balance']) < 1e-4
        if row['transient_balance_W'] is not None:
            assert abs(row['transient_balance_W']) < 1e-6
        assert abs(e['power_error_W']) < 1e-8 and abs(e['kcl_error_A']) < 1e-7
        assert abs(e['projected_W'] - e['copper_W']) < 1e-8
        assert abs(e['drop_mV'] * request['electrical']['current_A'] / 1000 - e['copper_W']) < 1e-8
        return result

    with patch.object(coupling, '_run_electrical_impl', observe), patch.object(
            coupling.JouleLoad, 'capture', record):
        final = engine.run(project)
    return final, calls


def check_case(name, current):
    project = fixture()
    pulse = name == 'cooldown'
    if pulse:
        project.update(heat=30., cool=1.)
    else:
        project.update(runMode='steady')
    project['nonlinear']['tLimitC'] = LIMIT_C
    project['electrical']['current_A'] = current
    project['electrical']['adaptive_mesh']['net_coarsen'] = False
    base, (reference,) = solve(deepcopy(project))
    project['electrical']['adaptive_mesh']['net_coarsen'] = True
    final, calls = solve(project)
    candidate = calls[0]
    merged = candidate['merge']
    assert candidate['requested'] and merged['active'] and merged['merged_groups'] > 0
    assert merged['samples'] == (candidate['substeps_accepted'] if pulse else 1)
    assert merged['samples'] > 0 and merged['max_indicator_K'] < 1. and not merged.get('needs_review')
    assert candidate['thermal_nodes'] < reference['thermal_nodes']
    assert candidate['electrical_nodes'] == reference['electrical_nodes']
    assert abs(candidate['peak_C'] - reference['peak_C']) < 1.
    for key in ('max_drop_mV', 'effective_mOhm', 'copper_W'):
        np.testing.assert_allclose(candidate[key], reference[key], rtol=.01, atol=0.)

    decision = final['electrical']['adaptive_mesh']['net_coarsen']
    band = max(1., .01 * abs(candidate['peak_C'] - project['ambient']))
    if name == 'control':
        assert candidate['margin_K'] > band and decision['active'] and len(calls) == 1
    else:
        assert candidate['margin_K'] <= band and len(calls) == 2
        assert not decision['active'] and decision['reason'] in final['notes']
        assert decision['max_indicator_K'] == merged['max_indicator_K']
        assert calls[1] == reference, (name, calls[1], reference)
        for key in ('verdict', 'peak_ref_C', 'design_margin_K', 'stop_reason'):
            assert final[key] == base[key]
        for key in ('peak_C', 'thermal_hotspot', 'first_exceeded', 'exceeded', 'max_drop_mV', 'copper_W'):
            assert final['electrical'][key] == base['electrical'][key]
        np.testing.assert_array_equal(final['t'], base['t'])
        np.testing.assert_array_equal(final['z'], base['z'])

    if name in ('below', 'above'):
        expected = .5 if name == 'below' else -.5
        assert all(abs(row['margin_K'] - expected) < .1 for row in (reference, candidate))
    if name == 'split':
        assert candidate['verdict'] == 'pass' and final['verdict'] == 'exceeded'
    if name in ('split', 'above'):
        event = reference['first_exceeded']
        assert event['method'] == 'steady' and event['time_s'] is None
        np.testing.assert_allclose([event['layer'], event['x_mm'], event['y_mm']], [1, 3.9, 2.9])
    if pulse:
        for row in (reference, candidate):
            assert row['end_board_max_C'] < LIMIT_C and row['peak_C'] > LIMIT_C + 5.
            assert row['end_s'] == project['heat'] + project['cool'] and row['sample_s'] == project['heat']
            event = row['first_exceeded']
            assert event['constraint'] == 'temperature' and event['method'] == 'brentq_rollback'
            assert 0. < event['time_s'] < project['heat']
            lo, hi = event['bracket_s']
            assert lo <= event['time_s'] <= hi and hi - lo <= event['time_tol_s']
            np.testing.assert_allclose([event['layer'], event['x_mm'], event['y_mm']], [1, 4.1, 2.9])
        assert abs(candidate['first_exceeded']['time_s'] - reference['first_exceeded']['time_s']) < .001

    print(f"PASS {name} {current} A: {reference['peak_C']:.6f} / {candidate['peak_C']:.6f} °C"
          f" -> {final['peak_ref_C']:.6f} °C {final['verdict']}", flush=True)
    return dict(name=name, current_A=current, mode=project['runMode'], review_band_K=band,
                heat_s=project['heat'] if pulse else None, cool_s=project['cool'] if pulse else None,
                steps=project['steps'] if pulse else None, reference=reference, candidate=candidate,
                decision=decision, returned=calls[-1], notes=final['notes'])


def verify(time_check=False):
    cases = [('control', 10.4), ('below', 10.497), ('split', 10.5224), ('above', 10.548),
             ('cooldown', 13.)]
    report = dict(fixture='verify_net_coarsen.fixture', ambient_C=fixture()['ambient'], limit_C=LIMIT_C,
                  cases=[check_case(*case) for case in cases])
    if time_check:
        # The root finder's bracket says nothing about the integration error.
        case = next(c for c in report['cases'] if c['name'] == 'cooldown')
        d = fixture()
        d.update(heat=case['heat_s'], cool=case['cool_s'], steps=2*case['steps'])
        d['electrical']['current_A'] = case['current_A']
        d['electrical']['adaptive_mesh']['net_coarsen'] = False
        d['nonlinear']['tLimitC'] = LIMIT_C
        _, (fine,) = solve(d)
        ref = case['reference']
        assert fine['verdict'] == ref['verdict'] and fine['first_exceeded']['constraint'] == 'temperature'
        report['time_check'] = dict(
            steps=d['steps'], refined=fine, peak_delta_K=fine['peak_C']-ref['peak_C'],
            time_delta_s=fine['first_exceeded']['time_s']-ref['first_exceeded']['time_s'])
        print('Observed change after doubling steps (s)', report['time_check']['time_delta_s'])
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path)
    parser.add_argument('--time-check', action='store_true', help='Repeat the cooldown reference with twice the steps')
    args = parser.parse_args()
    report = verify(args.time_check)
    if args.out:
        args.out.write_text(json.dumps(report, ensure_ascii=False, allow_nan=False, indent=2) + '\n',
                            encoding='utf-8')
