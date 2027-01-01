"""Offline PCB2 ampacity benchmark. Requires the original board ZIP locally."""
import argparse
from copy import deepcopy
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter, process_time
from unittest.mock import patch

import engine
from adaptive import mixed_primary
import thermal_rom_cache as cache
from verify_pcb2_coupled_rom import project
from verify_pcb2_large import conditions, require


def request(board, case):
    d = project(board, mixed=case == 'mixed', steady=case != 'pulse')
    d['nonlinear']['tLimitC'] = 150.
    cfg = d['electrical']
    cfg.update(action='ampacity', search=dict(max_A=48., tolerance_A=.25, max_trials=16))
    if case == 'pulse':
        cfg.update(drop_limit_mV=30.)
    return d


def run(d, reduced):
    data = deepcopy(d)
    if reduced:
        data['electrical']['thermal_rom'] = dict(enabled=True)
    clock, cpu = perf_counter(), process_time()
    el = engine.run(data)['electrical']
    wall_s, cpu_s = perf_counter()-clock, process_time()-cpu
    bounds, perf = el['ampacity'], el['performance']
    require(el['thermal_mesh'] == ('mixed' if d.get('hybrid_primary') else 'board'), 'Mesh fallback')
    require(len(bounds['trials']) == perf['trial_count'], 'Missing evaluations')
    fields = ('current_A', 'peak_C', 'limit_C', 'max_drop_mV', 'resolved', 'exceeded',
              'method', 'substeps_accepted')
    trials = [{k: row.get(k) for k in fields} for row in bounds['trials']]
    return dict(wall_s=wall_s, cpu_s=cpu_s, mesh=el['thermal_mesh'], nodes=perf['thermal_nodes'],
                thermal_rom=bounds.get('thermal_rom'), trials=trials,
                trial_s=sum(t['solve_s'] for t in perf['trials']),
                **{k: bounds[k] for k in ('status', 'reason', 'lower_A', 'upper_A', 'allowable_A')})


def validate(row, d, reduced):
    cfg = d['electrical']['search']
    lo, hi, trials = row['lower_A'], row['upper_A'], row['trials']
    require(row['status'] == 'bracketed' and row['allowable_A'] == lo, row['reason'])
    require(0 < hi-lo <= cfg['tolerance_A'] and len(trials) <= cfg['max_trials'], 'Invalid search bounds')
    require(all(t['resolved'] and t['limit_C'] == 150. for t in trials), 'Unresolved or wrong limit')
    for current, exceeded in ((lo, False), (hi, True)):
        require(any(t['current_A'] == current and t['exceeded'] == exceeded and
                    t['method'] == ('full' if reduced else None) for t in trials), 'Missing full endpoint')
    if reduced:
        diag = row['thermal_rom']
        require(diag['active'] and diag['verified_bounds'] and diag['reduced_solves'] > 0, 'Inactive ROM')
        require(diag['max_relative_residual'] <= 1.e-4, 'Residual not accepted')
        require(diag['full_trials'] + diag['reduced_trials'] == len(trials), 'Trial counter mismatch')


def compare(rows, d):
    """The accepted endpoints are full-order. Check EVERY scouting row at its own current."""
    baseline = rows['full']
    validate(baseline, d, False)
    reference = {t['current_A']: t for t in baseline['trials']}
    needed = sorted({t['current_A'] for row in rows.values() for t in row['trials']
                     if t['method'] == 'reduced'} - reference.keys())
    if needed:
        # Do not switch action to coupled. Load-dependent mixed meshing can
        # change when the requested drive or solver entry point changes.
        def replay(evaluate, *args, **kwargs):
            for current in needed:
                sample = evaluate(current)
                require(sample['resolved'], 'Replay did not converge')
                reference[current] = sample
            return dict(status='undetermined', trials=[], allowable_A=None, lower_A=None, upper_A=None)

        module = 'adaptive.mixed_ampacity' if d.get('hybrid_primary') else 'electrical.coupling'
        with patch(module + '.search', replay):
            result = engine.run(deepcopy(d))
        require(result['electrical']['thermal_mesh'] == baseline['mesh'], 'Replay changed mesh')
    comparisons = {}
    for key in ('cold', 'hit'):
        row = rows[key]
        validate(row, d, True)
        require(row['mesh'] == baseline['mesh'], 'Different grid type')
        if 'nodes' in baseline:
            require(row['nodes'] == baseline['nodes'], 'Different node counts')
        require(row['thermal_rom']['cache'] == ('miss' if key == 'cold' else 'memory'), 'Cache tier mismatch')
        delta = abs(row['allowable_A']-baseline['allowable_A'])
        err = 100*delta/baseline['allowable_A']
        require(delta <= d['electrical']['search']['tolerance_A'] and err <= 2., 'Ampacity mismatch')
        peak, voltage, checks = [], [], []
        for t in row['trials']:
            if t['method'] != 'reduced':
                continue
            ref = reference[t['current_A']]
            require(t['substeps_accepted'] == ref['substeps_accepted'], 'Changed time step count')
            peak.append(100*abs(t['peak_C']-ref['peak_C'])/max(1.e-10, abs(ref['peak_C']-d['ambient'])))
            voltage.append(100*abs(t['max_drop_mV']-ref['max_drop_mV'])/max(1.e-10, ref['max_drop_mV']))
            checks.append(dict(current_A=t['current_A'], full_peak_C=ref['peak_C'],
                               full_drop_mV=ref['max_drop_mV'], peak_rise_pct=peak[-1],
                               drop_pct=voltage[-1], replay=t['current_A'] in needed))
        require(max(peak) <= 1. and max(voltage) <= 1., 'Scouting error exceeds 1%')
        comparisons[key] = dict(ampacity_delta_A=delta, ampacity_pct=err, peak_rise_pct=max(peak),
                                drop_pct=max(voltage), speedup=baseline['wall_s']/row['wall_s'], checks=checks)
    return comparisons


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--board', type=Path, required=True)
    parser.add_argument('--case', choices=('steady', 'mixed', 'pulse'), required=True)
    parser.add_argument('--report', type=Path, required=True)
    args = parser.parse_args()
    d = request(args.board, args.case)
    data = dict(conditions=conditions(d), search=d['electrical']['search'], case=args.case, limit_C=150.,
                drop_limit_mV=d['electrical'].get('drop_limit_mV'), runs={})
    with TemporaryDirectory() as directory, patch.dict(os.environ, PCB_THERMAL_ROM_CACHE_DIR=directory):
        cache.clear()
        mixed_primary._worker.last = None
        for kind in ('full', 'cold', 'hit'):
            row = data['runs'][kind] = run(d, kind != 'full')
            print(kind, row['wall_s'], row['lower_A'], row['upper_A'], flush=True)
            args.report.write_text(json.dumps(data, indent=2, allow_nan=False), encoding='utf-8')
        data['comparison'] = compare(data['runs'], d)
        args.report.write_text(json.dumps(data, indent=2, allow_nan=False), encoding='utf-8')
        print(data['comparison'])


if __name__ == '__main__':
    main()
