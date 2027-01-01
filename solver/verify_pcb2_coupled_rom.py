"""Private PCB2 steady and pulse acceptance through the desktop electrothermal entry.

Example: --board PCB2.zip --mesh regular --report result.json
Use --mesh mixed for the fast mixed grid with the direct CPU backend.
Use --reload to drop RAM and mixed mesh caches before the first repeat.
Use --steady to compare sustained 0.3 W/MOS on the same current path.
The 1 W pulse fixture exceeds the temperature limit under sustained load.
--preflight checks archive geometry, load assumptions and request parameters
without building either mesh. No artwork, fields or basis files are exported.
"""
import argparse
from copy import deepcopy
import json
import os
from pathlib import Path
from time import perf_counter
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

import engine
from adaptive import mixed_primary
import thermal_rom_cache as cache
from verify_coupled_rom import check, compare, measure, timings
from verify_pcb2_large import conditions, payload, require


def project(board, mixed=False, current_A=8., *, steady=False):
    d = payload(board, route='multicore', pixel_mm=.1, thermal_cell_mm=1., electrical_cell_mm=.2,
                heat_s=2., cool_s=0., steps=12, auto_time_step=True, current_A=current_A,
                mos_W=.3 if steady else 1., mode='steady' if steady else 'pulse',
                load_focus=False, solver='auto')
    if not steady:
        d.update(snapshotStep=.1)
    d['electrical'].update(thermal_mode='smart' if mixed else 'board', alpha_per_K=.00393)
    if mixed:
        d.update(hybrid_primary=True, auto_hybrid=True, hybrid_quality='fast', mixed_backend='direct')
    return d


def steady_solve(d, use_rom):
    req = deepcopy(d)
    if use_rom:
        req['electrical']['thermal_rom'] = dict(enabled=True)
    start = perf_counter()
    result = engine.run(req)
    elapsed = perf_counter()-start
    el = result['electrical']
    perf = el['performance']
    log = result['nonlinear_log']
    require(el['resolved'] and log['converged'], 'Steady Picard did not converge')
    require(el['thermal_mesh'] == ('mixed' if d.get('hybrid_primary') else 'board'), 'Mesh fallback')
    require(abs(el['copper_W'] - el['projected_W']) < 1.e-8, 'Joule projection mismatch')
    row = dict(wall_s=elapsed, solve_s=perf.get('trials', [perf])[-1]['solve_s'], timing=timings(perf),
               nodes=result['nodes'], mesh=el['thermal_mesh'], peak_C=el['peak_C'],
               copper_W=el['copper_W'], drop_mV=el['max_drop_mV'], iterations=log['iterations'],
               exceeded=el['exceeded'], rom=result.get('thermal_rom'))
    data = dict(fields=np.frombuffer(engine.LAST_FIELD_BYTES, np.float32),
                probes=np.asarray(result['steady']))
    engine.LAST_FIELD_BYTES = None
    return row, data


def steady_errors(ref_row, ref, row, data, ambient):
    for key in ('nodes', 'mesh', 'exceeded'):
        require(row[key] == ref_row[key], 'Changed steady ' + key)
    np.testing.assert_array_equal(np.isnan(ref['fields']), np.isnan(data['fields']))
    delta = float(np.nanmax(abs(data['fields']-ref['fields'])))
    return dict(field_max_K=delta, steady_field_pct=100*delta/float(np.nanmax(abs(ref['fields']))),
                peak_pct=100*abs(row['peak_C']-ref_row['peak_C'])/(ref_row['peak_C']-ambient),
                steady_probes_pct=float(100*np.max(abs(data['probes']-ref['probes']) /
                                                     np.maximum(abs(ref['probes']), 1.e-20))),
                power_pct=100*abs(row['copper_W']/ref_row['copper_W']-1.),
                drop_pct=100*abs(row['drop_mV']/ref_row['drop_mV']-1.))


def verify(board, mixed, report, preflight=False, *, steady=False, reload=False):
    d = project(board, mixed, steady=steady)
    cfg = d['electrical']
    assumptions = conditions(d)
    assumptions.update(thermal_mode=cfg['thermal_mode'], mixed_backend=d.get('mixed_backend'),
                       quality=d.get('hybrid_quality'), alpha_per_K=cfg['alpha_per_K'],
                       reference_C=cfg['reference_C'], probe_order=[p[0] for p in d['probes']],
                       picard={k: d['nonlinear'][k] for k in ('tolT', 'tolP', 'maxIter', 'relax')},
                       changed_current_A=6., reload=reload)
    results = dict(conditions=assumptions, runs={}, status='preflight' if preflight else 'running')

    def save():
        report.write_text(json.dumps(results, indent=2, ensure_ascii=False, allow_nan=False), encoding='utf-8')

    save()
    if preflight:
        return results

    cache.clear()
    mixed_primary._worker.last = None
    changed = deepcopy(d)
    changed['electrical']['current_A'] = 6.
    reuse = ('hit', 'extended')
    for name, req, expected in (('full', d, ()), ('cold', d, ('built',)), ('warm', d, reuse),
                                ('changed_full', changed, ()), ('changed', changed, reuse)):
        if name == 'cold':
            # Both the reference and the trainer start with a cold mesh.
            mixed_primary._worker.last = None
            cache.clear()
        if name == 'warm' and reload:
            cache.clear()
            mixed_primary._worker.last = None
            engine._parse_artwork.cache_clear()
            engine._import_artwork.cache_clear()
        print(name, req['electrical']['current_A'], 'A', flush=True)
        row, data = (steady_solve if steady else measure)(req, bool(expected))
        row['current_A'] = req['electrical']['current_A']
        results['runs'][name] = row
        print(name, row['wall_s'], 's', row['nodes'], 'nodes',
              (row['rom'] or {}).get('status'), flush=True)
        save()
        if not steady:
            np.testing.assert_allclose(data['moments'], np.linspace(0., 2., 21), atol=1.e-12, rtol=0)
        if not expected:
            require(row['rom'] is None, 'Unexpected ROM on reference solve')
            baseline, ref = row, data
        else:
            row['error'] = (steady_errors if steady else compare)(baseline, ref, row, data, d['ambient'])
            row['wall_speedup'] = baseline['wall_s']/row['wall_s']
            row['solve_speedup'] = baseline['solve_s']/row['solve_s']
            save()
            if mixed and name == 'changed' and row['nodes'] != results['runs']['warm']['nodes']:
                # A load-driven mesh change invalidates K,C. Publishing a fresh
                # training run here is the only safe behaviour.
                expected = ('built',)
            check(row, row['error'], expected)
            if reload and name == 'warm':
                require(row['rom']['cache'] == 'disk', 'Expected a validated disk cache hit')
            if mixed and not steady:
                clock = row['transient']['auto_time_step']
                require(clock['over_target'] <= baseline['transient']['auto_time_step']['over_target'],
                        'New automatic-step curvature target violations')
        del data
    results['status'] = 'passed'
    save()
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--board', type=Path, required=True)
    parser.add_argument('--report', type=Path, required=True)
    parser.add_argument('--mesh', choices=['regular', 'mixed'], default='regular')
    parser.add_argument('--reload', action='store_true')
    parser.add_argument('--steady', action='store_true')
    parser.add_argument('--preflight', action='store_true')
    args = parser.parse_args()
    with TemporaryDirectory() as tmp, patch.dict(os.environ, PCB_THERMAL_NATIVE_64BIT='1',
                                                PCB_THERMAL_ROM_CACHE_DIR=tmp):
        verify(args.board, args.mesh == 'mixed', args.report, args.preflight,
               steady=args.steady, reload=args.reload)


if __name__ == '__main__':
    main()
