"""Opt-in desktop acceptance. Usage: --board PCB2.zip --mesh mixed --report result.json.

The ZIP stays external. All cases use a fixed 2 s pulse, the original full
solver's stage schedule, six physical probe pads and 0.1 s display snapshots.
A separate private directory prevents a pre-existing disk hit on a cold run.
"""
import argparse
from copy import deepcopy
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from unittest.mock import patch

import numpy as np

import engine
from adaptive import mixed_primary
import thermal_rom_cache as cache
from verify_pcb2_large import payload, require


def project(board, mixed):
    d = payload(board, route='multicore', heat_s=2., cool_s=0., steps=12, load_focus=False)
    del d['electrical']
    d.update(snapshotStep=.1)
    if mixed:
        d.update(hybrid_primary=True, auto_hybrid=True, hybrid_quality='fast',
                 mixed_backend='direct', submodel=dict(enabled=True, smart_mesh=True))
    else:
        d.update(cell=.5, rasterMM=.05)
    return d


def cases(d, mixed):
    # Move power between physical heaters without changing the total.
    shift = [1.1, .95, .99, .9, 1.05, 1.01]
    large = [1.2, .7, 1., .6, 1.3, 1.2]
    if not mixed:
        yield 'five', dict(d, sources=d['sources'][:-1]), 'built'
    yield 'six', d, 'built' if mixed else 'extended'
    yield 'repeat', d, 'hit'
    adjusted = deepcopy(d)
    for row, w in zip(adjusted['sources'], shift if mixed else large):
        row[6] = w
    yield 'changed', adjusted, 'hit'
    if mixed:
        remesh = deepcopy(d)
        for row, w in zip(remesh['sources'], large):
            row[6] = w
        yield 'remesh', remesh, 'built'


def measure(req, mixed, reduced):
    d = deepcopy(req)
    if reduced:
        d['thermal_rom'] = dict(enabled=True)
    start = perf_counter()
    z = mixed_primary.run(d) if mixed else engine.run(d)
    wall = perf_counter()-start
    mm = z.get('mixed_mesh', {})
    require(not mixed or mm.get('active'), 'Mixed board fallback')
    result = dict(wall_s=wall, nodes=z['nodes'], peak_C=z['transient_board_peak_C'],
                  mesh_reused=mm.get('mesh_reused'), mesh_s=mm.get('build_s'),
                  balance_W=z['balance'], transient_balance_W=z['transient_balance_W'],
                  steps=len(z['t'])-1, frames=z['fields_meta']['moments'],
                  rom=z.get('thermal_rom'))
    data = dict(t=z['t'], z=z['z'], steady=z['steady'],
                fields=np.frombuffer(engine.LAST_FIELD_BYTES, np.float32).reshape(result['frames'], -1))
    engine.LAST_FIELD_BYTES = None
    return result, data


def compare(ref, pred):
    """Normalize each trace and each board frame separately by its own peak."""
    np.testing.assert_array_equal(ref['t'], pred['t'])
    a = np.asarray(ref['fields']).reshape(len(pred['fields']), -1)
    b = np.asarray(pred['fields'])
    np.testing.assert_array_equal(np.isnan(a), np.isnan(b))
    require(not (np.isinf(a).any() or np.isinf(b).any()), 'Non-finite field')
    error = abs(a-b)
    scale = np.nanmax(abs(a), axis=1)
    maximum = np.nanmax(error, axis=1)
    require(np.all(maximum[scale == 0] == 0), 'Nonzero initial state')
    relative = 100*maximum/np.maximum(scale, 1.e-20)
    traces = np.asarray(ref['z'])
    delta = abs(traces-pred['z'])
    return dict(steady_pct=float(relative[0]), field_max_K=float(max(maximum[1:])),
                field_p95_K=float(np.nanpercentile(error[1:], 95)),
                worst_frame_pct=float(max(relative[1:])),
                worst_probe_pct=float(100*np.max(delta.max(0)/np.maximum(abs(traces).max(0), 1.e-20))),
                probe_max_K=float(delta.max()),
                steady_probe_max_K=float(np.max(abs(np.asarray(ref['steady'])-pred['steady']))))


def verify(board, mixed, report, tmp):
    d = project(board, mixed)
    results = {}
    for reduced in [False, True]:
        cache.clear()
        mixed_primary._worker.last = None
        for name, case, expected in cases(d, mixed):
            row = results.setdefault(name, dict(powers_W=[r[6] for r in case['sources']]))
            metrics, data = measure(case, mixed, reduced)
            row['reduced' if reduced else 'full'] = metrics
            print(name, 'ROM' if reduced else 'full', round(metrics['wall_s'], 3),
                  metrics['nodes'], (metrics['rom'] or {}).get('status'), flush=True)
            path = tmp / (name+'.npz')
            if not reduced:
                np.savez(path, **data)
            else:
                baseline = row['full']
                with np.load(path) as ref:
                    row['error'] = err = compare(ref, data)
                err['peak_pct'] = 100*abs(baseline['peak_C']-metrics['peak_C'])/(baseline['peak_C']-d['ambient'])
                row['speedup'] = baseline['wall_s']/metrics['wall_s']
            report.write_text(json.dumps(results, indent=2, allow_nan=False), encoding='utf-8')
            del data
            if reduced:
                diag = metrics['rom']
                require(diag and diag['active'] and diag['status'] == expected, str(diag))
                require(metrics['nodes'] == baseline['nodes'], 'Mesh changed vs full')
                require(max(err[k] for k in err if k.endswith('_pct')) <= 1., str(err))
                require(max(metrics['balance_W'], metrics['transient_balance_W']) < 1.e-7, 'Power audit failed')
                if expected == 'extended':
                    require(diag['new_ports'] == diag['training']['source_columns'] == 1, 'Old ports retrained')
                if mixed and expected == 'hit':
                    require(metrics['mesh_reused'], 'Unexpected remesh on equivalent grading')
    return results


def verify_matrix(board, report):
    """R[i,j] is rise at probe i for a unit heater j. No junction models."""
    d = project(board, False)
    d.update(mode='unit', runMode='steady', fields=False)
    cache.clear()
    out = dict(rows=[r[0] for r in d['probes']], columns=[r[0] for r in d['sources']])
    for name in ('reference', 'trained', 'hit'):
        start = perf_counter()
        z = engine.run(dict(d, thermal_rom={'enabled': name != 'reference'}))
        wall = perf_counter()-start
        matrix = np.asarray(z['steady']).T
        require(matrix.shape == (6, 6) and np.isfinite(matrix).all(), 'Invalid transfer matrix')
        out[name] = dict(wall_s=wall, R_K_W=matrix.tolist(), model=z.get('thermal_rom'))
        if name == 'reference':
            ref = matrix
        else:
            require(out[name]['model']['status'] == ('built' if name == 'trained' else 'hit'), str(out[name]))
            np.testing.assert_allclose(ref, matrix, atol=1.e-7, rtol=0)
        print(name, wall, np.max(abs(ref-matrix)), flush=True)
    report.write_text(json.dumps(out, indent=2, allow_nan=False), encoding='utf-8')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--board', type=Path, required=True)
    parser.add_argument('--report', type=Path, required=True)
    parser.add_argument('--mesh', choices=['regular', 'mixed', 'matrix'], required=True)
    args = parser.parse_args()
    with TemporaryDirectory() as tmp, patch.dict(os.environ, PCB_THERMAL_NATIVE_64BIT='1',
                                                PCB_THERMAL_ROM_CACHE_DIR=str(Path(tmp)/'rom')):
        if args.mesh == 'matrix':
            verify_matrix(args.board, args.report)
        else:
            verify(args.board, args.mesh == 'mixed', args.report, Path(tmp))


if __name__ == '__main__':
    main()
