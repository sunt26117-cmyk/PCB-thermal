"""One-process-per-method BLDC comparison, no external data, no silent fallback.

Run in a desktop worker environment, for example
    python solver/benchmark_mixed_primary.py --out result.json --mesh et.npz
The previous solver is a baseline, not an independent physical reference.
"""
import argparse
import json
from pathlib import Path
from time import perf_counter, process_time

import numpy as np

import engine
from benchmark_auto_hybrid import project
from benchmark_hybrid import _peak_mib


def measure(electric, method, mesh=None):
    d = project(electric)
    d.update(fields=True, auto_hybrid=False, hybrid_primary=method != 'previous',
             hybrid_quality=method, mixed_backend='direct')
    if electric:
        d['electrical']['maps'] = False
    start, cpu = perf_counter(), process_time()
    result = engine.run(d)
    elapsed, used = perf_counter()-start, process_time()-cpu
    mixed = result.get('mixed_mesh', {})
    report = result.get('electrical', {})
    if method != 'previous' and not mixed.get('active'):
        raise RuntimeError(mixed.get('reason', '整板混合求解未启用'))
    if electric and not report.get('resolved'):
        raise RuntimeError('电热未收敛')
    row = dict(method=method, peak_C=result['peak_ref_C'], balance=result['balance'],
               elapsed_s=elapsed, cpu_s=used, peak_RSS_MiB=_peak_mib(),
               nodes=result['nodes'], ambient_C=d['ambient'], sources=d['sources'])
    if electric:
        row.update(current_A=d['electrical']['current_A'], drop_mV=report['max_drop_mV'],
                   copper_W=report['copper_W'], electric_nodes=report.get('electric_nodes'),
                   mapping_error_W=report.get('mapping_max_error_W'))
    if mixed:
        row.update({key: mixed[key] for key in (
            'pitch_mm', 'thermal_xy_tri', 'thermal_xy_quad', 'thermal_nodes', 'build_s',
            'solve_s', 'geometry', 'backend', 'feedback', 'capacity_J_K', 'vias', 'mesh_reused')})
        for key in ('initial_build_s', 'predictor_s', 'rebuild_s', 'feedback_rebuilt',
                    'cached_circuit_s', 'cached_factor_estimated_bytes', 'thermal', 'warnings'):
            if key in mixed:
                row[key] = mixed[key]
        window = result['auto_hybrid']['windows'][0]
        row.update(peak_xy_mm=window['peak_xy_mm'], peak_layer=window['peak_layer'])
        if mesh:
            arrays = {'heat_'+k: np.asarray(v) for k,v in window['thermal'].items()}
            if electric:
                arrays.update({'dc_'+k: np.asarray(v) for k,v in window['electric'].items() if k != 'vias'})
            np.savez_compressed(mesh, **arrays)
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--analysis', choices=['thermal','electric'], default='electric')
    parser.add_argument('--method', choices=['fast','balanced','fine','previous'], default='fast')
    parser.add_argument('--mesh', type=Path)
    parser.add_argument('--repeat', action='store_true')
    args = parser.parse_args()
    runs = [measure(args.analysis == 'electric', args.method, args.mesh)]
    if args.repeat:
        runs.append(measure(args.analysis == 'electric', args.method))
        for key in ('peak_C', 'drop_mV', 'copper_W'):
            if key in runs[0]:
                np.testing.assert_allclose(runs[1][key], runs[0][key], atol=1.e-7)
    args.out.write_text(json.dumps(runs, indent=2, ensure_ascii=False, allow_nan=False), encoding='utf-8')
    for row in runs:
        print(row['method'], row['peak_C'], row['elapsed_s'], row['peak_RSS_MiB'], flush=True)


if __name__ == '__main__':
    main()
