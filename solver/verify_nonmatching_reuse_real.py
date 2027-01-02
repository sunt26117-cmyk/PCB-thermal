"""P3-only real cold/warm runs. No dispatch to production and no external files written."""
import argparse
from dataclasses import replace
import json
from time import perf_counter

import numpy as np
import scipy.sparse as sp

from adaptive.mixed_backend import Backend
from adaptive.nonmatching_block import solve_block_cg
from adaptive.nonmatching_direct import build_independent
from adaptive.nonmatching_session import IndependentSession
from pcbthermal.memory import peak_rss_bytes
from verify_nonmatching_real import prepare_fixture


def reference_step(base, watts, dt, previous):
    """Independent one-shot equation, with fresh layer and coarse factors."""
    start = perf_counter()
    rhs = base.power * (watts / .25)
    K, loss = base.K, base.g
    if dt is not None:
        mass = base.C / dt
        K = (K + sp.diags(mass)).tocsr()
        loss = loss + mass
        if previous is not None:
            rhs = rhs + mass * previous
    target = replace(base, power=rhs, K=K, g=loss)
    backend = Backend('direct')
    try:
        rise, stats = solve_block_cg(target, backend, coarse_mm=10.)
    finally:
        backend.close()
    return rise, stats, perf_counter()-start


def multi_source(args, region):
    # Two prescribed loads on opposite faces at the same footprint. Compare
    # the changed split to a fresh mesh and separately integrated RHS.
    def inputs(top, bottom):
        return dict(args, sources=[(0, region, top), (3, region, bottom)])

    with IndependentSession(coarse_mm=10.) as session:
        first = session.solve(**inputs(.25, .125))
        second = session.solve(**inputs(.125, .375))
        assert second.stats['source_maps_reused'] == 2 and second.stats['numeric_reuses'] == 4
        assert not np.array_equal(first.field, second.field)
    backend = Backend('direct')
    start = perf_counter()
    try:
        base = build_independent(**inputs(.125, .375), backend=backend)
        ref, detail = solve_block_cg(base, backend, coarse_mm=10.)
    finally:
        backend.close()
    elapsed = perf_counter()-start
    field = base.reconstruct(ref)
    np.testing.assert_allclose(second.field, field, rtol=0, atol=1.e-7)
    print('multi cold', json.dumps(first.stats))
    print('multi warm', json.dumps(dict(second.stats, max_delta_K=np.max(abs(field-second.field)))))
    print('multi reference', json.dumps(dict(detail, elapsed_s=elapsed, peak_MiB=peak_rss_bytes()/2**20)))


def run(original=None, multi=False):
    start = perf_counter()
    args, d, _, backend, _, _ = prepare_fixture(
        1.2, compact=True, controls=True, arcs=True, fast_match=True, spatial_workers=8, mesh_workers=4)
    backend.close()
    print('Preprocessing seconds', perf_counter()-start, flush=True)
    (layer, region, _), = args.pop('sources')
    if multi:
        return multi_source(args, region)
    trials = [('cold', .25, None), ('repeat', .25, None), ('double', .50, None),
              ('pulse', .25, .1), ('next', .50, .1), ('change_dt', .50, .25)]
    results = []
    with IndependentSession(coarse_mm=10.) as session:
        previous = None
        for label, w, dt in trials:
            res = session.solve(**args, sources=[(layer, region, w)], dt=dt, previous=previous,
                                probes=d.get('probes', ()))
            stats = res.stats
            assert stats['assembly_reused'] == (label != 'cold')
            assert stats['matrix_reused'] == (label in ('repeat', 'double', 'next'))
            assert stats['coarse_reused'] == stats['matrix_reused']
            assert stats['numeric_reuses'] == (4 if stats['matrix_reused'] else 0)
            assert stats['numeric_builds'] + stats['numeric_reuses'] == 4
            assert all(route in ('superlu', 'pardiso') for route in stats['actual'])
            print(label, json.dumps(dict(stats, peak_C=res.field.max()+d['ambient'],
                                         peak_MiB=peak_rss_bytes()/2**20)), flush=True)
            results.append(res)
            if dt is not None:
                previous = res
    if original:
        with np.load(original) as f:
            old = np.concatenate([f[f'temp{i}'] for i in range(4)])
        physical = results[0].field + d['ambient']
        np.testing.assert_allclose(physical, old, rtol=0, atol=1.e-7)
        print('Original full field max K', np.max(abs(physical-old)), flush=True)
    # Compare against an independently constructed, unretained P3 operator.
    backend = Backend('direct')
    start = perf_counter()
    try:
        base = build_independent(**args, sources=[(layer, region, .25)], backend=backend)
    finally:
        backend.close()
    print('Reference assembly seconds', perf_counter()-start, flush=True)
    last = None
    for (label, w, dt), res in zip(trials, results):
        ref, stats, elapsed = reference_step(base, w, dt, last)
        delta = float(np.max(abs(res.field-base.reconstruct(ref))))
        np.testing.assert_allclose(res.rise, ref, rtol=0., atol=1.e-7)
        np.testing.assert_allclose(res.field, base.reconstruct(ref), rtol=0., atol=1.e-7)
        print('reference', label, json.dumps(dict(stats, elapsed_s=elapsed, max_delta_K=delta,
                                                peak_MiB=peak_rss_bytes()/2**20)), flush=True)
        if dt is not None:
            last = ref
    print('PASS P3 reuse, independently assembled control and reconstructed fields')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--original', help='Optional preceding P3 strict BLDC .npz output')
    parser.add_argument('--multi', action='store_true', help='Run the opposite-face two-source test')
    options = parser.parse_args()
    run(options.original, options.multi)
