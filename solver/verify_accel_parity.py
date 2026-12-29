"""Audit a two-via pulse through engine.run. Any GPU fallback fails the comparison.

Default: 7,720 rows on CPU. --emulate and --native extend the FR-4 outline
to 101,580 rows for the production GPU size guard. Only --native uses a GPU.
This is a correctness test. Reassembling each reference makes timings invalid.
"""
import argparse
from contextlib import ExitStack
import json
import os
import sys
from unittest.mock import patch

import numpy as np
import scipy.sparse as sp

import engine
from adaptive.materials import CopperLaw
from benchmark_bldc_pulse import mesh_fingerprint
from electrical.events import ExceedanceTracker
from nonlinear_step import PicardStepper
from verify_copper_update import pulse_case
from verify_gpu_extended import emulate, stop_on_gpu_fallback
from verify_submodel import _make_outline_gerber


def fixture(large):
    data = pulse_case()
    if large:
        w, h = 140., 135.
        data.update(width=w, height=h)
        data['edge']['text'] = _make_outline_gerber([(0, 0), (w, 0), (w, h), (0, h)])
        data['electrical'].update(fast_pulse_cpu=False, variable_copper_amg=False)
    return data


def close(a, b, tol):
    assert np.isfinite(a).all() and np.isfinite(b).all()
    np.testing.assert_allclose(a, b, rtol=0., atol=tol, equal_nan=False)
    return float(np.max(np.abs(np.asarray(a) - b)))


def audit(data, *, active, nodes):
    """Rebuild K and hanging terms with the unscaled law at the live film state."""
    assemble, solve = PicardStepper._assemble, PicardStepper._solve
    accept, probe = ExceedanceTracker.on_accept, PicardStepper.probe_step
    states, timeline = [], []
    base = mesh_id = pending = previous = last_key = None
    counts = dict(main=0, probe=0, changes=0)
    worst = dict(K_W_K=0., stage_W_K=0., hanging_W_K=0., residual_l1_W=0.)

    def assembled(stepper, state, *args):
        nonlocal base, mesh_id, pending
        values = assemble(stepper, state, *args)
        k, c, _, _, border, _, _, hanging, *_ = values
        assert pending is None and not border
        net = stepper.net
        if base is None:
            assert net.iterative and net.hanging.size and net.links.vias[2].size
            assert net.C.size == nodes and net.problem.board.materials.k_copper == 385.
            mesh_id = mesh_fingerprint(net)
            base = stepper.system[0].copy()
        assert (stepper.system[0] != base).nnz == 0
        delta, h = CopperLaw(net, data['nonlinear']['copperK'], scale_raster=False).update(state)
        reference = base + delta
        assert k.dtype == np.float64 and (k != k.T).nnz == 0
        err = float(abs(reference-k).max())
        assert err < 1e-15, err
        worst['K_W_K'] = max(worst['K_W_K'], err)
        worst['hanging_W_K'] = max(worst['hanging_W_K'], close(h, hanging, 1e-15))
        pending = reference, c
        return values

    def solved(stepper, matrix, rhs, border, key, signature, initial):
        nonlocal pending, previous, last_key
        k, c = pending
        pending = None
        dt, weight = key
        reference = sp.diags(c/dt) + weight*k
        assert stepper._stage is None and matrix.dtype == rhs.dtype == np.float64
        err = float(abs(reference-matrix).max())
        assert err < 1e-15, err
        worst['stage_W_K'] = max(worst['stage_W_K'], err)
        counts['probe' if stepper._probing else 'main'] += 1
        if not stepper._probing:
            if last_key == key and (previous != matrix).nnz:
                counts['changes'] += 1
            previous, last_key = matrix.copy(), key
        b = rhs.copy()
        x = solve(stepper, matrix, rhs, border, key, signature, initial)
        assert x.dtype == np.float64 and x.shape == b.shape
        residual = reference @ x - b
        l1 = float(np.linalg.norm(residual, 1))
        assert l1 < 1e-10 and abs(residual.sum()) < 1e-10, l1
        assert np.linalg.norm(residual)/(1.+np.linalg.norm(b)) < 1e-10
        worst['residual_l1_W'] = max(worst['residual_l1_W'], l1)
        return x

    def probed(stepper, *args, **kwargs):
        log, factor = stepper.log, stepper.factor
        saved = dict(log.get('pattern_reuse', {}))
        n = counts['probe']
        out = probe(stepper, *args, **kwargs)
        assert stepper.log is log and stepper.factor is factor and not stepper._probing
        assert log.get('pattern_reuse', {}) == saved and counts['probe'] > n
        return out

    def accepted(tracker, stepper, before, after, t0, dt, scale, weight, *args, **kwargs):
        assert not stepper._probing and after.shape == (nodes,) and after.dtype == np.float64
        timeline.append((t0, dt, scale, weight))
        states.append(after.copy())
        return accept(tracker, stepper, before, after, t0, dt, scale, weight, *args, **kwargs)

    with patch.object(PicardStepper, '_assemble', assembled), patch.object(PicardStepper, '_solve', solved), \
            patch.object(PicardStepper, 'probe_step', probed), patch.object(ExceedanceTracker, 'on_accept', accepted):
        result = engine.run(data)
    el = result['electrical']
    trial, = el['performance']['trials']
    log = result['nonlinear_log']
    pattern = log['transient'].get('pattern_reuse', {})
    assert bool(pattern.get('active')) == active, pattern
    if active:
        assert pattern['builds'] == 1 and pattern['updates'] == counts['main'] > 1, pattern
    else:
        assert not pattern.get('updates', 0)
    assert mesh_id and el['thermal_mesh'] == 'quadtree' and el['adaptive_mesh']['candidate_nodes'] == nodes
    assert log['converged'] and el['resolved'] and el['exceeded'] and result['stop_reason'] == 'completed'
    assert el['first_exceeded']['method'] == 'brentq_rollback' and trial['event_probes'] > 0
    assert len(states) == el['substeps_accepted'] == trial['accepted_steps'] > 1
    assert {s[2] for s in timeline} == {0., 1.} and {s[3] for s in timeline} == {.5, 1.}
    assert trial['matrix_builds'] == trial['transient_iterations'] == counts['main']
    assert not trial['matrix_reuses'] and pending is None and min(counts.values()) > 0
    assert abs(result['transient_balance_W']) < 1e-8 and abs(el['projected_W']-el['copper_W']) < 1e-10
    assert el['copper_W'] > 0. and el['max_drop_mV'] > 0. and el['history']
    meta = result['fields_meta']
    fields = np.frombuffer(engine.LAST_FIELD_BYTES, dtype='<f4').copy()
    assert meta['dtype'] == 'float32' and fields.size == np.prod(
        [meta[k] for k in ('moments', 'cases', 'layers', 'ny', 'nx')]) > 0
    return result, mesh_id, timeline, states, fields, dict(pattern=pattern, counts=counts, worst=worst)


def compare(ref, test):
    old, mesh, steps, states, fields, _ = ref
    new, mesh1, steps1, states1, fields1, report = test
    assert mesh == mesh1 and steps == steps1 and old['fields_meta'] == new['fields_meta']
    assert old['moment_labels'] == new['moment_labels']
    a, b = old['electrical'], new['electrical']
    for key in ('constraint', 'kind', 'layer', 'x_mm', 'y_mm', 'method', 'via_indices_in_cell'):
        assert a['first_exceeded'][key] == b['first_exceeded'][key]
    close(old['t'], new['t'], 0.)
    assert old['moment_times_s'] == new['moment_times_s']
    close(old['z'], new['z'], 1e-9)
    for key in ('peak_C', 'max_drop_mV', 'copper_W', 'projected_W', 'history'):
        report[key + '_delta'] = close(a[key], b[key], 1e-8)
    report.update(mesh=mesh, accepted=len(steps), field_delta_K=close(fields, fields1, 2e-6),
                  accepted_delta_K=max(close(x, y, 1e-8) for x, y in zip(states, states1, strict=True)),
                  crossing_delta_s=close(a['first_exceeded']['time_s'], b['first_exceeded']['time_s'], 1e-9),
                  balance_W=new['transient_balance_W'])
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    route = parser.add_mutually_exclusive_group()
    route.add_argument('--emulate', action='store_true')
    route.add_argument('--native', action='store_true')
    extra = parser.add_mutually_exclusive_group()
    extra.add_argument('--amgx', choices=('resetup', 'rebuild'))
    extra.add_argument('--refine', action='store_true')
    parser.add_argument('--mirror', action='store_true')
    args = parser.parse_args()
    if not __debug__:
        parser.error('Verification requires Python assertions')
    if (args.amgx or args.refine or args.mirror) and not args.native:
        parser.error('--amgx, --refine and --mirror require --native')
    if args.native and (sys.platform != 'win32' or np.dtype(np.intp).itemsize != 8
                        or os.getenv('PCB_THERMAL_NATIVE_64BIT') != '1'
                        or os.getenv('PCB_THERMAL_DISABLE_GPU') == '1'):
        parser.error('requires enabled Windows x64 native GPU backend')
    large = args.native or args.emulate
    nodes = 101580 if large else 7720
    ref = audit(fixture(large), active=False, nodes=nodes)
    data = fixture(large)
    cfg = data['electrical']
    cfg['reuse_thermal_pattern'] = True
    if large:
        cfg.update(transient_backend='gpu', quadtree_gpu=True, quadtree_gpu_extended=True)
    if args.amgx:
        cfg.update(quadtree_amgx=True, amgx_reuse=args.amgx)
    if args.refine:
        cfg.update(cudss_refine_reuse=True)
    if args.mirror:
        cfg.update(cache_gpu_symmetry=True)
    with ExitStack() as stack:
        if args.emulate:
            create = stack.enter_context(emulate())
        if large:
            stack.enter_context(stop_on_gpu_fallback())
        test = audit(data, active=True, nodes=nodes)
        if args.emulate:
            create.assert_called_once()
    report = compare(ref, test)
    trial, = test[0]['electrical']['performance']['trials']
    stats = trial['acceleration']
    if large:
        assert 'fallback' not in stats and 'cleanup_error' not in stats, stats
        assert stats['actual'] == 'mixed' and stats['experimental_extended'] and stats['variable_copper']
        assert stats['gpu_calls'] == trial['steady_iterations'] + trial['transient_iterations']
        assert stats['cpu_calls'] == report['counts']['probe']
        assert not stats['probe']['factors'] and not stats['probe']['reuse']
        main = stats['main']
        for key in ('max_l1_W', 'max_balance_W', 'max_scaled_residual'):
            assert 0 <= main[key] < 1e-10
        if args.mirror:
            assert main.get('symmetry_hits', 0) > 0
        if args.amgx:
            assert stats['gpu_solver'] == 'amgx' and stats['amgx_mode'] == 'dDDI'
            assert stats['amgx_reuse'] == args.amgx and main['iterations'] > 0
            assert main['setups'] + main['resetups'] == main['factors'] > 1
            assert main['factors'] + main['reuse'] == stats['gpu_calls']
            if args.amgx == 'resetup':
                assert main['setups'] == 1 and main['resetups'] > 0
            else:
                assert main['resetups'] == 0
        else:
            assert main['refactors'] > 0
            assert bool(main.get('refinement_accepted')) == args.refine
        if args.native:
            from verify_gpu_devices import verify_vram_stats
            verify_vram_stats(stats)
        report['acceleration'] = stats
    else:
        assert stats['actual'] == 'cpu' and not stats['gpu_calls']
    path = 'native' if args.native else 'CPU emulation' if args.emulate else 'CPU'
    print(json.dumps(dict(status='passed', path=path, nodes=nodes, **report), allow_nan=False))


if __name__ == '__main__':
    main()
