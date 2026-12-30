"""Audit native accepted temperature fields on the net-coarsening Gerber fixture.

Run from the checkout with desktop/.venv/Scripts/python.exe -B -X utf8
scripts/verify_net_long_pulse.py --output <report.json>.
"""
import argparse
from copy import copy, deepcopy
import json
import math
import os
from pathlib import Path
import sys
from time import perf_counter
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'solver'))
for name in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
    os.environ[name] = '2' if os.environ.get(name) == '2' else '1'
os.environ.setdefault('PCB_THERMAL_NATIVE_64BIT', '1')

import numpy as np

import engine
from adaptive.projection import rectangle_area
from electrical import coupling
from electrical.dc import Circuit
from nonlinear_step import PicardStepper
from pcbthermal.memory import peak_rss_bytes
from verify_net_coarsen import fixture
from compare_mesh_accuracy import leaf_parents

TIME_ATOL_S = 1e-10
RSS_LIMIT_BYTES = 600_000_000
LIMITS = dict(cell_K=1., peak_K=1., probe_K=1., drop_relative=.01, copper_relative=.01,
              projection_error_W=1e-8, power_error_W=1e-8, kcl_error_A=1e-7, balance_W=1e-6)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def check_memory():
    peak = peak_rss_bytes()
    require(peak is None or peak < RSS_LIMIT_BYTES, f'Peak RSS exceeds {RSS_LIMIT_BYTES} bytes: {peak}')
    return peak


def mesh_coordinates(mesh):
    owner = np.full(mesh.shape, -1, dtype=np.intp)
    for index, ((x, y), size) in enumerate(zip(mesh.origin, mesh.size, strict=True)):
        region = owner[y:y + size, x:x + size]
        require(np.all(region == -1), 'Overlapping thermal leaves')
        region[:] = index
    raster = mesh.raster_topology
    return dict(owner=owner, pitch_mm=mesh.pitch * 1000, origin=mesh.origin.copy(),
                size=mesh.size.copy(), foil=raster.foil.copy(),
                foil_x_mm=raster.x.copy(), foil_y_mm=raster.y.copy())


def summary(result):
    el = result['electrical']
    log = result['nonlinear_log']['transient']
    keys = ('resolved', 'exceeded', 'first_exceeded', 'limit_C', 'margin_K', 'thermal_hotspot',
            'peak_C', 'max_drop_mV', 'copper_W', 'projected_W', 'substeps_accepted')
    return dict(**{key: el[key] for key in keys}, electrical_nodes=el['nodes'],
                thermal_nodes=el['performance']['thermal_nodes'],
                net_coarsen=el['adaptive_mesh'].get('net_coarsen'), stop_reason=result['stop_reason'],
                max_accepted_balance_W=log['max_balance_W'], worst_accepted_balance=log['worst_step'],
                transient_balance_W=result['transient_balance_W'])


def run(data, evidence):
    """Capture only accepted board fields, with the production solve and retry intact."""
    call_impl = coupling._run_electrical_impl
    assemble = PicardStepper._assemble
    accepted = coupling.ExceedanceTracker.on_accept
    attempts = []
    attempt = None
    last_assembly = None

    def record_assembly(stepper, *args, **kwargs):
        nonlocal last_assembly
        assembled = assemble(stepper, *args, **kwargs)
        if not stepper._probing:
            last_assembly = (stepper, *assembled[1:4])
        return assembled

    def record_accepted(tracker, stepper, before, after, start, dt, scale, weight, *args, **kwargs):
        nonlocal last_assembly
        require(not stepper._probing and after.dtype == np.float64, 'Unexpected step callback')
        require(last_assembly is not None and last_assembly[0] is stepper
                and stepper.interior is None and stepper._pending_accept is None,
                'Balance capture needs a fixed full-board clock')
        _, capacity, source, ground = last_assembly
        last_assembly = None
        net = tracker.net
        if 'mesh' not in attempt:
            attempt['mesh'] = mesh_coordinates(net.mesh)
            attempt['circuit'] = copy(tracker.load.circuit)
            attempt['probe_weights'] = [
                (name, int(layer) - 1, rectangle_area(net.mesh, x, y, w, h))
                for name, layer, x, y, w, h in data['probes']
            ]
            watch = getattr(net.mesh, 'merge_watch', None)
            attempt['guard'] = watch[-1] if watch is not None else None
        require(np.isfinite(after).all(), 'Nonfinite accepted thermal state')
        increment = after - before
        average = before + weight * increment
        input_W = float(source.sum())
        ambient_W = float(ground @ average)
        storage_W = float(capacity @ increment / dt)
        state = after[:attempt['circuit'].mapping.shape[0]].copy()
        board = state[:net.board_size].reshape(data['layers'], len(net.mesh.size))
        hot = int(board.argmax())
        entry = dict(start_s=float(start), time_s=float(start + dt), dt_s=float(dt),
                     power_scale=float(scale), weight=float(weight), state=state, board=board,
                     peak_C=float(board.ravel()[hot] + tracker.load.ambient),
                     hotspot=net.location(hot),
                     balance=dict(input_W=input_W, ambient_W=ambient_W, storage_W=storage_W,
                                  error_W=input_W - ambient_W - storage_W))
        attempt['steps'].append(entry)
        if len(attempt['steps']) % 8 == 1:
            check_memory()
        return accepted(tracker, stepper, before, after, start, dt, scale, weight, *args, **kwargs)

    def record_attempt(request, *args, **kwargs):
        nonlocal attempt, last_assembly
        last_assembly = None
        attempt = dict(requested_merge=bool(request['electrical']['adaptive_mesh'].get('net_coarsen')),
                       steps=[])
        attempts.append(attempt)
        record = dict(requested_merge=attempt['requested_merge'])
        evidence.append(record)
        started = perf_counter()
        try:
            result = call_impl(request, *args, **kwargs)
            attempt['summary'] = record['summary'] = summary(result)
            return result
        except Exception as exc:
            record['exception'] = {'type': type(exc).__name__, 'message': str(exc)}
            if exc.__cause__ is not None:
                record['exception']['cause'] = str(exc.__cause__)
            raise
        finally:
            last_assembly = None
            record['elapsed_s'] = perf_counter() - started
            record['accepted_steps'] = len(attempt['steps'])
            record['guard'] = attempt.get('guard')
            record['peak_rss_bytes'] = peak_rss_bytes()
            print(f"merge requested={record['requested_merge']}, "
                  f"accepted={record['accepted_steps']}, elapsed={record['elapsed_s']:.2f}s",
                  file=sys.stderr, flush=True)

    with patch.object(coupling, '_run_electrical_impl', record_attempt), \
            patch.object(PicardStepper, '_assemble', record_assembly), \
            patch.object(coupling.ExceedanceTracker, 'on_accept', record_accepted):
        final = engine.run(data)
    for attempt in attempts:
        if not attempt['steps']:
            continue
        circuit = attempt.pop('circuit')
        require(isinstance(circuit, Circuit), 'Expected the fixture single DC circuit')
        ambient = float(data['ambient'])
        rated = float(data['electrical']['current_A'])
        for row in attempt['steps']:
            state = row.pop('state')
            current = rated * row['power_scale']
            drop = copper = projection_error = power_error = kcl_error = 0.
            if current:
                temperatures = circuit.mapping.T @ state + ambient
                dc = circuit.solve(current, temperatures)
                drop = float(1000 * np.max(np.abs(dc['port_v'][0] - dc['port_v'][1:])))
                copper = float(dc['power_W'])
                projection_error = abs(float((circuit.mapping @ dc['heat']).sum()) - copper)
                power_error = float(dc['power_error_W'])
                kcl_error = float(dc['kcl_error_A'])
            row.update(drop_mV=drop, copper_W=copper, projection_error_W=projection_error,
                       power_error_W=power_error, kcl_error_A=kcl_error, probes_C={
                name: float(area @ row['board'][layer] / area.sum() + ambient)
                for name, layer, area in attempt['probe_weights']
            })
    final_summary = summary(final)
    require(final_summary['substeps_accepted'] == len(attempts[-1]['steps']),
            'Accepted step count disagrees with production report')
    return attempts, final_summary


def located_max(delta, x_mm, y_mm):
    layer, y, x = np.unravel_index(np.nanargmax(np.abs(delta)), delta.shape)
    signed = float(delta[layer, y, x])
    return dict(abs_K=abs(signed), signed_K=signed, layer=int(layer) + 1,
                x_mm=float(x_mm[x]), y_mm=float(y_mm[y]))


def compare(reference, candidate):
    old_mesh, new_mesh = reference['mesh'], candidate['mesh']
    old_owner, new_owner = old_mesh['owner'], new_mesh['owner']
    old_steps, new_steps = reference['steps'], candidate['steps']
    covered = old_owner >= 0
    for key in ('pitch_mm', 'foil', 'foil_x_mm', 'foil_y_mm'):
        np.testing.assert_array_equal(old_mesh[key], new_mesh[key])
    np.testing.assert_array_equal(covered, new_owner >= 0)
    pitch = old_mesh['pitch_mm']
    x_mm = (np.arange(old_owner.shape[1]) + .5) * pitch[0]
    y_mm = (np.arange(old_owner.shape[0]) + .5) * pitch[1]
    rx, ry = old_mesh['foil_x_mm'], old_mesh['foil_y_mm']
    ri, rj = np.floor(rx / pitch[0]).astype(int), np.floor(ry / pitch[1]).astype(int)
    inside = ((ri[None, :] >= 0) & (ri[None, :] < old_owner.shape[1]) &
              (rj[:, None] >= 0) & (rj[:, None] < old_owner.shape[0]))
    ri, rj = np.clip(ri, 0, old_owner.shape[1] - 1), np.clip(rj, 0, old_owner.shape[0] - 1)
    foil = old_mesh['foil']
    require(not np.any(foil & ~(inside & covered[np.ix_(rj, ri)])), 'Copper lies outside mesh')
    merged = covered & (new_mesh['size'][new_owner] > old_mesh['size'][old_owner])
    has_merge = merged.any()
    guard = candidate.get('guard')
    geometry_error = None
    try:
        if guard and guard.get('active'):
            a, b = old_mesh, new_mesh
            parent = leaf_parents(a['origin'], a['size'], pitch, b['origin'], b['size'], pitch, guard)
            require(np.array_equal(parent[old_owner[covered]], new_owner[covered]),
                    'Native parents disagree with the physical grid')
        else:
            for key in ('origin', 'size'):
                np.testing.assert_array_equal(old_mesh[key], new_mesh[key])
    except (AssertionError, ValueError) as exc:
        geometry_error = str(exc)
    rows, old_only, new_only = [], [], []
    i = j = 0
    while i < len(old_steps) and j < len(new_steps):
        old, new = old_steps[i], new_steps[j]
        t = old['time_s']
        offset = new['time_s'] - t
        if offset > TIME_ATOL_S:
            old_only.append(t)
            i += 1
            continue
        if offset < -TIME_ATOL_S:
            new_only.append(new['time_s'])
            j += 1
            continue
        old_board = old['board'][:, old_owner]
        new_board = new['board'][:, new_owner]
        delta = np.where(covered, new_board - old_board, np.nan)
        foil_delta = np.where(foil, delta[:, rj[:, None], ri], np.nan)
        scalar_keys = ('peak_C', 'drop_mV', 'copper_W')
        old_hot, new_hot = old['hotspot'], new['hotspot']
        dx = new_hot['x_mm'] - old_hot['x_mm']
        dy = new_hot['y_mm'] - old_hot['y_mm']
        rows.append(dict(old={k: v for k, v in old.items() if k != 'board'},
                         new={k: v for k, v in new.items() if k != 'board'},
                         time_delta_s=offset, same_step=all(
                             new[k] == old[k]
                             for k in ('start_s', 'dt_s', 'weight', 'power_scale')),
                         copper_layers=located_max(delta, x_mm, y_mm),
                         foil=located_max(foil_delta, rx, ry),
                         merged_max_rise_K=None if not has_merge else dict(
                             old=float(old_board[:, merged].max()), new=float(new_board[:, merged].max())),
                         deltas={k: new[k] - old[k] for k in scalar_keys},
                         probes_delta_K={k: new['probes_C'][k] - v for k, v in old['probes_C'].items()},
                         hotspot_delta=dict(distance_mm=math.hypot(dx, dy),
                                            layer_changed=new_hot['layer'] != old_hot['layer']),
                         balance_delta_W={k: new['balance'][k] - v for k, v in old['balance'].items()}))
        i += 1
        j += 1
    old_only.extend(row['time_s'] for row in old_steps[i:])
    new_only.extend(row['time_s'] for row in new_steps[j:])
    peaks = {}
    if rows:
        for key in ('copper_layers', 'foil'):
            row = max(rows, key=lambda row: row[key]['abs_K'])
            peaks[key] = dict(time_s=row['old']['time_s'], **row[key])
        for key in ('deltas', 'probes_delta_K', 'balance_delta_W'):
            peaks[key] = {k: max(abs(row[key][k]) for row in rows) for k in rows[0][key]}
        peaks['hotspot_distance_mm'] = max(row['hotspot_delta']['distance_mm'] for row in rows)
        peaks['hotspot_layer_changes'] = sum(row['hotspot_delta']['layer_changed'] for row in rows)
        peaks['max_time_delta_s'] = max(abs(row['time_delta_s']) for row in rows)
        if has_merge:
            peaks['merged_zone_max_rise_K'] = {
                route: max(row['merged_max_rise_K'][route] for row in rows) for route in ('old', 'new')
            }
    return dict(matched_count=len(rows), old_only_s=old_only, new_only_s=new_only,
                geometry_error=geometry_error,
                same_step_count=sum(row['same_step'] for row in rows), merged_cells=int(merged.sum()),
                pitch_mm=pitch.tolist(), foil_points_per_layer=foil.sum(axis=(1, 2)).tolist(),
                max_differences=peaks, paired_steps=rows)


def acceptance(report, expected_end):
    failures = []
    maxima = []

    def check(condition, label):
        if not condition:
            failures.append(label)

    old = report['baseline_final']
    final = report['requested_merge_final']
    attempts = report['requested_merge_attempts']
    comparisons = report['comparisons']
    guard = attempts[0].get('guard') or {}
    replay = len(attempts) == 2
    check(len(attempts) in (1, 2) and len(attempts) == len(comparisons),
          'expected one full merge attempt and at most one full replay')
    check(attempts[0]['requested_merge'] and guard.get('active') is True
          and guard.get('merged_groups', 0) > 0 and guard.get('samples') == old['substeps_accepted'],
          'no verified active merge attempt')
    candidate = attempts[0].get('summary', {})
    check(candidate.get('thermal_nodes', old['thermal_nodes']) < old['thermal_nodes'],
          'active candidate did not reduce thermal nodes')
    for label, result in [('baseline', old), ('final', final), ('candidate', candidate)]:
        check(result.get('resolved') is True and result.get('stop_reason') == 'completed',
              f'{label} did not complete')
        check(result.get('electrical_nodes') == old['electrical_nodes'], f'{label} electrical nodes differ')
        check(result.get('exceeded') is (result.get('first_exceeded') is not None),
              f'{label} limit event is inconsistent')
    for comp in comparisons:
        idx = comp['attempt']
        label = f'attempt {idx}'
        rows = comp['paired_steps']
        diag = comp['max_differences']
        check(comp['geometry_error'] is None, f"{label} geometry: {comp['geometry_error']}")
        check(comp['matched_count'] == comp['same_step_count'] == old['substeps_accepted'] > 0
              and not comp['old_only_s'] and not comp['new_only_s'],
              f'{label} accepted steps differ')
        if not rows:
            continue
        last = 0.
        for row in rows:
            step = row['old']
            check(abs(step['start_s'] - last) <= TIME_ATOL_S and step['dt_s'] > 0
                  and abs(step['start_s'] + step['dt_s'] - step['time_s']) <= TIME_ATOL_S,
                  f"{label} invalid timeline at {step['time_s']}")
            last = step['time_s']
        check(abs(last - expected_end) <= TIME_ATOL_S, f'{label} did not reach the requested end')
        def relative_max(key):
            return max(abs(row['deltas'][key]) / (abs(row['old'][key]) or 1.) for row in rows)

        observed = dict(cell_K=diag['copper_layers']['abs_K'], peak_K=diag['deltas']['peak_C'],
                        probe_K=max(diag['probes_delta_K'].values()),
                        drop_relative=relative_max('drop_mV'), copper_relative=relative_max('copper_W'))
        for key in ('projection_error_W', 'power_error_W', 'kcl_error_A'):
            observed[key] = max(abs(row[route][key]) for row in rows for route in ('old', 'new'))
        production = attempts[idx - 1].get('summary', {})
        observed['balance_W'] = max(old['max_accepted_balance_W'],
                                    production.get('max_accepted_balance_W', old['max_accepted_balance_W']),
                                    *(abs(row[route]['balance']['error_W'])
                                      for row in rows for route in ('old', 'new')))
        outside_limits = [key for key, limit in LIMITS.items() if not observed[key] <= limit]
        maxima.append(dict(attempt=idx, metrics=observed, outside_limits=outside_limits))
        if not replay or idx != 1:
            failures.extend(f'{label} {key} exceeds tolerance' for key in outside_limits)
        if replay and idx == 2:
            check(not comp['actual_merge'] and diag['copper_layers']['abs_K'] <= 1e-9
                  and diag['deltas']['peak_C'] <= 1e-9
                  and max(diag['probes_delta_K'].values()) <= 1e-9
                  and diag['deltas']['drop_mV'] <= 1e-8 and diag['deltas']['copper_W'] <= 1e-10
                  and diag['balance_delta_W']['error_W'] <= 1e-9
                  and diag['hotspot_distance_mm'] <= 1e-9 and not diag['hotspot_layer_changes'],
                  'replay accepted states differ from the independent baseline')

    final_guard = final.get('net_coarsen') or {}
    if replay:
        check(not attempts[1]['requested_merge'] and final_guard.get('active') is False
              and bool(final_guard.get('reason')), 'missing production rollback evidence')
        check(final['first_exceeded'] == old['first_exceeded']
              and final['exceeded'] == old['exceeded']
              and final['thermal_nodes'] == old['thermal_nodes']
              and final['thermal_hotspot'] == old['thermal_hotspot'],
              'replay production verdict, event, or hotspot differs from the baseline')
    else:
        check(final_guard.get('active') is True and not guard.get('needs_review')
              and guard.get('max_indicator_K', math.inf) < 1., 'candidate should have been rechecked')
        check(all(row.get('exceeded') is False and row.get('first_exceeded') is None for row in (old, final)),
              'unexpected limit event in accepted merge')
    return dict(passed=not failures, failures=failures, limits=LIMITS, metrics=maxima)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--heat', type=float, default=20., help='powered interval in seconds')
    parser.add_argument('--cool', type=float, default=20., help='cooling interval in seconds')
    parser.add_argument('--drop-limit-mv', type=float, help='optional production drop limit')
    parser.add_argument('--temperature-limit-c', type=float, help='optional production temperature limit')
    parser.add_argument('--output', type=Path, help='write per-step results to this JSON file')
    args = parser.parse_args()
    if not (math.isfinite(args.heat) and math.isfinite(args.cool) and args.heat > 0 and args.cool >= 0):
        parser.error('heat must be positive and cool nonnegative, both finite')
    old = fixture()
    old.update(heat=args.heat, cool=args.cool)
    if args.drop_limit_mv is not None:
        old['electrical']['drop_limit_mV'] = args.drop_limit_mv
    if args.temperature_limit_c is not None:
        old['nonlinear']['tLimitC'] = args.temperature_limit_c
    trial = deepcopy(old)
    trial['electrical']['adaptive_mesh']['net_coarsen'] = True
    report = dict(fixture='solver/verify_net_coarsen.py:fixture', heat_s=args.heat, cool_s=args.cool,
                  steps_per_stage=old['steps'], backend='cpu', time_atol_s=TIME_ATOL_S,
                  drop_limit_mV=args.drop_limit_mv, temperature_limit_C=args.temperature_limit_c,
                  baseline_attempts=[], requested_merge_attempts=[])
    started = perf_counter()
    try:
        original, report['baseline_final'] = run(old, report['baseline_attempts'])
        candidates, report['requested_merge_final'] = run(trial, report['requested_merge_attempts'])
        require(len(original) == 1 and original[0]['steps'], 'Missing baseline steps')
        report['comparisons'] = [
            dict(attempt=index, actual_merge=bool(candidate.get('guard')),
                 **compare(original[0], candidate))
            for index, candidate in enumerate(candidates, 1) if candidate['steps']
        ]
        report['peak_rss_bytes'] = check_memory()
        report['acceptance'] = acceptance(report, args.heat + args.cool)
    except Exception as exc:
        report['exception'] = dict(type=type(exc).__name__, message=str(exc))
        report['acceptance'] = dict(passed=False, failures=[str(exc)], limits=LIMITS)
        raise
    finally:
        report['elapsed_s'] = perf_counter() - started
        if args.output:
            args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + '\n', encoding='utf-8')
        brief = {k: v for k, v in report.items() if k != 'comparisons'}
        brief['comparisons'] = [{k: v for k, v in row.items() if k != 'paired_steps'}
                                for row in report.get('comparisons', [])]
        print(json.dumps(brief, indent=2, allow_nan=False))
    return 0 if report['acceptance']['passed'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
