"""Offline audit of single-network quadtree pulses. No production solver hooks."""
from copy import copy
import hashlib
import json
import math
from pathlib import Path
from unittest.mock import patch

import numpy as np


def _check(condition, msg):
    if not condition:
        raise ValueError(msg)


def _request_key(data):
    cfg = data['electrical'].copy()
    mesh = cfg['adaptive_mesh'].copy()
    mesh.pop('net_coarsen', None)
    cfg['adaptive_mesh'] = mesh
    raw = json.dumps(dict(data, electrical=cfg), sort_keys=True, allow_nan=False)
    return hashlib.sha256(raw.encode()).hexdigest()


def _electrical(load, state, scale):
    # Re-evaluate at the accepted endpoint, not the Picard midpoint. Isolate
    # the voltage and factor caches from all production and event probes.
    from electrical.dc import Circuit
    circuit = copy(load.circuit)
    _check(isinstance(circuit, Circuit), 'expected one electrical network')
    circuit._factor = circuit._last_voltage = circuit._last_resistance = None
    current = load.current * float(scale) * getattr(circuit, "factor_at_time", 1.)
    if not current:
        return dict(drop_mV=0., copper_W=0., projection_error_W=0., power_error_W=0., kcl_error_A=0.)
    mapping = circuit.mapping
    sol = circuit.solve(current, mapping.T @ state[:mapping.shape[0]] + load.ambient)
    volts = sol['port_v']
    return dict(drop_mV=float(np.max(abs(volts[0] - volts[1:])) * 1000),
                copper_W=sol['power_W'], kcl_error_A=sol['kcl_error_A'],
                power_error_W=sol['power_error_W'],
                projection_error_W=abs(float((mapping @ sol['heat']).sum()) - sol['power_W']))


def trace_solve(data, directory):
    """Run once in an isolated CLI process. Stream FP64 leaf fields to a new directory."""
    import engine
    from adaptive.projection import rectangle_area
    from electrical.events import ExceedanceTracker

    directory = Path(directory)
    key = _request_key(data)
    directory.mkdir(parents=True, exist_ok=False)
    original = ExceedanceTracker.on_accept
    rows = []
    probes = {}
    replayed = False

    def accept(tracker, stepper, before, after, t0, dt, scale, weight, *args, **kwargs):
        nonlocal replayed
        original(tracker, stepper, before, after, t0, dt, scale, weight, *args, **kwargs)
        _check(not stepper._probing and after.dtype == np.float64, 'invalid accepted state')
        if replayed or (tracker.substeps_accepted == 1 and rows):
            # Let a production replay finish, but never certify its reference
            # solution as a successful candidate or overwrite the first trace.
            replayed = True
            return
        _check(tracker.substeps_accepted == len(rows)+1, 'out-of-order accepted substep')
        mesh = tracker.net.mesh
        field = after[:tracker.board_size].reshape(data['layers'], len(mesh.size))
        _check(np.isfinite(field).all(), 'nonfinite thermal state')
        if not rows:
            np.savez(directory/'mesh.npz', origin=mesh.origin, size=mesh.size, pitch_mm=mesh.pitch*1000)
            for name, layer, x, y, w, h in data['probes']:
                areas = rectangle_area(mesh, x, y, w, h)
                indices = np.flatnonzero(areas)
                _check(len(indices) and name not in probes, 'empty or duplicate probe')
                probes[name] = int(layer)-1, indices, areas[indices]/areas.sum()
        readings = {name: float(field[k, ids] @ weights + tracker.load.ambient)
                    for name, (k, ids, weights) in probes.items()}
        np.save(directory/f'{len(rows)}.npy', field, allow_pickle=False)
        rows.append(dict(start_s=float(t0), dt_s=float(dt), time_s=float(t0+dt),
                         scale=float(scale), weight=float(weight), probes_C=readings,
                         **_electrical(tracker.load, after, scale)))
        if len(rows) == 1 or len(rows) % 20 == 0:
            print(f'{directory.name} step {len(rows)} at {t0+dt:.6g} s, {field.shape[1]} leaves', flush=True)

    with patch.object(ExceedanceTracker, 'on_accept', accept):
        result = engine.run(data)
    e = result['electrical']
    _check(not replayed, 'multiple trials or guard replay, discard trace')
    _check(e['resolved'] and len(rows) == e['substeps_accepted'] > 0, 'unresolved or incomplete pulse')
    summary = {k: e[k] for k in ('exceeded', 'first_exceeded', 'thermal_hotspot', 'peak_C',
                                'max_drop_mV', 'copper_W', 'nodes')}
    summary.update(request_sha256=key, ambient_C=data['ambient'], layers=data['layers'],
                   width_mm=data['width'], height_mm=data['height'], end_s=data['heat']+data['cool'],
                   merge=e['adaptive_mesh'].get('net_coarsen'),
                   balance_W=result['nonlinear_log']['transient']['max_balance_W'], steps=rows)
    (directory/'index.json').write_text(json.dumps(summary, allow_nan=False, indent=2,
                                                   default=lambda x: x.item()), encoding='utf-8')
    return result


def _grid(directory, header):
    with np.load(directory/'mesh.npz', allow_pickle=False) as grid:
        xy, size, pitch = (grid[k] for k in ('origin', 'size', 'pitch_mm'))
    extent = np.array([header['width_mm'], header['height_mm']])
    _check(pitch.shape == (2,) and np.all(pitch > 0), 'invalid pitch')
    shape = np.rint(extent/pitch).astype(int)
    _check(np.allclose(shape*pitch, extent) and np.all((shape > 0) & (shape <= 4096)),
           'invalid board lattice')
    _check(size.ndim == 1 and len(size) and xy.shape == (len(size), 2) and
           np.array_equal((xy.astype(np.int64)+size.astype(np.int64)[:, None]).max(axis=0), shape),
           'board extent differs from mesh')
    return xy, size, pitch


def _relative(a, b):
    # During cool-down the unpowered electrical reference is exactly zero.
    return abs(b-a)/abs(a) if a else abs(b)


def _finite(token):
    value = float(token)
    _check(math.isfinite(value), 'nonfinite history value')
    return value


def compare_traces(base_dir, trial_dir):
    """Match all committed steps and leaves. Never interpolate time or include a replay."""
    from compare_mesh_accuracy import leaf_parents

    dirs = Path(base_dir), Path(trial_dir)
    a, b = [json.loads((d/'index.json').read_text(encoding='utf-8'),
                       parse_float=_finite, parse_constant=_finite) for d in dirs]
    for key in ('request_sha256', 'ambient_C', 'layers', 'width_mm', 'height_mm', 'nodes', 'end_s'):
        _check(a[key] == b[key], f'mismatch in {key}')
    n, layers = len(a['steps']), a['layers']
    guard = b['merge'] or {}
    _check(n > 0 and len(b['steps']) == n, 'different accepted step counts')
    _check(not (a['merge'] or {}).get('active') and guard.get('active') is True and
           guard.get('samples') == n and guard['merged_groups'] > 0, 'no verified active candidate')
    old, new = _grid(dirs[0], a), _grid(dirs[1], b)
    parent = leaf_parents(*old, *new, guard)
    changed = old[1] != new[1][parent]
    centers = [(xy+s[:, None]*.5)*pitch for xy, s, pitch in (old, new)]
    region = np.full(layers, -np.inf)
    rows, last = [], 0.
    for i, (u, v) in enumerate(zip(a['steps'], b['steps'], strict=True)):
        _check(all(u[k] == v[k] for k in ('time_s', 'start_s', 'dt_s', 'scale', 'weight')),
               f'unaligned time or forcing at step {i+1}')
        _check(abs(last-u['start_s']) < 1e-10 and u['dt_s'] > 0 and
               abs(u['start_s']+u['dt_s']-u['time_s']) < 1e-10, 'invalid timeline')
        last = u['time_s']
        fields = [np.load(d/f'{i}.npy', allow_pickle=False) for d in dirs]
        for field, xy in zip(fields, centers):
            _check(field.shape == (layers, len(xy)) and field.dtype == np.float64
                   and np.all(np.isfinite(field)), 'invalid native state')
        region = np.maximum(region, fields[0][:, changed].max(axis=1))
        peaks = []
        for field, xy in zip(fields, centers):
            layer, pos = np.unravel_index(field.argmax(), field.shape)
            peaks.append(dict(layer=int(layer)+1, xy_mm=xy[pos].tolist(),
                              peak_C=float(field[layer, pos]+a['ambient_C'])))
        error = fields[1][:, parent] - fields[0]
        absolute = abs(error)
        layer, cell = np.unravel_index(absolute.argmax(), absolute.shape)
        _check(u['probes_C'].keys() == v['probes_C'].keys(), 'probe list mismatch')
        rows.append(dict(time_s=last, layer_max_K=absolute.max(axis=1).tolist(),
                         cell_K=float(absolute[layer, cell]), signed_K=float(error[layer, cell]),
                         layer=int(layer)+1, xy_mm=centers[0][cell].tolist(),
                         over_1K=int(np.count_nonzero(absolute > 1.)), hotspots=peaks,
                         hotspot_shift_mm=float(np.linalg.norm(np.subtract(*[p['xy_mm'] for p in peaks]))),
                         peak_K=abs(peaks[1]['peak_C']-peaks[0]['peak_C']),
                         probe_K={k: abs(v['probes_C'][k]-val) for k, val in u['probes_C'].items()},
                         drop_mV=abs(v['drop_mV']-u['drop_mV']), copper_W=abs(v['copper_W']-u['copper_W']),
                         drop_relative=_relative(u['drop_mV'], v['drop_mV']),
                         copper_relative=_relative(u['copper_W'], v['copper_W'])))
    _check(abs(last-a['end_s']) < 1e-9, 'incomplete timeline')
    maxima = {'max_'+k: max(r[k] for r in rows) for k in (
        'cell_K', 'peak_K', 'hotspot_shift_mm', 'drop_mV', 'copper_W', 'drop_relative', 'copper_relative')}
    maxima['max_probe_K'] = max((x for r in rows for x in r['probe_K'].values()), default=0.)
    for key in ('projection_error_W', 'power_error_W', 'kcl_error_A'):
        maxima['max_'+key] = max(abs(row[key]) for trace in (a, b) for row in trace['steps'])
    maxima['max_balance_W'] = max(abs(a['balance_W']), abs(b['balance_W']))
    limits = dict(max_cell_K=1., max_peak_K=1., max_probe_K=1., max_drop_relative=.01,
                  max_copper_relative=.01, max_projection_error_W=1e-8, max_power_error_W=1e-8,
                  max_kcl_error_A=1e-7, max_balance_W=1e-6)
    failures = [k for k, limit in limits.items() if not maxima[k] <= limit]
    if any(h['exceeded'] is not False or h['first_exceeded'] is not None for h in (a, b)):
        failures.append('unexpected limit event in accepted merge')
    if guard.get('needs_review') or not guard['max_indicator_K'] < 1.:
        failures.append('merged mesh should have been rechecked')
    return dict(passed=not failures, failures=failures, limits=limits, request_sha256=a['request_sha256'],
                accepted_steps=n, leaves=[len(xy) for xy in centers], layers=layers,
                cell_comparisons=layers*n*len(parent), merged_region_rise_K=region.tolist(),
                hotspot_layer_changes=sum(r['hotspots'][0]['layer'] != r['hotspots'][1]['layer'] for r in rows),
                worst_step=max(rows, key=lambda r: r['cell_K']), steps=rows, **maxima)


if __name__ == '__main__':
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('base', type=Path)
    parser.add_argument('merged', type=Path)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    report = compare_traces(args.base, args.merged)
    args.out.write_text(json.dumps(report, allow_nan=False, indent=2)+'\n', encoding='utf-8')
    print(json.dumps({k: v for k, v in report.items() if k != 'steps'}, indent=2, allow_nan=False))
    raise SystemExit(0 if report['passed'] else 1)
