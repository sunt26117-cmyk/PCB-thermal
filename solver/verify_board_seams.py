"""BLDC six-source study. Same-scale full-board FVM is NOT a continuum solution."""
import argparse
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import time

import numpy as np
import engine
import submodel
import verify_gerber
from pcbthermal import memory
from verify_stage4_v24 import BOARD, MOS, budget_refusal


def payload(cell):
    data, problem, _, _ = verify_gerber.fixture(BOARD.read_bytes(), .05)
    assert problem.board.layers == 4 and len(problem.vias) == 307
    data.update(width=100., height=100., layers=4, cell=cell, runMode='steady', heat=1., cool=0.,
                steps=2, mode='load', fields=False, rasterMM=.05)
    for name in MOS:
        p = data['parts'][name]
        data['sources'].append([name, 1, p['x'], p['y'], 4.5, 4., 1.])
        data['probes'].append(['P_'+name, 1, p['x'], p['y'], 1., 1.])
    return data, problem


def reference(report):
    data, problem = payload(.5)
    # Screening only: seven dense layers, without the extra finer raster cost.
    for pitch in (.4, .25):
        n = round(100/pitch)
        try:
            estimate = engine.check_budget(problem, dict(data, cell=pitch), 7, n, n)
            check = dict(estimate_bytes=estimate, status='preflight_only')
        except ValueError as exc:
            if not budget_refusal(exc):
                raise
            check = dict(status='refused', reason=str(exc))
        report['preflight'][str(pitch)] = check
    data['fields'] = True
    ctx = engine.prepare(data)
    r = engine.solve_prepared(data, ctx)
    net = ctx['net']
    assert r['power_W'] == [6.] and abs(r['balance']) < 1e-6
    assert r['nodes'] == 280000 and math.isclose(r['pixel_um'], 50.)
    field = np.frombuffer(engine.LAST_FIELD_BYTES, dtype='<f4').reshape(4, 200, 200)
    engine.LAST_FIELD_BYTES = None
    probes = dict(zip((p[0] for p in data['probes']), r['steady'][0], strict=True))
    report['reference'] = dict(probes_K=probes, nodes=r['nodes'], balance_W=r['balance'],
                               pixel_um=r['pixel_um'], peak_rise_K=float(field[:, net.active].max()))
    return field, net.cover.copy(), net.fill[:4].copy()


def measure(data, margin, ref, probes, focus=None):
    from verify_board_metrics import compare
    d = dict(data, submodel=dict(window_strategy='fixed', multi_window=True, seam_tol_K=1., flux_tol_pct=5.))
    raw = submodel.run_submodel(d, margin_mm=margin, fine_cell_mm=.5, target_names=list(MOS), bidirectional_power=False)
    rows = [raw, *raw.pop('_additional_windows', [])]
    seen_sources = [q for row in rows for q in row['sources']]
    seen_probes = {key for row in rows for key in row['probes']}
    assert sorted(seen_sources) == list(MOS) and seen_probes == set(probes)
    windows = []
    for row in rows:
        w, q, e = row['window'], row['quality'], row['energy']['steady']
        assert w['cut_edges_count'] > 0 and q['seam_samples'] > 0 and q['seam_location']
        assert math.isclose(e['input_W'], len(row['sources'])) and abs(e['error_W']) < 1e-6
        assert math.isclose(row['mesh']['raster_pixel_mm'], .05)
        assert math.isclose(row['_global_ctx']['info']['pixel_um'], 50.)
        assert set(q['reasons']) <= {'seam_temperature', 'cut_flux'}, q
        passed = q['seam_max_K'] <= 1 and q['cut_pct_of_steady_power'] < 5 and not q['reasons']
        assert passed == (q['rating'] == 'pass')
        diffs = {key: row['probe_steady_rise_K'][key]-value for key, value in probes.items()
                 if key in row['probe_steady_rise_K']}
        windows.append(dict(
            bounds_mm=[w[k] for k in ('x_I_min', 'x_I_max', 'y_I_min', 'y_I_max')],
            area_fraction=w['window_area_ratio'], local_nodes=row['mesh']['local_matrix_nodes'],
            sources=list(row['sources']), quality=q, energy=e,
            sides_diff_W=row['q_cut_steady']['sides_diff_W'],
            probe_diff_K=diffs, max_probe_K=max(map(abs, diffs.values()), default=0.)))
    if len(windows) != 1:
        return dict(global_mm=d['cell'], margin_mm=margin, window_count=len(windows), windows=windows,
                    max_probe_K=max(w['max_probe_K'] for w in windows), field=None,
                    field_note='multi_window: per-window seam diagnostics only; no combined stitched field metric')
    w = windows[0]
    stats = compare(raw, *ref, focus=focus)
    return dict(global_mm=d['cell'], margin_mm=margin, window_count=1, bounds_mm=w['bounds_mm'],
                area_fraction=w['area_fraction'], local_nodes=w['local_nodes'],
                quality=w['quality'], energy=w['energy'], sides_diff_W=w['sides_diff_W'],
                probe_diff_K=w['probe_diff_K'], max_probe_K=w['max_probe_K'], windows=windows, field=stats,
                focus=stats.get('focus'))


def run(path, cells=(2., 1.), margins=(6.4, 10.24, 16.384), focus=None):
    if not submodel._NATIVE_64 or np.dtype(np.intp).itemsize != 8:
        raise RuntimeError('Use the x64 desktop setting PCB_THERMAL_NATIVE_64BIT=1')
    report = dict(status='running', board_sha256=hashlib.sha256(BOARD.read_bytes()).hexdigest(),
                  local_mm=.5, reference_mm=.5, pixel_mm=.05, cells=list(cells), margins=list(margins),
                  preflight={}, focus=focus, windows=[])

    def save():
        path.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False)+'\n', encoding='utf8')

    ref = reference(report)
    save()
    print('reference', report['reference'], flush=True)
    gc.collect()
    for cell in cells:
        data, _ = payload(cell)
        for margin in margins:
            print('global / margin', cell, margin, flush=True)
            start = time.monotonic()
            try:
                result = measure(data, margin, ref, report['reference']['probes_K'], focus=focus)
            except ValueError as exc:
                if not budget_refusal(exc):
                    raise
                result = dict(global_mm=cell, margin_mm=margin, refused=str(exc))
            result['seconds'] = time.monotonic()-start
            report['windows'].append(result)
            print(result.get('quality', result.get('window_count', result.get('refused'))),
                  result.get('max_probe_K'), flush=True)
            save()
            gc.collect()
    good = [r for r in report['windows']
            if all(w['quality']['rating'] == 'pass' for w in r.get('windows', []))
            and r.get('windows')]
    report['status'] = ('unverified' if any('refused' in r for r in report['windows'])
                        else ('seam_pass' if good else 'review'))
    report['peak_bytes'] = memory.peak_rss_bytes()
    save()
    return {'seam_pass': 0, 'unverified': 2, 'review': 3}[report['status']]


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--report', required=True, type=Path)
    parser.add_argument('--cells', default='2,1')
    parser.add_argument('--margins', default='6.4,10.24,16.384')
    parser.add_argument('--focus', help='optional layer,x_mm,y_mm for a fixed comparison point')
    args = parser.parse_args()
    output = args.report
    cells = tuple(float(x) for x in args.cells.split(','))
    margins = tuple(float(x) for x in args.margins.split(','))
    focus = None
    if args.focus:
        values = [float(x) for x in args.focus.split(',')]
        if len(values) != 3:
            parser.error('focus must be layer,x_mm,y_mm')
        focus = dict(layer=int(values[0]), x_mm=values[1], y_mm=values[2])
    if not cells or not margins or any(c not in (2., 1., .5) for c in cells):
        parser.error('cells must be selected from 2,1,0.5')
    if not __debug__ or output.exists() or output.suffix != '.json':
        parser.error('Enable assertions and specify a new JSON report')
    sys.exit(run(output, cells, margins, focus))
