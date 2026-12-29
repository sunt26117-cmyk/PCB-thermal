"""Compare native thermal windows at all six BLDC MOS locations.

Each window keeps the same archived boundary trace on all three grids.
There is no local DC solve. Even a successful run cannot certify V24.
"""
import argparse
import hashlib
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np

import engine
from pcbthermal import copper
from pcbthermal.model import Via
from verify_v24_accuracy import BOARD, fingerprint, payload, require
from verify_v24_patch import FIELD_HASH, TRACE_HASH, pixel_metrics, run_grid

FIXTURE = BOARD.with_name('v24-windows.npz')
DIGEST = 'ef4ddeea7e9d3ac4cb27a3aff3f01a362a64d95e0f8fd2588ef72700341ae79b'
NAMES = ('Q1', 'Q2', 'Q3', 'Q4', 'Q5', 'Q6')


def verify_inputs(records):
    parts = [records[name+'_'+key] for name in NAMES for key in ('vias', 'raw', 'rim', 'box')]
    require(fingerprint(*(v if v.size else v.ravel() for v in parts)) == DIGEST, 'BLDC windows changed')
    require(fingerprint(records['Q3_raw'], records['Q3_rim']) == TRACE_HASH, 'Inconsistent Q3')


def check_source(field_path):
    """Re-import Gerber and check every via and boundary against the archived solve."""
    require(hashlib.sha256(field_path.read_bytes()).hexdigest() == FIELD_HASH, 'Unexpected boundary field')
    field = np.load(field_path, allow_pickle=False)
    d = payload('full', 'fine', 150.)
    p, _ = engine.board(d)
    src = copper.CopperSource.of(p)
    masks = np.stack([src.raster(k)[::-1] for k in range(4)])
    records = {}
    for name, layer, x, y, w, h, power in d['sources']:
        require(layer == 1 and power == 1., 'Expected top-layer 1 W sources')
        x0 = round(x*2)/2-3
        # Shift the Q6 cut so the upper two drill footprints lie fully outside it.
        y0 = round(y*2)/2-3 if name != 'Q6' else 76.5
        u, v = int(x0*4), int(y0*4)
        rim = field[:, v-1:v+25, u-1:u+25].copy()
        rim[:, 4:-4, 4:-4] = 0.
        vias = []
        for via in p.vias:
            gap = max(abs(via.x*1000-x0-3), abs(via.y*1000-y0-3))-3
            require(abs(gap) > via.diameter*500, 'Partial via at window boundary')
            if gap < 0:
                vias.append([via.x-.001*x0, via.y-.001*y0, via.diameter, float(via.filled), via.fill_k])
        records[name+'_vias'] = np.array(vias, dtype=float).reshape(-1, 5)
        records[name+'_raw'] = masks[:, 10*v:10*v+240, 10*u:10*u+240][:, ::-1].copy()
        records[name+'_rim'] = rim
        records[name+'_box'] = np.array([x0, y0, x-x0, y-y0, w, h])
    verify_inputs(records)


def reference_sweep(p, rim, ref, cells, values):
    """Compare like areas, retaining native control-volume errors as well."""
    rows = []
    previous = None
    for pitch in (.5, .25, .125, .1, .05):
        row, coarse, field = run_grid(p, rim, pitch)
        row.pop('target_C')
        factor = round(pitch/.025)
        n = field.shape[1]
        target = values.reshape(4, n, factor, n, factor).mean((2, 4))
        delta = np.abs(field-target)
        row.update(max_500um_K=float(np.abs(coarse-cells).max()),
                   max_native_K=float(delta.max()), p95_native_K=float(np.percentile(delta, 95)),
                   peak_delta_K=abs(row['peak_C']-ref['peak_C']),
                   capacity_relative=abs(row['capacity_J_K']/ref['capacity_J_K']-1))
        if previous is not None:
            row['previous_max_500um_K'] = float(np.abs(previous-coarse).max())
        previous = coarse
        require(row['capacity_relative'] < 1.e-10, 'Regular grid capacity mismatch')
        rows.append(row)
    return rows


def window_problem(records, d, name):
    _, _, x, y, w, h = records[name+'_box']
    p, _ = engine.board(dict(d, files=[], electrical={}, width=6., height=6., side=0.))
    p.zones.clear()
    p.imported = copper.imported_from_rasters(records[name+'_raw'], .025)
    p.add_heater(1, 1., rect=(x-w/2, y-h/2, x+w/2, y+h/2), name=name)
    p.vias = [Via(a, b, diameter, bool(fill), fill_k=f)
              for a, b, diameter, fill, f in records[name+'_vias']]
    return p


def compare(records, d, name, sweep=False):
    x0, y0 = records[name+'_box'][:2]
    p = window_problem(records, d, name)
    rim = records[name+'_rim']
    ref, cells, values = run_grid(p, rim, .025)
    ref.pop('target_C')  # This column is specific to Q3.
    result = dict(bounds_mm=[x0, y0, x0+6., y0+6.], vias=len(p.vias), reference=ref)
    if sweep:
        result['regular'] = reference_sweep(p, rim, ref, cells, values)
        with patch('adaptive.quadtree.source_quadrants', return_value=None):
            full, _, old = run_grid(p, rim, .1, True, source_edge_detail=True)
        full.pop('target_C')
        full.update(pixel_metrics(old, values, (x0, y0)))
        result['full_detail'] = full
    for key in ('baseline', 'detail'):
        row, grid, field = run_grid(p, rim, .1, True, source_edge_detail=(key == 'detail'))
        row.pop('target_C')
        row.update(pixel_metrics(field, values, (x0, y0)))
        row.update(max_500um_K=float(abs(grid-cells).max()),
                   capacity_relative=abs(row['capacity_J_K']/ref['capacity_J_K']-1),
                   peak_delta_K=abs(row['peak_C']-ref['peak_C']))
        require(row['capacity_relative'] < 1.e-10, name+' capacity mismatch')
        result[key] = row
    if sweep:
        compact = result['detail']
        require(full['leaves']-compact['leaves'] == 3*compact['detail']['uniform_quadrants'],
                name+' unexpected leaf count')
        for kind in ('corner_pixels', 'straight_pixels'):
            require(full['detail'][kind] == compact['detail'][kind], name+' contact count changed')
    return result


def study(sweep=False):
    d = payload('full', 'fine', 150.)
    cases = {}
    with np.load(FIXTURE, allow_pickle=False) as records:
        verify_inputs(records)
        for name in NAMES:
            row = cases[name] = compare(records, d, name, sweep)
            a, b = row['baseline'], row['detail']
            print(f"{name}: {a['pixel_max_K']:.6f} -> {b['pixel_max_K']:.6f} K, "
                  f"250 um {b['max_250um_K']:.6f} K, peak {b['peak_delta_K']:.6f} K", flush=True)
    return dict(status='diagnostic_only', formal_pass=False, fixture_sha256=DIGEST,
                local_pass=all(r['detail']['detail']['active'] and
                               r['detail']['pixel_max_K'] < r['baseline']['pixel_max_K'] and
                               max(r['detail'][k] for k in ('pixel_max_K', 'max_250um_K', 'peak_delta_K')) <= 1.
                               for r in cases.values()), cases=cases)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--report', type=Path)
    parser.add_argument('--sweep', action='store_true', help='Compare five regular pitches and full edge detail')
    parser.add_argument('--check-source', type=Path, help='Archived 10 A reference fine_v2.npy')
    args = parser.parse_args()
    if args.report and args.report.exists():
        parser.error('Supply a new report path')
    if args.check_source:
        check_source(args.check_source)
    report = study(args.sweep)
    if args.report:
        with args.report.open('x', encoding='utf-8') as f:
            json.dump(report, f, indent=2, allow_nan=False)
            f.write('\n')
    require(report['local_pass'], 'BLDC local thermal window regression')
