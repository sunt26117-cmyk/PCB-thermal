"""Desktop BLDC comparison. Run normally, then repeat *only* the local problem.

A finer P1 reference and an ungraded mixed mesh use precisely the same
physical cut, input loads and stack. No local coordinates are sent to /run.
"""
import argparse
import json
import os
from pathlib import Path
from time import perf_counter
from unittest.mock import patch
import numpy as np
import shapely as s

import engine
from adaptive import auto_hybrid, hybrid_patch
from adaptive.hybrid_quality import compact_rims
from benchmark_hybrid import probes
from verify_auto_electric import bldc_sheet
from verify_si_board_caps import bldc_input
from verify_submodel import _base_payload
from submodel import run_submodel_ui


def project(electric):
    if electric:
        d = bldc_sheet()
        d.update(sources=[['Q3', 1, 38.224, 51.93, 2., 2., .5]], fields=True)
        d['electrical'].update(pixel_mm=.15, current_A=2., thermal_mode='smart',
                               adaptive_mesh=dict(max_level=1, max_extra_level=2, solver='direct'))
    else:
        d = _base_payload(width=100, height=100, cell=2., run_mode='steady')
        d.update(bldc_input(), sources=[['Q1', 1, 7.5, 47.5, 3., 3., 1.]],
                 submodel=dict(enabled=True, smart_mesh=True, margin_mm=10, fine_cell_mm=.5))
    d['auto_hybrid'] = True
    return d


def thermal_reference(case, step, kw, pts):
    """Independent all-triangle reference. Cover the entire heater plus 0.15 mm.

    Four times the pitch away from the source keeps the original CAD drill
    contours and the whole solve below the existing direct-solver guard.
    """
    from adaptive.hybrid_heat import build_heat
    from adaptive.hybrid_grading import grid_shape
    start = perf_counter()
    levels = np.full(grid_shape(case, step), 2, np.uint8)
    x0, y0 = case.bounds[:2]
    j, i = np.ogrid[:levels.shape[0],:levels.shape[1]]
    x, y = x0+i*step, y0+j*step
    for _, area, _ in case.sources:
        a, b, c, d = area.bounds
        levels[(x>=a-.15) & (x<c+.15) & (y>=b-.15) & (y<d+.15)] = 0
    net = build_heat(case.domain, step, case.copper, thickness_um=case.cu, dielectric_mm=case.gaps,
                     h=10., ambient_C=kw['ambient_C'], origin=case.bounds[:2], levels=levels,
                     cut_C=kw['cut_C'], vias=case.vias, plating_um=case.plating, triangulate=True,
                     thickness_mm=case.thickness, board_template=case.board_template)
    q = hybrid_patch.heater_power(net, case.sources)
    t = perf_counter()
    temperature = net.solve(q)
    row = dict(peak_C=temperature.max(), drop_V=None, joule_W=0., heater_W=q.sum(),
               balance_W=net.balance_W, thermal_nodes=temperature.size, electric_nodes=0,
               thermal_xy_tri=len(net.mesh.tri), thermal_xy_quad=0, electric_tri=0, electric_quad=0,
               build_s=t-start, solve_s=perf_counter()-t, heat_capacity_J_K=net.C.sum())
    return row, net.sample(temperature, pts)


def run(electric, profiles=False):
    d = project(electric)
    captures = []
    original = hybrid_patch.CoupledPatch

    def observe(case, pitch, **kw):
        system = original(case, pitch, **kw)
        captures.append((case, pitch, kw, system))
        return system

    variants = {}
    planner = auto_hybrid._plans

    def plans(inputs, board, load):
        if profiles:
            for key in ('fast', 'fine'):
                variants[key] = planner(dict(inputs, hybrid_quality=key), board, load)[0][0]
        return planner(inputs, board, load)

    started = perf_counter()
    with patch.object(hybrid_patch, 'CoupledPatch', observe), patch.object(auto_hybrid, '_plans', plans):
        solved = (engine.run if electric else run_submodel_ui)(d)
    elapsed = perf_counter()-started
    auto = solved['auto_hybrid']
    assert auto['active'] and len(auto['windows']) == 1, auto['reason']
    row = auto['windows'][0]
    case, pitch, kw, system = captures.pop()
    assert row['thermal_xy_tri'] and row['thermal_xy_quad'] and row['mapped_cut']
    if electric:
        assert row['electric_tri'] and row['electric_quad'], row.get('electrical_load')
    else:
        assert len(case.vias) == 32
    report = dict(analysis='electrothermal' if electric else 'thermal', total_s=elapsed,
                  board_s=elapsed-auto['total_s'], auto_s=auto['total_s'], geometry_s=auto['geometry_s'],
                  cell_mm=d['cell'], cu=d['cu'], plate=d['plate'], gaps=d['gaps'],
                  cut=row['cut_source'], bounds_mm=case.bounds, vias=len(case.vias), rows=[])
    print('Automatic entry', report, flush=True)
    pts, rim = probes(case)
    keep = s.contains_xy(compact_rims(case, pitch)[0].domain, *pts.T)
    for cfg in variants.values():
        # Never use different areas or different boundary data to compare presets.
        np.testing.assert_allclose(cfg['bounds_mm'], case.bounds)
        keep &= s.contains_xy(compact_rims(case, cfg['pitch_mm'])[0].domain, *pts.T)
    pts = pts[keep]
    report.update(probes=len(pts), excluded=int((~keep).sum()), rim=int(keep[-rim:].sum()))
    current = kw.pop('load_current_A')
    kw.pop('electric_pitch')
    kw.pop('backend', None)  # The automatic run already closed its factor handles.
    samples = []
    modes = [('automatic', pitch), ('uniform', pitch)]
    modes.extend((k, cfg['pitch_mm']) for k, cfg in variants.items())
    for mode, step in [*modes, ('P1', .09 if electric else .025)]:
        if mode == 'automatic':
            T = np.array(row['thermal']['temperature_C'])
            report['thermal_targets'] = row['load_adaptive']['thermal']
            sample = system.heat.sample(T, pts)
            del system
        elif mode == 'P1' and not electric:
            row, sample = thermal_reference(case, step, kw, pts)
        else:
            extra = (dict(load_current_A=current, electric_pitch=variants[mode]['electric_pitch_mm'])
                     if mode in variants else {})
            sim = original(case, step, triangulate=mode == 'P1', **extra, **kw)
            t0 = perf_counter()
            T, row = sim.solve(current)
            row['solve_s'] = perf_counter()-t0
            sample = sim.heat.sample(T, pts)
            del sim
        samples.append(sample)
        stats = {k:row[k] for k in ['peak_C','drop_V','joule_W','heater_W','balance_W','thermal_nodes',
                                      'electric_nodes','thermal_xy_tri','thermal_xy_quad','electric_tri',
                                      'electric_quad','build_s','solve_s','heat_capacity_J_K']}
        stats.update(mode=mode, pitch_mm=step, local_s=row['build_s']+row['solve_s'])
        if mode in variants or mode == 'automatic':
            levels = row['load_adaptive']
            stats.update(target_mm=levels['thermal']['min_mm'], short_edge_mm=levels['geometry']['min_edge_mm'],
                         core_pct=levels['thermal']['core_pct'])
        report['rows'].append(stats)
        print(mode, stats, flush=True)
    ref = report['rows'][-1]
    for values, item in zip(samples, report['rows']):
        err = np.abs(values-samples[-1])
        item.update(max_K=err.max(), p95_K=np.percentile(err,95), rim_K=err[:, -report['rim']:].max(),
                    hotspot_K=abs(item['peak_C']-ref['peak_C']),
                    drop_pct=100*abs(item['drop_V']/ref['drop_V']-1) if electric else None)
    first, uniform = report['rows'][:2]
    report['speedup_vs_uniform'] = uniform['local_s']/first['local_s']
    report['speedup_vs_P1'] = ref['local_s']/first['local_s']
    print(json.dumps(report, ensure_ascii=False, allow_nan=False), flush=True)
    assert first['max_K'] < 1. and (not electric or first['drop_pct'] < 2.)
    assert abs(first['heater_W']-d['sources'][0][-1]) < 1.e-12 and first['balance_W'] < 1.e-8
    return report


def repeats(electric, mesh_dir=None):
    """Consecutive solve requests in one native process, excluding UI transfer."""
    from copy import deepcopy
    source = project(electric)
    dispatch = engine.run if electric else run_submodel_ui
    tag = 'electric' if electric else 'thermal'
    if mesh_dir:
        mesh_dir.mkdir(parents=True, exist_ok=True)
    results = []
    tests = [('balanced', 1.), ('balanced', 1.), ('balanced', .8)]
    if mesh_dir:
        tests += [('fast', 1.), ('fine', 1.)]
    for number, (preset, scale) in enumerate(tests):
        d = deepcopy(source)
        d['sources'][0][-1] *= scale
        d['hybrid_quality'] = preset
        started = perf_counter()
        state = dispatch(d)
        elapsed = perf_counter()-started
        auto = state['auto_hybrid']
        assert auto['active'] and len(auto['windows']) == 1, auto.get('reason')
        w = auto['windows'][0]
        assert w['quality']['preset'] == preset
        item = dict(preset=preset, elapsed_s=elapsed, board_s=elapsed-auto['total_s'],
                    geometry_s=auto['geometry_s'], geometry_reused=w['geometry_reused'],
                    cache=state.get('perf', {}).get('cache'), **{k:w[k] for k in
                    ['build_s', 'solve_s', 'peak_C', 'thermal_nodes', 'heater_W', 'balance_W']})
        if number == 1:
            assert abs(item['peak_C']-results[0]['peak_C']) < 1.e-7
        assert item['balance_W'] < 1.e-8 and abs(item['heater_W']-d['sources'][0][-1]) < 1.e-12
        results.append(item)
        print(item, flush=True)
        if mesh_dir and scale == 1. and number != 1:
            (mesh_dir / f'{tag}-{preset}.json').write_text(
                json.dumps(w, allow_nan=False, ensure_ascii=False), encoding='utf8')
        del state, auto, w
    print(json.dumps(dict(analysis=tag, requests=results), allow_nan=False), flush=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--case', choices=['thermal', 'electric', 'both'], default='both')
    ap.add_argument('--profiles', action='store_true', help='compare fast and fine on the same cut')
    ap.add_argument('--repeat', action='store_true', help='time consecutive solve requests')
    ap.add_argument('--mesh-dir', type=Path, help='with --repeat, save one real window for each preset')
    args = ap.parse_args()
    if os.getenv('PCB_THERMAL_NATIVE_64BIT') != '1':
        ap.error('set PCB_THERMAL_NATIVE_64BIT=1 before starting Python')
    for electric in [False, True]:
        if args.case in ('both', 'electric' if electric else 'thermal'):
            if args.repeat:
                repeats(electric, args.mesh_dir)
            else:
                run(electric, args.profiles)
