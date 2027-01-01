"""Real BLDC local mesh comparison. Each measurement has its own CPU process."""
import argparse
import math
import json
import multiprocessing
import platform
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import scipy
import shapely as s

from adaptive.hybrid_patch import CoupledPatch, geometry_patch
from adaptive.hybrid_quality import compact_rims, triangle_quality
from hybrid_baseline import baseline
from signal_integrity.geometry import build
from verify_si_board_caps import bldc_input


def config():
    return dict(bounds_mm=[14, 27, 28, 34], net='U', source='Q1_3', sink='Q2_4',
                current_A=8., contact_mm=.8, pitch_mm=.25, h=10., cut_C=25.,
                heaters=[dict(layer=0, bounds_mm=[15.5, 30, 18, 32.5], power_W=1.)])


def probes(case):
    # Common locations in board coordinates, not values from a rescaled image.
    x, y, X, Y = case.bounds
    xx, yy = np.meshgrid(np.arange(x+.0625, X, .125), np.arange(y+.0625, Y, .125))
    pts = np.c_[xx.ravel(), yy.ravel()]
    pts = pts[s.contains_xy(case.domain, *pts.T)]
    a = np.arange(48)*(np.pi/24)
    rim = np.vstack([np.array([x, y]) + (.01+d/2)*np.c_[np.cos(a), np.sin(a)]
                     for x, y, d in case.vias])
    return np.vstack((pts, rim)), len(rim)


def _peak_mib():
    if sys.platform == 'win32':
        import psutil
        return psutil.Process().memory_info().peak_wset / (1 << 20)
    if sys.platform == 'linux':
        # Linux ru_maxrss also includes the parent's RSS at fork before exec.
        for line in Path('/proc/self/status').read_text().splitlines():
            if line.startswith('VmHWM:'):
                return int(line.split()[1]) / 1024
    import resource
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1 << (20 if sys.platform == 'darwin' else 10))


def dense_capacity_reference(case, heat):
    """Compute CAD-domain capacity with nominal circular bore corrections.

    This oracle uses original polygon areas and material data, not FE areas
    or assembled mass. The selected bore identities are checked against
    the original drill list and complete shared interior rings.
    """
    regions = [case.domain, *case.copper]
    areas = np.array([g.area for g in regions])
    correction = np.zeros_like(areas)
    curves = heat.integration_mesh.curves
    selected = set()
    if curves is not None:
        # The element curve records identify which drill was certified; the
        # hole-area correction comes from the original CAD and nominal radius.
        keep = np.ones(len(curves.radius), bool) if curves.foil is None else ~curves.foil
        selected = set(map(tuple, np.round(np.c_[curves.center[keep], curves.radius[keep]], 9)))
        nominal = {(round(x, 9), round(y, 9)): diameter/2 for x, y, diameter in case.vias}
        for x, y, r in selected:
            assert abs(r - nominal[x, y]) < 1.e-8
            planes = []
            for k, region in enumerate(regions):
                matches = []
                for part in s.get_parts(region):
                    for ring in part.interiors:
                        xy = np.asarray(ring.coords)[:-1]
                        if len(xy) >= 4 and np.max(abs(np.linalg.norm(xy - [x, y], axis=1) - r)) < 1.e-7:
                            matches.append(s.Polygon(ring).area)
                assert len(matches) <= 1
                if matches:
                    correction[k] += math.pi*r*r - matches[0]
                    planes.append(k)
            assert 0 in planes and len(planes) >= 3, planes
    board = heat.board
    rho_cp = board.layer_laminate()[1]
    copper_cp = board.materials.rho_copper*board.materials.cp_copper
    slab = np.asarray(board.slab_thicknesses())
    foil = np.asarray(case.cu)*1.e-6

    def plate(ar):
        return float(np.sum((rho_cp*slab*ar[0] +
                             (copper_cp-rho_cp)*foil*ar[1:])*1.e-6))

    # All complete plated barrels add the same true annulus, regardless
    # of whether a drill boundary uses chordal or circular integration.
    vias = np.asarray([*case.vias, *case.passive_vias])
    radius = vias[:, 2]*.5e-3
    t = board.via_plating
    via_storage = float(np.sum(np.pi*(radius**2-(radius-t)**2))*slab.sum()*copper_cp)
    expected = plate(areas-correction)+via_storage
    assert abs(heat.via_capacity_J_K/via_storage-1) < 1.e-9
    return dict(expected_J_K=expected, polygonal_J_K=plate(areas)+via_storage,
                curved_bores=len(selected), domain_correction_mm2=float(correction[0]),
                copper_correction_mm2=correction[1:].tolist(), via_J_K=via_storage,
                selected_bores=sorted(selected))


def measure(case, method, pitch, ep, send, current=8., steps=1, pts=None, dense_capacity=False):
    if pts is None:
        pts, _ = probes(case)
    if method == 'tree':
        row = baseline(case, pitch, current, pts, ep)
    else:
        sim = CoupledPatch(case, pitch, electric_pitch=ep, triangulate=method == 'P1',
                           load_current_A=current if method == 'graded' else None,
                           horizon_s=2. if steps > 1 else None)
        t0 = perf_counter()
        field = None
        for _ in range(steps):
            field, row = sim.solve(current, previous_C=field, dt=2./steps if steps > 1 else None)
        row['solve_s'] = perf_counter()-t0
        row['heat_quality'] = triangle_quality(sim.heat.mesh, pitch)
        if sim.electric is not None:
            row['electric_quality'] = triangle_quality(sim.electric.mesh, ep)
        row['probes_C'] = sim.heat.sample(field, pts)
        if dense_capacity:
            row['capacity_oracle'] = dense_capacity_reference(case, sim.heat)
    row.update(mode=method, pitch_mm=pitch, electric_pitch_mm=ep,
               rss_MiB=_peak_mib(), total_s=row['build_s']+row['solve_s'])
    send.send(row)
    send.close()


def fresh(case, *args, current=8., steps=1, pts=None, dense_capacity=False):
    ctx = multiprocessing.get_context('spawn')
    rx, tx = ctx.Pipe(duplex=False)
    worker = ctx.Process(target=measure, args=(case, *args, tx, current, steps, pts, dense_capacity))
    worker.start()
    tx.close()
    try:
        return rx.recv()
    finally:
        rx.close()
        worker.join()
        if worker.exitcode:
            raise RuntimeError(f'{args} exited with status {worker.exitcode}')


def dense_comparison(repeats):
    """Independent 32-drill thermal stress test with a finite reference."""
    d = bldc_input()
    cfg = dict(bounds_mm=[3,43,13,53], cut_C=25., h=10.,
               heaters=[dict(bounds_mm=[6,46,9,49], layer=0, power_W=1.)])
    case = geometry_patch(d, build(d), cfg)
    assert len(case.vias) == 32
    points, rim = probes(case)
    # Equal-area chord approximations shift the hole boundary slightly.
    # Reject probes outside any of the physical domains, not high-error ones.
    active = np.ones(len(points), bool)
    for p in (.125, .08, .0625):
        active &= s.contains_xy(compact_rims(case, p)[0].domain, *points.T)
    assert active[-rim:].all()
    pts = points[active]
    report = dict(config=cfg, vias=len(case.vias), cu=d['cu'], gaps=d['gaps'], plate=d['plate'],
                  platform=platform.platform(), probes_per_layer=len(pts), rim_per_layer=rim,
                  excluded_per_layer=int((~active).sum()), rows=[])
    for method, pitch in [('mixed', .08), ('graded', .08), ('graded', .0625), ('graded', .125)]:
        count = repeats if pitch == .08 else 1
        samples = [fresh(case, method, pitch, None, current=0., pts=pts, dense_capacity=True) for _ in range(count)]
        row = sorted(samples, key=lambda item: item['total_s'])[count//2]
        field = row.pop('probes_C')
        if not report['rows']:
            ref, reference = field, row
        err = abs(field-ref)
        row.update(runs_s=[x['total_s'] for x in samples], rss_MiB=max(x['rss_MiB'] for x in samples),
                   max_K=float(err.max()), p95_K=float(np.percentile(err,95)),
                   rim_K=float(err[:, -rim:].max()), hotspot_K=abs(row['peak_C']-reference['peak_C']))
        print(method, pitch, row['thermal_nodes'], row['heat_quality'], row['max_K'], row['total_s'], flush=True)
        report['rows'].append(row)
    return report


def compare(repeats=1, *, graded=False, current=8., watts=1., steps=1, focus=False):
    cfg, d = config(), bldc_input()
    cfg['current_A'] = current
    cfg['heaters'][0]['power_W'] = watts
    if steps > 1:
        cfg.update(dt_s=2./steps, steps=steps)
    t = perf_counter()
    case = geometry_patch(d, build(d), cfg)
    import_s = perf_counter()-t
    pts, n = probes(case)
    report = dict(config=cfg, cu=d['cu'], gaps=d['gaps'], plate=d['plate'],
                  platform=platform.platform(), python=platform.python_version(),
                  numpy=np.__version__, scipy=scipy.__version__, shapely=s.__version__,
                  import_s=import_s, vias=case.vias, probes_per_layer=len(pts), rim_per_layer=n,
                  rows=[])
    ref = None
    cases = [('P1', .0625, .0625), ('P1', .125, .125),
             ('mixed', .0625, .0625), ('mixed', .125, .125), ('mixed', .25, .25),
             ('mixed', .5, .5), ('mixed', .5, .25),
             ('tree', .5, .5), ('tree', .25, .25), ('tree', .125, .125), ('tree', .0625, .0625),
             ('tree', .5, .25), ('tree', .25, .125), ('mixed', .25, .125)]
    if graded:
        cases = [('P1', .0625, .0625)] + [
            (method, p, p) for p in (.25, .125, .0625) for method in ('mixed', 'graded')]
        if focus:
            cases = [cases[0], *cases[3:5]]
        if steps > 1:
            cases = [('P1', .125, .125), ('mixed', .125, .125), ('graded', .125, .125)]
    for args in cases:
        count = 1 if graded and args[0] == 'P1' else repeats
        samples = [fresh(case, *args, current=current, steps=steps) for _ in range(count)]
        row = sorted(samples, key=lambda item: item['total_s'])[count//2]
        row['runs_s'] = [x['total_s'] for x in samples]
        row['rss_MiB'] = max(x['rss_MiB'] for x in samples)
        field = row.pop('probes_C')
        if ref is None:
            ref = field
            target = row
        err = abs(field-ref)
        row.update(max_K=float(err.max()), p95_K=float(np.percentile(err, 95)),
                   rim_K=float(err[:, -n:].max()), hotspot_K=abs(row['peak_C']-target['peak_C']),
                   drop_pct=abs(row['drop_V']/target['drop_V']-1)*100,
                   loss_pct=abs(row['joule_W']/target['joule_W']-1)*100)
        print(args, ' '.join(f"{k}={row[k]:.6g}" for k in
              ('peak_C','drop_V','max_K','p95_K','rim_K','drop_pct','total_s','rss_MiB')), flush=True)
        report['rows'].append(row)
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path)
    parser.add_argument('--repeats', type=int, choices=(1, 3, 5), default=1)
    parser.add_argument('--graded', action='store_true', help='Compare load-driven and uniform patches')
    parser.add_argument('--focus', action='store_true', help='Only test the 0.125 mm candidate pair')
    parser.add_argument('--amps', type=float, default=8.)
    parser.add_argument('--watts', type=float, default=1.)
    parser.add_argument('--steps', type=int, default=1, help='Use >1 for a two-second transient')
    parser.add_argument('--dense', action='store_true', help='32-drill thermal window')
    opt = parser.parse_args()
    if opt.dense:
        if opt.graded or opt.focus or opt.steps != 1 or opt.watts != 1 or opt.amps != 8:
            parser.error('--dense has a fixed load')
        data = dense_comparison(opt.repeats)
        if opt.out:
            opt.out.write_text(json.dumps(data, indent=2, allow_nan=False)+'\n', encoding='utf8')
        ref, other, finer, coarse = data['rows']
        assert other['heat_quality']['short_triangles'] < ref['heat_quality']['short_triangles']
        # The ungraded baseline uses the original inscribed CAD polygons;
        # graded rows use true circular bores where physically certified.
        # Keep the strict mass and conservation tolerance against independent,
        # geometry-specific analytical capacities (rather than unlike domains).
        assert ref['capacity_oracle']['curved_bores'] == 0
        assert other['capacity_oracle']['curved_bores'] > 0
        for row in data['rows']:
            expected = row['capacity_oracle']['expected_J_K']
            assert row['balance_W'] < 1.e-8
            assert abs(row['heat_capacity_J_K']/expected-1) < 1.e-9, row['capacity_oracle']
            assert abs(row['capacity_oracle']['polygonal_J_K']/ref['capacity_oracle']['polygonal_J_K']-1) < 1.e-9
        # The candidate mesh resolutions must retain the same selected bores.
        assert other['capacity_oracle']['selected_bores'] == finer['capacity_oracle']['selected_bores'] == coarse['capacity_oracle']['selected_bores']
        assert max(other['max_K'], finer['max_K']) < 1.
        sys.exit(0)
    if not opt.graded and (opt.amps != 8 or opt.watts != 1 or opt.steps != 1):
        parser.error('Custom loads require --graded')
    if opt.amps <= 0 or opt.watts < 0 or not 1 <= opt.steps <= 500:
        parser.error('Use positive current, nonnegative watts, and 1–500 steps')
    data = compare(opt.repeats, graded=opt.graded, current=opt.amps, watts=opt.watts, steps=opt.steps, focus=opt.focus)
    if opt.out:
        opt.out.write_text(json.dumps(data, indent=2, allow_nan=False)+'\n', encoding='utf8')
    if opt.graded:
        for ref, graded in zip(data['rows'][1::2], data['rows'][2::2]):
            print('same-pitch speedup', graded['pitch_mm'], ref['total_s']/graded['total_s'])
            assert graded['projection_error_W'] < 1.e-12 and graded['balance_W'] < 1.e-8
            assert abs(graded['heat_capacity_J_K']/ref['heat_capacity_J_K'] - 1) < 1.e-9
            if graded['pitch_mm'] <= .125:
                assert graded['max_K'] < 1 and graded['drop_pct'] < 1 and graded['loss_pct'] < 1
        sys.exit(0)
    # Check refinement and independent element type before grading a candidate.
    assert data['rows'][1]['max_K'] < .25 and data['rows'][1]['drop_pct'] < .5
    assert data['rows'][2]['max_K'] < .1 and data['rows'][2]['drop_pct'] < .25
    for r in data['rows']:
        assert r['balance_W'] < 1e-8 and r.get('projection_error_W', 0.) <= 1e-12
        if r['mode'] == 'mixed' and r['pitch_mm'] <= .25:
            assert r['max_K'] < 1 and r['drop_pct'] < 1 and r['loss_pct'] < 1
