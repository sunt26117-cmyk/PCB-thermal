"""Audit the BLDC VIN probe meshes, with and without six MOS loads.

Run python3 -B solver/verify_bldc_focus.py --export-prefix /tmp/pcb-focus
or add --analyze-only to audit the four saved NPZ files without rerunning the probe.
If a summary already exists, --analyze-only checks it without overwriting any files.
No transient solve is performed. The cold power array contains only VIN Joule heat.
Add --steady-report FILE to compare the two loaded meshes under continuous power.
The raw field gate is 1 K. A failed comparison is saved before exiting nonzero.
"""
import argparse
import gc
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from adaptive import coupled, load_focus, quadtree
from benchmark_bldc_pulse import reconstructed
from electrical.coupling import probe_solver
from electrical.dc import Circuit
from verify_stage4_v24 import MOS


def require(ok, message):
    if not ok:
        raise ValueError(message)


def project_input(case, focus):
    d = reconstructed()
    d['electrical']['adaptive_mesh']['load_focus'] = focus
    if case == 'mos':
        for name in MOS:
            x, y = (d['parts'][name][k] for k in ('x', 'y'))
            d['sources'].append([name, 1, x, y, 4.5, 4., 1.])
            d['probes'].append(['P_'+name, 1, x, y, 1., 1.])
    return d


def capture(case, focus, path):
    d = project_input(case, focus)
    data = dict(boxes=np.asarray([s[2:6] for s in d['sources']], float).reshape(-1, 4),
                ports=np.asarray([[p[k] for k in ('x_mm', 'y_mm', 'w_mm', 'h_mm')]
                                  for p in d['electrical']['ports']]))
    hotspots, blocked, ports = coupled._hotspots, load_focus._blocked, coupled._ports
    mapping, load = Circuit.map_to_heat, Circuit.load

    def seeds(circuit, ambient, fine, power=None):
        result = hotspots(circuit, ambient, fine, power)
        data.update(hot=np.asarray(result).reshape(-1, 2)*1e3, fine=fine)
        return result

    def protection(*args, **kwargs):
        result = blocked(*args, **kwargs)
        data['blocked'] = result
        return result

    def project(net, d, info):
        unit, probes = ports(net, d, info)
        n = len(net.mesh.size)
        data.update(source=unit.reshape(net.nl, n, unit.shape[1]).sum(0).T,
                    probe=probes.toarray().reshape(probes.shape[0], net.nl, n).sum(1))
        return unit, probes

    def mapped(circuit, net):
        result = mapping(circuit, net)
        require(hasattr(net, 'mesh'), 'Expected smart mesh')
        m = net.mesh
        rt = m.raster_topology
        require(rt is circuit.topology.raster_topology, 'DC/thermal raster mismatch')
        mat = circuit.mapping
        data.update(origin=m.origin, size=m.size, pitch=m.pitch, shape=m.shape,
                    foil=rt.foil, vin=circuit.mask, pix=rt.pitch, y0=rt.y_origin,
                    via=np.asarray([(v.x, v.y, v.diameter) for v in net.problem.vias])*1e3,
                    selected=np.asarray(circuit.selected, dtype=np.intp),
                    mapped=(mat.getnnz(axis=1) > 0).reshape(-1, len(m.size)).any(0),
                    map_error=np.max(np.abs(mat.sum(axis=0)-1)),
                    faces=m.faces, root_size=m.root_size, residual=m.residual_multi_island,
                    omitted_faces=[] if m.omitted_faces is None else m.omitted_faces,
                    cover=[] if m.cover is None else m.cover,
                    aperture=[] if m.face_aperture is None else m.face_aperture)
        return result

    def powered(circuit, current, theta, ambient):
        result = load(circuit, current, theta, ambient)
        require(current == 8. and ambient == d['ambient'] == 25. and not theta.any(),
                'Expected cold 8 A solve at 25 °C')
        data['power'] = result[0].reshape(-1, len(data['size'])).sum(0)
        return result

    with (patch.object(coupled, '_hotspots', seeds), patch.object(load_focus, '_blocked', protection),
          patch.object(coupled, '_ports', project), patch.object(Circuit, 'map_to_heat', mapped),
          patch.object(Circuit, 'load', powered)):
        result = probe_solver(d)
    status = {k: result[k] for k in ('nodes', 'board_nodes', 'mesh', 'load_focus', 'cold_loss_W')}
    data['status'] = json.dumps(status, ensure_ascii=False)
    with path.open('xb') as output:
        np.savez(output, **data)
    print(path, status, flush=True)


def read_grid(path, case, focus):
    with np.load(path, allow_pickle=False) as f:
        g = SimpleNamespace(**f)
    g.status = json.loads(str(g.status))
    mode = g.status['load_focus'] or {}
    require(g.status['mesh'] == 'quadtree' and mode.get('active', False) is focus,
            f'{path}: unexpected mesh or fallback: {g.status}')
    n = len(g.size)
    count = len(MOS) if case == 'mos' else 0
    require(g.boxes.shape == (count, 4) and g.ports.shape == (2, 4) and g.hot.shape == (9, 2)
            and len(g.via) == 307 and len(g.selected) == 21 and g.mapped.any(),
            f'{path}: unexpected fixture')
    if focus:
        require(mode['networks'] == 1 and mode['sources'] == mode['probes'] == count
                and g.blocked.shape == g.vin.shape[1:], f'{path}: wrong protection plan')
    require(g.status['board_nodes'] == 7*n and g.residual == 0, f'{path}: layers or residual islands')
    require(g.map_error <= 1e-12 and g.mapped.shape == g.power.shape == (n,) and
            (g.power >= 0).all() and not g.power[~g.mapped].any(), f'{path}: invalid VIN mapping')
    np.testing.assert_allclose(g.power.sum(), g.status['cold_loss_W'], atol=1e-12, rtol=1e-9)
    for rows in (g.source, g.probe):
        require(rows.shape == (count, n) and (rows >= 0).all(), f'{path}: invalid projections')
        np.testing.assert_allclose(rows.sum(1), 1., atol=1e-12, rtol=0)

    # This fixture is an uncut rectangle. No missing face can be justified by a slot.
    require(not g.omitted_faces.size and np.allclose(g.cover, 1., rtol=0, atol=1e-12)
            and np.allclose(g.aperture, 1., rtol=0, atol=1e-12),
            f'{path}: unexpected cut cell or closed face')
    g.face_aperture = g.aperture if g.aperture.size else None
    quadtree.validate_mesh_topology(g)
    g.mm = g.pitch*1e3
    np.testing.assert_allclose(g.mm*g.shape[::-1], [100., 100.], atol=1e-10, rtol=0)
    # Independent full-coverage test and common XY frame. Each pixel stores its leaf ID.
    g.owner = np.full(g.shape, -1, np.int32)
    for s in np.unique(g.size):
        ids = np.flatnonzero(g.size == s)
        x, y = g.origin[ids].T
        j, i = np.indices((s, s))
        g.owner[y[:, None]+j.ravel(), x[:, None]+i.ravel()] = ids[:, None]
    require((g.owner >= 0).all() and (g.size**2).sum() == g.owner.size, f'{path}: holes or overlap')
    g.width = g.size[g.owner]
    g.bins = 1 << np.arange(int(g.root_size).bit_length())
    return g


def hist(g, sizes, weights=None):
    return np.bincount(sizes, weights=weights, minlength=int(g.bins[-1])+1)[g.bins].tolist()


def describe(g):
    power = np.asarray(hist(g, g.size, g.power))
    points = {}
    for key, coords in [('vias', g.via), ('vin_vias', g.via[g.selected]), ('hot', g.hot),
                        ('ports', g.ports), ('mos', g.boxes)]:
        x, y = np.floor(coords[:, :2]/g.mm).astype(int).T
        steps = g.width[y, x]
        points[key] = dict(counts=hist(g, steps))
        if key != 'vias':
            points[key]['step_mm'] = (steps*g.mm[0]).tolist()
    return dict(**g.status, leaves=len(g.size), faces=len(g.faces),
                topology_valid=True, residual_islands=int(g.residual), full_coverage=True,
                leaves_by_step=hist(g, g.size), area_mm2=hist(g, g.size, g.size**2*g.mm.prod()),
                vin_mapped_leaves=hist(g, g.size[g.mapped]),
                vin_zero_W_leaves=int(np.count_nonzero(g.mapped & (g.power == 0.))),
                vin_power_W=power.tolist(), vin_power_pct=(power*100/power.sum()).tolist(),
                mos_power_W=hist(g, g.size, g.source.sum(0)),
                mos_per_device_W={name: hist(g, g.size, w) for name, w in zip(MOS, g.source)},
                probe_weights={name: hist(g, g.size, w) for name, w in zip(MOS, g.probe)},
                centers=points)


def raster_overlap(g, pixels):
    """Any positive overlap with a bottom-up copper pixel, including partial pixels."""
    ranges = []
    for n, h, start, limit in zip(g.shape[::-1], g.mm, (0., g.y0), pixels.shape[::-1]):
        edges = (np.arange(n+1)*h-start)/g.pix
        lo = np.floor(edges[:-1]+1e-10).astype(int).clip(0, limit)
        hi = np.ceil(edges[1:]-1e-10).astype(int).clip(0, limit)
        ranges.append((lo, hi))
    (x0, x1), (y0, y1) = ranges
    integral = np.pad(pixels, ((1, 0), (1, 0))).cumsum(0).cumsum(1)
    strips = integral[y1]-integral[y0]
    return strips[:, x1] > strips[:, x0]


def box_area(g, box, pad=0.):
    """Exact intersection areas in mm², not an estimate from cell centers."""
    overlaps = []
    for n, step, center, span in zip(g.shape[::-1], g.mm, box[:2], box[2:]):
        edges = np.arange(n+1)*step
        lo = np.maximum(edges[:-1], center-.5*span-pad)
        hi = np.minimum(edges[1:], center+.5*span+pad)
        overlaps.append(np.maximum(hi-lo, 0.))
    return np.outer(overlaps[1], overlaps[0])


def disks(g, points, radii):
    mask = np.zeros(g.shape, bool)
    for point, r in zip(points, radii, strict=True):
        center = point[:2]
        x0, y0 = np.maximum(0, np.floor((center-r)/g.mm).astype(int))
        x1, y1 = np.minimum(g.shape[::-1], np.ceil((center+r)/g.mm).astype(int))
        dx, dy = [np.maximum(0., np.abs((np.arange(start, end)+.5)*h-c)-.5*h)
                  for start, end, h, c in zip((x0, y0), (x1, y1), g.mm, center)]
        mask[y0:y1, x0:x1] |= dy[:, None]**2+dx**2 <= r**2
    return mask


def changes(a, b):
    """Transition matrix on the same XY lattice, rows before and columns after."""
    table = [hist(b, b.width[a.width == width]) for width in a.bins]
    return dict(finest_cells_by_step=table, coarser_cells=int((b.width > a.width).sum()),
                finer_cells=int((b.width < a.width).sum()))


def compare(a, b, landmarks):
    """Compare default (a) and focused (b) over identical physical locations."""
    np.testing.assert_array_equal(a.boxes, b.boxes)
    changed = b.width > a.width
    finer = b.width < a.width
    protected = np.zeros_like(changed)
    regions = {}

    def region(name, mask, guard=True, area=None):
        if guard:
            protected[mask] = True
        rows = dict(protected=guard, finest_cells=int(mask.sum()),
                    coarser_cells=int(changed[mask].sum()), finer_cells=int(finer[mask].sum()))
        for key, g in [('before', a), ('after', b)]:
            rows[key+'_leaves'] = hist(g, g.size[np.unique(g.owner[mask])])
        if area is not None:
            rows.update(area_mm2=float(area.sum()), coarser_mm2=float(area[changed].sum()))
        regions[name] = rows

    region('board', np.ones_like(changed), False)
    region('vin_raster', raster_overlap(a, a.vin.any(axis=0)))
    # Actual DC support includes zero-watt branches and barrel projections.
    region('vin_mapped', a.mapped[a.owner] | b.mapped[b.owner])
    region('blocked_pixels', raster_overlap(a, b.blocked))
    for name, box in zip(('VIN_A', 'VIN_B'), a.ports, strict=True):
        area = box_area(a, box)
        region(name, area > 0, area=area)
    region('vias', disks(a, a.via, a.via[:, 2]*.5))
    selected = a.via[a.selected]
    region('vin_vias', disks(a, selected, selected[:, 2]*.5))
    region('via_buffers', disks(a, a.via, np.maximum(a.fine, .5*(a.via[:, 2]+a.fine))))
    region('hotspot_buffers', disks(a, a.hot, np.full(len(a.hot), 4*a.fine)))
    # Also measure the same six geometric locations in the unpowered case.
    # They are not protected MOS footprints until configured as heat sources.
    active = bool(len(a.boxes))
    for kind in ('source', 'probe'):
        support = np.zeros_like(changed)
        buffers = np.zeros_like(changed)
        for i, (name, box) in enumerate(zip(MOS, landmarks, strict=True)):
            if kind == 'probe':
                box = (*box[:2], 1., 1.)
            area = box_area(a, box)
            region(name+'_'+kind+'_box', area > 0, active, area)
            if active:
                before = getattr(a, kind)[i][a.owner]
                after = getattr(b, kind)[i][b.owner]
                support |= (before > 0) | (after > 0)
                np.testing.assert_allclose(before, after, atol=1e-12, rtol=0)
                # All six have the same applied flux.
                buffers |= box_area(a, box, (8 if kind == 'source' else 2)*a.fine) > 0
        if active:
            region(kind+'_support', support)
            region(kind+'_buffers', buffers)
    region('all_protected', protected)
    np.testing.assert_array_equal(a.mapped[a.owner], b.mapped[b.owner])
    # Compare power per unit area even if the two grids have different leaf IDs.
    delta = np.abs(a.power[a.owner]/a.width**2-b.power[b.owner]/b.width**2)
    require(delta.sum() < 1e-10, 'VIN power distribution changed')
    require(not changed[protected].any(), f'Coarsened protected areas: '
            f'{[k for k, v in regions.items() if v["protected"] and v["coarser_cells"]]}')
    require(len(a.size) > len(b.size), 'No leaf reduction')
    return dict(regions=regions, transitions=changes(a, b), vin_power_l1_W=float(delta.sum()),
                changed_area_mm2=float(changed.sum()*a.mm.prod()),
                leaf_reduction_pct=100.*(1.-len(b.size)/len(a.size)))


def audit(paths):
    grids = {key: read_grid(path, *key) for key, path in paths.items()}
    ref = grids['vin', False]
    for g in grids.values():
        for field in ('shape', 'pitch', 'fine', 'bins', 'foil', 'vin', 'pix', 'y0', 'via',
                      'selected', 'ports', 'hot'):
            np.testing.assert_array_equal(getattr(g, field), getattr(ref, field), err_msg=field)
    boxes = grids['mos', False].boxes
    report = dict(current_A=8., ambient_C=25., step_mm=(ref.mm[0]*ref.bins).tolist(),
                  shape=ref.shape.tolist(), raster_mm=float(ref.pix), raster_y0_mm=float(ref.y0),
                  hot_mm=ref.hot.tolist(), ports_mm=ref.ports.tolist(), mos_mm=boxes.tolist(),
                  note='Counts and power arrays follow step_mm. Area changes use common finest XY cells.'
                       ' Rectangles use exact clipped areas. Cold losses exclude MOS power.')
    for case in ('vin', 'mos'):
        a, b = grids[case, False], grids[case, True]
        report[case] = dict(before=describe(a), after=describe(b), **compare(a, b, boxes))
    report['adding_mos'] = {key: changes(grids['vin', focus], grids['mos', focus])
                            for key, focus in [('before', False), ('after', True)]}
    return report


def steady_case(path, focus):
    """Hold the audited pulse mesh fixed under continuous VIN and MOS loading."""
    from electrical.coupling import _run_electrical_impl

    grid = read_grid(path, 'mos', focus)

    class Monitor:
        def dc_input(self, d):
            return d

        def before_mesh(self, d, circuit):
            self.d = d

        def prepared(self, ctx, circuit):
            mesh = ctx['net'].mesh
            for key in ('origin', 'size', 'faces', 'pitch'):
                np.testing.assert_array_equal(getattr(mesh, key), getattr(grid, key))
            state = ctx['info']['adaptive_mesh'].get('load_focus') or {}
            require(state.get('active', False) is focus, 'Unexpected mesh fallback')
            # Production selects load focus only for pulses. Change the time
            # mode in this private offline run AFTER verifying the exact mesh.
            self.d['runMode'] = 'steady'

        def trial(self, ctx, load, result, summary):
            require(summary['resolved'] and result['balance'] < 1e-6, 'Unresolved steady case')
            net = ctx['net']
            # Compare the actual piecewise-constant control-volume averages
            # on a common support. Do not smooth through the display grid.
            self.field = load.powered_state.reshape(net.nl, -1)[:4, grid.owner]
            self.row = dict(peak_C=summary['peak_C'], thermal_hotspot=summary['thermal_hotspot'],
                            copper_W=load.last_power,
                            drop_mV=load.last_drop, capacity_J_K=net.C.sum(),
                            probes_K=result['steady'][0], residual_W=result['residual_W'],
                            balance_W=result['balance'], picard=result['nonlinear_log']['iterations'])

    monitor = Monitor()
    d = project_input('mos', focus)
    require(d['cu'] == [35]*4 and d['ambient'] == 25., 'Unexpected layer weights or ambient')
    d['fields'] = False
    d['nonlinear'].update(tolT=1e-6, tolP=1e-8, maxIter=100, relax=.8)
    _run_electrical_impl(d, _verification=monitor)
    return monitor.row, monitor.field


def check_field(g, row, field):
    """Reproduce the native peak and six probe outputs from unsmoothed leaf values."""
    require(field.shape == (4, *g.shape) and np.isfinite(field).all(), 'Invalid steady field')
    x, y = g.origin.T
    leaves = field[:, y, x]
    require(np.array_equal(field, leaves[:, g.owner]), 'Steady field does not match mesh')
    np.testing.assert_allclose(g.probe @ leaves[0], row['probes_K'], rtol=0, atol=1e-10)
    k, i = np.unravel_index(leaves.argmax(), leaves.shape)
    np.testing.assert_allclose(leaves[k, i]+25., row['peak_C'], rtol=0, atol=1e-10)
    center = (g.origin[i]+.5*g.size[i])*g.mm
    if 'thermal_hotspot' in row:
        hot = row['thermal_hotspot']
        require(hot['layer'] == k+1, 'Wrong hotspot layer')
        np.testing.assert_allclose(center, [hot['x_mm'], hot['y_mm']], rtol=0, atol=1e-10)
    return dict(layer=int(k)+1, x_mm=float(center[0]), y_mm=float(center[1]))


def field_metrics(a, b, ref, test, *, restrict=False):
    """All four 35 µm foil layers have the same volume per finest XY cell."""
    if restrict:
        # Each finest cell has equal area, so its count is the exact overlap
        # weight. Never take a plain mean over unequal reference leaves.
        means = np.array([np.bincount(test.owner.ravel(), weights=layer.ravel())/test.size**2
                          for layer in a])
        a = means[:, test.owner]
    mag = np.abs(b-a)
    k, j, i = np.unravel_index(mag.argmax(), mag.shape)
    leaf = test.owner[j, i]
    center = test.origin[leaf]+.5*test.size[leaf] if restrict else np.array([i, j])+.5
    x, y = center*test.mm
    worst = dict(layer=int(k)+1, x_mm=float(x), y_mm=float(y), before_C=float(a[k, j, i]+25.),
                 after_C=float(b[k, j, i]+25.), signed_K=float(b[k, j, i]-a[k, j, i]),
                 after_step_mm=float(test.size[leaf]*test.mm[0]))
    if not restrict:
        worst['before_step_mm'] = float(ref.width[j, i]*ref.mm[0])
    return dict(max_K=float(mag[k, j, i]), p95_K=float(np.percentile(mag, 95)), worst_at=worst,
                samples_above_1K=int(np.count_nonzero(mag > 1.)))


def steady_metrics(ref, test, before, after, a, b):
    """Compare two computed meshes. This does not estimate error against exact physics."""
    for key in ('shape', 'pitch', 'hot', 'boxes'):
        np.testing.assert_array_equal(getattr(ref, key), getattr(test, key), err_msg=key)
    require((test.width >= ref.width).all(), 'Focused mesh is not a coarsening of the reference')
    p = check_field(ref, before, a)
    q = check_field(test, after, b)
    shift = np.hypot(q['x_mm']-p['x_mm'], q['y_mm']-p['y_mm'])
    x, y = np.floor(ref.hot/ref.mm).astype(int).T
    seeds = np.abs(b[:, y, x]-a[:, y, x]).max(axis=0)
    raw = field_metrics(a, b, ref, test)
    common = field_metrics(a, b, ref, test, restrict=True)
    probes = np.abs(np.subtract(after['probes_K'], before['probes_K']))
    relative = float(abs(after['capacity_J_K']/before['capacity_J_K']-1))
    report = dict(case='8 A VIN + six 1 W MOS, continuous load on audited pulse meshes',
                  before=before, after=after, shape=list(a.shape), capacity_relative=relative,
                  **raw, common_volume=common,
                  weighting='Raw values repeat each native leaf mean on the common finest XY lattice. '
                            'Common volume restricts the reference by overlap area to each focused leaf. '
                            'Both P95 values and exceedance counts use equal-volume finest samples '
                            'across four 35 µm layers. Worst coordinates are finest sample centers '
                            'for raw values and focused leaf centers for common volumes. '
                            'Signed differences are focused minus reference.',
                  hotspots=dict(before=p, after=q, shift_mm=float(shift), layer_changed=p['layer'] != q['layer']),
                  seed_max_K=float(seeds.max()), seed_max_over_layers_K=seeds.tolist(),
                  peak_K=float(abs(after['peak_C']-before['peak_C'])),
                  probes_K=probes.tolist(), probe_max_K=float(probes.max()),
                  gates=dict(max_K=1., peak_K=1., probe_max_K=1., seed_max_K=1., capacity_relative=1e-10))
    # The area-restricted diagnostic never replaces the full unaveraged gate.
    report['failures'] = [k for k, limit in report['gates'].items() if not report[k] <= limit]
    report['passed'] = not report['failures']
    return report


def steady_comparison(paths):
    before, a = steady_case(paths['mos', False], False)
    gc.collect()
    after, b = steady_case(paths['mos', True], True)
    gc.collect()
    ref = read_grid(paths['mos', False], 'mos', False)
    test = read_grid(paths['mos', True], 'mos', True)
    return steady_metrics(ref, test, before, after, a, b)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--export-prefix', default='pcb-focus')
    parser.add_argument('--analyze-only', action='store_true')
    parser.add_argument('--steady-report', type=Path, help='Also solve the two loaded meshes at steady state')
    args = parser.parse_args()
    if args.steady_report and args.steady_report.exists():
        parser.error('Use a new steady report path')
    paths = {(case, focus): Path(f'{args.export_prefix}-{case}-{int(focus)}.npz')
             for case in ('vin', 'mos') for focus in (False, True)}
    summary = Path(f'{args.export_prefix}-summary.json')
    if not args.analyze_only:
        for path in [summary, *paths.values()]:
            require(not path.exists(), f'Refusing to overwrite {path}')
        for (case, focus), path in paths.items():
            capture(case, focus, path)
            gc.collect()
    report = audit(paths)
    result = json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False)
    if args.analyze_only and summary.exists():
        require(json.loads(summary.read_text(encoding='utf-8')) == report,
                f'Archive does not match {summary}')
    else:
        with summary.open('x', encoding='utf-8') as output:
            output.write(result+'\n')
    for case in ('vin', 'mos'):
        row = report[case]
        print(case, row['before']['board_nodes'], '->', row['after']['board_nodes'],
              'protected cells coarsened:', row['regions']['all_protected']['coarser_cells'])
    print(summary)
    if args.steady_report:
        steady = steady_comparison(paths)
        body = json.dumps(steady, indent=2, allow_nan=False)
        with args.steady_report.open('x', encoding='utf-8') as out:
            out.write(body+'\n')
        print(body)
        if not steady['passed']:
            failures = ', '.join(f'{k}={steady[k]!r} > {steady["gates"][k]}' for k in steady['failures'])
            raise SystemExit(f'Steady comparison FAILED ({failures}). Report saved to {args.steady_report}')


if __name__ == '__main__':
    main()
