"""BLDC local checks for the nested block reference. No whole-board claims."""
from types import SimpleNamespace as NS
import numpy as np
from scipy.ndimage import binary_dilation, map_coordinates

from pcbthermal import copper
from verify_v24_accuracy import payload, require
from verify_v24_patch import pixel_metrics, run_grid
from verify_v24_windows import FIXTURE, verify_inputs, window_problem


def window(name, labels=None, *, reference_mm=None):
    """Return one 6 mm window using the same frozen boundary as verify_v24_windows.

    A 200x200 full-board label grid may be supplied, as may a 12x12 crop.
    Otherwise construct the source-only bands on the 0.5 mm physical grid.
    No direct current or outside-board load is added to the 1 W source.
    """
    with np.load(FIXTURE, allow_pickle=False) as data:
        verify_inputs(data)
        box = data[name+'_box']
        x0, y0, x, y, w, h = box.tolist()
        p = window_problem(data, payload('full', 'fine', 150.), name)
        rim = data[name+'_rim']
    src = copper.CopperSource.of(p)
    require(p.board.layers == 4 and all(src.raster(k).shape == (240, 240) for k in range(4))
            and len(p.heaters) == 1 and p.board.h_side == 0., 'Invalid local fixture')
    if labels is None:
        pos = .5*np.arange(12)
        device = ((pos+.5 > x-w/2) & (pos < x+w/2))[None, :] & (
                  (pos+.5 > y-h/2) & (pos < y+h/2))[:, None]
        rings = [binary_dilation(device, np.ones((3, 3), bool), iterations=i) for i in (1, 2, 3)]
        labels = np.select(rings, [5, 3, 2], default=1).astype(np.int32)
    if labels.shape == (200, 200):
        col, row = int(2*x0), int(2*y0)
        labels = labels[row:row+12, col:col+12]
    require(labels.shape == (12, 12) and np.isin(labels, (1, 2, 3, 5, 10)).all(), 'Invalid block map')
    case = NS(name=name, problem=p, src=src, rim=rim, origin_mm=(x0, y0), labels=labels.copy(),
              sources=[[name, 1, x, y, w, h, 1.]], reference=None)
    if reference_mm is not None:
        reference(case, reference_mm)
    return case


def reference(case, step=.025):
    """Compute a fresh independent regular solution at the requested pitch."""
    require(step in (.025, .05, .125, .25), 'Use a pitch dividing the 250 um reporting grid')
    row, cells, field = run_grid(case.problem, case.rim, step)
    row.pop('target_C')
    case.reference = NS(step=step, summary=row, grid=cells, field=field)
    return case.reference


def boundary(case, mesh):
    """Copper edge cell IDs and fixed four-layer rises. Dielectric nodes are free."""
    require(mesh.owner.shape == (240, 240), 'Window must cover 240 x 240 raw pixels')
    ids = np.flatnonzero(mesh.exposed.any(axis=1))
    x, y = mesh.centers[ids].T*.025
    theta = np.stack([map_coordinates(layer, [y*4+.5, x*4+.5], order=1) for layer in case.rim])
    require(theta.shape == (4, len(ids)) and theta.min() > 0., 'Invalid boundary interpolation')
    return ids, theta


def field(mesh, rise):
    """Piecewise constant reconstruction on the native thermal raster, Y up."""
    u = np.asarray(rise).reshape(-1, mesh.n)[:4, :]
    require(u.shape == (4, mesh.n) and np.isfinite(u).all(), 'Invalid copper temperatures')
    return u[:, mesh.owner]


def compare(actual, target):
    """Area means over common 0.25 mm and 0.5 mm cells, also retaining native peaks."""
    out = dict(peak_C=float(actual.max()+25.), peak_delta_K=abs(float(actual.max()-target.max())))
    for n, label in ((12, '500um'), (24, '250um')):
        def restrict(a):
            ratio = a.shape[-1]//n
            return a.reshape(4, n, ratio, n, ratio).mean((2, 4))
        err = abs(restrict(actual)-restrict(target))
        out['max_'+label+'_K'] = float(err.max())
        out['p95_'+label+'_K'] = float(np.percentile(err, 95))
        crop = n//6
        out['max_core_'+label+'_K'] = float(err[:, crop:-crop, crop:-crop].max())
    return out


def metrics(case, mesh, rise):
    """Report native pixels only when compared with a native 25 um reference."""
    require(case.reference is not None, 'Call reference(case, step) before metrics')
    actual = field(mesh, rise)
    target = case.reference.field
    out = compare(actual, target)
    out['reference_mm'] = case.reference.step
    if case.reference.step == .025:
        out.update(pixel_metrics(actual, target, case.origin_mm))
        out['max_inner_4mm_K'] = float(abs(actual-target)[:, 40:-40, 40:-40].max())
        weights = np.bincount(mesh.owner.ravel())
        means = [np.bincount(mesh.owner.ravel(), weights=v.ravel())/weights for v in actual-target]
        out['max_native_cell_K'] = float(np.abs(means).max())
    return out


def solve_pinned(net, q, pins, u, report):
    """Solve the unconstrained rows in-place. Include edge reactions in the energy audit."""
    from pcbthermal import fvm
    pin, u = pins.ravel(), u.ravel()
    free = np.flatnonzero(~pin)
    matrix = net.K[free][:, free].tocsr()
    if len(free) >= 100000:
        from verify_v24_accuracy import SteadyReference
        linear = report['linear'] = {}
        reference = SteadyReference(linear)
        factor = reference.factor

        def backsolve(rhs):
            scale = np.linalg.norm(rhs)
            if scale == 0:
                return np.zeros_like(rhs)
            return scale*reference.solve(matrix, rhs[:, None]/scale, np.zeros((len(rhs), 1)))[:, 0]
    else:
        factor = fvm.lu_factor(matrix)
        backsolve = factor.solve
    try:
        u[free] = backsolve((q-net.K @ u)[free])
        history = []
        for _ in range(101):
            correction = net.correction(u)
            require(abs(correction.sum()) < 1.e-12, 'Nonconservative correction')
            imbalance = q+correction-net.K @ u
            residual = imbalance[free]
            history.append(float(np.max(abs(residual))))
            if history[-1] < 1.e-12:
                break
            require(len(history) < 101, 'Deferred refinement failed')
            u[free] += .8*backsolve(residual)
    finally:
        if hasattr(factor, 'close'):
            factor.close()
    export, ambient = float(imbalance[pin].sum()), float(net.ground @ u)
    balance = abs(float(q.sum())-export-ambient)
    require(balance <= 1.e-8, 'Window heat balance failed')
    report.update(n_pins=int(pin.sum()), corrections=len(history)-1, residual_W=history[-1],
                  history_W=history, balance_W=balance, ambient_W=ambient, rim_export_W=export)


def solve(case, kind):
    """Hold the same physical boundary interpolation on both block grids."""
    from time import perf_counter
    from verify_v24_blocks import rectangle_grid, assemble, ports

    start = perf_counter()
    report = dict(kind=kind)
    mesh = rectangle_grid(case.labels, kind)
    net = assemble(case.problem, mesh, case.src, report)
    q = ports(mesh, net, case.sources).toarray().ravel()
    require(abs(q.sum()-1.) < 1e-12, 'Unbalanced source')
    ids, fixed = boundary(case, mesh)
    pins = np.zeros((net.nl, mesh.n), dtype=bool)
    pins[:4, ids] = True
    u = np.zeros_like(pins, dtype=float)
    u[:4, ids] = fixed
    solve_pinned(net, q, pins, u, report)
    values = field(mesh, u)
    report.update(seconds=perf_counter()-start, n_leaves=mesh.n, peak_C=float(values.max()+25))
    if case.reference is not None:
        report['vs_uniform'] = metrics(case, mesh, u)
    return NS(report=report, mesh=mesh, rise=u.ravel(), field=values)


def worst_site(case, mesh, layer, cell):
    """Trace a control-volume maximum back to the actual mask and heater."""
    pos = mesh.centers[cell]*.025+case.origin_mm
    x0, y0, x1, y1 = mesh.bounds[cell]
    raw = case.src.raster(layer)[::-1][y0:y1, x0:x1]
    _, _, x, y, w, h, _ = case.sources[0]
    dx = max(0., min(x1*.025, x+w/2)-max(x0*.025, x-w/2))
    dy = max(0., min(y1*.025, y+h/2)-max(y0*.025, y-h/2))
    return dict(layer=int(layer)+1, x_mm=float(pos[0]), y_mm=float(pos[1]),
                width_um=int(x1-x0)*25, height_um=int(y1-y0)*25,
                mask_rows_y_up=raw.tolist(), copper_fraction=float(raw.mean()/255),
                projected_heater_fraction=float(dx*dy/(raw.size*.025**2)))


def study(name, labels=None, *, reference_mm=None):
    case = window(name, labels, reference_mm=reference_mm)
    coarse, fine = (solve(case, kind) for kind in ('coarse', 'fine'))
    ns = np.bincount(coarse.mesh.owner.ravel())
    grouped = np.array([np.bincount(coarse.mesh.owner.ravel(), weights=v.ravel())/ns
                        for v in coarse.field-fine.field])
    i, j = np.unravel_index(abs(grouped).argmax(), grouped.shape)
    location = worst_site(case, coarse.mesh, i, j)
    x, y = fine.mesh.bounds[:, :2].T
    parent = coarse.mesh.owner[y, x]
    require(np.array_equal(parent[fine.mesh.owner], coarse.mesh.owner), 'Non-nested fine cell')
    require(np.all(np.bincount(parent) == 4), 'Invalid nested subdivision')
    delta = compare(coarse.field, fine.field)
    delta.update(max_cell_K=float(abs(grouped[i, j])), signed_at_worst_K=float(grouped[i, j]), worst_at=location,
                 p95_cell_K=float(np.percentile(abs(grouped), 95)),
                 capacity_relative=abs(coarse.report['capacity_J_K']/fine.report['capacity_J_K']-1.))
    ids = case.labels[(coarse.mesh.centers[:, 1]//20).astype(int),
                      (coarse.mesh.centers[:, 0]//20).astype(int)]
    delta['max_by_density_K'] = {str(code): float(np.abs(grouped[:, ids == code]).max())
                                 for code in np.unique(ids)}
    require(delta['capacity_relative'] < 1e-10, 'Changing thermal mass')
    return dict(formal_pass=False, name=name, coarse=coarse.report, fine=fine.report, sensitivity=delta)


def staged_labels(root, *, density=False):
    from verify_v24_blocks import pilot
    return pilot(root, density=density)[0]


def main():
    import argparse
    import json
    from pathlib import Path
    from pcbthermal import memory
    from verify_v24_blocks import pilot
    from verify_v24_windows import DIGEST, NAMES
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stages', type=Path, required=True, help='Audited uniform 10 A checkpoints')
    parser.add_argument('--reference-mm', type=float, choices=(.025, .05, .125, .25),
                        help='Also solve an independent regular thermal window')
    parser.add_argument('--density', action='store_true')
    parser.add_argument('--windows', choices=NAMES, nargs='+', default=['Q3', 'Q5'])
    parser.add_argument('--report', type=Path, required=True)
    args = parser.parse_args()
    if args.report.exists():
        parser.error('Choose a fresh report path')
    labels, _, info = pilot(args.stages, density=args.density)
    out = dict(status='diagnostic_only', formal_pass=False, fixture_sha256=DIGEST,
               pilot=info, windows={})
    for name in args.windows:
        print(name, 'checking coarse/fine pair', flush=True)
        record = study(name, labels, reference_mm=args.reference_mm)
        out['windows'][name] = record
        print(name, record['sensitivity'], flush=True)
    out.update(peak_rss_bytes=memory.peak_rss_bytes())
    with args.report.open('x', encoding='utf8') as stream:
        json.dump(out, stream, indent=2, allow_nan=False)


if __name__ == '__main__':
    main()
