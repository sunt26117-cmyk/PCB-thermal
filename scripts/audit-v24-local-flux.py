"""L1 Q5 lateral flux audit, Windows uniform pair 52598887450 only.

Use the same --source, --input and new --out path as audit-v24-uniform-cell.py.
--source SNAPSHOT --self-test checks synthetic contacts and the flux identity.
"""
import argparse
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np

spec = importlib.util.spec_from_file_location('cell', Path(__file__).with_name('audit-v24-uniform-cell.py'))
cell = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cell)
DIRECTIONS = ('west', 'east', 'south', 'north')


def tile(conditions):
    """A 300 um square of the original 25 um mask. Exclude local barrel contacts."""
    from pcbthermal import viawell
    check = cell.require
    check(not (conditions['nonlinear'].get('copperK') or {}).get('enabled')
          and conditions['kcu'] == 398. and conditions['rasterMM'] == .025
          and conditions['environment']['mode'] == 'bare', 'Expected fixed thermal conductivity and films')
    with np.load(cell.windows.FIXTURE, allow_pickle=False) as data:
        cell.windows.verify_inputs(data)
        problem = cell.windows.window_problem(data, dict(conditions, cell=.25), 'Q5')
        origin = data['Q5_box'][:2]
        xy = (np.array([cell.X, cell.Y])-1000*origin)/25
        x, y = xy.astype(int)
        check(np.array_equal(xy, [x, y]) and min(x, y) >= 4, 'Unaligned mask')
        raw = data['Q5_raw'][:, ::-1][:, y-4:y+8, x-4:x+8].copy()
    check(raw.shape == (4, 12, 12) and raw.dtype == np.uint8, 'Incomplete copper tile')
    cover = np.ones((240, 240))
    step = cell.uniform.blocks.UM
    for v in problem.vias:
        check(min(v.x, v.y, .006-v.x, .006-v.y) > viawell.EDGE_REACH_CELLS*step,
              'Window edge could alter via footprint')
        footprint, _, _ = viawell.footprint(v.x, v.y, v.diameter/2, step, 0., cover, step, 0.)
        check(footprint and not any(y-4 <= r < y+8 and x-4 <= c < x+8 for r, c in footprint),
              'A via footprint touches the diagnostic tile')
    return problem, raw


def perimeter(m):
    """Four outward sets, in increasing tangential coordinate, for m by m cells."""
    ids = np.arange((3*m)**2, dtype=np.int32).reshape(3*m, 3*m)[m:2*m, m:2*m]
    inside = np.stack((ids[:, 0], ids[:, -1], ids[0], ids[-1]))
    outside = inside+np.array([-1, 1, -3*m, 3*m], np.int32)[:, None]
    return inside, outside


def links(problem, raw, step):
    """Rebuild the aligned square windows using each grid's own face kernel."""
    import verify_v24_uniform_grid as grid
    from verify_v24_block_faces import conductance
    m = 4//step
    side = 3*m
    mesh = grid._mesh(side, side, step)
    mesh.delta = np.full((mesh.n, 2), step, dtype=np.int32)
    fill = raw.reshape(4, side, step, side, step).sum((2, 4)).reshape(4, -1)/(255*step**2)
    stack = cell.uniform.blocks.laminate_stack(problem, mesh, fill)
    bare = stack.sheet[0]-stack.added[0]*fill[0]
    base, added = float(bare.mean()), float(stack.added[0])
    cell.require(len(stack.sheet) == 7 and np.ptp(bare) < 1.e-15 and base > 0 and added > 0,
                 'Unexpected retained laminate or copper sheet')
    i, j = perimeter(m)
    axis = np.broadcast_to(np.array([0, 0, 1, 1])[:, None], i.shape)
    faces = np.column_stack((i.ravel(), j.ravel(), axis.ravel()))
    g = conductance(raw[0, ::-1], mesh.bounds*2, faces, np.full(mesh.n, base), added).reshape(i.shape)
    # The original whole-board bare mean is not archived. Each full-grid
    # kernel checks range < 1e-15. Allow also for FP64 summing and averaging.
    cells = (4000//step)**2
    db = 1.e-15+4*cells*np.finfo(float).eps*base
    full = base+added+db
    # For terminal transfer under diagonal shift s, dG/ds = -v.T u.
    # Opposite unit drives satisfy 0 <= u,v and u+v <= 1, hence |dG/ds| <= N/4.
    # At zero shift Rayleigh monotonicity bounds the effect of the bare mean.
    shift = step**2/4*1.e-12*full
    rounding = db/(base-db)*full
    if step == 2:
        # Compact producer uses x-fast storage even when scanning a transposed image.
        table = np.full((2, mesh.n), np.nan)
        def record(k, axis, ids, values):
            table[axis, ids] = values
        grid._lateral(mesh, step, raw[:1], SimpleNamespace(lateral=record), [base], [added], {})
        compact = table[axis, np.minimum(i, j)]
        cell.require(np.all(abs(compact-g) <= shift+rounding), 'Compact face orientation mismatch')
        g = compact
    cell.require(np.all(g > shift+rounding), 'Invalid boundary conductance')
    center = np.arange(mesh.n).reshape(side, side)[m:2*m, m:2*m]
    return dict(g=g, film=stack.ground[0, center], nominal_bare_W_K=base, copper_increment_W_K=added,
                batch_bound_W_K=shift, bare_mean_bound_W_K=rounding)


def balance(a, b, coarse, fine):
    """Outward heat positive. Temperatures are rises in K. All powers are integrated."""
    g, h = coarse['g'][:, 0], fine['g']
    tc, mean = a[1, 1], b[2:4, 2:4].mean()
    nc = a.ravel()[perimeter(1)[1][:, 0]]
    nf = b.reshape(3, 2, 3, 2).mean((1, 3)).ravel()[perimeter(1)[1][:, 0]]
    i, j = perimeter(2)
    dt = b.ravel()[i]-b.ravel()[j]
    jump = mean-nf
    coarse_W = g*(tc-nc)
    fine_W = (h*dt).sum(axis=1)
    # Project the same center-to-center gradient to half the distance.
    # The two parts of the face mismatch depend on this choice of gradient.
    parts = dict(neighbor=g*(nc-nf), face=fine_W-g*jump, net_outflow=coarse_W-fine_W,
                 face_conductance=(h.sum(axis=1)/2-g)*jump,
                 face_profile=(h*(dt-jump[:, None]/2)).sum(axis=1))
    D = g.sum()
    contrib = {key: float(term.sum()/D) for key, term in parts.items()}
    closure = sum(contrib[k] for k in ('neighbor', 'face', 'net_outflow'))-(tc-mean)
    cell.require(abs(closure) < 1.e-11 and np.max(abs(
        parts['face_conductance']+parts['face_profile']-parts['face'])) < 1.e-12, 'Flux decomposition failed')
    dc, df = (link['batch_bound_W_K']+link['bare_mean_bound_W_K'] for link in (coarse, fine))
    ef = df*abs(dt).sum()
    errors = dict(neighbor=dc*abs(nc-nf).sum(), face=ef+dc*abs(jump).sum(),
                  net_outflow=ef+dc*abs(tc-nc).sum(), face_conductance=(dc+df)*abs(jump).sum(),
                  face_profile=df*abs(dt-jump[:, None]/2).sum())
    bounds = {k: float((e+4*dc*abs(contrib[k]))/(D-4*dc)) for k, e in errors.items()}
    return dict(signed_K=float(tc-mean), closure_K=float(closure), contributions_K=contrib,
                reconstruction_bounds_K=bounds, coarse_out_W=coarse_W.tolist(), fine_out_W=fine_W.tolist(),
                fine_segment_out_W=(h*dt).tolist(), coarse_neighbor_rise_K=nc.tolist(),
                fine_neighbor_mean_rise_K=nf.tolist(), fine_segment_jump_K=dt.tolist(),
                directional_W={k: v.tolist() for k, v in parts.items()},
                coarse_air_W=float(tc*coarse['film'][0, 0]), fine_air_W=float((b[2:4, 2:4]*fine['film']).sum()))


def audit(root):
    a, left, mos_a, ja = cell.lane(root, 100)
    b, right, mos_b, jb = cell.lane(root, 50)
    check = cell.require
    check(all(a[k] == b[k] for k in ('conditions', 'thermal_sha256', 'dc_sha256', 'via_geometry_sha256',
                                     'via_rim_sha256', 'request_sha256')), 'Different physical inputs')
    conditions = a['conditions']
    artwork = cell.artwork(conditions['sources'])
    p, raw = tile(conditions)
    check(raw[0, 4:8, 4:8].tolist() == artwork['raw_25um_uint8'], 'Translated or reversed Q5 tile')
    coarse, fine = (links(p, raw, step) for step in (4, 2))
    x, y = cell.X//100, cell.Y//100
    trials = []
    for n, (amps, expected) in enumerate(cell.MAXIMA.items()):
        worst = cell.worst(left[n], right[n], conditions['ambient'])
        check(worst['worst_at'] == cell.compare._location(0, y, x, 100) and worst['signed_K'] == -expected,
              'Changed layer, location or reference value')
        l = left[n, 0, y-1:y+2, x-1:x+2]
        r = right[n, 0, 2*y-2:2*y+4, 2*x-2:2*x+4]
        result = balance(l, r, coarse, fine)
        check(abs(result['signed_K']-worst['signed_K']) < 1.e-12 and not ja[n].any() and not jb[n].any()
              and mos_a.sum() == mos_b.sum(), 'Different target footprint or local injection')
        for name, row in (('coarse', a), ('fine', b)):
            result[name+'_other_out_W'] = float(mos_a.sum()-sum(result[name+'_out_W'])-result[name+'_air_W'])
            check(row['trials'][n]['max_unbalanced_flux_W'] == 0., 'Unexpected hanging-face correction')
        result.update(current_A=amps, residual_bound_W=a['trials'][n]['residual_W']+4*b['trials'][n]['residual_W'])
        trials.append(result)
    def summary(link):
        return dict(G_W_K=link['g'].tolist(), **{k: v for k, v in link.items() if k not in ('film', 'g')})
    return dict(status='diagnostic_only', formal_pass=False, ampacity_verified=False, reference_stable=None,
                commit=cell.PIN, solver_sha256=cell.SOLVER, run=52598887450, manifest_sha256=cell.MANIFESTS,
                target=worst['worst_at'], window_sha256=artwork['window_sha256'], tile_sha256=cell.uniform.v24.fingerprint(raw),
                directions=DIRECTIONS, segment_order='increasing y for west/east, increasing x for south/north',
                mos_W=float(mos_a.sum()), joule_W=0., window_vias=len(p.vias), tile_via_footprints=0,
                coarse=summary(coarse), fine=summary(fine), trials=trials,
                identity='L1 coarse minus area mean fine = neighbor + face + net_outflow. Each term divides '
                         'outward watts by sum of four coarse lateral G. Face = face_conductance + face_profile '
                         'using the same linear gradient at half pitch. This identity does not assign causality.',
                scope='Other outward watts are inferred from local balance, including vertical flux and residual. '
                      'Only archived Q5 window vias were checked. Bounds cover batch shift and bare mean variation '
                      'on the saved fields, excluding sparse-solve roundoff. No bitwise replay is claimed.')


def self_test():
    from verify_submodel import _base_payload
    import engine
    p, _ = engine.board(_base_payload(6., 6., cu=[35]*4, thick=1.6))
    raw = np.zeros((4, 12, 12), dtype=np.uint8)
    raw[0, 4:8, 2:5] = 255
    raw[0, 7:10, 6] = 96
    c, f = (links(p, raw, step) for step in (4, 2))
    cell.require(c['g'][0] > c['g'][1] and f['g'][3, 1] > f['g'][3, 0], 'Mirrored mask')
    a, b = np.arange(9.).reshape(3, 3), np.arange(36.).reshape(6, 6)
    row = balance(a, b, c, f)
    np.testing.assert_array_equal(row['fine_segment_jump_K'], [[1, 1], [-1, -1], [6, 6], [-6, -6]])
    np.testing.assert_equal(row['contributions_K']['face_profile'], 0.)
    json.dumps(row, allow_nan=False)
    print('PASS mixed edge orientation, matched gradient, power and temperature identities')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source', type=Path, required=True)
    p.add_argument('--input', type=Path)
    p.add_argument('--out', type=Path)
    p.add_argument('--self-test', action='store_true')
    args = p.parse_args()
    cell.pin(args.source.resolve())
    if args.self_test and not (args.input or args.out):
        return self_test()
    if args.self_test or not args.input or not args.out or args.out.exists():
        p.error('Specify --source and either --self-test or --input with a new --out path')
    report = audit(args.input)
    with args.out.open('x', encoding='utf8') as f:
        json.dump(report, f, indent=2, allow_nan=False)
        f.write('\n')
    for row in report['trials']:
        print(row['current_A'], 'A', row['contributions_K'])


if __name__ == '__main__':
    main()
