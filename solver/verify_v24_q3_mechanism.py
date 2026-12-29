"""Isolate the missing temperature gradient in one Q3 control volume.

Only the 6 mm pinned window is solved. The largest matrix has 4,032 rows.
The equal-temperature experiments change the trial space on four top-layer
cells, leaving the fine-grid operator, load and boundary samples intact.
"""
import argparse
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import scipy
from scipy import sparse

from pcbthermal import copper, fvm, laminate
from verify_v24_accuracy import BOARD_SHA, GATES, require, solver_digest
from verify_v24_block_faces import _partial_flux
from verify_v24_patch import TRACE_HASH, X0, Y0, problem, run_grid

# Bottom-origin indices in the 12 x 12 coarse window.
Y, X = 7, 8
TARGET = (0, slice(2*Y, 2*Y+2), slice(2*X, 2*X+2))


def uniform_pair(p, rim):
    coarse, _, _ = run_grid(p, rim, .5)
    fine, _, field = run_grid(p, rim, .25)
    require((coarse['rows'], fine['rows']) == (1008, 4032)
            and abs(coarse['capacity_J_K']/fine['capacity_J_K']-1.) <= GATES['capacity_relative'],
            'Unexpected Q3 layers or heat capacity')
    for row in (coarse, fine):
        require(row['residual_W'] < 1.e-11 and row['source_error_W'] <= GATES['projection_W'],
                'Unresolved Q3 window')
    require(abs(field[TARGET].mean()+p.board.ambient-fine['target_C']) < 1.e-10,
            'Wrong Q3 control volume')
    return dict(coarse_C=coarse['target_C'], fine_mean_C=fine['target_C'],
                fine_minus_coarse_K=fine['target_C']-coarse['target_C'],
                max_residual_W=max(coarse['residual_W'], fine['residual_W'])), field


def target_geometry(coarse, net, field):
    """Read coverage from original bytes, separately from the FVM fill array."""
    mask = net.copper.raster(0)[::-1]
    raw = mask[20*Y:20*(Y+1), 20*X:20*(X+1)]
    sums = raw.reshape(2, 10, 2, 10).sum(axis=(1, 3))
    np.testing.assert_array_equal(sums, [[640, 304], [24230, 24230]])
    fill = sums/(100.*255.)
    np.testing.assert_allclose(net.fill[TARGET], fill, atol=3.e-8, rtol=0.)
    np.testing.assert_allclose(coarse.fill[0, Y, X], fill.mean(), atol=3.e-8, rtol=0.)
    watts = net.Q[TARGET]
    np.testing.assert_allclose(watts, .25**2/(4.5*4.), atol=1.e-14, rtol=0.)
    coarse_watts = float(coarse.Q[0, Y, X])
    require(abs(coarse_watts-watts.sum()) <= GATES['projection_W'], 'Changed target heat input')
    # The first row of gy crosses the target's midline. The next leaves
    # its upper two children towards the copper band at larger Y.
    gy = net._lateral_links()[1][TARGET]
    rise = field[0, 2*Y:2*Y+3, 2*X:2*X+2]
    flow = -gy*np.diff(rise, axis=0)
    require((gy > 0.).all() and (gy[1] > 100*gy[0]).all() and (flow[0] > 0.).all(),
            'Expected a high-resistance midline with upward heat flow')
    return dict(center_mm=[X0+(X+.5)*.5, Y0+(Y+.5)*.5],
                mean_fill=float(raw.mean()/255.), fill=fill.tolist(),
                coarse_source_W=coarse_watts, source_W=watts.tolist(),
                temperature_C=(field[TARGET]+net.problem.board.ambient).tolist(),
                y_conductance_W_K=gy.tolist(), y_heat_flow_W=flow.tolist())


def constrained_trials(net, field):
    """Tie only the requested children and re-solve all free window nodes."""
    fixed = np.zeros_like(net.C, dtype=bool)
    fixed[:4, [0, -1], :] = True
    fixed[:4, :, [0, -1]] = True
    lift = np.zeros_like(net.C)
    lift[:4][fixed[:4]] = field[fixed[:4]]
    fixed, lift = fixed.ravel(), lift.ravel()
    free = np.flatnonzero(~fixed & ~net.drop.ravel())
    ids = np.arange(net.C.size).reshape(net.C.shape)[TARGET]
    q = net.Q.ravel()
    rhs = q-net.K @ lift
    results = {}
    for key, rows, cols in (('independent', 2, 2), ('tie_x', 2, 1),
                            ('tie_y', 1, 2), ('tie_xy', 1, 1)):
        owner = np.arange(q.size)
        owner[ids] = ids[:rows, :cols]
        unique, col = np.unique(owner[free], return_inverse=True)
        require(len(unique) == len(free)-4+rows*cols, 'Incorrect constraint count')
        P = sparse.csr_matrix((np.ones(len(free)), (free, col)), shape=(len(q), len(unique)))
        reduced = (P.T @ net.K @ P).tocsc()
        u = lift+P @ sparse.linalg.spsolve(reduced, P.T @ rhs)
        reaction = q-net.K @ u
        residual = float(abs(P.T @ reaction).max())
        export = float(reaction[fixed].sum())
        balance = abs(float(q.sum()-net.g_amb.ravel() @ u)-export)
        require(residual < 1.e-11 and balance < 1.e-10
                and abs(reaction[ids].sum()) < 1.e-11 and np.array_equal(u[fixed], lift[fixed]),
                'Q3 constraint, fixed boundary or heat balance failed')
        if key == 'independent':
            np.testing.assert_allclose(u.reshape(net.C.shape)[:4], field, rtol=0., atol=1.e-8)
        temp = u[ids]+net.problem.board.ambient
        results[key] = dict(free_dofs=len(unique), temperature_C=temp.tolist(), mean_C=float(temp.mean()),
                            projected_residual_W=residual, cut_export_W=export, balance_W=balance)
    return results


def fp64_faces(src, layer, a_full, b_bare, reduction, cover, ny, nx, width, height, **kwargs):
    """Keep the local conduction problems and replace only sheet arithmetic."""
    n = src.pixels_per_cell(width/nx, height/ny)
    raw = src.raster(layer)[::-1]
    require(src.mapping == 'faces' and ny == nx and n in (10, 20) and raw.shape == (ny*n, nx*n)
            and np.all(cover == 1.) and not kwargs.get('rings') and kwargs.get('outline') is None,
            'Expected the aligned full-coverage Q3 lattice')
    sheet = raw/255.*(a_full-b_bare)+b_bare
    sheet.reshape(ny, n, nx, n)[:] -= reduction[:, None, :, None]
    return copper.face_conductances(sheet, n)


def unregularized(windows):
    """The two isothermal ends anchor every pixel in these positive sheets."""
    require(np.all(windows > 0.), 'A floating pixel needs separate treatment')
    _, ny, nx = windows.shape
    flux = windows[:, 0, 0]*(ny/nx)
    mixed = np.ptp(windows, axis=(1, 2)) > 0.
    if mixed.any():
        flux[mixed] = _partial_flux(windows[mixed], np.ones(nx), np.ones(ny))
    return flux


def full_ladder(board, fill, dx, active, **kwargs):
    return [laminate.GapPlan(k, d, laminate.n_for_gap(d, *laminate.parameters()), active)
            for k, d in enumerate(board.gap_thicknesses())]


def study():
    p, rim = problem()
    require(not p.vias and not p.board.h_side and len(p.heaters) == 1, 'Unexpected Q3 window')
    base, field = uniform_pair(p, rim)
    net = fvm.Network(p, 24, 24)
    target = target_geometry(fvm.Network(p, 12, 12), net, field)
    trials = constrained_trials(net, field)
    # Each sensitivity retains the previous change. Patches are scoped to this
    # isolated offline diagnostic. No coefficient enters the production path.
    with patch.object(copper.CopperSource, 'lateral', fp64_faces):
        precision, _ = uniform_pair(p, rim)
        with patch.object(copper, '_window_flux', unregularized):
            exact, _ = uniform_pair(p, rim)
            with patch.object(laminate, 'plan_gaps', full_ladder):
                full, _ = uniform_pair(p, rim)

    # Fixture regressions for a known discrepancy, never an acceptance test.
    np.testing.assert_allclose([base['coarse_C'], base['fine_mean_C']], [75.696362, 84.565221],
                               atol=1.e-4, rtol=0.)
    require(abs(trials['tie_x']['mean_C']-base['fine_mean_C']) < .1
            and all(abs(trials[k]['mean_C']-base['coarse_C']) < .25 for k in ('tie_y', 'tie_xy')),
            'Q3 no longer exhibits the directional effect')
    for case, limit in ((precision, 1.e-5), (exact, 1.e-5), (full, .01)):
        require(abs(case['fine_minus_coarse_K']-base['fine_minus_coarse_K']) < limit,
                'Unexpected Q3 sensitivity')
    return dict(status='diagnostic_only', formal_pass=False, ampacity_verified=False,
                solver_sha256=solver_digest(), numpy=np.__version__, scipy=scipy.__version__,
                board_sha256=BOARD_SHA, fixture_arrays_sha256=TRACE_HASH,
                window_mm=[X0, Y0, X0+6, Y0+6], thermal_pixel_um=25, pinned_copper_rim=True,
                joule_W=0., source_W=1., target=target, baseline=base, constraints=trials,
                fp64_faces=precision, fp64_no_diagonal_shift=exact, fp64_no_shift_full_ladder=full)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--report', type=Path, help='Optional new JSON report path')
    args = parser.parse_args()
    if args.report and args.report.exists():
        parser.error('Choose a new report path')
    text = json.dumps(study(), indent=2, allow_nan=False)
    if args.report:
        with args.report.open('x', encoding='utf-8') as stream:
            stream.write(text+'\n')
    print(text)
