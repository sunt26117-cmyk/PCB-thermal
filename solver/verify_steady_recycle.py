"""Repeatable fixed-operator steady electrothermal tests. Large runs are opt-in."""
import argparse
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import spsolve

from adaptive.boundaries import FrozenFactor
from adaptive.krylov_history import KrylovHistory


def verify():
    # Explicit small SPD preconditioner keeps the test independent of PyAMG.
    n = 80
    k = sp.diags([-1., 3., -1.], [-1, 0, 1], shape=(n, n), format='csc')
    b = np.linspace(.1, 1., n)
    def start():
        f = FrozenFactor(SimpleNamespace(iterative=True), 0)
        f.begin_fixed_steady()
        f.preconditioner = sp.eye(n, format='csr')
        f.cg_info.update(method='amg', smoother='forward_backward')
        return f

    def checked(f, mat, j, column=False):
        rhs = b * (1 + .02*j)
        if column:
            rhs = rhs[:, None]
        initial = np.zeros_like(rhs)
        saved = rhs.copy()
        answer = f.solve(mat, rhs, None, initial)
        assert answer.shape == rhs.shape and not np.any(initial) and np.array_equal(rhs, saved)
        assert np.linalg.norm(mat @ answer - rhs) < 1.e-10*(1+np.linalg.norm(rhs))
        np.testing.assert_allclose(answer.ravel(), spsolve(mat, rhs), rtol=0., atol=1.e-9)

    f = start()
    for j in range(10):
        checked(f, k, j, column=j % 2 == 0)
    assert f.cg_info['k_steady_used'] >= 7
    assert f.cg_info['k_max_bytes'] <= 10*b.nbytes
    changed = k + sp.eye(n)*.1
    checked(f, changed, 10)
    assert f.cg_info['history_skip'] == 'matrix_changed' and f._history is None
    f.begin_fixed_steady()
    checked(f, k, 1)
    assert f._history is not None and f._history.last[1] == 1
    f.begin_fixed_steady()
    assert f._history is None
    with patch('adaptive.boundaries.memory.check_desktop_budget', return_value=(False, {})):
        checked(f, k, 1)
    assert f.cg_info['history_skip'] == 'budget' and f._history is None
    for target in ('after','before'):
        f = start()
        with patch.object(KrylovHistory, target, side_effect=MemoryError):
            checked(f, k, 1)
        assert f._history is None and f.cg_info['history_skip'] == 'allocation'
    f = start()
    checked(f, k, 1)
    with patch.object(KrylovHistory,'before', return_value=np.full(n, 1.e25)):
        # False convergence must fail the true-residual gate. The normal
        # fallback rebuilds and solves with the original, zero initial state.
        checked(f, k, 2)
    assert f.retries == 1 and f._history is None and not f.steady_sweeps
    print('PASS fixed-operator seed projection, both input shapes, budget, failed residual and independent trials')


def bldc(task, *, current_A=None, source_edge_detail=False, copper_only=False):
    import json
    from contextlib import nullcontext
    from electrical.coupling import run_electrical
    from verify_v24_accuracy import payload, interval
    from pcbthermal.memory import peak_rss_bytes
    # This is the desktop engineering raster. No formal V24 claim.
    d = payload('full', 'smart', 150. if task == 'ampacity' else None)
    d['nonlinear']['tLimitC'] = 150.
    cfg = d['electrical']
    cfg['pixel_mm'] = d['rasterMM'] = .1
    cfg['adaptive_mesh'].update(halo=2, load_focus=False, source_edge_detail=source_edge_detail)
    if current_A is not None:
        cfg['current_A'] = current_A
    d['copperOnly'] = copper_only
    cfg['search']['max_A'] = 100.
    with (patch.object(FrozenFactor, 'begin_fixed_steady', lambda self: None)
          if task == 'baseline' else nullcontext()):
        run = run_electrical(d)
        e = run['electrical']
    fields = ['peak_C','max_drop_mV','cg_iterations','cg_preconditioner','cg_max_residual_W',
              'power_error_W','kcl_error_A','copper_W','performance','ampacity']
    result = {key: e[key] for key in fields if key in e}
    if task == 'ampacity':
        result['interval'] = interval(e['ampacity'])
    else:
        assert e['resolved'] and e['thermal_mesh']=='quadtree'
        assert not source_edge_detail or e['adaptive_mesh']['source_edge_detail']['active']
        result['sources'] = [p for p in run['ports'] if p['role']=='source']
        assert len(result['sources']) == 6
        assert all(p['copperOnly'] == copper_only for p in result['sources'])
        assert e['cg_preconditioner']['method']=='amg' and e['cg_max_residual_W'] < 1.e-10
        assert (e['cg_preconditioner'].get('k_steady_used', 0) > 0) == (task=='steady')
    result.update(peak_rss_bytes=peak_rss_bytes(), formal_v24=False)
    print(json.dumps(result, allow_nan=False, indent=2, ensure_ascii=False))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bldc', choices=('baseline','steady','ampacity'))
    parser.add_argument('--source-edge-detail', action='store_true')
    parser.add_argument('--copper-only', action='store_true')
    parser.add_argument('--current-A', type=float)
    args = parser.parse_args()
    if args.current_A is not None and (not np.isfinite(args.current_A) or args.current_A <= 0):
        parser.error('--current-A requires a finite positive current')
    if (args.current_A is not None or args.source_edge_detail or args.copper_only) and args.bldc != 'steady':
        parser.error('use --bldc steady for a sensitivity run')
    if args.bldc:
        bldc(args.bldc, current_A=args.current_A, source_edge_detail=args.source_edge_detail,
             copper_only=args.copper_only)
    else:
        verify()
