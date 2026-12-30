"""Offline local tree checks. No project files or optional native library needed."""
import numpy as np
import scipy.sparse as sp

from verify_submodel import _base_payload
from submodel import run_submodel
from submodel_mesh import _interpolation


def patch_test():
    rng = np.random.default_rng(27182)
    for shape in ((40, 61), (43, 52), (47, 41)):
        y, x = np.indices(shape)
        protected = ((x-22)**2 + (y-11)**2 < 25) | (x == 32)
        protected[:3] = protected[-3:] = True
        protected[:, :3] = protected[:, -3:] = True
        P = _interpolation(protected)
        rows, cols = P.nonzero()
        independent = rows[P.data == 1.]
        order = np.argsort(cols[P.data == 1.])
        independent = independent[order]
        assert len(independent) == P.shape[1] < .7 * P.shape[0]
        np.testing.assert_array_equal(P @ np.ones(P.shape[1]), np.ones(P.shape[0]))
        assert np.all(np.isin(np.flatnonzero(protected), independent))
        T = (21. + .25*x - .13*y).ravel()
        np.testing.assert_allclose(P @ T[independent], T, rtol=0, atol=1e-13)
        C, q = rng.uniform(size=(2, T.size))
        mass = P.T @ sp.diags(C) @ P
        np.testing.assert_allclose(mass.sum(), C.sum(), rtol=1e-13)
        np.testing.assert_allclose((P.T @ q).sum(), q.sum(), rtol=1e-13)
        assert ((mass - mass.T).nnz == 0 or abs(mass - mass.T).max() < 1e-12)
        # A protected vertical air cut may not be bridged by interpolation.
        assert np.all(np.sign(x.ravel()[rows] - 32) == np.sign(x.ravel()[independent[cols]] - 32))


def solve(smart, nonlinear=False, small=False):
    d = _base_payload(width=48., height=40., cu=(70, 35), cell=2., steps=4, heat=.5, cool=.15)
    d['sources'] = [['A', 1, 24., 20., 4., 4., 1.5]]
    d['probes'] = [['hot', 1, 24., 20., 1., 1.], ['via', 2, 25., 20., 1., 1.]]
    d['vias'] = [[25., 20., .3]]
    if nonlinear:
        d['nonlinear'] = dict(enabled=True, tolT=.005, tolP=.001, maxIter=50, relax=.6,
                              powerModels={'A': dict(enabled=True, kind='alpha', alpha=.005, tRef=25.)})
    d['submodel'] = dict(mesh_backend="l4", smart_mesh=smart, window_strategy='fixed', cpu_solver='direct')
    return run_submodel(d, margin_mm=3. if small else 15., fine_cell_mm=1. if small else .5,
                        bidirectional_power=False)


def main():
    patch_test()
    fallback = solve(True, small=True)['perf']['mesh']
    assert fallback['mode'] == 'uniform' and fallback['reason'], fallback
    for nl in (False, True):
        ref, test = solve(False, nl), solve(True, nl)
        a, b = ref['_local_res'], test['_local_res']
        mesh = test['perf']['mesh']
        assert mesh['mode'] == 'smart' and mesh['leaves'] <= .7 * mesh['reference'], mesh
        assert test['window']['cut_edges_count'] == 4
        np.testing.assert_array_equal(a['t'], b['t'])
        delta = max(abs(a[k] - b[k]).max() for k in ('steady_full', 'end_full'))
        probes = np.max(np.abs(np.subtract(a['probes_t'], b['probes_t'])))
        cut = max(abs(u['local_W'] - v['local_W']) for u, v in zip(a['cut_history'], b['cut_history']))
        print('P(T)' if nl else 'linear', mesh, 'field K', delta, 'probe K', probes,
              'cut W', cut, 'imbalance W', b['max_transient_balance_W'])
        assert delta <= .5 and probes <= .1 and cut <= .03
        assert b['max_transient_balance_W'] < 1e-8 and b['max_linear_residual_W'] < 1e-8
        if not nl:
            assert b['steady_energy_balance_W'] < 1e-9 and b['steady_residual_W'] < 1e-10
    print('PASS local balanced mesh')


if __name__ == '__main__':
    main()
