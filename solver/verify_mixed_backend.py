"""Shared heat/DC backend tests. Native calls are simulated without a GPU or Windows DLL."""
import json
import unittest
from unittest.mock import patch

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import spsolve
from shapely.geometry import box

import progress
from adaptive import mixed_backend as mixed
from adaptive.hybrid_heat import build_heat


def matrix(n=128):
    return sp.diags([-np.ones(n-1), np.full(n, 2.1), -np.ones(n-1)],
                    [-1, 0, 1], format='csr')


class Session:
    def __init__(self, route, stats):
        self.route = route
        self.main = stats['main']
        self.closed = False
        self.previous = None

    def solve(self, a, b, probe):
        assert not self.closed and probe is False
        if a is not self.previous:
            self.main['factors'] += 1
        self.previous = a
        return spsolve(a, b)

    def close(self):
        self.closed = True


class Native:
    changing = True

    def __init__(self, a, stats):
        self.closed = False
        stats['setups'] += 1

    def solve(self, a, b, initial):
        assert not self.closed
        return spsolve(a, b), 3, 0.

    def close(self):
        self.closed = True


class MixedBackend(unittest.TestCase):
    @unittest.skipUnless(mixed.fvm.USE_PARDISO and mixed.sys.platform == 'win32', 'native MKL')
    def test_symbolic_budget_recheck_on_real_mkl(self):
        a = matrix(18000)
        b = a @ np.linspace(1., 3., a.shape[0])
        backend = mixed.Backend('auto')
        check = mixed.memory.check_desktop_budget
        stages = []

        def deny_direct(stage, required):
            stages.append(stage)
            if stage == 'mixed_direct':
                return False, dict(budget_bytes=123000000)
            return check(stage, required)

        with patch.object(mixed.memory, 'check_desktop_budget', side_effect=deny_direct), \
                patch.object(mixed.sp.linalg, 'splu', side_effect=AssertionError('unbudgeted LU')):
            factor = backend.factor(a)
            x = factor.solve(b)
        np.testing.assert_allclose(a @ x, b, rtol=1e-12)
        self.assertEqual(factor.actual, 'pardiso')
        self.assertIn('mixed_symbolic', stages)
        self.assertIn('mixed_numeric', stages)
        self.assertGreater(backend.stats['thermal']['pardiso_peak_bytes'], 0)
        backend.close()

    def test_auto_layered_direct_denial_keeps_mesh_and_tries_multicore(self):
        a = matrix()
        b = np.ones(a.shape[0])
        backend = mixed.Backend('auto')
        with patch.object(mixed.sys, 'platform', 'win32'):
            routes = backend._routes(315680, layered=True)
            self.assertEqual(routes[:2], ['direct', 'amgcl'])
            opt_out = mixed.Backend('auto', dict(cpu_opt_out=['fast_pulse_cpu']))
            self.assertNotIn('amgcl', opt_out._routes(315680, layered=True))
        factor = backend.factor(a)
        factor.routes = routes
        check = mixed.memory.check_desktop_budget

        def deny_direct(stage, required):
            if stage == 'mixed_direct':
                return False, dict(budget_bytes=123000000)
            return check(stage, required)

        with patch.object(mixed.memory, 'check_desktop_budget', side_effect=deny_direct), \
                patch.object(mixed, 'FixedAMG', Native):
            x = factor.solve(b)
        np.testing.assert_allclose(a @ x, b, rtol=1e-12)
        self.assertEqual(factor.actual, 'amgcl')
        self.assertIn('预算 0.123 GB', backend.stats['thermal']['fallbacks'][0])
        backend.close()

    def test_real_layer_count_guard_before_operators(self):
        backend = mixed.Backend('auto')
        check = mixed.memory.check_desktop_budget
        counts = []

        def tight(stage, required, **kw):
            if stage == 'mixed_layer_nodes':
                counts.append(required)
                return False, dict(budget_bytes=10000)
            return check(stage, required, **kw)

        with patch.object(mixed.memory, 'check_desktop_budget', side_effect=tight), \
                patch('adaptive.hybrid_heat.operators', side_effect=AssertionError('assembled')):
            with self.assertRaisesRegex(MemoryError, '叠层.*预算'):
                build_heat(box(0, 0, 2, 2), 1., [box(0, 0, 2, 2)]*4, thickness_um=[35]*4,
                           dielectric_mm=[.4]*3, h=5., ambient_C=25., cut_C=None,
                           full_board=True, backend=backend)
        self.assertEqual(counts, [4*9*4800])

    def test_failed_routes_identify_physics_and_preserve_first_cause(self):
        backend = mixed.Backend('direct')
        a = matrix()
        for kind, name in [('electric', '电网络'), ('thermal', '热网络')]:
            factor = backend.factor(a, kind=kind)
            factor.routes = ['direct', 'cg']
            with patch.object(factor, '_solve', side_effect=[MemoryError('预算不足'), ValueError('CG 未收敛')]):
                with self.assertRaisesRegex(ValueError, name+'.*direct.*预算不足.*cg.*未收敛'):
                    factor.solve(np.ones(a.shape[0]))
        backend.close()

    def test_confirm_thermal_route_after_predictor(self):
        events = []
        backend = mixed.Backend('amgx')
        a = matrix()
        with progress.progress_scope(events.append), patch.object(mixed, '_gpu_session', Session):
            backend.factor(a).solve(np.ones(a.shape[0]))
            progress.emit_now(actual_backend=None)  # engine enters the steady phase
            backend.factor(a).solve(np.ones(a.shape[0]))
        self.assertEqual(events[-1]['thermal_mesh'], 'mixed')
        self.assertEqual(events[-1]['actual_backend'], 'gpu')
        self.assertEqual(events[-1]['adaptive_solver'], 'amgx')
        self.assertEqual(events[-1]['gpu_solver'], 'amgx')
        backend.close()

    def test_cpu_solutions_and_private_snapshot(self):
        a = matrix()
        expected = np.linspace(.2, 2, a.shape[0])
        rhs = a @ expected
        for request in ('direct', 'cg'):
            backend = mixed.Backend(request)
            factor = backend.factor(a, kind='electric')
            b = np.column_stack([rhs, -rhs])
            x = factor.solve(b)
            np.testing.assert_allclose(x, np.column_stack([expected, -expected]), atol=1.e-9)
            a.data *= 2
            np.testing.assert_allclose(factor.solve(rhs[:, None]), expected[:, None], atol=1.e-9)
            updated = backend.factor(a, kind='electric', reuse=factor)
            self.assertIs(updated, factor)
            np.testing.assert_allclose(updated.solve(rhs), expected/2, atol=1.e-9)
            backend.factor(a.copy(), kind='electric', reuse=factor)
            self.assertGreater(backend.stats['electric']['reuses'], 0)
            self.assertIn(backend.stats['electric']['actual'], ('superlu', 'pardiso', 'cg', 'pyamg'))
            self.assertLess(backend.stats['electric']['max_relative_residual'], 1.e-9)
            json.dumps(backend.stats, allow_nan=False)
            backend.close()
            with self.assertRaises(ValueError):
                updated.solve(rhs)
            a.data /= 2

    def test_project_config(self):
        def route(top=None, **cfg):
            return mixed.Backend.from_project(dict(electrical=cfg, mixed_backend=top)).requested
        self.assertEqual(route(), 'auto')
        self.assertEqual(route('mkl'), 'mkl')
        self.assertEqual(route('mkl', mixed_backend='amgx'), 'amgx')
        self.assertEqual(route(transient_backend='gpu'), 'cudss')
        self.assertEqual(route(transient_backend='gpu', quadtree_amgx=True), 'amgx')
        self.assertEqual(route(adaptive_mesh=dict(solver='cg')), 'cg')
        self.assertEqual(route(adaptive_mesh=dict(solver='direct')), 'direct')
        self.assertNotIn('direct', mixed.Backend('auto')._routes(500000)[:1])

    def test_simulated_gpu_lifecycle_and_residual_rejection(self):
        a, b = matrix(), np.arange(128, dtype=float)
        for route in ('amgx', 'cudss'):
            with patch.object(mixed, '_gpu_session', side_effect=Session) as open_session:
                backend = mixed.Backend(route)
                heat = backend.factor(a)
                electric = backend.factor(a, kind='electric')
                np.testing.assert_allclose(heat.solve(b), spsolve(a, b))
                original = backend.session
                heat.solve(-b)
                self.assertEqual(open_session.call_count, 1)
                changed = backend.factor(2*a, reuse=heat)
                np.testing.assert_allclose(changed.solve(b), spsolve(a, b)/2)
                self.assertEqual(open_session.call_count, 1)
                electric.solve(b)
                self.assertTrue(original.closed)
                rejected = backend.session
                rejected.solve = lambda a, b, probe: np.zeros_like(b)
                np.testing.assert_allclose(electric.solve(b), spsolve(a, b))
                self.assertTrue(rejected.closed)
                self.assertEqual(backend.stats['thermal']['actual'], route)
                self.assertIn('残差', backend.stats['electric']['fallbacks'][0])
                self.assertIn(backend.stats['electric']['actual'], ('superlu', 'pardiso'))
                backend.close()

    def test_pardiso_symbolic_reuse(self):
        class Pardiso:
            _use_phases = True

            def __init__(self, a, mtype):
                self.a, self.closed = a.copy(), False

            def same_structure(self, a):
                return not self.closed and np.array_equal(a.indices, self.a.indices)

            def refactorize(self, a):
                self.a = a.copy()
                return self

            def solve(self, b):
                return spsolve(self.a, b)

            def close(self):
                self.closed = True

        a, b = matrix(), np.ones(128)
        with patch.object(mixed.fvm, 'USE_PARDISO', True), patch.object(mixed.fvm, 'PARDISO_MIN_DOF', 1), \
                patch.object(mixed.fvm, '_PardisoFactor', Pardiso):
            backend = mixed.Backend('mkl')
            first = backend.factor(a)
            first.solve(b)
            native = first.solver
            second = backend.factor(2*a, reuse=first)
            np.testing.assert_allclose(second.solve(b), spsolve(2*a, b))
            self.assertIs(second.solver, native)
            self.assertEqual(backend.stats['thermal']['actual'], 'pardiso')
            self.assertEqual(backend.stats['thermal']['symbolic_reuses'], 1)
            backend.close()
            self.assertTrue(native.closed)

    def test_stiff_row_cannot_mask_a_different_equation(self):
        a = sp.diags([1.e12, 1., 1.], format='csr')
        b = np.array([0., 1., 1.])
        x = np.array([0., 1.+1.e-7, 1.])
        ok, _, _ = mixed._residual(a, b, x, np.linalg.norm(b), roundoff=True)
        self.assertFalse(ok)

    def test_simulated_cpu_hierarchy(self):
        a, b = matrix(), np.ones(128)
        with patch.object(mixed, 'FixedAMG', side_effect=Native) as create:
            backend = mixed.Backend('amgcl')
            factor = backend.factor(a)
            factor.solve(b)
            original = factor.solver
            changed = backend.factor(a*1.5, reuse=factor)
            np.testing.assert_allclose(changed.solve(b), spsolve(a*1.5, b))
            self.assertEqual(create.call_count, 1)
            self.assertEqual(backend.stats['thermal']['amgcl']['setups'], 1)
            with patch.object(original, 'solve', side_effect=RuntimeError('rejected')):
                np.testing.assert_allclose(changed.solve(b), spsolve(a*1.5, b), rtol=1.e-9)
            self.assertTrue(original.closed)
            self.assertIn(backend.stats['thermal']['actual'], ('cg', 'pyamg'))
            backend.close()

    def test_guarded_thermal_warm_start(self):
        a = matrix()
        b = a @ np.ones(a.shape[0])
        with patch.object(mixed, 'FixedAMG', Native):
            backend = mixed.Backend('amgcl')
            factor = backend.factor(a)
            good, bad = np.ones(len(b))*.9, np.ones(len(b))*4
            factor.solve(b, initial=good)
            factor.solve(b, initial=bad)
            changed = backend.factor(a*10., reuse=factor)
            x = changed.solve(b[:,None], initial=good[:,None])
            np.testing.assert_allclose(x, .1)
            self.assertEqual(backend.stats['thermal']['warm_starts'], 1)
            backend.close()

    def test_heat_interface_and_dt(self):
        domain = box(0, 0, 10, 8)
        port = box(3.15, 3.06, 4.39, 3.88)
        backend = mixed.Backend('direct')
        heat = build_heat(domain, 1., [domain], thickness_um=[35], dielectric_mm=[], h=15,
                          ambient_C=25, cut_C=None, backend=backend, interfaces=[port],
                          contacts=[(0, port, 310., True)])
        watts = heat.op.areas[None, :]/domain.area
        np.testing.assert_allclose(heat.face_g.sum(axis=0) + heat.pad_g.sum(axis=0)
                                   + heat.side_g[0], heat.g[0])
        temp = heat.solve(watts)
        self.assertLess(heat.balance_W, 1.e-8)
        self.assertGreater(temp.max(), 25.)
        for dt in (.02, .02, .03):
            temp = heat.solve(watts, previous_C=temp, dt=dt)
        self.assertEqual(backend.stats['thermal']['calls'], 4)
        self.assertEqual(backend.stats['thermal']['factors'], 3)
        backend.close()


if __name__ == '__main__':
    unittest.main(verbosity=2)
