"""Current-operator checks for mixed thermal LU defect correction."""
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import scipy.sparse as sp

import engine
from adaptive import mixed_backend as mixed
from adaptive.boundaries import FrozenFactor
from nonlinear_step import PicardStepper
from verify_mixed_backend import Native, matrix
from verify_slot_electrical import fixture


def signature(k=400., film=0.):
    return np.array([10., 8., 6., 0., 0., film, 400., k])


def pulse(level):
    d = fixture()
    d.update(hybrid_primary=True, hybrid_quality='fast', mixed_backend='direct',
             cell=1., runMode='pulse', heat=.03, cool=0., steps=4,
             sources=[['Q', 1, 2., 4., .6, .6, .035]], probes=[['P', 1, 2., 4., .6, .6]],
             submodel=dict(enabled=True, smart_mesh=True, reuse_cache=False),
             nonlinear=dict(enabled=True, relax=.5, tolT=.02, tolP=.001, maxIter=50,
                            copperK=dict(enabled=True, level=level, kRef=398., aK=-.13, tRef=25.)))
    d['electrical'].update(auto_time_step=level == 2, thermal_mode='smart', alpha_per_K=.00393)
    return engine.run(d)


class CopperFrozen(unittest.TestCase):
    def network(self, request='direct'):
        backend = mixed.Backend(request)
        self.addCleanup(backend.close)
        net = SimpleNamespace(mesh=object(), mixed_backend=backend,
                              boundary=SimpleNamespace(variable=False, law=dict(enabled=True)))
        return net, backend.stats['thermal']

    def test_reference_and_current_rhs(self):
        net, stats = self.network()
        f = FrozenFactor(net, 0)
        a, b, sig = matrix(12), np.arange(12.)[:, None], signature()
        f.solve(a, b, sig)
        saved = f.factor.solver
        a.data *= 1.002
        sig[-1] = 420.  # exactly 5% change in one cell
        rhs = b[::-1].copy()
        x = f.solve(a.tocsc(), rhs, sig)
        relative = np.linalg.norm(rhs - a @ x)/np.linalg.norm(rhs)
        self.assertLess(relative, 1.e-9)
        self.assertAlmostEqual(stats['max_relative_residual'], relative, delta=1.e-14)
        np.testing.assert_array_equal(f.factor.matrix.data, matrix(12).data)
        np.testing.assert_array_equal(f.reference, signature())
        self.assertIs(f.factor.solver, saved)
        self.assertEqual(stats['frozen_corrections'], 3)
        self.assertEqual((stats['calls'], stats['factors'], stats['reuses']), (2, 1, 1))
        self.assertEqual(stats['calls_by_backend'], {stats['actual']: 2})
        # Cumulative drift is measured from the factored state at 400.
        f.solve(1.001*a, b, signature(420.001))
        self.assertEqual((stats['frozen_reuses'], stats['frozen_rejections']), (1, 1))
        self.assertEqual((f.count, f.retries), (2, 1))

    def test_film_graph_and_same_signature_changes(self):
        net, stats = self.network()
        f = FrozenFactor(net, 0)
        a, b = matrix(12), np.arange(12.)
        f.solve(a, b, signature())
        f.solve(1.001*a, b, signature(401., 1.e-6))
        a = a + sp.diags([np.full(10, .001)]*2, [-2, 2])
        sig = signature(402., 1.e-6)
        f.solve(a, b, sig)
        a.data *= 2.
        np.testing.assert_allclose(a @ f.solve(a, b, sig), b, atol=1.e-12)
        self.assertEqual((f.count, stats['frozen_rejections'], stats['frozen_corrections']), (4, 2, 0))
        self.assertEqual(stats['frozen_reuses'], 0)

    def test_stalled_exhausted_or_invalid_trial_rebuilds_direct(self):
        for multiplier, corrections in ((3., 1), (1.03, 3), (1.001, 0)):
            with self.subTest(multiplier=multiplier):
                net, stats = self.network()
                f = FrozenFactor(net, 0)
                a, b = matrix(12), np.arange(12.)
                f.solve(a, b, signature())
                if not corrections:
                    f.factor.solver = SimpleNamespace(solve=lambda rhs: np.full_like(rhs, np.nan))
                current = multiplier*a
                x = f.solve(current, b, signature(401.))
                np.testing.assert_allclose(current @ x, b, atol=1.e-12)
                self.assertEqual(stats['frozen_corrections'], corrections)
                self.assertEqual((stats['calls'], stats['factors'], stats['reuses']), (2, 2, 0))
                self.assertEqual((stats['frozen_rejections'], f.retries), (1, 1))
                self.assertLess(stats['max_relative_residual'], 1.e-9)
                self.assertFalse(stats['fallbacks'])

    def test_roundoff_is_checked_on_each_current_row(self):
        def stiff(value):
            return sp.block_diag((np.array([[value+1, -value], [-value, value+1]]), sp.eye(3)), format='csr')
        net, stats = self.network()
        f = FrozenFactor(net, 0)
        b = np.ones(5)
        f.solve(stiff(5.), b, signature())
        a = stiff(1.e8)
        # Opposite FP64 cancellation in the stiff rows is admissible.
        trial = b.copy()
        trial[0] += np.finfo(float).eps
        f.factor.solver = SimpleNamespace(solve=lambda rhs: trial.copy())
        x = f.solve(a, b, signature(401.))
        self.assertGreater(np.linalg.norm(b - a @ x)/np.linalg.norm(b), 1.e-9)
        self.assertEqual((stats['roundoff_limited'], stats['frozen_reuses']), (1, 1))
        # The same allowance must not mask an error in a different row.
        trial[2] += 1.e-7
        x = f.solve(a, b, signature(402.))
        self.assertAlmostEqual(x[2], 1., delta=1.e-12)
        self.assertEqual((stats['frozen_rejections'], stats['factors']), (1, 2))

    def test_time_stage_and_probe_isolation(self):
        net, stats = self.network()
        a, b = matrix(12), np.arange(12.)
        with PicardStepper(net, None, dict(ambient=25., nonlinear={}), None, {}) as step:
            def solve(scale, k, key=(.1, 1.)):
                return step._cpu_solve(scale*a, b, 0, key, signature(k), None)
            solve(1., 400.)
            main = step.factor
            def trial(*args):
                solve(1., 400.)
                x = solve(1.001, 401.)
                self.assertTrue(step.factor.is_probe)
                self.assertEqual(step.factor.count, 2)
                return x, None, None
            with patch.object(step, '_step', trial):
                step.probe_step(np.zeros_like(b), 0., .1, 1., weight=1.)
            self.assertIs(step.factor, main)
            self.assertEqual(stats['frozen_reuses'], 0)
            solve(1.001, 401.)
            self.assertEqual(stats['frozen_reuses'], 1)
            # Same dt*weight, different stage. Never try the older factor.
            solve(1.002, 402., (.2, .5))
            self.assertIsNot(step.factor, main)
            self.assertEqual(step.log['factorizations'], 2)
            self.assertEqual((stats['frozen_reuses'], stats['frozen_rejections']), (1, 0))
            self.assertIsNone(net.mixed_backend.take_steady_cache())

    def test_pardiso_correction_and_failed_phase_33(self):
        phases = []

        class Pardiso:
            def __init__(self, mtype):
                self.fail = False

            def set_phase(self, phase):
                self.phase = phase

            def _call_pardiso(self, a, b):
                phases.append(self.phase)
                if self.phase == 22:
                    self.lu = sp.linalg.splu((a + sp.triu(a, 1).T).tocsc())
                if self.phase == 33:
                    if self.fail:
                        self.fail = False
                        raise Exception('simulated PyPardisoError')
                    return self.lu.solve(b)

            def free_memory(self, everything):
                phases.append(-1)

        with patch.multiple(mixed.fvm, USE_PARDISO=True, PARDISO_MIN_DOF=1, _PyPardisoSolver=Pardiso), \
                patch.dict(mixed.fvm._PARDISO_STATS):
            net, stats = self.network('mkl')
            f = FrozenFactor(net, 0)
            a, b = matrix(12), np.arange(12.)
            f.solve(a, b, signature())
            f.solve(1.002*a, b, signature(401.))
            self.assertEqual((phases.count(11), phases.count(22), stats['frozen_reuses']), (1, 1, 1))
            f.factor.solver._solver.fail = True
            x = f.solve(1.003*a, b, signature(402.))
            np.testing.assert_allclose((1.003*a) @ x, b, atol=1.e-12)
            self.assertEqual(stats['actual'], 'pardiso')
            self.assertEqual((phases.count(11), phases.count(22), stats['symbolic_reuses']), (1, 2, 1))
            self.assertEqual((stats['calls'], stats['frozen_rejections']), (3, 1))
            f.close()
            self.assertEqual(phases.count(-1), 1)

    def test_iterative_backend_keeps_current_operator(self):
        net, stats = self.network('amgcl')
        f = FrozenFactor(net, 0)
        a, b = matrix(12), np.arange(12.)
        with patch.object(mixed, 'FixedAMG', Native):
            f.solve(a, b, signature())
            x = f.solve(1.001*a, b, signature(401.))
            np.testing.assert_allclose((1.001*a) @ x, b, atol=1.e-12)
        self.assertEqual(stats['actual'], 'amgcl')
        self.assertEqual((stats['frozen_reuses'], stats['frozen_rejections']), (0, 0))

    def test_electrothermal_pulses_against_full_refactorization(self):
        for level in (1, 2):
            with self.subTest(level=level):
                with patch.object(mixed._Factor, 'try_frozen', return_value=None):
                    ref = pulse(level)
                result = pulse(level)
                heat = result['mixed_mesh']['backend']['thermal']
                base = ref['mixed_mesh']['backend']['thermal']
                self.assertTrue(result['mixed_mesh']['active'] and result['electrical']['resolved'])
                self.assertTrue(result['nonlinear_log']['converged'])
                self.assertEqual(heat['calls'], base['calls'])
                self.assertLess(heat['factors'], base['factors'])
                self.assertEqual(heat['factors'] + heat['reuses'], heat['calls'])
                self.assertGreater(heat['frozen_reuses'], 0)
                self.assertLessEqual(heat['max_relative_residual'], 1.e-9)
                self.assertFalse(heat['fallbacks'])
                self.assertLess(result['transient_balance_W'], 1.e-7)
                self.assertEqual(result['t'], ref['t'])
                for key in ('steady', 'z', 'transient_board_peak_C', 'power_W'):
                    np.testing.assert_allclose(result[key], ref[key], atol=1.e-7, rtol=0.)
                self.assertAlmostEqual(result['electrical']['copper_W'], ref['electrical']['copper_W'],
                                       delta=1.e-10)
                tr = result['nonlinear_log']['transient']
                for key in ('steps', 'iterations', 'picard_step_counts', 'matrix_builds'):
                    self.assertEqual(tr[key], ref['nonlinear_log']['transient'][key])
                self.assertEqual(tr['matrix_builds'], tr['iterations'])
                self.assertEqual(tr['factorizations'] + result['boundary_factorizations'], heat['factors'])


if __name__ == '__main__':
    unittest.main(verbosity=2)
