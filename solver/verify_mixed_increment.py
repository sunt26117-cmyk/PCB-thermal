"""Picard-local initial increments for mixed-mesh thermal LU correction."""
import os
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import scipy.sparse as sp

from adaptive import mixed_backend as mixed
from adaptive.boundaries import FrozenFactor
from nonlinear_step import PicardStepper
from verify_copper_frozen import signature
from verify_mixed_backend import matrix


class MixedIncrement(unittest.TestCase):
    def test_coupled_switches_preserve_actual_steps(self):
        from verify_copper_frozen import pulse
        from verify_mixed_pcb2 import _observe_pulse

        # Exercise the production circuit, not a replay fed with old solutions.
        # This small fixture also runs through the native path when available.
        def run(heat, dc, limited, symbolic):
            with patch.dict(os.environ, PCB_THERMAL_INCREMENT_REUSE=heat,
                            PCB_THERMAL_ELECTRIC_REUSE=dc, PCB_THERMAL_REFERENCE_REFINE1=limited,
                            PCB_THERMAL_STAGE_SYMBOLIC_REUSE=symbolic), \
                    patch.object(mixed.fvm, 'PARDISO_MIN_DOF', 1), _observe_pulse() as timings:
                result = pulse(2)
            self.assertGreater(timings['steady_s'], 0.)
            self.assertGreater(timings['transient_s'], 0.)
            self.assertTrue(result['electrical']['resolved'])
            self.assertLess(result['transient_balance_W'], 1.e-7)
            return result, timings

        ref, clock = run(*'0000')
        base = ref['mixed_mesh']['backend']
        for switches in ('1000', '0100', '1100', '1111'):
            with self.subTest(switches=switches):
                current, timing = run(*switches)
                self.assertEqual(timing['step_sha256'], clock['step_sha256'])
                for field in ('iterations', 'steps', 'subdivisions', 'picard_step_counts'):
                    self.assertEqual(current['nonlinear_log']['transient'][field],
                                     ref['nonlinear_log']['transient'][field])
                for field in ('z', 'steady', 't', 'transient_board_peak_C'):
                    np.testing.assert_allclose(current[field], ref[field], atol=1.e-7, rtol=0.)
                for field in ('copper_W', 'max_drop_mV'):
                    self.assertAlmostEqual(current['electrical'][field], ref['electrical'][field], delta=1.e-8)
                backend = current['mixed_mesh']['backend']
                if switches[0] == '1':
                    self.assertLess(backend['thermal']['reference_backsolves'],
                                    base['thermal']['reference_backsolves'])
                if switches[1] == '1':
                    self.assertGreater(backend['electric'].get('frozen_reuses', 0), 0)
                if switches[3] == '1' and base['thermal']['actual'] == 'pardiso':
                    self.assertGreater(backend['thermal'].get('symbolic_reuses', 0),
                                       base['thermal'].get('symbolic_reuses', 0))
                    self.assertEqual(backend['thermal']['factors'], base['thermal']['factors'])
                for role in ('physical', 'self_check'):
                    self.assertNotIn('refine1_calls', timing['pardiso_phases'].get('phase33_' + role, {}))

    def network(self):
        backend = mixed.Backend('direct')
        self.addCleanup(backend.close)
        return SimpleNamespace(mesh=object(), mixed_backend=backend, iterative=False,
                               boundary=SimpleNamespace(variable=False, law=dict(enabled=True)),
                               correction_rhs=lambda state, hanging: np.zeros_like(state))

    def test_round_two_only_across_load_jump_probe_and_retry(self):
        # Three rounds, a two-round probe, then a rejected interval followed
        # by two successful half steps. Each assembly changes K and its signature.
        powers = iter([1., 2., 2., 1., 1., 8., 4., 8., 8., 8., 8.])
        solutions, hints, restored = [], [], []
        net = self.network()
        load = SimpleNamespace(circuit=SimpleNamespace(
            snapshot_probe=lambda load: lambda: restored.append(('probe', len(solutions))),
            snapshot_step=lambda load: lambda: restored.append(('step', len(solutions)))))

        def assemble(state, scale, forced):
            n = len(solutions)
            k = np.full(3, 1.+n*1.e-5)
            q = np.full(3, next(powers))
            return sp.diags(k), np.ones(3), q, k, 0, q, None, None, signature(400.+n), None

        solve = FrozenFactor.solve

        def record(factor, *args, **kwargs):
            hints.append(kwargs.get('frozen_increment'))
            result = solve(factor, *args, **kwargs)
            solutions.append(result)
            return result

        cfg = dict(ambient=25., nonlinear=dict(tolT=1.))
        with patch.dict(os.environ, PCB_THERMAL_INCREMENT_REUSE='1'), \
                patch.object(FrozenFactor, 'solve', record), \
                PicardStepper(net, None, cfg, None, {}, joule=load) as step:
            step._assemble = assemble
            t, _, _ = step.advance(np.full(3, 25.), 0., .01, 1.)
            main = step.factor
            step.probe_step(t, .01, .01, 1.)
            self.assertIs(step.factor, main)
            step.cfg['maxIter'] = 2
            step.advance(t, .01, .01, 8.)
            self.assertEqual(step.log['subdivisions'], 1)
            self.assertEqual(step.log['picard_step_counts'], {'3': 1, '2': 2})
            self.assertEqual(restored, [('probe', 5), ('step', 7)])
            self.assertEqual([i for i, x in enumerate(hints) if x is not None], [1, 6, 8, 10])
            for i in (1, 6, 8, 10):
                np.testing.assert_array_equal(hints[i], solutions[i-1])
                self.assertFalse(np.shares_memory(hints[i], solutions[i-1]))
            self.assertLess(step.log['max_residual_W'], 1.e-7)

    def test_disabled_and_krylov_initial_do_not_seed_direct(self):
        net = self.network()
        with patch.dict(os.environ, PCB_THERMAL_INCREMENT_REUSE='0'), \
                PicardStepper(net, None, dict(ambient=25., nonlinear={}), None, {}) as step:
            self.assertFalse(step._reuse_mixed_increment)
        f = FrozenFactor(net, 0)
        a, b = matrix(12), np.arange(12.)
        x = f.solve(a, b, signature())
        with patch.object(f.factor, 'try_frozen', wraps=f.factor.try_frozen) as trial:
            current = 1.0001*a
            f.solve(current, b, signature(401.), initial=x)
            trial.assert_called_once_with(current, b)

    def test_exact_hint_needs_no_backsolve_and_invalid_hints_take_original_path(self):
        net = self.network()
        f = FrozenFactor(net, 0)
        a, b = matrix(12), np.arange(12.)[:, None]
        f.solve(a, b, signature())
        current = 1.0001*a
        x = np.ones_like(b)
        rhs = current @ x
        with patch.object(f.factor, '_reference_solve', wraps=f.factor._reference_solve) as ref:
            result = f.solve(current, rhs, signature(401.), frozen_increment=x)
            np.testing.assert_array_equal(result, x)
            ref.assert_not_called()
            self.assertEqual(f.factor.stats['increment_backsolves'], {'0': 1})
            for bad in (np.full_like(b, np.nan), x[:-1]):
                ref.reset_mock()
                result = f.solve(current, rhs, signature(401.), frozen_increment=bad)
                np.testing.assert_allclose(current @ result, rhs, atol=1.e-9)
                np.testing.assert_array_equal(ref.call_args_list[0].args[0], rhs.ravel())
            self.assertEqual(f.factor.stats['increment_trials'], 1)

    def test_failed_hint_correction_retries_original_rhs_before_refactor(self):
        f = FrozenFactor(self.network(), 0)
        a, b = matrix(12), np.arange(12.)
        x = f.solve(a, b, signature())
        saved = x.copy()
        current = 1.0001*a
        reference = f.factor._reference_solve
        attempts = []

        def fail_once(rhs, **kwargs):
            attempts.append(rhs.copy())
            if len(attempts) == 1:
                return None
            return reference(rhs, **kwargs)

        with patch.object(f.factor, '_reference_solve', fail_once):
            result = f.solve(current, b, signature(401.), frozen_increment=x)
        np.testing.assert_allclose(attempts[0], b-current @ saved)
        np.testing.assert_array_equal(attempts[1], b)
        np.testing.assert_array_equal(x, saved)
        np.testing.assert_allclose(current @ result, b, atol=1.e-9)
        self.assertEqual((f.count, f.retries), (1, 0))

    def test_failed_limited_reference_disables_cap_and_retries(self):
        f = FrozenFactor(self.network(), 0)
        a, b = matrix(12), np.arange(12.)
        f.mass_reference = .01
        f.solve(a, b, signature())
        factor = f.factor
        factor.backend.refine_reference_once = True
        solver = factor.solver
        factor.solver = SimpleNamespace(physical_refinements=2, solve=solver.solve)
        original = factor._correct
        attempts = []

        def fail_first(*args):
            attempts.append(factor._limited_reference)
            if len(attempts) == 1:
                raise FloatingPointError('limited reference failed')
            return original(*args)

        current = 1.0001*a
        with patch.object(factor, '_correct', fail_first):
            x = f.solve(current, b, signature(401.))
        self.assertEqual(attempts, [True, False])
        self.assertFalse(factor.backend.refine_reference_once)
        self.assertEqual(f.count, 1)
        np.testing.assert_allclose(current @ x, b, atol=1.e-9)

    def test_film_change_and_unusable_factor_discard_hint(self):
        net = self.network()
        f = FrozenFactor(net, 0)
        a, b = matrix(12), np.arange(12.)
        x = f.solve(a, b, signature())
        with patch.object(f.factor, 'try_frozen', side_effect=AssertionError('film changed')):
            f.solve(1.001*a, b, signature(401., 1.), frozen_increment=x)
        with patch.object(f.factor, 'try_frozen', return_value=None) as trial:
            current = 1.002*a
            result = f.solve(current, b, signature(402., 1.), frozen_increment=x)
            trial.assert_called_once_with(current, b, initial=x)
            np.testing.assert_allclose(current @ result, b, atol=1.e-12)
        self.assertEqual(f.retries, 2)


if __name__ == '__main__':
    unittest.main(verbosity=2)
