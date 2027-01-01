"""Check phase accounting and per-RHS refinement scope with optional oneMKL."""
import unittest
from unittest.mock import patch

import numpy as np
import scipy.sparse as sp

from pcbthermal import fvm


class PardisoPhases(unittest.TestCase):
    def test_symbolic_budget_denial_never_factors_or_uses_superlu(self):
        events = []

        class Wrapper:
            def __init__(self, mtype):
                self.iparm = np.zeros(64, dtype=np.int32)

            def set_phase(self, phase):
                self.phase = phase

            def _call_pardiso(self, a, b):
                events.append(self.phase)
                self.iparm[14:17] = [300, 200, 400]
                return b.copy()

            def get_iparm(self, i):
                return self.iparm[i-1]

            def free_memory(self, everything):
                events.append('closed')

        def deny(peak):
            events.append(peak)
            raise MemoryError('numeric budget')

        with patch.object(fvm, 'USE_PARDISO', True), patch.object(fvm, 'PARDISO_MIN_DOF', 1), \
                patch.object(fvm, '_PyPardisoSolver', Wrapper), \
                patch.object(fvm.spla, 'splu', side_effect=AssertionError('unbudgeted LU')):
            with self.assertRaisesRegex(MemoryError, 'numeric budget'):
                fvm.lu_factor(self.a, pardiso_guard=deny)
        self.assertEqual(events, [11, 600*1024, 'closed'])

    def setUp(self):
        self.a = sp.diags([-.57, 1.2, -.57], [-1, 0, 1], shape=(47, 47), format='csr')
        self.b = np.linspace(.15, 1., self.a.shape[0])

    def test_scope_and_failure(self):
        class Wrapper:
            def __init__(self, mtype):
                self.iparm = np.zeros(64, dtype=np.int32)
                self.fail = False

            def get_iparm(self, i):
                return self.iparm[i-1]

            def set_iparm(self, i, value):
                self.iparm[i-1] = value

            def set_phase(self, phase):
                self.phase = phase

            def _call_pardiso(self, a, b):
                if self.phase == 33:
                    if self.fail:
                        raise RuntimeError('injected phase 33 failure')
                    self.iparm[6] = self.iparm[7]
                    return b.copy()

            def free_memory(self, everything):
                pass

        totals, sample = {}, {}
        with patch.object(fvm, '_PyPardisoSolver', Wrapper), fvm.record_pardiso_phases(totals):
            factor = fvm._PardisoFactor(self.a)
            self.addCleanup(factor.close)
            raw = factor._solver
            # A wrapper that does not materialize default parameters stays untouched.
            raw.iparm[7] = 4
            trial = dict(purpose='reference', thermal_reference_refine1=True)
            factor.solve_tagged(self.b, **trial)
            self.assertEqual(tuple(raw.iparm[[0, 6, 7]]), (0, 4, 4))
            raw.iparm[0] = 1
            raw.iparm[4] = 17
            with fvm.record_pardiso_phases(sample), fvm.record_pardiso_phases(totals):
                factor.solve_tagged(self.b, **trial)
                self.assertEqual(tuple(raw.iparm[[0, 4, 6, 7]]), (1, 17, 1, 4))
                raw.fail = True
                with self.assertRaises(RuntimeError):
                    factor.solve_tagged(self.b, **trial)
                self.assertEqual(tuple(raw.iparm[[0, 4, 7]]), (1, 17, 4))
            raw.fail = False
            with self.assertRaises(ValueError):
                factor.solve_tagged(self.b, thermal_reference_refine1=True)
            factor.solve(np.column_stack([self.b, self.b]))
            factor.refactorize(self.a)
            self.assertEqual(raw.iparm[6], 4)
        self.assertEqual((totals['phase11']['calls'], totals['phase22']['calls']), (1, 2))
        trials = totals['phase33_reference']
        self.assertEqual((trials['calls'], trials['failures'], trials['refine1_calls'],
                          trials['refine1_unavailable']), (3, 1, 2, 1))
        self.assertEqual(sample['phase33_reference']['internal_refinements'], {'1': 1})
        self.assertEqual(totals['phase33_physical']['internal_refinements'], {'4': 2})

        # If the adapter cannot restore the original parameter, the shared
        # backend must receive a dead handle and build a new factor.
        def broken_set(index, value):
            if value == 4:
                raise RuntimeError('injected restore failure')
            raw.iparm[index-1] = value
        with patch.object(raw, 'set_iparm', broken_set), self.assertRaisesRegex(RuntimeError, 'restore failure'):
            factor.solve_tagged(self.b, **trial)
        self.assertTrue(factor._closed)
        self.assertFalse(factor.same_structure(self.a))


    def test_unreadable_counters_do_not_change_normal_solve(self):
        class Incomplete:
            def get_iparm(self, index):
                raise RuntimeError('unsupported accessor')

            def set_phase(self, phase):
                pass

            def _call_pardiso(self, a, b):
                return b.copy()

            def free_memory(self, everything):
                pass

        bucket = {}
        with patch.object(fvm, '_PyPardisoSolver', return_value=Incomplete()), fvm.record_pardiso_phases(bucket):
            factor = fvm._PardisoFactor(self.a)
            self.addCleanup(factor.close)
            np.testing.assert_equal(factor.solve(self.b), self.b)
        self.assertEqual(bucket['phase33_physical']['refinement_count_unavailable'], 1)

    @unittest.skipUnless(fvm.USE_PARDISO, 'oneMKL is unavailable')
    def test_live_solver(self):
        totals = {}
        with patch.object(fvm, 'PARDISO_MIN_DOF', 1), fvm.record_pardiso_phases(totals):
            factor = fvm.lu_factor(self.a)
            self.assertIsInstance(factor, fvm._PardisoFactor)
            self.addCleanup(factor.close)
            solver = factor._solver
            self.assertEqual(solver.get_iparm(1), 1)
            default = int(solver.get_iparm(8))
            self.assertGreaterEqual(default, 1)
            for purpose, cap in (('physical', False), ('reference', True), ('correction', True), ('physical', False)):
                x = factor.solve_tagged(self.b, purpose=purpose, thermal_reference_refine1=cap)
                actual = int(solver.get_iparm(7))
                self.assertIn(str(actual), totals['phase33_' + purpose]['internal_refinements'])
                self.assertTrue(0 <= actual <= (1 if cap else default))
                self.assertEqual(solver.get_iparm(8), default)
                np.testing.assert_allclose(self.a @ x, self.b, rtol=1.e-12, atol=1.e-14)
        self.assertEqual(totals['phase33_self_check']['calls'], 1)
        self.assertEqual(totals['phase33_physical']['calls'], 2)


if __name__ == '__main__':
    unittest.main()
