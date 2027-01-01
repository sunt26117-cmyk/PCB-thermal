"""Small offline checks of online thermal projection for coupled iterations."""
import os
import unittest
from unittest.mock import patch

import numpy as np
import scipy.sparse as sp
from scipy.linalg import cho_factor

from coupled_basis import OnlineBasis
import thermal_rom_cache as cache
from verify_thermal_krylov import _chain


class CoupledBasis(unittest.TestCase):
    def test_steady_transient_and_increment(self):
        K, C, B = _chain()
        model = OnlineBasis(K, C)
        self.assertEqual(model.rank, 0)
        self.assertFalse(model.observe(np.zeros_like(C)))
        with self.assertRaisesRegex(ValueError, 'Empty'):
            model.solve(B[:, 0])
        with self.assertRaisesRegex(ValueError, 'empty'):
            model.snapshot()
        for mass, weight in ((0., 1.), (12., .5), (3., 1.)):
            full = mass*np.diag(C) + weight*K.toarray()
            x = np.linalg.solve(full, B[:, 0])
            original = x.copy()
            self.assertTrue(model.observe(x))
            np.testing.assert_array_equal(x, original)
            self.assertFalse(model.observe(-3.*x))
            rhs = B[:, 0] - .6*B[:, 1]
            y = model.solve(rhs, mass=mass, weight=weight)
            defect = rhs - full @ y
            self.assertGreater(np.linalg.norm(defect), 1.e-6)
            np.testing.assert_allclose(model.snapshot().V.T @ defect, 0., atol=1.e-11)
            self.assertLess(abs(defect.sum()), 1.e-11)
            # The driver's full solve can supply a correction to the prediction.
            correction = np.linalg.solve(full, defect)
            self.assertTrue(model.observe(correction))
            z = model.solve(rhs, mass=mass, weight=weight)
            np.testing.assert_allclose(z, np.linalg.solve(full, rhs), rtol=1.e-11, atol=1.e-11)
        self.assertEqual(model.rank, 7)
        self.assertEqual(model.added_rank, 7)
        b = model.snapshot()
        np.testing.assert_allclose(b.V.T @ b.V, np.eye(b.rank), atol=1.e-13)
        np.testing.assert_allclose(b.Kr, b.V.T @ (K @ b.V), atol=1.e-13)
        np.testing.assert_allclose(b.Cr, b.V.T @ (C[:, None]*b.V), atol=1.e-13)

    def test_isolated_pins_and_algebraic_load(self):
        K, C, B = _chain()
        K = sp.block_diag((K, sp.eye(2)), format='coo')
        # Explicit stored zeros must not mark the first pin as connected.
        n = K.shape[0]
        K = sp.csc_matrix((np.r_[K.data, 0., 0.],
                           (np.r_[K.row, n-2, 0], np.r_[K.col, 0, n-2])), shape=K.shape)
        stored = K.nnz
        C = np.r_[C, 0., 0.]
        q = np.r_[B[:, 0], 0., 2.]
        model = OnlineBasis(K, C)
        self.assertTrue(model.observe(np.linalg.solve(K.toarray(), q)))
        self.assertEqual(stored, K.nnz)
        V = model.snapshot().V
        np.testing.assert_array_equal(V[-2], 0.)
        self.assertGreater(V[-1, 0], 0.)
        approx = model.solve(q, mass=15., weight=.5)
        self.assertAlmostEqual(float((15.*C*approx + .5*(K @ approx) - q).sum()), 0., places=10)

    def test_cache_extension_and_factor_invalidation(self):
        K, C, B = _chain()
        with patch.dict(os.environ, PCB_THERMAL_ROM_CACHE_MIB='8', PCB_THERMAL_ROM_DISK_MIB='0'):
            cache.clear()
            self.addCleanup(cache.clear)
            base = OnlineBasis(K, C)
            base.observe(np.linalg.solve(K.toarray(), B[:, 0]))
            key = 'online-test/' + cache.operator_key(K, C)
            first = base.snapshot()
            self.assertTrue(cache.put(key, cache.Entry(first, cache.column_keys(B), (0.,))))
            old = cache.get(key).basis
            model = OnlineBasis(K, C, previous=old)
            self.assertEqual(model.added_rank, 0)
            self.assertTrue(np.shares_memory(model.snapshot().V, old.V))
            with patch('coupled_basis.cho_factor', wraps=cho_factor) as factor:
                for j in range(2):
                    model.solve(B[:, j])
                self.assertEqual(factor.call_count, 1)
                x = np.linalg.solve(K.toarray(), B[:, 1])
                model.observe(x)
                np.testing.assert_allclose(model.solve(B[:, 1]), x, atol=1.e-11)
                self.assertEqual(factor.call_count, 2)
            self.assertEqual(model.added_rank, 1)
            saved = model.snapshot()
            self.assertTrue(model.observe(B[:, 0]))
            self.assertTrue(np.shares_memory(saved.V, model.snapshot().V))
            for a, expected in zip((saved.V, saved.Kr, saved.Cr), (first.V, first.Kr, first.Cr)):
                self.assertFalse(a.flags.writeable)
                np.testing.assert_array_equal(a[:expected.shape[0], :expected.shape[1]], expected)
            np.testing.assert_array_equal(old.V, first.V)

    def test_relative_deflation_and_limit(self):
        K, C, B = _chain()
        model = OnlineBasis(K, C, max_rank=3, rtol=1.e-7)
        self.assertTrue(model.observe(B[:, 0]))
        self.assertFalse(model.observe(1.e-12*(B[:, 0]+1.e-9*B[:, 1])))
        self.assertTrue(model.observe(1.e-12*(B[:, 0]+1.e-5*B[:, 1])))
        self.assertEqual(model.rank, 3)
        before = model.snapshot().V.copy()
        self.assertFalse(model.observe(C))
        np.testing.assert_array_equal(model.snapshot().V, before)
        constant = OnlineBasis(K, C, max_rank=1)
        self.assertFalse(constant.observe(B[:, 0]))
        self.assertEqual(constant.rank, 0)
        self.assertTrue(constant.observe(np.ones_like(C)))
        self.assertEqual(constant.rank, 1)

    def test_invalid_inputs(self):
        K, C, B = _chain()
        with self.assertRaises(ValueError):
            OnlineBasis(K, -C)
        with self.assertRaises(ValueError):
            OnlineBasis(sp.triu(K), C)
        model = OnlineBasis(K, C)
        for invalid in (B, C[:-1], C + np.nan):
            with self.assertRaises(ValueError):
                model.observe(invalid)
        model.observe(B[:, 0])
        with self.assertRaises(ValueError):
            model.solve(B[:, 0], mass=-1.)
        with self.assertRaises(ValueError):
            model.solve(B[:, 0], weight=0.)
        with self.assertRaises(ValueError):
            OnlineBasis(K, C, previous=model.snapshot(), max_rank=1)


if __name__ == '__main__':
    unittest.main()
