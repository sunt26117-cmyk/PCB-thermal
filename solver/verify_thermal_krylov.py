"""Small independent checks for the linear thermal rational Krylov basis."""
import unittest
from unittest.mock import patch

import numpy as np
import scipy.sparse as sp

from pcbthermal import fvm
from thermal_krylov import build_basis


def _chain():
    """Grounded 1-D conductor with irregular capacity and two heaters."""
    n = 113
    D = sp.diags([-np.ones(n-1), np.ones(n-1)], [0, 1], shape=(n-1, n))
    K = D.T @ sp.diags(np.geomspace(.1, 10., n-1)) @ D + .005 * sp.eye(n)
    C = np.linspace(.05, 1., n)
    C[[2, 3, 45, 46, 52, 99, 111]] = 0.
    B = np.zeros((n, 2))
    B[[2, 3], 0] = [.75, .25]
    B[-4, 1] = 1.
    return K.tocsr(), C, B


class ThermalKrylov(unittest.TestCase):
    def test_interpolation_and_deflation(self):
        K, C, B = _chain()
        sources = np.column_stack((B, B[:, 0], B.mean(axis=1), np.zeros(len(C))))
        basis = build_basis(K, sp.diags(C), sp.csr_matrix(sources), [.1, 1., 1., 100.], max_rank=9)
        stats = basis.stats
        self.assertEqual(stats['shifts'], [0., .1, 1., 100.])
        self.assertEqual(stats['factorizations'], 4)
        self.assertEqual(stats['rhs_solves'], 20)
        self.assertEqual(stats['deflated'], 12)
        self.assertEqual(basis.rank, 9)
        V = basis.V
        self.assertTrue(V.flags.f_contiguous and V.flags.owndata)
        self.assertEqual(basis.nbytes, 8 * (V.size + 2*basis.rank**2))
        np.testing.assert_allclose(V.T @ V, np.eye(basis.rank), atol=1.e-13)
        np.testing.assert_allclose(V.T @ (K @ V), basis.Kr, atol=1.e-13)
        np.testing.assert_allclose(V.T @ (C[:, None] * V), basis.Cr, atol=1.e-13)
        self.assertGreater(np.min(np.linalg.eigvalsh(basis.Kr)), 0)
        self.assertGreaterEqual(np.min(np.linalg.eigvalsh(basis.Cr)), -1.e-13)
        for s in stats['shifts']:
            expected = np.linalg.solve(K.toarray() + np.diag(s*C), B)
            reduced = V @ np.linalg.solve(basis.Kr + s*basis.Cr, V.T @ B)
            np.testing.assert_allclose(reduced, expected, atol=1.e-11, rtol=1.e-11)

    def test_incremental_source_and_shift(self):
        K, C, B = _chain()
        shifts = [0., .02, .2, 2., 20.]
        first = build_basis(K, C, B[:, 0], shifts)
        saved = tuple(a.copy() for a in (first.V, first.Kr, first.Cr))
        for a in (first.V, first.Kr, first.Cr):
            a.setflags(write=False)
        extended = build_basis(K, C, B[:, 1], shifts, previous=first)
        for a, old in zip((extended.V, extended.Kr, extended.Cr), saved):
            np.testing.assert_array_equal(a[:old.shape[0], :old.shape[1]], old)
        self.assertEqual(extended.stats['rhs_solves'], len(shifts))
        self.assertEqual(extended.stats['balance_rank'], 0)
        self.assertEqual(extended.stats['added_rank'], len(shifts))
        extra = build_basis(K, C, B, [100.], previous=extended)
        self.assertEqual(extra.stats['factorizations'], 1)
        self.assertEqual(extra.stats['rhs_solves'], 2)
        fresh = build_basis(K, C, B, shifts + [100.])
        self.assertEqual(extra.rank, fresh.rank)
        np.testing.assert_allclose(extra.V @ extra.V.T, fresh.V @ fresh.V.T, atol=2.e-10)
        repeated = build_basis(K, C, B, shifts, previous=extra, max_rank=extra.rank)
        self.assertEqual(repeated.stats['added_rank'], 0)
        np.testing.assert_array_equal(repeated.V, extra.V)

    def test_pulse_and_discrete_balance(self):
        K, C, B = _chain()
        # Append pinned voids with zero C and one powered algebraic node.
        K = sp.block_diag([K, sp.eye(3)], format='csc')
        B = np.vstack((B, np.zeros((3, 2))))
        B[-1, 0] = .1
        C = np.r_[C, 0., 0., 0.]
        basis = build_basis(K, C, B, np.geomspace(.01, 100., 11))
        V = basis.V
        np.testing.assert_array_equal(V[-3:-1], 0.)
        self.assertGreater(V[-1, 0], 0.)
        temp = np.zeros(len(C))
        reduced = np.zeros(basis.rank)
        error = peak = 0.
        for dt, count, power in [(.01, 60, (4., 2.)), (.12, 50, (0., 2.)),
                                 (1., 68, (2.5, 3.)), (1., 40, (0., 0.))]:
            full_step = K.toarray() + np.diag(C/dt)
            red_step = basis.Kr + basis.Cr/dt
            q = B @ power
            for _ in range(count):
                temp = np.linalg.solve(full_step, q + C/dt * temp)
                old = V @ reduced
                reduced = np.linalg.solve(red_step, V.T @ q + basis.Cr @ reduced/dt)
                rise = V @ reduced
                balance = C @ (rise - old)/dt + (K @ rise).sum() - q.sum()
                self.assertLess(abs(balance), 1.e-10)
                peak = max(peak, np.max(np.abs(temp)))
                error = max(error, np.max(np.abs(rise - temp)))
        self.assertLess(error/peak, .01)

    def test_static_descriptor(self):
        K, C, B = _chain()
        basis = build_basis(K, C*0., B, [0., .1, 1., 10.])
        self.assertEqual(basis.rank, 3)
        np.testing.assert_array_equal(basis.Cr, 0.)

    def test_failure_releases_factor(self):
        K, C, B = _chain()
        factor = unittest.mock.Mock(wraps=sp.linalg.splu(K.tocsc()))
        factor.solve_tagged = None
        factor.close = unittest.mock.Mock()
        with patch.object(fvm, 'lu_factor', return_value=factor):
            with self.assertRaisesRegex(ValueError, 'max_rank'):
                build_basis(K, C, B, [0.], max_rank=2)
        factor.close.assert_called_once()

    def test_invalid_inputs(self):
        K, C, B = _chain()
        with self.assertRaisesRegex(ValueError, 'symmetric'):
            build_basis(sp.triu(K), C, B, [0.])
        with self.assertRaisesRegex(ValueError, 'diagonal'):
            build_basis(K, K, B, [0.])
        with self.assertRaisesRegex(ValueError, 'capacity'):
            build_basis(K, -C, B, [0.])
        for shifts in ([-1.], [np.inf], [np.nan]):
            with self.assertRaisesRegex(ValueError, 'shifts'):
                build_basis(K, C, B, shifts)


if __name__ == '__main__':
    unittest.main()
