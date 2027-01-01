"""Small deterministic counterexamples. Memory snapshots are synthetic, operators are real."""
import unittest
from contextlib import closing, ExitStack
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from scipy import sparse
from adaptive.boundaries import FrozenFactor
from adaptive import mixed_backend
from pcbthermal import memory, pressure

M = 1 << 20


class GrowthBudget(unittest.TestCase):
    def setUp(self):
        stack = ExitStack()
        self.addCleanup(stack.close)
        self.rss = stack.enter_context(patch.object(memory, 'process_rss_bytes', return_value=1022*M))
        self.available = stack.enter_context(patch.object(memory, 'desktop_available_bytes', return_value=1280*M))
        self.cap = stack.enter_context(patch.object(memory, 'limit_bytes', return_value=8*1024*M))
        self.release = stack.enter_context(patch.object(pressure, 'release_optional_caches', return_value={}))

    def test_original_border_rejection(self):
        # Star fill costs far more than headroom. The original code counted
        # 1022 MiB twice and rejected even the small diagonal fallback.
        n = 100001
        link = sparse.csr_matrix(np.full((n-1,1), -.001))
        a = sparse.bmat([[2*sparse.eye(n-1), link], [link.T, sparse.csr_matrix([[101.]])]], format='csc')
        with closing(FrozenFactor(SimpleNamespace(iterative=True),1)) as factor:
            exact = np.linspace(.5,1.5,n)
            b = a @ exact
            x = factor.solve(a,b,None)
            self.assertEqual(factor.cg_info['fallback'],'high_degree_border')
            self.assertEqual(factor.cg_info['method'],'jacobi')
            np.testing.assert_allclose(x,exact,atol=1e-8,rtol=0)
            self.assertLess(np.linalg.norm(b-a@x),1e-10*(1+np.linalg.norm(b)))
        self.release.assert_not_called()

    def test_both_limits_and_single_read(self):
        self.available.side_effect = [1280*M, 1280*M, 1280*M, 1280*M]
        ok, s = memory.check_desktop_growth('test',1024*M)
        self.assertTrue(ok)
        self.assertEqual(s['required_bytes'],2046*M)
        self.assertEqual(s['budget_bytes'],2046*M)
        self.assertEqual(self.available.call_count,1)
        self.assertFalse(memory.check_desktop_growth('test',1024*M+1)[0])
        self.cap.return_value=1100*M
        self.assertTrue(memory.check_desktop_growth('test',78*M)[0])
        self.assertFalse(memory.check_desktop_growth('test',78*M+1)[0])
        self.assertEqual(self.available.call_count,4)

    def test_no_credit_for_unknown_ram_or_beyond_address_limit(self):
        self.available.return_value = None
        self.assertFalse(memory.check_desktop_growth('test', 6_400_000_001-1022*M)[0])
        self.available.return_value = 8*1024*M
        with patch.object(np, 'intp', np.int32):
            self.assertTrue(memory.check_desktop_growth('test', 1_600_000_000-1022*M)[0])
            self.assertFalse(memory.check_desktop_growth('test', 1_600_000_001-1022*M)[0])

    def test_static_and_mixed(self):
        self.assertFalse(memory.check_desktop_budget('hybrid_mesh',1100*M)[0])
        with self.assertRaises(MemoryError):
            mixed_backend._check_total('layer_nodes',1100*M)
        mixed_backend._budget('pyamg',120*M)
        with self.assertRaises(MemoryError):
            mixed_backend._budget('pyamg',1024*M+1)

    def test_actual_reclaim_only(self):
        self.rss.side_effect=[1022*M,940*M]
        self.cap.return_value=1100*M
        ok, data = memory.check_desktop_growth('test',150*M,reclaim=True)
        self.assertTrue(ok)
        self.assertEqual(data['required_bytes'],1090*M)
        self.release.assert_called_once()

    def test_persistent_shortfall(self):
        self.available.return_value=M
        ok, data=memory.check_desktop_growth('test',M,reclaim=True)
        self.assertFalse(ok)
        self.assertEqual(data['growth_bytes'],M)
        self.release.assert_called_once()
        self.assertEqual(self.available.call_count,2)

    def test_small_border_requires_storage_even_for_trial(self):
        self.available.return_value=100
        a=sparse.eye(6,format='csc')
        with closing(FrozenFactor(SimpleNamespace(iterative=True),1)) as f, \
                patch('adaptive.coupled.JacobiCG',side_effect=AssertionError('unsafe allocation')):
            with self.assertRaises(memory.MemoryGuardError):
                f._cg_once(a,np.ones(6),None,trial=True)


if __name__ == '__main__':
    unittest.main(verbosity=2)
