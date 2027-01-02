"""Portable native-session lifecycle oracle; no CUDA DLL is loaded."""
import unittest
from unittest.mock import patch
import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import spsolve
from adaptive import mixed_backend as mixed


def matrix(n=8, bump=0.):
    return sp.diags([-1., 2.1+bump, -1.], [-1,0,1],shape=(n,n),format='csr')


class FakeNamed:
    instances=[]
    fail=False
    def __init__(self,route,stats):
        assert route=='cudss'
        self.stats=stats
        self.slots={}
        self.closed=False
        self.closed_names=[]
        self.instances.append(self)
    def named_graph_matches(self,kind,a):
        old=self.slots.get(kind)
        return old is not None and mixed._same_graph(old,a)
    def close_named(self,kind):
        if self.slots.pop(kind,None) is not None:
            self.closed_names.append(kind)
    def solve_named(self,kind,a,b,stats):
        assert not self.closed
        assert kind in ('electric','thermal')
        if self.fail:
            raise RuntimeError('synthetic GPU failure')
        old=self.slots.get(kind)
        if old is None:
            stats['factors']+=1
        elif not mixed._same_graph(old,a):
            raise AssertionError('unretired changed pattern')
        elif np.array_equal(old.data,a.data):
            stats['reuse']+=1
        else:
            stats['factors']+=1
            stats['refactors']+=1
        self.slots[kind]=a.copy()
        assert len(self.slots)<=2
        return spsolve(a,b)
    def close(self):
        self.closed=True
        self.slots.clear()
        self.stats.update(observed_delta_mib=128,min_free_mib=4096)


class Retained(unittest.TestCase):
    def setUp(self):
        FakeNamed.instances=[]
        FakeNamed.fail=False
        self.patch=patch.object(mixed,'_gpu_session',FakeNamed)
        self.patch.start()
        self.addCleanup(self.patch.stop)
        self.backend=mixed.Backend('cudss',{'retain_cudss_slots':True})
        self.addCleanup(self.backend.close)

    def solve(self,a,kind):
        b=np.linspace(.2,1.,a.shape[0])
        f=self.backend.factor(a,kind=kind)
        try:
            x=f.solve(b)
            np.testing.assert_allclose(x,spsolve(a,b),rtol=1e-12,atol=1e-12)
        finally:
            f.close()

    def test_alternating_and_same_graph_update(self):
        a=matrix()
        b=matrix(10)
        self.solve(a,'thermal')
        self.solve(b,'electric')
        self.solve(a,'thermal')
        self.assertEqual(len(FakeNamed.instances),1)
        stats=self.backend.stats
        self.assertEqual(stats['thermal']['factors'],1)
        self.assertEqual(stats['thermal']['gpu']['main']['reuse'],1)
        self.assertEqual(stats['electric']['factors'],1)
        self.solve(matrix(10,.2),'electric')
        self.assertEqual(stats['electric']['gpu']['main']['refactors'],1)
        self.solve(matrix(12),'thermal')
        self.assertEqual(FakeNamed.instances[0].closed_names,['thermal'])
        self.assertEqual(len(FakeNamed.instances[0].slots),2)
        self.backend.close()
        self.assertTrue(FakeNamed.instances[0].closed)
        self.assertEqual(stats['thermal']['gpu']['observed_delta_mib'],128)
        self.assertEqual(stats['electric']['gpu']['min_free_mib'],4096)
        self.assertEqual(stats['retained_peak_observed_delta_mib'],128)
        self.assertEqual(stats['retained_min_free_mib'],4096)

    def test_failed_gpu_discards_cache_and_cpu_validates(self):
        self.solve(matrix(),'thermal')
        self.solve(matrix(10),'electric')
        FakeNamed.fail=True
        self.solve(matrix(),'thermal')
        self.assertTrue(FakeNamed.instances[0].closed)
        self.assertNotEqual(self.backend.stats['thermal']['actual'],'cudss')
        self.assertTrue(any('synthetic GPU failure' in s for s in self.backend.stats['thermal']['fallbacks']))

    def test_outer_rejection_discards_both_slots(self):
        self.solve(matrix(),'thermal')
        self.solve(matrix(10),'electric')
        original=FakeNamed.solve_named
        def wrong(self,kind,a,b,stats):
            return original(self,kind,a,b,stats)+.1
        with patch.object(FakeNamed,'solve_named',wrong):
            self.solve(matrix(),'thermal')
        self.assertTrue(FakeNamed.instances[0].closed)
        self.assertNotEqual(self.backend.stats['thermal']['actual'],'cudss')
        self.assertTrue(self.backend.stats['thermal']['fallbacks'])

    def test_vram_pressure_evicts_other_once(self):
        from electrical.cudss_backend import NoRoom
        self.solve(matrix(),'thermal')
        original=FakeNamed.solve_named
        def limited(self,kind,a,b,stats):
            if kind=='electric' and 'thermal' in self.slots:
                raise NoRoom('synthetic VRAM headroom')
            return original(self,kind,a,b,stats)
        with patch.object(FakeNamed,'solve_named',limited):
            self.solve(matrix(10),'electric')
        self.assertEqual(self.backend.stats['electric']['actual'],'cudss')
        self.assertEqual(self.backend.stats['retained_gpu_evictions'],1)
        self.assertEqual(set(FakeNamed.instances[0].slots),{'electric'})

    def test_named_phase_counters_do_not_require_legacy_main(self):
        from types import SimpleNamespace
        from electrical import cudss_backend as gpu
        owner = SimpleNamespace(stats={'experimental_extended':True},
                                monitor=SimpleNamespace(guard=lambda: None),
                                ds=SimpleNamespace(cudssExecute=None),
                                cu=SimpleNamespace(cudaDeviceSynchronize=None))
        thermal, electric = {}, {}
        with patch.object(gpu, 'call'), patch.object(gpu, 'monotonic', side_effect=[0., .25, 1., 1.5]):
            gpu.Slot(owner, timing_stats=thermal).phase(3)
            gpu.Slot(owner, timing_stats=electric).phase(3)
        self.assertEqual(thermal, {'analysis_seconds':.25})
        self.assertEqual(electric, {'analysis_seconds':.5})
        self.assertNotIn('main', owner.stats)

    def test_explicit_opt_in_default_legacy(self):
        x=mixed.Backend('cudss')
        self.assertFalse(x._retain_cudss_slots)
        x.close()


if __name__=='__main__':unittest.main(verbosity=2)
