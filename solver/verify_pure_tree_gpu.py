"""Portable integration tests for explicit whole-board legacy pure tree route.
A mock linear solver demonstrates routing and unchanged deferred flux equations,
not native GPU admission or performance. Actual native Windows tests required.
"""
import unittest
from unittest.mock import patch
import numpy as np
from scipy.sparse.linalg import spsolve
import engine
from electrical import transient_backend
from verify_thermal_board import small

class MockBackend:
    instances=[]
    def __init__(self, data, eligible, *, quadtree=False):
        assert eligible and quadtree and data['electrical']['transient_backend']=='gpu'
        self.enabled=True
        self.cpu_fallback=None
        self.stats=dict(requested='gpu',actual='gpu',gpu_calls=0,cpu_calls=0)
        self.closed=False
        self.instances.append(self)
    def try_gpu(self, a,b,border,probe,*,stage=None):
        assert not self.closed and border==0
        if probe:
            self.stats['cpu_calls']+=1
            return None
        self.stats['gpu_calls']+=1
        return np.asarray(spsolve(a,b)).reshape(-1)
    def close(self):self.closed=True

class DeclinedBackend(MockBackend):
    def __init__(self,*a,**kw):
        super().__init__(*a,**kw)
        self.enabled=False
        self.stats.update(actual='cpu',fallback='synthetic resource refusal')
    def try_gpu(self,a,b,border,probe,**kw):
        self.stats['cpu_calls']+=1
        return None
    def fallback_stats(self):return None

class PureTreeGPU(unittest.TestCase):
    def project(self,mode):
        d=small()
        d.update(environment={'mode':'bare'},runMode=mode,fields=False,hybrid_primary=False)
        return d
    def parity(self,a,b):
        self.assertEqual(a['refinement_status'], 'quadtree')
        self.assertEqual(b['refinement_status'], 'quadtree')
        for key in ('steady','t','z'):
            np.testing.assert_allclose(a[key],b[key],rtol=1.e-8,atol=1.e-7)
        self.assertAlmostEqual(a['peak_ref_C'],b['peak_ref_C'],places=7)
        self.assertLess(abs(b['balance']),1.e-8)
        self.assertFalse(b['nonlinearMode'])
    def test_explicit_steady_and_pulse(self):
        for mode in ('steady','pulse'):
            with self.subTest(mode=mode):
                d=self.project(mode);base=engine.run(d)
                MockBackend.instances=[]
                with patch.object(transient_backend,'TransientBackend',MockBackend):
                    r=engine.run(dict(d,pure_thermal_backend='cudss_tree'))
                self.parity(base,r)
                info=r['pure_thermal_backend'];self.assertTrue(info['eligible'])
                self.assertGreater(info['tree_backend']['gpu_calls'],0)
                self.assertTrue(all(x.closed for x in MockBackend.instances))
    def test_decline_cpu_and_no_geometry_change(self):
        d=self.project('pulse');base=engine.run(d)
        with patch.object(transient_backend,'TransientBackend',DeclinedBackend):
            r=engine.run(dict(d,pure_thermal_backend='cudss_tree'))
        self.parity(base,r)
        self.assertEqual(r['pure_thermal_backend']['tree_backend']['actual'],'cpu')
        self.assertGreater(r['pure_thermal_backend']['tree_backend']['cpu_calls'],0)
    def test_regular_grid_and_shell_do_not_attempt(self):
        for d in (dict(self.project('steady'),submodel={}),small()):
            with patch.object(transient_backend,'TransientBackend',side_effect=AssertionError('unexpected GPU')):
                r=engine.run(dict(d,pure_thermal_backend='cudss_tree'))
            self.assertFalse(r['pure_thermal_backend']['eligible'])
    def test_actual_size_or_platform_guard(self):
        d=self.project('steady');base=engine.run(d)
        r=engine.run(dict(d,pure_thermal_backend='cudss_tree'))
        self.parity(base,r)
        stats=r['pure_thermal_backend']['tree_backend']
        self.assertEqual(stats['actual'],'cpu')
        self.assertEqual(stats['gpu_calls'],0)
        self.assertIn(stats['fallback'],('native_windows_x64_required','outside_validated_size_range',
                                        'disabled_by_environment','no visible CUDA device (CUDA_VISIBLE_DEVICES)'))
    def test_fine_board_selection_preserves_matrix(self):
        from adaptive import coupled, mixed_backend
        from verify_pure_regular_gpu import Session
        d=self.project('steady')
        denied=dict(candidate_nodes=100,reference_nodes=101,reason='fixture_density_guard')
        with patch.object(coupled,'prepare',return_value=(None,denied)):
            base=engine.run(d)
            with patch.object(mixed_backend,'_gpu_session',Session):
                r=engine.run(dict(d,pure_thermal_backend='cudss_tree'))
        self.assertEqual(base['refinement_status'],'full_fine')
        self.assertEqual(r['refinement_status'],'full_fine')
        np.testing.assert_allclose(base['steady'],r['steady'],rtol=1.e-10,atol=1.e-9)
        self.assertEqual(r['pure_thermal_backend']['requested_mesh'],'quadtree')
        self.assertEqual(r['pure_thermal_backend']['backend']['thermal']['actual'],'cudss')
    def test_window_fallback_is_explicit(self):
        d=self.project('steady');d['submodel'].update(margin_mm=.5)
        with patch.object(transient_backend,'TransientBackend',side_effect=AssertionError('unexpected GPU')):
            r=engine.run(dict(d,pure_thermal_backend='cudss_tree'))
        self.assertFalse(r['pure_thermal_backend']['eligible'])
        self.assertEqual(r['pure_thermal_backend']['reason'],'local_window_owns_solver')

if __name__=='__main__':unittest.main(verbosity=2)
