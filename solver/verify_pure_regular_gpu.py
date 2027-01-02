"""Explicit isolated pure regular GPU route: portable engine parity tests.

Native verification requires Windows and a trusted CUDA runtime. The mock
does not prove GPU performance. This test protects the physical engine path,
not the device library implementation.
"""
import unittest
from unittest.mock import patch
import numpy as np
from scipy.sparse.linalg import spsolve
import engine
from adaptive import mixed_backend
from verify_submodel import _base_payload


class Session:
    opened=[]
    def __init__(self,route,stats):
        assert route=='cudss'
        self.main=stats['main']
        self.closed=False
        self.opened.append(self)
    def solve(self,a,b,probe):
        assert not self.closed and not probe
        self.main['factors']+=1
        return spsolve(a,b)
    def close(self):
        self.closed=True


def project(mode='steady'):
    d=_base_payload(width=8,height=6,cell=1.,run_mode=mode,heat=.1,cool=.02,steps=4)
    d['sources']=[['Q',1,4.,3.,1.,1.,.25]]
    d['probes']=[['P',1,4.,3.,1.,1.]]
    d['fields']=False
    return d


class PureRegularGPU(unittest.TestCase):
    def parity(self,a,b):
        for key in ('steady','t','z'):
            np.testing.assert_allclose(a[key],b[key],rtol=1.e-10,atol=1.e-9)
        self.assertAlmostEqual(a['peak_ref_C'],b['peak_ref_C'],places=8)
        self.assertLess(abs(b['balance']),1.e-8)

    def test_explicit_steady_and_pulse(self):
        for mode in ('steady','pulse'):
            with self.subTest(mode=mode):
                d=project(mode)
                base=engine.run(d)
                self.assertNotIn('pure_thermal_backend',base)
                Session.opened=[]
                with patch.object(mixed_backend,'_gpu_session',Session):
                    result=engine.run(dict(d,pure_thermal_backend='cudss'))
                self.parity(base,result)
                info=result['pure_thermal_backend']
                self.assertTrue(info['eligible'])
                self.assertEqual(info['backend']['thermal']['actual'],'cudss')
                self.assertGreater(info['backend']['thermal']['calls'],0)
                self.assertTrue(Session.opened and all(x.closed for x in Session.opened))

    def test_unsupported_mode_reports_never_attempted(self):
        d=project()
        d['mode']='unit'
        base=engine.run(d)
        with patch.object(mixed_backend,'_gpu_session',side_effect=AssertionError('unexpected GPU opening')):
            result=engine.run(dict(d,pure_thermal_backend='cudss'))
        self.parity(base,result)
        info=result['pure_thermal_backend']
        self.assertFalse(info['eligible'])
        self.assertEqual(info['reason'],'unsupported_thermal_mode')
        self.assertNotIn('backend',info)

    def test_real_failure_retains_cpu_equation(self):
        d=project('pulse')
        base=engine.run(d)
        with patch.object(mixed_backend,'_gpu_session',side_effect=RuntimeError('synthetic GPU failure')):
            result=engine.run(dict(d,pure_thermal_backend='cudss'))
        self.parity(base,result)
        stats=result['pure_thermal_backend']['backend']['thermal']
        self.assertNotEqual(stats['actual'],'cudss')
        self.assertTrue(any('synthetic GPU failure' in x for x in stats['fallbacks']))

if __name__=='__main__':unittest.main(verbosity=2)
