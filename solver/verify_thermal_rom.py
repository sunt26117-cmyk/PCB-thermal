"""Offline integration checks for engine.run with the opt-in linear thermal ROM."""
from copy import deepcopy
import os
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

import engine
import thermal_rom
import thermal_rom_cache as cache
from verify_submodel import _base_payload, _gerber_rect, _make_outline_gerber, _wrap_gerber


class ThermalROM(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        env = patch.dict(os.environ, PCB_THERMAL_ROM_CACHE_DIR=temp.name,
                         PCB_THERMAL_ROM_CACHE_MIB='4', PCB_THERMAL_ROM_DISK_MIB='8')
        env.start()
        self.addCleanup(env.stop)
        self.addCleanup(cache.clear)
        cache.clear()
        self.req = _base_payload(width=16, height=12, cu=[35, 35], cell=1., heat=2., cool=.4)
        self.req.update(fields=True, snapshotStep=.15,
                        sources=[['Q1', 1, 5, 6, 4, 4, .65], ['Q2', 2, 12, 6, 3, 3, .3]],
                        probes=[['P1', 1, 5, 6, 2, 2], ['P2', 2, 12, 6, 2, 2]])

    def compare(self, status, **kw):
        req = dict(self.req, **kw)
        full = engine.run(deepcopy(req))
        a = np.frombuffer(engine.LAST_FIELD_BYTES, np.float32)
        reduced = engine.run(dict(deepcopy(req), thermal_rom={'enabled': True}))
        b = np.frombuffer(engine.LAST_FIELD_BYTES, np.float32)
        diag = reduced['thermal_rom']
        self.assertEqual(diag['status'], status, diag)
        self.assertEqual(diag['active'], status != 'fallback')
        self.assertEqual(reduced['moment_times_s'], full['moment_times_s'])
        self.assertEqual(reduced['fields_meta'], full['fields_meta'])
        np.testing.assert_array_equal(full['t'], reduced['t'])
        np.testing.assert_allclose(reduced['steady'], full['steady'], rtol=1e-8, atol=1e-9)
        self.assertLess(reduced['residual_W'], 1e-8)
        self.assertLess(reduced['balance'], 1e-8)
        if req['runMode'] == 'pulse':
            self.assertLess(reduced['transient_balance_W'], 1e-8)
            for name in ['aux', 'z']:
                trace = np.array(full[name])
                if trace.size:
                    np.testing.assert_array_less(abs(trace-reduced[name]).max(0),
                                                 .01*abs(trace).max(0)+1.e-10)
        fields = full['fields_meta']['moments']
        diff = abs(a-b).reshape(fields, -1).max(axis=1)
        np.testing.assert_array_less(diff, .01*abs(a).reshape(fields, -1).max(axis=1)+1e-8)
        return diag

    def test_incremental_and_changed_load(self):
        q1, q2 = self.req['sources']
        cold = self.compare('built', sources=[q1])
        extended = self.compare('extended')
        self.assertEqual(extended['training']['previous_rank'], cold['rank'])
        self.assertEqual(extended['training']['source_columns'], 1)
        self.assertEqual(extended['training']['rhs_solves'], len(extended['training']['shifts']))
        q2[-1] = 1.
        q1[0] = 'renamed'
        with patch('thermal_rom.build_basis', side_effect=AssertionError('unexpected training')):
            hit = self.compare('hit', sources=[q2, q1], probes=self.req['probes'][::-1])
            self.assertEqual(hit['cache'], 'memory')
            self.compare('hit', sources=[q1], cool=0., heat=1.)
            cache.clear()
            self.assertEqual(self.compare('hit', mode='unit')['cache'], 'disk')
        q1[2] += 2.
        self.assertEqual(self.compare('extended')['new_ports'], 1)

    def test_boundaries_capacity_and_steady(self):
        self.compare('built', runMode='steady')
        self.compare('hit', runMode='steady', mode='unit')
        self.compare('built', runMode='steady', top=15.)
        self.compare('built')
        self.compare('built', cp=900.)
        self.compare('built', packages={'Q1': [[.8, .01], [1.1, .03]]})

    def test_shared_shell(self):
        env = dict(mode='metal', length=30., width=24., height=12., wall=1.,
                   density=2700., specific=900., conductivity=200., inside=8., outside=15.)
        self.compare('built', environment=env)
        self.compare('hit', environment=env)

    def test_regular_gerber_power_refresh(self):
        rect = _wrap_gerber([_gerber_rect(.1, .1, 15.9, 11.9)])
        req = dict(self.req, thermal_rom={'enabled': True}, runMode='steady',
                   edge=dict(name='edge.gko', text=_make_outline_gerber([(0,0),(16,0),(16,12),(0,12)])),
                   files=[dict(name=f, text=rect) for f in ('top.gtl','bottom.gbl')])
        with patch.dict(os.environ, PCB_THERMAL_NATIVE_64BIT='1'):
            initial = engine.run(req)
            req['sources'][0][-1] = 1.
            warm = engine.run(req)
            self.assertTrue(warm['thermal_rom']['mesh_reused'])
            self.assertEqual(initial['ports'][0]['power_W'], .65)
            self.assertEqual(warm['ports'][0]['power_W'], 1.)
            ref = engine.run(dict(req, thermal_rom={}))
            np.testing.assert_allclose(warm['steady'], ref['steady'], rtol=1.e-8)
            req['top'] += 2
            changed = engine.run(req)
            self.assertFalse(changed['thermal_rom']['mesh_reused'])
            self.assertEqual(changed['thermal_rom']['status'], 'built')
            req['sources'][0][-1] = -1.
            with self.assertRaises(ValueError):
                engine.run(req)

    def test_refusal_does_not_publish_or_corrupt(self):
        with patch.object(thermal_rom, '_MAX_SAMPLE_PCT', 0.):
            self.compare('fallback')
        self.assertEqual(cache.cache_info()['puts'], 0)
        self.compare('built', sources=self.req['sources'][:1])
        with patch.object(thermal_rom, '_MAX_RANK', 2):
            self.compare('fallback')
        self.compare('hit', sources=self.req['sources'][:1])
        self.compare('fallback', nonlinear={'enabled': True})
        self.assertEqual(cache.cache_info()['puts'], 1)


if __name__ == '__main__':
    unittest.main()
