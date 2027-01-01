"""Power-only reuse must match an independently rebuilt mixed thermal mesh."""
import os
import unittest
from unittest.mock import patch

import numpy as np

from adaptive import mixed_primary as primary
import thermal_rom_cache as cache
from verify_mixed_primary import _project


def _thermal():
    d, _ = _project(electric=False)
    d.update(thermal_rom=dict(enabled=True))
    return d


class VerifiedPowerReuse(unittest.TestCase):
    def setUp(self):
        env = patch.dict(os.environ, PCB_THERMAL_NATIVE_64BIT='1',
                         PCB_THERMAL_ROM_CACHE_MIB='16', PCB_THERMAL_ROM_DISK_MIB='0')
        env.start()
        self.addCleanup(env.stop)
        self.reset()
        self.addCleanup(self.reset)

    @staticmethod
    def reset():
        primary._worker.last = None
        cache.clear()

    def test_weighted_pad_reuse_and_independent_rebuild(self):
        d = _thermal()
        d['sources'][0][1] = 2
        d['sourcePads'] = dict(Q=[dict(dx=x, dy=0., w=.4, h=.65, weight=w)
                                  for x, w in [(-.25, 1.), (.25, 3.)]])
        d['sources'].append(['R', 2, 10., 5., 1., 1., .01])
        d['sources'].append(['S', 1, 10., 5., 1., 1., .01])
        initial = primary.run(d)
        d['sources'][0][6] = .06
        warm = primary.run(d)
        self.assertTrue(warm['mixed_mesh']['mesh_reused'])
        self.assertEqual(warm['thermal_rom']['status'], 'hit')
        self.assertEqual(initial['ports'][0]['power_W'], .05)
        self.assertEqual(warm['ports'][0]['power_W'], .06)
        saved = primary._worker.last[1]
        self.assertEqual([k for k, _, _ in saved.case.sources], [1, 1, 1, 0])
        np.testing.assert_allclose([w for _, _, w in saved.case.sources], [.015, .045, .01, .01])
        self.reset()
        cold = primary.run(d)
        fresh = primary._worker.last[1]
        self.assertFalse(cold['mixed_mesh']['mesh_reused'])
        self.assertEqual(warm['ports'], cold['ports'])
        self.assertEqual(warm['mixed_mesh']['thermal'], cold['mixed_mesh']['thermal'])
        self.assertEqual(warm['auto_hybrid']['windows'][0]['heated_sources'],
                         cold['auto_hybrid']['windows'][0]['heated_sources'])
        np.testing.assert_array_equal(saved.base, fresh.base)
        np.testing.assert_array_equal(saved.unit, fresh.unit)
        np.testing.assert_array_equal(saved.heat.C, fresh.heat.C)
        self.assertEqual((saved.heat.K - fresh.heat.K).nnz, 0)
        np.testing.assert_allclose(warm['steady'], cold['steady'], atol=1.e-11, rtol=0.)

    def test_new_target_or_pitch_forces_rebuild(self):
        d = _thermal()
        first = primary.run(d)['mixed_mesh']
        d['sources'][0][6] = .065
        changed = primary.run(d)['mixed_mesh']
        self.assertEqual(first['pitch_mm'], changed['pitch_mm'])
        self.assertFalse(changed['mesh_reused'])
        self.assertNotEqual(first['thermal_nodes'], changed['thermal_nodes'])
        d['sources'][0][6] = .25
        strong = primary.run(d)['mixed_mesh']
        self.assertFalse(strong['mesh_reused'])
        self.assertNotEqual(changed['nominal_pitch_mm'], strong['nominal_pitch_mm'])

    def test_activation_and_validation(self):
        d = _thermal()
        d['sources'].append(['R', 1, 10., 5., 1., 1., 0.])
        primary.run(d)
        # Overlap leaves the target grid unchanged. The heated trace set
        # nevertheless depends on which footprint pieces are powered.
        d['sources'][1][6] = .001
        self.assertFalse(primary.run(d)['mixed_mesh']['mesh_reused'])
        d['sources'][1][6] = -1.
        with self.assertRaisesRegex(ValueError, '功率'):
            primary.run(d)

    def test_local_fallback_is_visible(self):
        d = _thermal()
        d['environment'] = dict(mode='metal')
        response = primary.dispatch(d, lambda: {'legacy': True})
        self.assertTrue(response['legacy'])
        self.assertFalse(response['thermal_rom']['active'])
        self.assertEqual(response['thermal_rom']['status'], 'fallback')

    def test_opt_in_only_and_geometry_key(self):
        for settings in (dict(thermal_rom=dict(enabled=False)),
                         dict(hybrid_quality='balanced'), dict(nonlinear=dict(enabled=True))):
            with self.subTest(settings=settings):
                d = dict(_thermal(), **settings)
                primary.run(d)
                d['sources'][0][6] = .06
                self.assertFalse(primary.run(d)['mixed_mesh']['mesh_reused'])
        d = _thermal()
        primary.run(d)
        d['sources'][0][2] += .1
        self.assertFalse(primary.run(d)['mixed_mesh']['mesh_reused'])


if __name__ == '__main__':
    unittest.main()
