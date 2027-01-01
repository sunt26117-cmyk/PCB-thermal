"""Exercise production Gerber import, two-way projection and implicit local steps."""
import json
import unittest

import numpy as np

import engine
from adaptive.hybrid_patch import CoupledPatch, geometry_patch, transfer
from signal_integrity.geometry import build
from verify_si_board_transient import artwork
from verify_si_geometry import payload


def example():
    d = artwork()
    d.update(ambient=25., local_hybrid=dict(bounds_mm=[.5, .2, 9.5, 3.9], net='A',
             source='JA_1', sink='JA_2', current_A=4., contact_mm=.35,
             pitch_mm=.36, electric_pitch_mm=.23, view=True, h=10., cut_C=25.,
             heaters=[dict(layer=0, bounds_mm=[4., .7, 6., 1.3], power_W=.05)]))
    return d


class HybridPatchTests(unittest.TestCase):
    def test_transfer(self):
        d = example()
        a = geometry_patch(d, build(d), d['local_hybrid'])
        sim = CoupledPatch(a, .36, electric_pitch=.23)
        M = sim.M
        np.testing.assert_allclose(M.sum(axis=0).A1, 1., atol=1.e-12, rtol=0)
        self.assertTrue((M.data > 0).all())
        self.assertFalse(M[~sim.heat.fill[0]].nnz)
        rng = np.random.default_rng(11)
        P, T = rng.random(M.shape[1]), rng.random(M.shape[0])
        self.assertAlmostEqual(float((M@P) @ T), float(P @ (M.T@T)), places=11)
        sim.heat.fill[:] = False
        with self.assertRaises(ValueError):
            transfer(sim.electric, sim.heat, 0)

    def test_dc_and_temperature(self):
        d = example()
        r = engine.run(d)['local_hybrid']
        json.dumps(r, allow_nan=False)
        self.assertGreater(r['iterations'], 1)
        self.assertGreater(r['peak_C'], 25.)
        self.assertLess(r['balance_W'], 1.e-9)
        self.assertLess(r['projection_error_W'], 1.e-12)
        self.assertAlmostEqual(max(r['electric']['voltage_V']), r['drop_V'])
        self.assertAlmostEqual(r['drop_V']*4, r['joule_W'], places=10)
        # The file origin is (10, 20), whereas local pin and mesh coordinates start at zero.
        self.assertAlmostEqual(min(x for x, _ in r['thermal']['xy']), .5)
        # The backing under a single foil must participate.
        self.assertGreater(r['heat_capacity_J_K'], 9*3.7*.0015*1.6)
        d['local_hybrid']['cut_C'] = 50.
        r2 = engine.run(d)['local_hybrid']
        self.assertTrue(r2['geometry_reused'])
        self.assertGreater(r2['joule_W'], r['joule_W']*1.05)

    def test_time(self):
        d = example()
        results = []
        for n in (2, 4, 8):
            d['local_hybrid'].update(steps=n, dt_s=.2/n)
            r = engine.run(d)['local_hybrid']
            results.append(r['peak_C'])
            self.assertEqual(len(r['history']), n)
            self.assertLess(max(t['balance_W'] for t in r['history']), 1.e-9)
            self.assertGreater(r['storage_W'], 0.)
        self.assertLess(abs(results[2]-results[1]), abs(results[1]-results[0]))

    def test_unlabelled_thermal(self):
        d = payload()
        d.update(cu=[35,35], plate=20, thick=1.6, parts={},
                 local_hybrid=dict(bounds_mm=[.5,.5,6.5,3.5], pitch_mm=.3,
                                   heaters=[dict(layer=0, bounds_mm=[1,1,3,3], power_W=.1)]))
        r = engine.run(d)['local_hybrid']
        self.assertEqual(r['vias'], 1)
        self.assertEqual(r['electric_nodes'], 0)
        self.assertGreater(r['peak_C'], 25.)
        d['local_hybrid']['bounds_mm'][0] = 2.
        with self.assertRaisesRegex(ValueError, '钻孔'):
            engine.run(d)

    def test_mapped_cut(self):
        d = example()
        prof = dict(x=[1, 2, 4], y=[1, 3], bottom=[[31, 32, 34]], top=[[35, 36, 38]],
                    left=[[31, 35]], right=[[34, 38]])
        d['local_hybrid'] = dict(bounds_mm=[1,1,4,3], cut_profile=prof, view=True)
        r = engine.run(d)['local_hybrid']
        self.assertTrue(r['mapped_cut'])
        self.assertEqual(r['surface_boundary']['mode'], 'manual')
        self.assertTrue(any('仅约束切边' in w for w in r['warnings']))
        self.assertIsNone(r['cut_C'])
        v = np.asarray(r['thermal']['temperature_C'])[0]
        x, y = np.asarray(r['thermal']['xy']).T
        fixed = (x == 1) | (x == 4) | (y == 1) | (y == 3)
        np.testing.assert_allclose(v[fixed], (28+x+2*y)[fixed])
        for change in [dict(dt_s=.2), dict(cut_C=25.), dict(cut_profile=dict(prof, right=[[99,38]]))]:
            with self.assertRaises(ValueError):
                engine.run(dict(d, local_hybrid={**d['local_hybrid'], **change}))

    def test_surface_boundary(self):
        d = example()
        # Half of the pad falls inside the window. No other sink or source.
        surface = dict(top=0., bottom=0., pads=[[1, 1., 2., 2., 1., 1000.]])
        d['local_hybrid'] = dict(bounds_mm=[1,1,4,3], cut_C=35., project_surface=surface)
        r = engine.run(d)['local_hybrid']
        self.assertEqual(r['surface_boundary']['mode'], 'project')
        self.assertAlmostEqual(r['surface_boundary']['tim_W_K'], .001)
        self.assertGreater(r['tim_W'], 0.)
        self.assertAlmostEqual(r['cut_W'] + r['tim_W'], 0.)
        self.assertAlmostEqual(r['convection_W'], 0.)
        surface.update(bottom=200., pads=[])
        r = engine.run(d)['local_hybrid']
        self.assertGreater(r['convection_W'], 0.)
        self.assertAlmostEqual(r['tim_W'], 0.)
        with self.assertRaisesRegex(ValueError, '不支持外壳'):
            engine.run(dict(d, environment={'mode':'metal'}))
        for unsupported in [dict(environment={'mode':'metal'}), dict(radiation=True),
                            dict(heatsinkBlocks=[dict(dynamic=True, pads=[[1,1,2,2,1,1000]])])]:
            d['local_hybrid']['project_surface'] = dict(surface, **unsupported)
            with self.assertRaisesRegex(ValueError, '不支持'):
                engine.run(d)

    def test_invalid(self):
        for change in [dict(bounds_mm=[0,0,1,1]), dict(net='missing'),
                       dict(source='JA_2'), dict(net=None), dict(steps=2), dict(dt_s=0.),
                       dict(heaters=[dict(layer=2, bounds_mm=[1,1,2,2], power_W=1.)])]:
            d = example()
            d['local_hybrid'].update(change)
            with self.assertRaises(ValueError):
                engine.run(d)
        with self.assertRaises(ValueError):
            engine.run(dict(example(), electrical={'enabled': True}))
        with self.assertRaises(ValueError):
            engine.run(dict(example(), signal_integrity={'action': 'inspect'}))


if __name__ == '__main__':
    unittest.main(verbosity=2)
