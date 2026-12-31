"""Production-route checks for load-derived local meshes and size guards."""
import json
import unittest
from unittest.mock import patch

import numpy as np

import engine
from adaptive.hybrid_grading import targets
from adaptive.hybrid_patch import geometry_patch
from signal_integrity.geometry import build
from verify_hybrid_patch import example
from verify_si_geometry import payload


def run(current, watts, **overrides):
    d = example()
    cfg = d['local_hybrid']
    cfg.update(load_adaptive=True, pitch_mm=.125, electric_pitch_mm=.1,
               current_A=current)
    cfg['heaters'][0]['power_W'] = watts
    cfg.update(overrides)
    r = engine.run(d)['local_hybrid']
    json.dumps(r, allow_nan=False)
    return r


class Grading(unittest.TestCase):
    def test_power_and_current(self):
        a, b, c = run(1., .02), run(10., .02), run(1., .5)
        for row in (a, b, c):
            self.assertLess(row['projection_error_W'], 1.e-12)
            self.assertLess(row['balance_W'], 1.e-9)
            self.assertAlmostEqual(row['heat_capacity_J_K'], a['heat_capacity_J_K'], places=10)
            self.assertAlmostEqual(row['drop_V']*row['current_A'], row['joule_W'], places=10)
            for name in ('thermal', 'electric'):
                self.assertAlmostEqual(sum(row['load_adaptive'][name]['target_pct']), 100.)
        self.assertAlmostEqual(b['load_adaptive']['cold_joule_W']/a['load_adaptive']['cold_joule_W'], 100.)
        for field in ('thermal', 'electric'):
            self.assertGreater(b[field+'_nodes'], a[field+'_nodes'])
            self.assertGreater(c[field+'_nodes'], a[field+'_nodes'])
        self.assertGreater(c['load_adaptive']['max_gradient_K_mm'], a['load_adaptive']['max_gradient_K_mm'])

    def test_spatial_targets(self):
        d = example()
        a = geometry_patch(d, build(d), d['local_hybrid'])
        loss = np.zeros((4, 9))
        gradient = np.zeros_like(loss)
        loss[2, 4] = .1
        gradient[2, 6] = 20.
        for electric in (True, False):
            m, _ = targets(a, .1, 1., loss, gradient, electric=electric, current_A=2.)
            self.assertEqual(m[25, 45], 0)
            self.assertEqual(m[25, 65], 0)
            self.assertEqual(m[-1, -1], 3)
            if not electric:
                self.assertEqual(m[8, 44], 0)

    def test_reverse_and_transient(self):
        a, b = [run(amps, .03, dt_s=.02, steps=3) for amps in (3., -3.)]
        self.assertEqual(len(a['history']), 3)
        for row in a['history']:
            self.assertLess(row['balance_W'], 1.e-9)
        for name in ('thermal', 'electric'):
            np.testing.assert_array_equal(a[name]['xy'], b[name]['xy'])
        self.assertAlmostEqual(a['peak_C'], b['peak_C'])
        self.assertAlmostEqual(a['drop_V'], -b['drop_V'])
        self.assertGreater(a['storage_W'], 0.)

    def test_heat_only_and_zero(self):
        d = payload()
        d.update(cu=[35,35], plate=20, thick=1.6, parts={},
                 local_hybrid=dict(bounds_mm=[.5,.5,6.5,3.5], pitch_mm=.125, load_adaptive=True,
                                   heaters=[dict(layer=0, bounds_mm=[1,1,3,3], power_W=.1)]))
        heat = engine.run(d)['local_hybrid']
        self.assertIsNone(heat['load_adaptive']['electric'])
        self.assertEqual(heat['vias'], 1)
        self.assertLess(heat['balance_W'], 1.e-9)
        self.assertAlmostEqual(heat['heater_W'], .1)
        cold = run(0., 0.)
        self.assertEqual(cold['load_adaptive']['cold_joule_W'], 0.)
        self.assertAlmostEqual(cold['peak_C'], 25.)

    def test_floor_and_guards(self):
        ok = run(1., .02, min_edge_mm=.001)
        self.assertGreaterEqual(ok['load_adaptive']['geometry']['min_edge_mm'], .001)
        with self.assertRaisesRegex(ValueError, '三角形最短边'):
            run(1., .02, min_edge_mm=.08)
        for options in (dict(load_adaptive=1), dict(min_edge_mm=-.1),
                        dict(load_adaptive=False, min_edge_mm=.1)):
            with self.assertRaises(ValueError):
                run(1., .02, **options)
        with patch('adaptive.hybrid_grading.memory.check_desktop_budget', return_value=(False, {})):
            with self.assertRaisesRegex(ValueError, '目标图超出预算'):
                run(1., .02)


if __name__ == '__main__':
    unittest.main(verbosity=2)
