"""Run with python -B solver/verify_single_current_profile.py."""
import unittest

import numpy as np

from verify_electrical import fixture, run
from verify_multinet import rails


def single(mode='split'):
    # Two strips on separate layers. All input current passes through one via
    # before splitting between adjacent electrodes at the far end.
    d, e = fixture()
    d.update(runMode='pulse', heat=.35, cool=.15, height=20.)
    p, q = e['ports']
    e['rects'].append(dict(e['rects'][0], layer=2))
    e.update(current_A=4., return_mode=mode, alpha_per_K=0.,
             ports=[p, dict(q, layer=2, y_mm=4.5, h_mm=1., share=.25),
                    dict(q, layer=2, y_mm=5.5, h_mm=1., share=.75)],
             via_arrays=[dict(nx=1, ny=1, x_mm=10., y_mm=5., w_mm=1., h_mm=1., diameter_mm=.4)],
             adaptive_mesh=dict(max_level=2))
    return d, e


def profile(*pairs):
    return [dict(time_s=t, scale=s) for t, s in pairs]


class SingleProfile(unittest.TestCase):
    def check_pulse(self, mode, mesh, points, crossing):
        d, e = single(mode)
        ref = run(d)
        expected_A = [4., -1., -3.] if mode == 'split' else [4., -2., -2.]
        np.testing.assert_allclose([p['current_A'] for p in ref['ports']], expected_A, atol=1e-8)
        drop = max(p['drop_mV'] for p in ref['ports'])
        e.update(action='coupled', thermal_mode=mesh, current_profile=points,
                 drop_limit_mV=drop*.5, via_history_indices=[0])
        r = run(d)
        self.assertTrue(r['resolved'] and r['exceeded'])
        self.assertEqual(r['thermal_mesh'], 'board' if mesh == 'board' else 'quadtree')
        self.assertNotIn('networks', r)
        self.assertEqual(r['first_exceeded']['constraint'], 'drop')
        self.assertAlmostEqual(r['first_exceeded']['time_s'], crossing, places=12)
        self.assertAlmostEqual(r['sample_s'], d['heat'])
        times = [p['time_s'] for p in points] + [d['heat']]
        scales = np.array([p['scale'] for p in points])
        self.assertEqual(r['current_profile'], points)
        self.assertEqual(r['rated_A'], e['current_A'])
        self.assertAlmostEqual(r['current_A'], e['current_A']*scales[-1])
        self.assertAlmostEqual(r['max_drop_mV'], drop*max(scales))
        self.assertAlmostEqual(r['projected_W'], r['copper_W'], places=12)
        self.assertAlmostEqual(r['copper_W'], ref['copper_W']*scales[-1]**2, places=12)
        np.testing.assert_allclose([p['current_A'] for p in r['ports']],
                                   np.array(expected_A)*scales[-1], atol=1e-8)
        self.assertAlmostEqual(r['vias'][0]['peak_A'], 4.*scales[-1])
        self.assertEqual(r['via_top10'], r['vias'])

        # History rows close the preceding interval. Check both sides of every
        # non-grid switch, including the zero-power tail and cooling interval.
        t, power, voltage = np.asarray(r['history']).T
        dt = np.diff(np.r_[0., t])
        self.assertTrue(np.all(dt > 0.))
        self.assertAlmostEqual(t[-1], d['heat']+d['cool'])
        for edge in times[1:]:
            self.assertLess(min(abs(t-edge)), 1e-12)
        expected = np.r_[scales, 0.][np.searchsorted(times[1:], t-.5*dt)]
        np.testing.assert_allclose(power, ref['copper_W']*expected**2, atol=1e-11)
        np.testing.assert_allclose(voltage, drop*expected, atol=1e-8)
        energy = ref['copper_W']*(np.diff(times) @ scales**2)
        self.assertAlmostEqual(dt @ power, energy, places=11)
        via = r['via_history']['samples']
        np.testing.assert_allclose([v['time_s'] for v in via], np.r_[0., t], atol=1e-12)
        np.testing.assert_allclose([v['vias'][0]['peak_A'] for v in via],
                                   4.*np.r_[scales[0], expected], atol=1e-8)

    def test_switches(self):
        for mesh in ('board', 'smart'):
            for mode in ('split', 'shared'):
                with self.subTest(mesh=mesh, mode=mode):
                    self.check_pulse(mode, mesh, profile((0., 0.), (.053, .25), (.147, .75), (.237, 0.)), .147)
                    self.check_pulse(mode, mesh, profile((0., .75), (.137, .25)), 0.)

    def test_constant_scale(self):
        # A one-point profile has no switches to initialize the segment clock.
        self.check_pulse('split', 'board', profile((0., .75)), 0.)

    def test_ampacity(self):
        d, e = single()
        drop = max(p['drop_mV'] for p in run(d)['ports'])
        # Peak scale .75 at a nominal 3.2 A gives .6 of the 4 A reference.
        e.update(action='ampacity', thermal_mode='board', drop_limit_mV=.6*drop,
                 current_profile=profile((0., 0.), (.137, .75), (.259, 0.)),
                 search=dict(max_A=6., tolerance_A=.02))
        result = run(d)['ampacity']
        self.assertEqual(result['status'], 'bracketed')
        self.assertNotIn('networks', result)
        self.assertNotIn('fixed_ratio', result)
        self.assertLessEqual(result['lower_A'], 3.2)
        self.assertGreaterEqual(result['upper_A'], 3.2)
        self.assertLessEqual(result['upper_A']-result['lower_A'], .02)
        self.assertEqual(result['allowable_A'], result['lower_A'])
        self.assertAlmostEqual(result['first_exceeded']['time_s'], .137)

    def test_reject_nonpulse(self):
        for action, run_mode in [('dc', 'pulse'), ('coupled', 'steady'), ('ampacity', 'steady')]:
            with self.subTest(action=action, run_mode=run_mode):
                d, e = single()
                d['runMode'] = run_mode
                e.update(action=action, current_profile=profile((0., .5)))
                with self.assertRaisesRegex(ValueError, '单脉冲'):
                    run(d)

    def test_invalid_profile(self):
        d, e = single()
        e.update(action='coupled', thermal_mode='board')
        for points in [profile((0., 0.)), profile((.01, 1.)), profile((0., 1.1)),
                       profile((0., 1.), (.1, 0.), (.1, .5)),
                       profile((0., 1.), (d['heat'], 0.))]:
            with self.subTest(points=points):
                e['current_profile'] = points
                with self.assertRaises(ValueError):
                    run(d)

    def test_first_network_name(self):
        d, e = rails()
        self.assertEqual(run(d)['networks'][0]['name'], '主网络')
        e['name'] = '供电 A'
        self.assertEqual(run(d)['networks'][0]['name'], e['name'])
        e['additional_networks'][0]['name'] = e['name']
        with self.assertRaisesRegex(ValueError, '重复'):
            run(d)


if __name__ == '__main__':
    unittest.main()
