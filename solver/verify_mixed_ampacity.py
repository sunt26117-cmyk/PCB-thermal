"""Small whole-board ampacity regressions, including independent DC rails."""
from copy import deepcopy
import json
import os
import unittest
from unittest.mock import patch

import numpy as np

import engine
from adaptive import mixed_board, mixed_primary
from electrical import mixed_cold
from electrical.mixed_dc import ConnectivityError
from verify_mixed_primary import _project
from verify_slot_electrical import fixture as slot_board


R_MOHM = 1.e3*1.724e-8*.0198/(.002*35.e-6)


def project(multi=False):
    d, el = _project(multinet=multi)
    d['submodel'] = dict(reuse_cache=False)
    el.update(action='ampacity', drop_limit_mV=30.,
              search=dict(fixed_ratio=multi, max_A=10., tolerance_A=.5, max_trials=8,
                          response_model=True))
    return d, el


class MixedAmpacity(unittest.TestCase):
    def test_conflict_guard_on_selected_networks_and_cached_mesh(self):
        # A 60 µm gap shares a 200 µm pixel. It is remote from the
        # upper rail, but touches the lower rail's selected net.
        d, el = project()
        d.update(width=10., height=6., fields=False, submodel=dict(reuse_cache=True))
        def pads(y):
            return [dict(layer=1, x_mm=x, y_mm=y, w_mm=.4, h_mm=.4) for x in (1., 3.5)]
        el.update(current_A=.05, pixel_mm=.2, ports=pads(5.), rects=[
            dict(layer=1, x_mm=x, y_mm=y, w_mm=w, h_mm=h) for x, y, w, h in
            ((2.455, 2., 4.91, 4.), (7.485, 2., 5.03, 4.), (5., 5., 10., .6))])
        self.addCleanup(setattr, mixed_primary._worker, 'last', None)
        with patch.object(mixed_cold, '_conflicts', wraps=mixed_cold._conflicts) as check:
            self.assertTrue(engine.run(d)['mixed_mesh']['active'])
            if os.getenv('PCB_THERMAL_NATIVE_64BIT') == '1':
                self.assertTrue(engine.run(d)['mixed_mesh']['mesh_reused'])
                self.assertEqual(check.call_count, 2)
        el['additional_networks'] = [dict(name='LOW', current_A=.05, ports=pads(2.))]
        el['search']['fixed_ratio'] = True
        with self.assertRaisesRegex(ConnectivityError, 'LOW.*阻断'):
            mixed_primary.dispatch(d, lambda: self.fail('Unsafe search fell back to raster'))

    def test_one_grid_independent_loads(self):
        d, el = project()
        saved = deepcopy(el)
        with patch.object(mixed_board, 'build', wraps=mixed_board.build) as build:
            result = engine.run(d)
        self.assertEqual(build.call_count, 1)
        self.assertEqual(el, saved)
        json.dumps(result, allow_nan=False)
        report = result['electrical']
        self.assertIs(result['mixed_mesh'], report['mixed_mesh'])
        self.assertEqual(report['thermal_mesh'], 'mixed')
        bounds = report['ampacity']
        self.assertEqual(bounds['status'], 'bracketed')
        self.assertLessEqual(bounds['lower_A'], 30./R_MOHM)
        self.assertGreater(bounds['upper_A'], 30./R_MOHM)
        self.assertLessEqual(bounds['upper_A']-bounds['lower_A'], .5)
        trials = bounds['trials']
        self.assertEqual(len(trials), report['performance']['trial_count'])
        self.assertEqual(trials[0]['peak_C'], d['ambient'])
        rise = trials[1]['peak_C']-d['ambient']
        for row in trials:
            amps = row['current_A']
            self.assertAlmostEqual(row['max_drop_mV'], R_MOHM*amps)
            self.assertAlmostEqual(row['peak_C'], d['ambient']+rise*(amps/el['current_A'])**2)
        view, = result['auto_hybrid']['windows']
        self.assertTrue(view['thermal']['tri'] and view['thermal']['quad'])
        self.assertEqual(view['sample_current_A'], trials[-1]['current_A'])
        self.assertAlmostEqual(np.max(view['thermal']['temperature_C']), trials[-1]['peak_C'])
        self.assertIsNone(engine.LAST_FIELD_BYTES)

    def test_independent_pulse_edges(self):
        d, el = project(True)
        d.update(runMode='pulse', heat=.035, cool=.015, steps=4)
        el.update(auto_time_step=True,
                  current_profile=[dict(time_s=0., scale=.5), dict(time_s=.0073, scale=0.)])
        el['additional_networks'][0]['current_profile'] = [
            dict(time_s=0., scale=0.), dict(time_s=.0123, scale=1.), dict(time_s=.0263, scale=0.)]
        result = mixed_primary.run(d)
        report = result['electrical']
        bounds = report['ampacity']
        self.assertEqual(bounds['status'], 'bracketed')
        self.assertEqual(bounds['first_exceeded']['constraint'], 'drop')
        self.assertAlmostEqual(bounds['first_exceeded']['time_s'], .0123)
        self.assertEqual(bounds['networks'][1]['allowable_A'], 2*bounds['allowable_A'])
        for row in bounds['trials']:
            self.assertAlmostEqual(row['max_drop_mV'], 2*R_MOHM*row['current_A'])
        for row in report['performance']['trials']:
            self.assertGreater(row['auto_time_step']['steps'], 0)
        self.assertAlmostEqual(result['auto_hybrid']['windows'][0]['time_s'], d['heat'])

    def test_plated_slot_matches_coupled_trial(self):
        d = slot_board()
        d.update(hybrid_primary=True, hybrid_quality='fast', mixed_backend='direct', fields=True,
                 nonlinear=dict(enabled=True, relax=1., tolT=1.e-7, tolP=1.e-7))
        el = d['electrical']
        el.update(thermal_mode='smart', drop_limit_mV=3.,
                  search=dict(max_A=10., tolerance_A=.5, max_trials=8, response_model=True))
        baseline = mixed_primary.run(d)['electrical']
        self.assertGreater(baseline['slot_W'], 0.)
        el.update(action='ampacity')
        report = mixed_primary.run(d)['electrical']
        self.assertEqual(report['mixed_mesh']['geometry']['plated_slots'], 1)
        self.assertLess(report['mapping_max_error_W'], 1.e-10)
        trials = report['ampacity']['trials']
        rated, lower = trials[1:3]
        for key in ('peak_C', 'max_drop_mV'):
            self.assertAlmostEqual(rated[key], baseline[key])
        self.assertGreater(rated['max_drop_mV']/rated['current_A'], lower['max_drop_mV']/lower['current_A'])

    def test_background_junction_and_no_fields(self):
        d, el = project()
        d.update(fields=False, sources=[['Q', 1, 10., 5., 1., 1., .05]], packages=dict(Q=[[2., .05]]))
        el.update(tj_limits_C=dict(Q=25.01))
        result = mixed_primary.run(d)
        bounds = result['electrical']['ampacity']
        self.assertEqual(bounds['status'], 'background_exceeded')
        self.assertEqual(bounds['first_exceeded']['kind'], 'junction')
        self.assertFalse(bounds['response_model']['eligible'])
        self.assertNotIn('auto_hybrid', result)

    def test_protections(self):
        d, el = project(True)
        el['search']['fixed_ratio'] = False
        with self.assertRaisesRegex(ValueError, '固定比例'):
            mixed_primary.run(d)
        el['search']['fixed_ratio'] = True
        el['additional_networks'][0]['ports'] = el['ports']
        with self.assertRaises(ConnectivityError):
            mixed_primary.dispatch(d, lambda: self.fail('A CAD short cannot fall back to raster'))

        d, el = project()
        with patch.object(engine, 'solve_prepared', side_effect=ValueError('未收敛')):
            result = mixed_primary.run(d)
        bounds = result['electrical']['ampacity']
        self.assertEqual(bounds['status'], 'undetermined')
        self.assertIsNone(bounds['allowable_A'])
        self.assertNotIn('auto_hybrid', result)

        el['search'].update(max_trials=3)
        original = engine.solve_prepared

        def trip(data, context):
            if context['joule'].current:
                raise ValueError('熔断')
            return original(data, context)

        with patch.object(engine, 'solve_prepared', side_effect=trip):
            result = mixed_primary.run(d)
        bounds = result['electrical']['ampacity']
        self.assertIsNone(bounds['upper_A'])
        self.assertIsNone(bounds['allowable_A'])
        view, = result['auto_hybrid']['windows']
        self.assertEqual(view['sample_current_A'], 0.)
        self.assertEqual(view['peak_C'], d['ambient'])

        d['environment'] = dict(mode='enclosure')
        fallback = mixed_primary.dispatch(d, lambda: dict(electrical=dict()))
        self.assertFalse(fallback['mixed_mesh']['active'])
        self.assertIs(fallback['mixed_mesh'], fallback['electrical']['mixed_mesh'])


if __name__ == '__main__':
    unittest.main(verbosity=2)
