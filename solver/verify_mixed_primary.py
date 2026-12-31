"""Whole-board thermal and electrothermal acceptance through the strict mixed entry."""
from base64 import b64decode
import json
import os
import unittest
from unittest.mock import patch

import numpy as np

import engine
import progress
from adaptive import mixed_primary
from adaptive.mixed_backend import Backend
from electrical.mixed_dc import ConnectivityError
from verify_electrical import fixture
from verify_multinet import rails


def _project(electric=True, multinet=False):
    d, cfg = rails() if multinet else fixture()
    d.update(hybrid_primary=True, hybrid_quality='fast', mixed_backend='direct', fields=True)
    if electric:
        cfg.update(action='coupled', thermal_mode='smart', maps=True)
        d['nonlinear'] = dict(enabled=True, relax=1., tolT=1.e-7, tolP=1.e-7)
    else:
        d.pop('electrical')
        d.update(sources=[['Q',1,10.,5.,1.,1.,.05]], probes=[['P',1,10.,5.,1.,1.]])
    return d, cfg


class MixedPrimary(unittest.TestCase):
    def solve(self, project):
        result = mixed_primary.run(project)
        json.dumps(result, allow_nan=False)
        self.assertEqual(result['refinement_status'], 'mixed')
        mesh = result['mixed_mesh']
        self.assertTrue(mesh['active'])
        self.assertGreater(mesh['backend']['thermal']['calls'], 0)
        self.assertLess(result['balance'], 1.e-7)
        self.assertLess(result['transient_balance_W'], 1.e-7)
        if project['fields']:
            self.assertEqual(result['auto_hybrid']['scope'], 'board')
            view, = result['auto_hybrid']['windows']
            self.assertEqual(view['bounds_mm'], [0.,0.,project['width'],project['height']])
            self.assertEqual(np.size(view['thermal']['temperature_C']), mesh['thermal_nodes'])
            meta = result['fields_meta']
            size = int(np.prod([meta[k] for k in ('moments', 'cases', 'layers', 'ny', 'nx')]))
            self.assertEqual(len(engine.LAST_FIELD_BYTES), 4*size)
        if 'electrical' in project:
            rep = result['electrical']
            self.assertTrue(rep['resolved'])
            self.assertEqual(rep['thermal_mesh'], 'mixed')
            self.assertGreater(mesh['backend']['electric']['calls'], 0)
            self.assertLess(rep['mapping_max_error_W'], 1.e-10)
            self.assertLess(rep['projection_error_W'], 1.e-11)
            self.assertLess(rep['power_error_W'], 1.e-8)
            self.assertLess(rep['kcl_error_A'], 1.e-7)
            if project['fields']:
                self.assertEqual(view['networks'], len(rep['networks']))
                self.assertEqual(len(view['electric']['xy']), rep['electric_nodes'])
                self.assertEqual(len(view['electric']['voltage_V']), rep['electric_nodes'])
        return result

    def test_thermal_cauer_and_balance(self):
        d, _ = _project(electric=False)
        d.update(packages=dict(Q=[[2.,.05]]), hybrid_quality='balanced')
        result = self.solve(d)
        self.assertEqual(result['aux_names'], ['Tj_Q'])
        self.assertTrue(result['has_cauer_tj'])
        self.assertAlmostEqual(result['power_W'][0], .05)
        self.assertAlmostEqual(result['boundary_flux'][0][0]['convection_W'], .05, delta=1.e-8)
        # The probe and final stage have exactly the same board contact.
        self.assertAlmostEqual(result['aux_steady'][0][0]-result['steady'][0][0], .05*2., delta=1.e-8)
        self.assertAlmostEqual(result['peak_ref_C'], d['ambient']+result['aux_steady'][0][0], delta=.001)
        self.assertNotIn('electrical', result)

    def test_paused_mesh_is_the_solved_geometry(self):
        d, el = _project()
        el.update(pause_after_mesh=True, current_A=2., alpha_per_K=.00393)
        d['nonlinear'].update(relax=.5, tolT=.02, tolP=.001)
        published = []
        with progress.mesh_scope(lambda data, pause: published.append((data, pause))):
            result = engine.run(d)
        (data, pause), = published
        self.assertTrue(pause)
        self.assertEqual(data['mesh'], 'mixed')
        self.assertEqual(data['nodes'], result['nodes'])
        field = result['auto_hybrid']['windows'][0]['thermal']
        for key in ('xy', 'tri', 'quad'):
            self.assertEqual(data['overlay']['geometry'][key], field[key])
        self.assertLess(result['balance'], 1.e-10)
        self.assertTrue(result['electrical']['resolved'])

    def test_prepared_board_preview_before_solving(self):
        for action in ('thermal', 'ampacity', 'dc'):
            with self.subTest(action=action):
                # The fast preset has no pilot solve. No factor should be
                # needed to publish its accepted mesh on any of these paths.
                d, el = _project(electric=action != 'thermal', multinet=action == 'dc')
                d['submodel'] = dict(enabled=True, smart_mesh=True, reuse_cache=False)
                if action == 'ampacity':
                    el.update(action='ampacity', pause_after_mesh=True, drop_limit_mV=30.,
                              search=dict(max_A=10., tolerance_A=.5, max_trials=8))
                if action == 'dc':
                    el.update(action='dc', pause_after_mesh=True, diagnostics=False)
                    el['rects'][1]['layer'] = 2
                    for port in el['additional_networks'][0]['ports']:
                        port['layer'] = 2
                published = []
                def capture(payload, pause):
                    self.assertFalse(pause)
                    self.assertFalse(factor.called)
                    published.append(payload)
                with patch.object(Backend, 'factor', autospec=True, side_effect=Backend.factor) as factor, \
                        progress.mesh_scope(capture):
                    result = engine.run(d)
                    self.assertTrue(factor.called)
                payload, = published
                self.assertEqual(payload['mesh'], 'mixed')
                overlay = payload['overlay']
                self.assertEqual(overlay['encoding'], 'mixed_xy')
                geometry = overlay['geometry']
                self.assertEqual(overlay['count'], len(geometry['tri'])+len(geometry['quad']))
                window, = result['auto_hybrid']['windows']
                if action == 'dc':
                    self.assertEqual(payload['physics'], 'dc')
                    self.assertEqual(payload['nodes'], len(geometry['xy']))
                    self.assertEqual(set(geometry), {'xy', 'tri', 'quad', 'layer'})
                    self.assertEqual(set(geometry['layer']), {0, 1})
                    field = window['electric']
                else:
                    self.assertEqual(payload['nodes'], result['mixed_mesh']['thermal_nodes'])
                    self.assertEqual(set(geometry), {'xy', 'tri', 'quad'})
                    field = window['thermal']
                for key in geometry:
                    self.assertEqual(geometry[key], field[key])

    def test_mos_table_uses_the_accepted_junction(self):
        from verify_power_table import model
        d, _ = _project(electric=False)
        d.update(packages=dict(Q=[[2.,.05]]), nonlinear=dict(enabled=True, tolT=1.e-7,
                 tolP=1.e-9, maxIter=70, powerModels={'Q': model([[25,.05],[125,.1]])}))
        r = self.solve(d)
        row = r['nonlinear_log']['table_feedback']['Q']
        self.assertEqual(row['node'], 'Junction')
        self.assertGreater(row['power_W'], .05)
        tj = d['ambient'] + r['aux_steady'][0][0]
        self.assertAlmostEqual(row['power_W'], np.interp(tj, [25.,125.], [.05,.1]), delta=1.e-8)

    def test_variable_film_and_copper(self):
        d, _ = _project(electric=False)
        d.update(nonlinear=dict(enabled=True, autoNaturalConv=True, convectionInputMode='conv_only',
                                radiation=dict(enabled=True), copperK=dict(enabled=True, level=2),
                                relax=.8, tolT=1.e-5, maxIter=70))
        result = self.solve(d)
        self.assertTrue(result['nonlinear_log']['converged'])
        row = result['boundary_flux'][0][0]
        self.assertGreater(row['radiation_W'], 0.)
        self.assertAlmostEqual(row['convection_W']+row['radiation_W'], .05, delta=1.e-6)
        self.assertGreater(result['mixed_mesh']['backend']['thermal']['factors'], 1)

    def test_thermal_pulse(self):
        d, _ = _project(electric=False)
        d.update(runMode='pulse', heat=.2, cool=.2, steps=4, packages=dict(Q=[[2.,.05]]))
        result = self.solve(d)
        self.assertEqual(result['moment_times_s'], [None, .2, .4])
        audit = result['mixed_mesh']['heat_flow']
        self.assertEqual(audit['phase'], 'heat_end')
        self.assertEqual(audit['sample_s'], .2)
        self.assertEqual(result['auto_hybrid']['windows'][0]['heat_flow']['sample_s'], .2)
        self.assertGreater(result['transient_board_peak_C'], d['ambient'])
        self.assertLess(result['peak_ref_C'], d['ambient']+result['aux_steady'][0][0])
        self.assertAlmostEqual(result['t'][-1], .4)
        self.assertGreater(np.max(result['aux']), result['aux'][-1][0][0])

    def test_independent_networks_with_temperature_feedback(self):
        d, el = _project(multinet=True)
        el.update(current_A=2.)
        el['additional_networks'][0]['current_A'] = 4.
        d['sources'] = [['Q',1,10.,7.,1.,1.,.03]]
        cold = self.solve(d)
        el['alpha_per_K'] = .00393
        hot = self.solve(d)
        self.assertGreater(hot['peak_ref_C'], cold['peak_ref_C'])
        self.assertGreater(hot['nonlinear_log']['iterations'], 2)
        for name in ('thermal', 'electric'):
            self.assertGreater(hot['mixed_mesh']['backend'][name]['calls'], 1)
        report = hot['electrical']
        self.assertEqual(len(report['networks']), 2)
        for a, b in zip(cold['electrical']['networks'], report['networks']):
            self.assertGreater(b['copper_W'], a['copper_W'])
            self.assertGreater(b['max_drop_mV'], a['max_drop_mV'])
        self.assertAlmostEqual(hot['power_W'][0], .03 + report['copper_W'], delta=1.e-8)
        self.assertAlmostEqual(report['copper_W'], sum(n['copper_W'] for n in report['networks']))
        self.assertEqual(set(hot['auto_hybrid']['windows'][0]['electric']['network']), {0,1})

    def test_cross_layer_feedback_and_grading(self):
        d, el = _project()
        d.update(hybrid_quality='balanced', cu=[35]*4)
        el.update(current_A=3., alpha_per_K=.00393)
        el['rects'] = [dict(el['rects'][0], layer=k) for k in (1,4)]
        el['ports'][1]['layer'] = 4
        el['via_arrays'] = [dict(nx=1, ny=1, x_mm=10, y_mm=5, w_mm=1, h_mm=1, diameter_mm=.4)]
        result = self.solve(d)
        self.assertGreater(result['mixed_mesh']['feedback']['refined_cells'], 0)
        report = result['electrical']
        via, = report['vias']
        np.testing.assert_allclose(via['segments_A'], [3.]*3, atol=1.e-7)
        self.assertGreater(via['copper_W'], 0.)
        self.assertGreater(min(via['barrel_layer_C']), d['ambient'])
        self.assertAlmostEqual(report['copper_W'], report['foil_W']+via['copper_W'])
        self.assertAlmostEqual(result['power_W'][0], report['copper_W'], delta=1.e-8)
        electric = result['auto_hybrid']['windows'][0]['electric']
        self.assertEqual(set(electric['layer']), {0,3})
        self.assertEqual(electric['vias'][0]['layers'], [0,3])

    def test_automatic_pulse_hits_switches_and_turnoff(self):
        d, el = _project(multinet=True)
        d.update(runMode='pulse', heat=.35, cool=.15, steps=4)
        el.update(auto_time_step=True, drop_limit_mV=30.,
                  current_profile=[dict(time_s=0., scale=.5), dict(time_s=.073, scale=0.)])
        el['additional_networks'][0]['current_profile'] = [
            dict(time_s=0., scale=0.), dict(time_s=.123, scale=1.), dict(time_s=.263, scale=0.)]
        result = self.solve(d)
        self.assertGreater(result['nonlinear_log']['transient']['auto_time_step']['steps'], 0)
        rep = result['electrical']
        self.assertEqual(result['verdict'], 'exceeded')
        self.assertEqual(rep['first_exceeded']['constraint'], 'drop')
        self.assertAlmostEqual(rep['first_exceeded']['time_s'], .123)
        t, p, drop = np.asarray(rep['history']).T
        for edge in (.073, .123, .263, .35, .5):
            self.assertLess(min(abs(t-edge)), 1.e-11)
        # The accepted step's load applies over its interval, including
        # the step landing exactly on a switch. No energy during dead time.
        R = 1.724e-8*.0198/(.002*35.e-6)
        self.assertAlmostEqual(np.diff(np.r_[0., t]) @ p, R*(2.**2*.073 + 8.**2*.14), delta=1.e-10)
        self.assertAlmostEqual(drop.max(), R*8.*1000, delta=1.e-7)
        self.assertAlmostEqual(rep['sample_s'], .35)
        self.assertEqual(rep['copper_W'], 0.)
        self.assertEqual(rep['current_sections']['checked'], 0)
        self.assertEqual(result['mixed_mesh']['heat_flow']['sample_s'], .35)
        self.assertTrue(all(n['current_A'] == 0. for n in rep['networks']))
        for payload in rep['fields'].values():
            self.assertFalse(np.frombuffer(b64decode(payload), '<f4').any())
        self.assertFalse(np.any(result['auto_hybrid']['windows'][0]['electric']['voltage_V']))

    @unittest.skipUnless(os.getenv('PCB_THERMAL_NATIVE_64BIT') == '1', 'Desktop cache only')
    def test_repeat_identical_project_and_change_current(self):
        d, el = _project()
        d.update(fields=False, submodel=dict(reuse_cache=True))
        el.update(current_A=2.)
        first = self.solve(d)
        repeat = self.solve(d)
        self.assertTrue(repeat['mixed_mesh']['mesh_reused'])
        self.assertNotIn('auto_hybrid', repeat)
        self.assertNotIn('fields', repeat['electrical'])
        self.assertAlmostEqual(first['peak_ref_C'], repeat['peak_ref_C'])
        el.update(current_A=4.)
        changed = self.solve(d)
        self.assertFalse(changed['mixed_mesh']['mesh_reused'])
        self.assertAlmostEqual(changed['electrical']['copper_W'], 4.*first['electrical']['copper_W'])
        self.assertGreater(changed['peak_ref_C'], repeat['peak_ref_C'])

    def test_unsupported_condition_reports_fallback(self):
        d, _ = _project(electric=False)
        d['environment'] = dict(mode='enclosure')
        result = mixed_primary.dispatch(d, lambda: dict(legacy=True))
        self.assertTrue(result['legacy'])
        self.assertFalse(result['mixed_mesh']['active'])
        self.assertIn(result['mixed_mesh']['reason'], result['notes'][-1])

    def test_fallback_clears_live_preview_before_rebuilding(self):
        d, _ = _project(electric=False)
        events = []

        def failed_solve(data):
            progress.publish_mesh(dict(mesh='mixed'))
            raise RuntimeError('failed after preview')

        def legacy():
            self.assertEqual(events, [('mixed', False), ('fallback', False)])
            return {}

        with patch.object(mixed_primary, 'run', failed_solve), progress.mesh_scope(
                lambda data, pause: events.append((data['mesh'], pause))):
            result = mixed_primary.dispatch(d, legacy)
        self.assertEqual(result['mixed_mesh']['reason'], 'failed after preview')

    def test_invalid_topology_cannot_fall_back_to_raster(self):
        d, el = _project(multinet=True)
        el['additional_networks'][0]['ports'] = el['ports']
        with self.assertRaisesRegex(ConnectivityError, '同一连通网络'):
            mixed_primary.dispatch(d, lambda: self.fail('A CAD short must stop the solve'))


if __name__ == '__main__':
    unittest.main()
