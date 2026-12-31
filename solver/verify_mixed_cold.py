"""Opt-in, standalone mixed DC via the normal desktop request path."""
from base64 import b64decode
from contextlib import ExitStack
import json
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import shapely as s

import engine
from adaptive.hybrid_fem import operators
from adaptive.hybrid_mesh import Mesh
from adaptive.mixed_backend import Backend
from electrical import mixed_cold, mixed_dc
from pcbthermal.model import Via
from verify_electrical import fixture
from verify_multinet import rails
from verify_slot_electrical import fixture as artwork


class MixedCold(unittest.TestCase):
    def solve(self, d):
        d.update(hybrid_primary=True, hybrid_quality='fast', mixed_backend='direct')
        with ExitStack() as scope:
            for name in ('adaptive.hybrid_heat.build_heat', 'adaptive.mixed_board.build_heat',
                         'adaptive.hybrid_heat.HeatNetwork.__init__', 'engine.prepare',
                         'engine.solve_prepared', 'electrical.mixed_dc.axial_profile'):
                scope.enter_context(patch(name, side_effect=AssertionError(name)))
            result = engine.run(d)
        json.dumps(result, allow_nan=False)
        mesh = result['mixed_mesh']
        self.assertTrue(mesh['active'], mesh.get('reason'))
        self.assertEqual(mesh['physics'], 'dc')
        backend = mesh['backend']
        self.assertEqual(backend['thermal']['calls'], 0)
        self.assertEqual(backend['thermal']['factors'], 0)
        self.assertTrue(backend['electric']['actual'])
        report = result['electrical']
        self.assertEqual(backend['electric']['calls'], len(report.get('networks', [report])))
        self.assertLess(report['kcl_error_A'], 1.e-8)
        self.assertLess(report['power_error_W'], 1.e-9)
        self.assertNotIn('thermal_mesh', report)
        self.assertNotIn('projected_W', report)
        if d.get('fields') is not False:
            self.assertEqual(result['auto_hybrid']['scope'], 'board')
            window, = result['auto_hybrid']['windows']
            self.assertNotIn('thermal', window)
            electric = window['electric']
            for key in ('xy', 'layer', 'voltage_V', 'network'):
                self.assertEqual(len(electric[key]), mesh['electric_nodes'])
            for key in ('tri', 'quad'):
                self.assertEqual(len(electric[key]), mesh['electric_'+key])
            if d['electrical'].get('maps', True):
                watts = np.frombuffer(b64decode(report['fields']['copper_W']), '<f4')
                self.assertEqual(len(watts), report['network']['pixel_count'])
                np.testing.assert_allclose(watts.sum(), report['copper_W'], rtol=1.e-6)
        else:
            self.assertNotIn('auto_hybrid', result)
            self.assertNotIn('fields', report)
        return report

    def test_strip_at_prescribed_temperature(self):
        d, cfg = fixture()
        d.update(fields=True)
        cfg.update(maps=True, name='VIN', temperature_C=120., alpha_per_K=.00393)
        report = self.solve(d)
        self.assertEqual(report['name'], 'VIN')
        self.assertEqual(report['temperature_C'], 120.)
        self.assertGreater(report['electric_tri'], 0)
        self.assertGreater(report['electric_quad'], 0)
        resistance = 1.724e-8*1.393*.0198/(.002*35.e-6)
        self.assertAlmostEqual(report['effective_mOhm'], resistance*1000., delta=1.e-8)
        self.assertAlmostEqual(report['drop_mV'], 10.*resistance*1000., delta=1.e-8)
        self.assertEqual(report['network']['pixel_count'], 4000)
        self.assertEqual(report['diagnostics']['summary']['total'], 0)
        self.assertAlmostEqual(report['diagnostics']['summary']['peak_J_A_mm2'], 10./(.035*2.), places=2)
        d['fields'] = False
        cfg['diagnostics'] = False
        del cfg['temperature_C']
        second = self.solve(d)
        self.assertNotIn('diagnostics', second)
        self.assertEqual(second['temperature_C'], d['ambient'])

    def test_near_coincident_copper_edges_keep_distinct_voltages(self):
        from verify_mixed_pcb2 import _assembly_profile
        # An interface on another layer can cut an ordinary strip into very
        # thin triangles. A common-mode roundoff error must not dominate KCL.
        x = np.array([0., 1., 1.+1.e-8, 2., 2.+1.e-8, 3., 4.])
        xy = np.column_stack((np.repeat(x, 2), np.tile([0., 1.], len(x))))
        tri = np.array([[j, j+2, j+3] if k == 0 else [j, j+3, j+1]
                        for j in range(0, len(xy)-2, 2) for k in (0, 1)])
        mesh = Mesh(xy, tri, np.empty((0, 4), int))
        d, cfg = fixture()
        d.update(width=4., height=1., cu=[35.])
        cfg.pop('rects')
        cfg.update(ports=[dict(layer=1, x_mm=t, y_mm=.5, w_mm=1., h_mm=1.) for t in (.5, 3.5)])
        problem, _ = engine.board(d)
        domain = s.box(0., 0., 4., 1.)
        case = SimpleNamespace(domain=domain, bounds=domain.bounds, copper=[domain], vias=[])
        layout = SimpleNamespace(board=problem.board, integration_mesh=mesh, op=operators(mesh),
                                 fill=np.ones((1, len(tri)), bool), isothermal=True)
        backend = Backend('direct')
        self.addCleanup(backend.close)
        dc = mixed_dc.build(case, layout, cfg, .2, backend=backend)
        _, report = dc.solve(20.)
        self.assertGreater(report['voltage_difference_dofs'], 0)
        self.assertEqual(report['electric_nodes'], len(xy))
        self.assertEqual(report['nodes'], len(xy)-6)
        resistance = 1.724e-8*2./35.e-6
        self.assertAlmostEqual(report['resistance_ohm'], resistance, delta=1.e-14)
        self.assertLess(backend.stats['electric']['max_relative_residual'], 1.e-10)
        self.assertLess(report['kcl_error_A'], 1.e-10)
        self.assertLess(report['power_error_W'], 1.e-12)
        net, = dc.members
        profile = _assembly_profile(net)
        json.dumps(profile, allow_nan=False)
        self.assertAlmostEqual(profile['min_foil_edge_mm'], 1.e-8, delta=1.e-15)
        self.assertEqual(profile['voltage_difference_dofs'], report['voltage_difference_dofs'])
        self.assertGreater(profile['basis_arrays_bytes'], 0)
        for name in ('control', 'difference'):
            self.assertGreater(profile[name]['foil_nnz'], 0)
        for left in (1., 2.):
            x = net.mesh.xy[:, 0]
            drop = net.voltage[x == left].mean()-net.voltage[x == left+1.e-8].mean()
            np.testing.assert_allclose(drop, cfg['current_A']*resistance*5.e-9, rtol=1.e-6)
        self.assertEqual(dc.solve(20., -1.)[1]['copper_W'], 0.)
        self.assertEqual(dc.solve(20.)[1]['copper_W'], report['copper_W'])
        cfg.update(alpha_per_K=.00393)
        dc = mixed_dc.build(case, layout, cfg, .2, backend=backend)
        for t in (25., 50., 100., 200.):
            _, row = dc.solve(t)
            expected = resistance*(1.+cfg['alpha_per_K']*(t-20.))
            self.assertAlmostEqual(row['resistance_ohm'], expected, delta=1.e-14)
            self.assertLess(row['kcl_error_A'], 1.e-10)
            self.assertLess(row['power_error_W'], 1.e-12)

    def test_pcb2_dc_scan_on_small_strip(self):
        from verify_mixed_pcb2 import check_dc_project
        d, cfg = fixture()
        d.update(fields=False, hybrid_primary=True, hybrid_quality='balanced', mixed_backend='direct')
        cfg.update(action='coupled', thermal_mode='smart', alpha_per_K=.00393)
        result = check_dc_project(d)
        json.dumps(result, allow_nan=False)
        self.assertTrue(result['feedback_rebuilt'])
        self.assertEqual(result['predictor_backend']['thermal']['calls'], 1)
        self.assertEqual(result['predictor_backend']['electric']['calls'], 1)
        initial, feedback = result['meshes']
        for mesh, phase, count in ((initial, 'initial', 9), (feedback, 'feedback', 6)):
            self.assertEqual(mesh['phase'], phase)
            self.assertEqual(len(mesh['samples']), count)
            self.assertEqual(mesh['backend']['calls'], count)
            self.assertEqual(mesh['networks'][0]['basis_arrays_bytes'], 0)
            for sample in mesh['samples']:
                if 'uniform_C' in sample:
                    rho = 1.724e-8*(1.+cfg['alpha_per_K']*(sample['uniform_C']-20.))
                    watts = cfg['current_A']**2*rho*.0198/(.002*35.e-6)
                    self.assertAlmostEqual(sample['copper_W'], watts, delta=1.e-9)

    def test_two_networks_and_split_electrodes(self):
        d, cfg = rails()
        d['fields'] = True
        p, q = cfg['ports']
        cfg.update(ports=[p, dict(q, y_mm=6.4, h_mm=.8, share=.25), dict(q, y_mm=7.6, h_mm=.8, share=.75)],
                   return_mode='split')
        report = self.solve(d)
        a, b = report['networks']
        self.assertNotIn('effective_mOhm', report)
        np.testing.assert_allclose([r['current_A'] for r in a['ports']], [4., -1., -3.])
        np.testing.assert_allclose([r['current_A'] for r in b['ports']], [8., -8.])
        self.assertNotIn('drop_mV', a)
        self.assertIn('diagnostics', b)
        self.assertAlmostEqual(report['copper_W'], a['copper_W']+b['copper_W'])
        self.assertEqual(report['network']['pixel_count'], 8000)
        cfg['additional_networks'][0]['ports'] = cfg['ports']
        with self.assertRaisesRegex(mixed_dc.ConnectivityError, '同一连通网络'):
            self.solve(d)

    def test_fixed_temperature_via_through_antipads(self):
        d, cfg = fixture()
        d.update(cu=[35]*4, fields=True)
        cfg.update(current_A=30., temperature_C=100., alpha_per_K=.00393,
                   rects=[dict(cfg['rects'][0], layer=k) for k in (1, 4)],
                   ports=[dict(via_index=0, layer=k) for k in (1, 4)],
                   via_arrays=[dict(nx=1, ny=1, x_mm=10., y_mm=5., w_mm=1., h_mm=1., diameter_mm=.4)])
        report = self.solve(d)
        area = Via(.010, .005, .0004).copper_area(d['plate']*1.e-6)
        expected = 1.724e-8*(1.+.00393*80.)*1.565e-3/area
        self.assertAlmostEqual(report['resistance_ohm'], expected, delta=1.e-12)
        via, = report['vias']
        np.testing.assert_allclose(via['segments_A'], [30., 30., 30.], atol=1.e-8)
        np.testing.assert_allclose(via['layer_C'], [100.]*4)
        self.assertNotIn('barrel_peak_C', via)
        self.assertEqual(report['diagnostics']['summary']['counts_by_category']['via_bottleneck'], 1)

    def test_plated_slot_and_nonplated_open(self):
        d = artwork()
        d['fields'] = True
        d['electrical'].update(action='dc', maps=True, temperature_C=45.)
        report = self.solve(d)
        slot, = report['plated_slots']
        np.testing.assert_allclose(slot['axial_A'], [4.], atol=1.e-8)
        self.assertGreater(slot['tangential_W'], 0.)
        self.assertAlmostEqual(report['copper_W'], report['slot_W']+report['foil_W'])
        d = artwork(False)
        d['electrical']['action'] = 'dc'
        with self.assertRaisesRegex(mixed_dc.ConnectivityError, '未导通'):
            self.solve(d)

    def test_conflict_guard_and_unsupported_requests(self):
        d, cfg = fixture()
        d.update(width=10., height=4., fields=False)
        cfg.update(pixel_mm=.2, rects=[dict(layer=1, x_mm=x, y_mm=2., w_mm=w, h_mm=4.)
                                      for x, w in ((2.455, 4.91), (7.485, 5.03))],
                   ports=[dict(layer=1, x_mm=x, y_mm=2., w_mm=.4, h_mm=.4) for x in (1., 3.5)])
        with self.assertRaisesRegex(mixed_dc.ConnectivityError, '阻断'):
            self.solve(d)
        cfg['current_A'] = .05
        self.assertTrue(self.solve(d)['topology_warnings'])
        cfg['current_profile'] = [dict(time_s=0., scale=1.)]
        with self.assertRaisesRegex(ValueError, '电流曲线'):
            mixed_cold.run(d)


if __name__ == '__main__':
    unittest.main()
