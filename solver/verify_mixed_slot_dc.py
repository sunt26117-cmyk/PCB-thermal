"""Small mixed DC checks for a 2 mm routed cut with 0.8 mm drill."""
from base64 import b64decode
from dataclasses import replace
import json
from types import SimpleNamespace
import unittest

import numpy as np
import shapely as s

import engine
from adaptive.hybrid_heat import build_heat
from electrical import mixed_dc
from pcbthermal.model import Via
from verify_slot_electrical import fixture as artwork
from verify_slot_thermal import fixture
from verify_submodel import _gerber_rect, _wrap_gerber


BOARD = s.box(0, 0, 10, 8)
RHO = 1.724e-8


def port(layer, x=5., w=10., h=8.):
    return dict(layer=layer, x_mm=x, y_mm=4., w_mm=w, h_mm=h)


def circuit(copper, ports, *, vias=(), plated=True, offsets=(0.,), **options):
    slot, = fixture().board.plated_slots
    domain, rims = BOARD, []
    for y in offsets:
        shift = np.array([0., y*.001])
        local = replace(slot, ring=slot.ring+shift, path=slot.path+shift)
        rim = s.LinearRing(local.ring*1000)
        domain = domain.difference(s.Polygon(rim))
        if plated:
            rims.append((local, rim))
    for x, y, d in vias:
        domain = domain.difference(s.Point(x, y).buffer(d/2))
    layers = len(copper)
    cfg = dict(current_A=4., ports=ports, **options)
    pads = [pad for _, pad in mixed_dc.contact_regions(cfg, layers, 10, 8)]
    heat = build_heat(domain, .5, copper, thickness_um=[35.]*layers, thickness_mm=1.6,
                      dielectric_mm=[(1.6-.035*layers)/max(layers-1, 1)]*(layers-1),
                      h=5., ambient_C=20., cut_C=None, vias=vias, interfaces=pads,
                      slot_rims=tuple(rims))
    case = SimpleNamespace(domain=domain, bounds=BOARD.bounds, copper=copper, vias=vias)
    return mixed_dc.build(case, heat, cfg, .5)


class MixedSlotDC(unittest.TestCase):
    def solve(self, dc, temperature=20., time=None):
        q, report = dc.solve(temperature, time)
        json.dumps(report, allow_nan=False)
        self.assertTrue((q >= 0.).all())
        self.assertAlmostEqual(float(q.sum()), report['copper_W'], delta=1.e-12)
        self.assertAlmostEqual(report['via_W']+report['slot_W']+report['foil_W'],
                               report['copper_W'], delta=1.e-12)
        for key, bound in [('kcl_error_A', 1.e-8), ('power_error_W', 1.e-10),
                           ('transfer_error_W_C', 1.e-10), ('projection_error_W', 1.e-12)]:
            self.assertLess(report[key], bound)
        return q, report

    def test_gerber_excellon_whole_board_automatic_pulse(self):
        # A routed G01 PTH and a clear Gerber rectangle just 10 µm outside
        # its bounds. Exercise the normal desktop entry, including fallback.
        d = artwork()
        clear = _wrap_gerber([_gerber_rect(0, 0, 10, 8), '%LPC*%', _gerber_rect(3.59, 3.59, 6.41, 4.41)])
        d['files'].insert(1, dict(name='inner.gbr', text=clear))
        d.update(cu=[35, 18, 35], runMode='pulse', heat=.04, cool=.01, steps=4, fields=True,
                 hybrid_primary=True, hybrid_quality='fast', mixed_backend='direct',
                 nonlinear=dict(enabled=True, relax=1., tolT=1.e-5, tolP=1.e-6))
        el = d['electrical']
        el['ports'][1]['layer'] = 3
        el.update(auto_time_step=True, thermal_mode='smart', maps=True,
                  current_profile=[dict(time_s=0., scale=.5), dict(time_s=.013, scale=1.)])
        result = engine.run(d)
        mesh = result['mixed_mesh']
        self.assertTrue(mesh['active'], mesh.get('reason'))
        self.assertEqual(result['refinement_status'], 'mixed')
        self.assertEqual(result['auto_hybrid']['scope'], 'board')
        window, = result['auto_hybrid']['windows']
        self.assertGreater(len(window['thermal']['tri']), 0)
        self.assertGreater(len(window['thermal']['quad']), 0)
        self.assertGreater(result['nonlinear_log']['transient']['auto_time_step']['steps'], 0)
        report = result['electrical']
        self.assertEqual(report['thermal_mesh'], 'mixed')
        self.assertTrue(report['resolved'])
        self.assertAlmostEqual(report['sample_s'], .04)
        times = np.asarray(report['history'])[:, 0]
        self.assertLess(min(abs(times-.013)), 1.e-11)
        self.assertLess(report['mapping_max_error_W'], 1.e-10)
        self.assertLess(result['transient_balance_W'], 1.e-7)
        slot, = report['plated_slots']
        self.assertEqual(slot['segments'], mesh['geometry']['slot_segments'])
        np.testing.assert_allclose(slot['rim_contact'], [1., 0., 1.], atol=1.e-12)
        np.testing.assert_allclose(slot['axial_A'], [4., 4.], atol=1.e-8)
        self.assertGreater(slot['tangential_W'], 0.)
        self.assertAlmostEqual(report['copper_W'], slot['copper_W']+report['foil_W'])

    def test_axial_resistance_antipad_feedback_and_display(self):
        dc = circuit([BOARD, s.Polygon(), BOARD], [port(1), port(3)])
        heat = dc.heat
        edges, = heat.slot_edges
        area = edges.slot.copper_area(heat.board.via_plating)
        q, result = self.solve(dc)
        slot, = result['plated_slots']
        np.testing.assert_allclose(slot['rim_contact'], [1., 0., 1.], atol=1.e-12)
        np.testing.assert_allclose(slot['axial_A'], [4., 4.], atol=1.e-9)
        self.assertLess(slot['tangential_W'], 1.e-20)
        self.assertEqual(slot['contact_W'], 0.)
        self.assertEqual(result['vias'], [])
        self.assertAlmostEqual(result['resistance_ohm'], RHO*1.565e-3/area, delta=1.e-12)
        np.testing.assert_allclose(q.sum(axis=1)/q.sum(), [.25, .5, .25], rtol=1.e-10)
        np.testing.assert_allclose(q[1, edges.cell]/q[1].sum(), edges.area_m2/area, rtol=1.e-9)
        # A warm bare middle layer changes the resistance of both gap links.
        t = np.full_like(heat.C, 20.)
        t[1] = 120.
        _, warm = self.solve(dc, t)
        self.assertAlmostEqual(warm['slot_W']/result['slot_W'], 1.+.00393*50., delta=1.e-9)
        restore = dc.snapshot()
        _, result = self.solve(dc, np.random.default_rng(31).uniform(20., 120., heat.C.shape))
        self.assertGreater(result['slot_W'], 0.)
        self.assertEqual(self.solve(dc, time=-1.)[0].sum(), 0.)
        restore()
        fields = dc.add_fields(warm)['fields']
        self.assertEqual(warm['network']['slot_indices'], [0])
        self.assertEqual(warm['network']['via_indices'], [])
        values = {k: np.frombuffer(b64decode(v), '<f4') for k, v in fields.items()}
        self.assertTrue(all(np.isfinite(v).all() for v in values.values()))
        np.testing.assert_allclose(values['copper_W'].sum(), warm['copper_W'], rtol=1.e-6)
        np.testing.assert_allclose(values['J_A_mm2'].max(), 4./(area*1.e6), rtol=1.e-6)

    def test_tangential_resistance_same_layer(self):
        # Fully contacted caps leave two equal uncontacted straight walls
        # carrying current in parallel, with no other path between the caps.
        caps = s.union_all([s.box(0, 0, 4, 8), s.box(6, 0, 10, 8)])
        dc = circuit([caps], [port(1, 2., 4.), port(1, 8., 4.)], alpha_per_K=0.)
        q, result = self.solve(dc)
        edge, = dc.heat.slot_edges
        slot, = result['plated_slots']
        self.assertEqual(slot['axial_A'], [])
        self.assertEqual(slot['axial_W'], 0.)
        self.assertAlmostEqual(slot['tangential_W'], result['copper_W'], delta=1.e-12)
        # Correct polygon lengths to the true perimeter and plating area.
        snapped = s.Polygon(dc.heat.integration_mesh.xy[edge.a]).length
        length = 2.*edge.slot.perimeter/snapped
        effective_t = edge.slot.copper_area(dc.heat.board.via_plating)/edge.slot.perimeter
        expected = RHO*length/(2.*effective_t*.0016)
        self.assertAlmostEqual(result['resistance_ohm'], expected, delta=1.e-12)
        self.assertGreater(q[~dc.heat.fill].sum(), 0.)
        np.testing.assert_array_equal(self.solve(dc, 80.)[0], q)

    def test_only_edges_can_connect_and_no_duplicate_network(self):
        ports = [port(1), port(2)]
        for copper, plated in [(BOARD, False), (s.box(1, 3, 3.6, 5), True),
                               (BOARD.difference(s.box(3.59, 3.59, 6.41, 4.41)), True)]:
            with self.subTest(plated=plated, area=copper.area):
                with self.assertRaisesRegex(mixed_dc.ConnectivityError, '未导通'):
                    circuit([BOARD, copper], ports, plated=plated)
        with self.assertRaisesRegex(mixed_dc.ConnectivityError, '同一连通网络'):
            circuit([BOARD]*2, ports, additional_networks=[dict(ports=ports, current_A=3.)])

    def test_round_barrel_parallel_to_slot(self):
        dc = circuit([BOARD]*2, [port(1), port(2)], vias=[(2., 2., .4)], alpha_per_K=0.)
        _, result = self.solve(dc)
        slot, = result['plated_slots']
        via, = result['vias']
        self.assertEqual((slot['slot_index'], via['via_index']), (0, 0))
        self.assertGreater(result['via_W'], 0.)
        plate = dc.heat.board.via_plating
        slot_area = dc.heat.slot_edges[0].slot.copper_area(plate)
        via_area = Via(.002, .002, .0004).copper_area(plate)
        self.assertAlmostEqual(result['resistance_ohm'], RHO*1.565e-3/(slot_area+via_area), delta=1.e-12)
        np.testing.assert_allclose(slot['axial_A'][0]+via['segments_A'][0], 4., atol=1.e-8)

    def test_two_slots_in_one_or_two_networks(self):
        together = circuit([BOARD]*2, [port(1), port(2)], offsets=(2., -2.))
        _, report = self.solve(together)
        np.testing.assert_allclose([s['axial_A'] for s in report['plated_slots']], [[2.], [2.]])
        # The first physical slot belongs to the second network with
        # bottom-to-top current. Network order cannot determine slot IDs.
        rails = s.union_all([s.box(0, 0, 10, 3.5), s.box(0, 4.5, 10, 8)])
        first = [dict(port(k, h=3.), y_mm=2.) for k in (1, 2)]
        second = [dict(port(k, h=3.), y_mm=6.) for k in (2, 1)]
        other = dict(name='upper', current_A=3., ports=second)
        split = circuit([rails]*2, first, offsets=(2., -2.), name='lower', additional_networks=[other])
        q, report = self.solve(split)
        slots = report['plated_slots']
        self.assertEqual([(s['slot_index'], s['network_name']) for s in slots], [(0, 'upper'), (1, 'lower')])
        np.testing.assert_allclose([s['axial_A'] for s in slots], [[-3.], [4.]])
        self.assertAlmostEqual(report['slot_W'], float(q.sum()), delta=1.e-12)


if __name__ == '__main__':
    unittest.main()
