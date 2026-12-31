"""Automatic P1/Q1 window selection, plus real BLDC geometry and solves."""
import json
import unittest
from unittest.mock import patch

import numpy as np
import shapely as s

from adaptive.auto_window import recommended_sizes, select_window, select_windows
from adaptive.hybrid_heat import build_heat
from adaptive.hybrid_patch import CoupledPatch, geometry_patch, heater_power
from pcbthermal.model import Board
from signal_integrity import ground, patch_geometry
from verify_si_board_caps import bldc_input
from verify_si_geometry import payload


class Windows(unittest.TestCase):
    def setUp(self):
        self.d = dict(payload(), cu=[35, 35], thick=1.6, plate=20)
        self.board, _ = patch_geometry(self.d)

    def test_shifted_origin_and_drill(self):
        # With the default margin the left cut would bisect the drill at x=2.
        self.d['sources'] = [['off', 1, 1, 1, 1, 1, 0], ['heat', 2, 7, 2, 1, 1, .1]]
        cfg, info = select_window(self.d, self.board)
        case = geometry_patch(self.d, self.board, cfg)
        self.assertEqual(info['source_indices'], [1])
        self.assertEqual(case.sources[0][0], 1)
        self.assertEqual(case.sources[0][1].bounds, (6.5, 1.5, 7.5, 2.5))
        cut = s.box(*case.bounds)
        self.assertTrue(self.board['_domain'].covers(cut))
        self.assertFalse(cut.boundary.intersects(self.board['_drill_cut']))
        self.assertNotEqual(case.bounds[0], 2.)

    def test_overlap_and_priority(self):
        board = dict(self.board, _domain=s.box(0, 0, 110, 25))
        self.d['sources'] = [
            ['cold', 1, 95, 10, 3, 3, .01],
            ['hot', 1, 30, 10, 2, 2, 2.],
            ['back', 2, 31, 11, 3, 3, .5],
            ['warm', 1, 65, 10, 2, 2, .5],
        ]
        electric = dict(bounds_mm=[.2, 4., 1.2, 5.], current_A=-8.)
        result = select_windows(self.d, board, electric)
        self.assertEqual([r['source_indices'] for _, r in result], [[], [1, 2], [3]])
        self.assertTrue(s.box(*result[0][0]['bounds_mm']).covers(s.box(*electric['bounds_mm'])))
        self.assertEqual([r['power_W'] for r in result[1][0]['heaters']], [2., .5])
        self.assertEqual([r['layer'] for r in result[1][0]['heaters']], [0, 1])
        for _, info in result:
            self.assertEqual(info['uncovered_indices'], [0])
            self.assertIn('cold', ' '.join(info['warnings']))
        json.dumps(result, allow_nan=False)

    def test_heat_in_void(self):
        self.d['sources'] = [['hole', 1, 2, 2, .1, .1, 1.]]
        with self.assertRaisesRegex(ValueError, '钻孔'):
            select_window(self.d, self.board)
        self.d['sources'].append(['warm', 1, 3, 2, 1., 1., .1])
        cfg, info = select_window(self.d, self.board)
        self.assertEqual(info['source_indices'], [1])
        self.assertEqual(info['uncovered_indices'], [0])
        self.assertEqual(len(cfg['heaters']), 1)

    def test_diagonal_pitch(self):
        self.d['sources'] = [['warm', 1, 8., 8., 1., 1., .01]]
        coarse, _ = select_window(self.d, self.board)
        # The indexed artwork is in Gerber coordinates with origin (10,20).
        trace = s.Polygon([(15, 25), (18, 28), (15, 28)])
        board = dict(self.board, _indexes=[(s.STRtree([trace]), None), self.board['_indexes'][1]])
        fine, info = select_window(self.d, board)
        self.assertAlmostEqual(info['diagonal_mm'], 3*2**.5)
        self.assertLess(fine['pitch_mm'], coarse['pitch_mm'])

    def test_partial_power(self):
        board = dict(self.board, _domain=s.box(0, 0, 100, 20))
        self.d['sources'] = [['hot', 1, 15, 10, 2, 2, 1.], ['wide', 2, 30, 10, 30, 2, .3]]
        cfg, info = select_window(self.d, board)
        self.assertEqual(info['source_indices'], [0, 1])
        self.assertEqual(info['partial_sources'], [1])
        self.assertEqual(info['uncovered_indices'], [1])
        self.assertEqual(cfg['heaters'][0]['power_W'], 1.)
        portion = s.box(*cfg['bounds_mm']).intersection(s.box(15, 9, 45, 11))
        self.assertAlmostEqual(cfg['heaters'][1]['power_W'], .3*portion.area/60)

    def test_notch_and_slot(self):
        notch = s.box(0., 7., 5., 10.)
        slot = s.box(8., 3., 8.5, 4.).boundary
        board = dict(self.board, _domain=self.board['_domain'].difference(notch),
                     _slot_rims=[('', slot, .5)])
        self.d['sources'] = [['H', 1, 5., 5., 1., 1., .02]]
        cfg, _ = select_window(self.d, board)
        window = s.box(*cfg['bounds_mm'])
        self.assertTrue(window.covers(s.box(4.5, 4.5, 5.5, 5.5)))
        self.assertFalse(window.intersects(slot))
        self.assertTrue(board['_domain'].covers(window))
        with self.assertRaises(ValueError):
            select_window(self.d, board, dict(bounds_mm=[2, 8, 3, 9]))

    def test_clearance(self):
        # A real board corner may meet a heater. A notch is not an artificial
        # cut, and a heater squeezed against it cannot be reviewed safely.
        self.d['sources'] = [['edge', 1, .5, .5, 1., 1., .3]]
        cfg, _ = select_window(self.d, self.board)
        self.assertEqual(cfg['bounds_mm'][:2], [0., 0.])
        board = dict(self.board, _domain=self.board['_domain'].difference(s.box(4., 5., 8., 10.)))
        self.d['sources'] = [['edge', 1, 6., 4.35, 1., 1., .3]]
        with self.assertRaisesRegex(ValueError, '间距'):
            select_window(self.d, board)
        self.d['sources'][0][3] = 3.95
        cfg, _ = select_window(self.d, board)
        self.assertGreaterEqual(cfg['bounds_mm'][3]-4.45, 2*cfg['pitch_mm']-1.e-8)
        self.assertLess(cfg['bounds_mm'][3], 5.)

    def test_budget_and_load(self):
        self.d['sources'] = [['H', 1, 5, 5, 2, 2, 1.]]
        with patch('adaptive.auto_window.memory.desktop_budget_bytes', return_value=150e6):
            cfg, info = select_window(self.d, self.board)
            self.assertTrue(info['budget_limited'])
            self.assertGreater(cfg['pitch_mm'], .1)
        with patch('adaptive.auto_window.memory.desktop_budget_bytes', return_value=0):
            with self.assertRaisesRegex(ValueError, '预算'):
                select_window(self.d, self.board)
        for power in [0., -1., float('nan')]:
            self.d['sources'][0][-1] = power
            with self.assertRaises(ValueError):
                select_window(self.d, self.board)


class Quality(unittest.TestCase):
    def test_preview(self):
        def pitches(**data):
            info = recommended_sizes(data)
            self.assertEqual(info['recommended'], 'balanced')
            profiles = info['profiles']
            for p in profiles.values():
                self.assertAlmostEqual(p['triangle_mm'], .16*p['pitch_mm'])
            return [profiles[k]['pitch_mm'] for k in ('fast', 'balanced', 'fine')]

        light, medium, heavy = [.32, .2, .125], [.2, .125, .08], [.16, .1, .0625]
        self.assertEqual(pitches(pth=True), light)
        self.assertEqual(pitches(drill={'text': 'M48'}), medium)
        self.assertEqual(pitches(vias=[[2, 2, .5]]*19, non_plated=[[1, 1, .5]]), heavy)
        self.assertEqual(pitches(cell=.5), medium)
        self.assertEqual(pitches(cell=.25), heavy)
        self.assertEqual(pitches(sources=[['Q', 1, 3, 4, 2, 2, 1.]]), heavy)
        self.assertEqual(pitches(sources=[[f'Q{i}', 1, i, i, 1, 1, .01] for i in range(3)]), medium)
        el = dict(enabled=True, current_A=1., additional_networks=[
            dict(current_A=20., current_profile=[dict(scale=0.), dict(scale=.75)])])
        self.assertEqual(pitches(electrical=el), heavy)
        self.assertEqual(pitches(hybrid_peak_A=0., electrical=el), light)
        self.assertEqual(pitches(hybrid_peak_A=15.), heavy)
        el['additional_networks'][0]['current_profile'][1]['scale'] = .25
        self.assertEqual(pitches(electrical=el), medium)
        self.assertEqual(pitches(electrical=dict(el, enabled=False)), light)
        outlets = [dict(role='out', outlet_A=8.), dict(role='out', outlet_A=7.)]
        self.assertEqual(pitches(electrical=dict(enabled=True, return_mode='amps', ports=outlets)), heavy)

    def test_window_profiles(self):
        d = dict(payload(), cu=[35, 35], thick=1.6, plate=20, sources=[['H', 1, 5, 5, 2, 2, 1.]])
        board, _ = patch_geometry(d)
        electric = dict(bounds_mm=[3., 4., 4., 6.], current_A=2.)
        default = select_window(d, board, electric)
        self.assertEqual(default, select_window(dict(d, hybrid_quality='balanced'), board, electric))
        for name, pitch in [('fast', .16), ('balanced', .1), ('fine', .0625)]:
            cfg, info = select_window(dict(d, hybrid_quality=name), board, electric)
            self.assertFalse(info['budget_limited'])
            self.assertEqual(cfg['quality'], dict(preset=name, pitch_mm=pitch,
                                                  triangle_mm=.16*pitch, electric_pitch_mm=pitch))
            self.assertEqual(cfg['pitch_mm'], pitch)
            self.assertEqual(cfg['electric_pitch_mm'], pitch)
            self.assertTrue(s.box(*cfg['bounds_mm']).covers(s.box(*electric['bounds_mm']).buffer(2*pitch)))
            self.assertEqual(cfg['heaters'], default[0]['heaters'])
        with self.assertRaisesRegex(ValueError, '档位'):
            select_window(dict(d, hybrid_quality='bad'), board)

    def test_memory_guard(self):
        d = dict(payload(), thick=1.6, sources=[['H', 1, 5, 5, 2, 2, 1.]])
        board, _ = patch_geometry(d)
        with patch('adaptive.auto_window.memory.desktop_budget_bytes', return_value=150e6):
            pitches = []
            for mode in ('fast', 'balanced', 'fine'):
                cfg, info = select_window(dict(d, hybrid_quality=mode), board)
                self.assertTrue(info['budget_limited'])
                self.assertIn('预算', ' '.join(info['warnings']))
                pitches.append(cfg['pitch_mm'])
            self.assertGreaterEqual(pitches[0], 1.5*pitches[1])
            self.assertEqual(pitches[2], pitches[1])
        with patch('adaptive.auto_window.memory.desktop_budget_bytes', return_value=0):
            with self.assertRaisesRegex(ValueError, '预算'):
                select_window(dict(d, hybrid_quality='fine'), board)


class BoardEdges(unittest.TestCase):
    def setUp(self):
        self.board = Board(width=.008, height=.006, h_top=0., h_bottom=0., h_side=25.)

    def build(self, width, **kw):
        box = s.box(0., 0., width, 6.)
        return build_heat(box, .65, [box, box], thickness_um=[35, 35], dielectric_mm=[1.53],
                          ambient_C=25., h=0., board_template=self.board, **kw)

    def test_full_board(self):
        net = self.build(8., cut_C=100.)
        self.assertTrue(np.isnan(net.cut_C).all())
        self.assertAlmostEqual(net.g.sum(), .028*.0016*25.)
        net.solve(np.full(net.fill.shape, .01/net.fill.size))
        self.assertEqual(net.cut_W, 0.)
        self.assertAlmostEqual(net.convection_W, .01, places=10)

    def test_one_cut(self):
        def profile(k, xy):
            self.assertTrue((xy[:, 0] == 4.).all())
            return 30.+k
        net = self.build(4., cut_C=profile, layer_k=[200., 300.])
        self.assertAlmostEqual(net.g.sum(), .014*.0016*25.)
        cut = net.mesh.xy[:, 0] == 4.
        self.assertTrue(np.isnan(net.cut_C[:, ~cut]).all())
        net.update_cut(lambda k, xy: profile(k, xy)+3.)
        self.assertTrue((net.cut_C[1, cut] == 34.).all())
        net.solve(np.zeros(net.fill.shape), dt=.05)
        self.assertLess(net.balance_W, 1.e-10)
        with self.assertRaises(ValueError):
            self.build(4., layer_k=[200.])


class Packages(unittest.TestCase):
    def build(self, cut=None):
        box = s.box(0., 0., 5., 4.)
        return build_heat(box, .5, [box], thickness_um=[35], dielectric_mm=[], thickness_mm=1.6,
                          ambient_C=25., h=60., cut_C=cut)

    def test_steady_pads_and_cut(self):
        net = self.build(25.)
        a = heater_power(net, [(0, s.box(0, 1, 1, 2), .15), (0, s.box(2, 2, 3, 3), .35)])
        b = heater_power(net, [(0, s.box(3, 1, 4, 2), .25)])
        free, capacity = net._free.copy(), net.C.copy()
        net.add_packages([('Q1', [(2., .01), (3., .02)], a), ('Q2', [(1., .04)], b)])
        np.testing.assert_array_equal(net._free, free)
        np.testing.assert_array_equal(net.C, capacity)
        self.assertAlmostEqual(net.package_capacity_J_K, .07)
        for cut in (25., 40.):
            net.update_cut(lambda k, xy: cut)
            t = net.solve(a+b)
            junction = net.accept_packages()
            # At steady state each terminal sees its weighted mean pad
            # temperature plus the drop along its own series resistance.
            for name, r, q in [('Q1', 5., a), ('Q2', 1., b)]:
                contact = (q[0] @ (net.mean @ t[0]))/q.sum()
                self.assertAlmostEqual(junction[name], contact+r*q.sum(), places=9)
            self.assertAlmostEqual(net.cut_W+net.convection_W, .75, places=9)

    def test_pulse_and_picard_retries(self):
        net = self.build()
        q = net.op.areas[None, :]/net.op.areas.sum()
        net.add_packages([('Q', [(2., .01), (4., .03)], q)])
        # Uniform heating and loss reduce this mesh to a three-node circuit.
        G = np.array([[.5, -.5, 0.], [-.5, .75, -.25], [0., -.25, .25+net.g.sum()]])
        C = np.array([.01, .03, net.C.sum()])
        previous, old = None, np.zeros(3)
        for dt in (.01, .01, .1):
            # A discarded Picard attempt must not advance junction storage.
            net.solve(1.5*q, previous, dt)
            t = net.solve(1.2*q, previous, dt)
            expected = np.linalg.solve(G+np.diag(C/dt), [1., 0., .2]+C*old/dt)
            np.testing.assert_allclose(t, 25.+expected[2], atol=1.e-9, rtol=0)
            self.assertAlmostEqual(net.accept_packages()['Q'], 25.+expected[0], places=9)
            self.assertAlmostEqual(net.storage_W, C @ (expected-old)/dt, places=9)
            self.assertLess(net.balance_W, 1.e-10)
            previous, old = t, expected

    def test_coupled_step(self):
        from verify_hybrid_patch import example
        d = example()
        case = geometry_patch(d, patch_geometry(d)[0], d['local_hybrid'])
        sim = CoupledPatch(case, .25, load_current_A=4., horizon_s=.1)
        sim.heat.add_packages([('Q', [(2., .1)], sim.base)])
        t, row = sim.solve(4., dt=.1)
        tj = sim.heat.accept_packages()['Q']
        self.assertGreater(row['iterations'], 1)
        # One implicit storage increment, irrespective of the Picard count.
        stored = (sim.heat.C*(t-25.)).sum()+.1*(tj-25.)
        self.assertAlmostEqual(stored/.1, row['storage_W'], places=9)
        self.assertLess(row['balance_W'], 1.e-9)


class BLDC(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.d = bldc_input()
        cls.board, _ = patch_geometry(cls.d)

    def solve(self, row, electrical=None):
        d = dict(self.d, sources=[row])
        cfg, info = select_window(d, self.board, electrical)
        case = geometry_patch(d, self.board, cfg)
        self.assertEqual(info['drills'], len(case.vias))
        self.assertGreater(info['diagonal_mm'], 1.)
        amps = cfg.get('current_A', 0.)
        sim = CoupledPatch(case, cfg['pitch_mm'], electric_pitch=cfg['electric_pitch_mm'],
                           load_current_A=amps)
        _, result = sim.solve(amps)
        self.assertLess(result['balance_W'], 1.e-8)
        self.assertAlmostEqual(result['heater_W'], row[-1])
        self.assertGreater(result['thermal_xy_tri'], 0)
        self.assertGreater(result['thermal_xy_quad'], 0)
        return result, info

    def test_phase_u(self):
        contacts = [ground._locate(pin, 'source', self.board, 'U', .8)['region']
                    for pin in ('Q1_3', 'Q2_4')]
        electric = dict(net='U', source='Q1_3', sink='Q2_4', current_A=8., contact_mm=.8,
                        bounds_mm=s.union_all(contacts).bounds)
        result, _ = self.solve(['Q2', 1, 16.75, 31.25, 2.5, 2.5, 1.], electric)
        self.assertAlmostEqual(result['drop_V']*8., result['joule_W'], places=10)
        self.assertGreater(result['electric_nodes'], 0)

    def test_dense_vias(self):
        result, info = self.solve(['H', 1, 7.5, 47.5, 3., 3., 1.])
        self.assertEqual(info['drills'], 32)
        self.assertEqual(result['electric_nodes'], 0)


if __name__ == '__main__':
    unittest.main(verbosity=2)
