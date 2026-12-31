"""Small physical networks and manufactured fields for foil cross sections."""
import json
import math
from types import SimpleNamespace
import unittest

import numpy as np
import shapely as s
from shapely.affinity import rotate

from adaptive.current_sections import _Plane, analyze
from adaptive.hybrid_fem import operators
from adaptive.hybrid_grading import current_detail
from adaptive.hybrid_heat import build_heat
from adaptive.hybrid_mesh import Mesh
from electrical import mixed_dc


def _board(copper, ports=((1.,6.), (11.,6.)), *, pitch=.4, angle=0., amps=8., size=.4):
    copper = rotate(copper, angle, (6., 6.))
    case = SimpleNamespace(copper=[copper], domain=s.box(0., 0., 12., 12.),
                           vias=[], bounds=(0., 0., 12., 12.))
    electrodes = [rotate(s.Point(*p), angle, (6.,6.)) for p in ports]
    cfg = dict(current_A=amps, ports=[dict(layer=1, x_mm=p.x, y_mm=p.y, w_mm=size,
                                          h_mm=size) for p in electrodes])
    heat = build_heat(case.domain, pitch, case.copper, thickness_um=[35], dielectric_mm=[],
                      h=12., ambient_C=20.,
                      interfaces=[p for _, p in mixed_dc.contact_regions(cfg, 1, 12., 12.)])
    dc = mixed_dc.build(case, heat, cfg, pitch)
    dc.solve(20.)
    return dc, case, pitch


def _plane(dc, case):
    net, = dc.members
    return _Plane(net, np.arange(len(net.rows)), case.copper[0])


_STRIP = s.box(.5, 4.8, 11.5, 7.2)
_NECK = _STRIP.difference(s.box(5.7, 3., 6.3, 5.6)).difference(s.box(5.7, 6.4, 6.3, 9.))


class Sections(unittest.TestCase):
    def test_short_neck_and_rotation_request_real_grading(self):
        for angle in (0., 23., 45.):
            with self.subTest(angle=angle):
                dc, case, pitch = _board(_NECK, angle=angle)
                requests, info = analyze(dc, case, pitch, 'balanced')
                json.dumps(info, allow_nan=False)
                neck = next(r for r in info['candidates'] if r['reason'] == 'neck')
                self.assertAlmostEqual(abs(neck['section_A']), 8., places=7)
                self.assertAlmostEqual(neck['width_mm'], .8, places=6)
                self.assertAlmostEqual(neck['width_ratio'], 1/3, places=6)
                self.assertLess(neck['axial_cells'], 3)
                self.assertEqual(neck['decision'], 'refine')
                self.assertTrue(any(r['reason'] == 'neck' for r in requests))
                levels = np.zeros((30, 30), np.uint8)
                _, detail, grading = current_detail(case, pitch, levels, None, requests,
                                                    xy_budget=10000)
                self.assertGreater(grading['accepted'], 0)
                self.assertGreater(detail[15, 15], 0)

    def test_bend_crowding_and_stops(self):
        bend = s.union(s.box(.5, 6.25, 8.75, 7.75), s.box(7.25, .5, 8.75, 7.))
        ports = [(1., 7.), (8., 1.)]
        requests, info = analyze(*_board(bend, ports), 'balanced')
        self.assertTrue(any(r['reason'] == 'crowding' for r in requests))
        row = info['candidates'][0]
        self.assertEqual(row['kind'], 'crowding')
        self.assertLess(row['effective_width_mm'], .8*row['width_mm'])
        self.assertGreater(row['flux_jump'], .08)
        self.assertFalse(analyze(*_board(bend, ports, amps=.02), 'balanced')[0])
        self.assertFalse(analyze(*_board(bend, ports, pitch=.1), 'balanced')[0])

    def test_straight_step_and_electrode_guard(self):
        for angle in (0., 45.):
            dc, case, pitch = _board(_STRIP, angle=angle)
            t = math.radians(angle)
            cut = _plane(dc, case).section([6., 6.], [math.cos(t), math.sin(t)])
            self.assertAlmostEqual(cut['width_mm'], 2.4)
            self.assertAlmostEqual(cut['section_A'], 8.)
            self.assertAlmostEqual(cut['crowding_ratio'], 1., delta=.01)
            requests, info = analyze(dc, case, pitch, 'balanced')
            self.assertFalse(requests)
            self.assertGreater(info['skipped']['contact'], 0)
        step = _STRIP.difference(s.box(6., 3., 12., 5.6)).difference(s.box(6., 6.4, 12., 9.))
        requests, info = analyze(*_board(step), 'balanced')
        self.assertFalse(any(r['reason'] == 'neck' for r in requests))
        self.assertTrue(any(r['kind']=='step' and r['width_ratio'] is None
                            for r in info['candidates']))

    def test_branch_slit_and_antipad(self):
        tee = s.union(s.box(.5, 6.5, 11.5, 7.5), s.box(5.5, .5, 6.5, 7.))
        dc, case, pitch = _board(tee, [(6., 1.), (1., 7.), (11., 7.)])
        plane = _plane(dc, case)
        for x, sign in ((3., -1), (9., 1)):
            self.assertAlmostEqual(plane.section([x, 7.], [1,0])['section_A'], sign*4., delta=.01)
        self.assertFalse(any(r['reason']=='neck' for r in analyze(dc, case, pitch, 'balanced')[0]))
        for gap, width in ((s.box(4., 5.98, 8., 6.02), 1.18), (s.Point(6., 6.).buffer(.85), .35)):
            dc, case, _ = _board(_STRIP.difference(gap))
            plane = _plane(dc, case)
            self.assertIsNone(plane.section([6.,6.], [1,0]))
            cuts = [plane.section([6., y], [1,0]) for y in (5.,7.)]
            for row in cuts:
                self.assertAlmostEqual(row['width_mm'], width, delta=1.e-5)
                self.assertAlmostEqual(row['section_A'], 4., delta=.01)

    def test_bilinear_zero_crossing_and_clipped_energy(self):
        # V=x(y-1), unit sheet conductance. The normal component changes
        # sign at the midpoint. A midpoint sample alone would see no flux.
        xy = np.array([[0.,0.],[2.,0.],[2.,2.],[0.,2.]])
        mesh = Mesh(xy, np.empty((0,3), int), np.arange(4)[None,:])
        net = SimpleNamespace(mesh=mesh, op=operators(mesh), n=4, groups=np.arange(4),
                              terminals=[], vias=SimpleNamespace(nodes=np.empty(0, int)),
                              voltage=xy[:,0]*(xy[:,1]-1), foil=np.ones(1),
                              foil_rho=np.ones(1), foil_loss=np.array([20./3.]))
        plane = _Plane(net, np.arange(1), s.box(0.,0.,2.,2.))
        cut = plane.section([1.,1.], [1,0])
        self.assertAlmostEqual(cut['gradient_A'], 0.)
        self.assertAlmostEqual(cut['crowding_ratio'], 1.9, places=7)
        self.assertAlmostEqual(cut['effective_width_mm'], 1.5)
        self.assertAlmostEqual(plane.window([1.,1.], 1.), 7./6.)

    def test_accepted_foil_law_survives_rollback(self):
        dc, case, pitch = _board(_NECK)
        net, = dc.members
        before = net.foil_loss, net.foil_rho, net.amps
        restore = dc.snapshot()
        dc.solve(80., time_s=-1.)
        self.assertFalse(analyze(dc, case, pitch, 'balanced')[0])
        restore()
        self.assertIs(net.foil_loss, before[0])
        self.assertIs(net.foil_rho, before[1])
        self.assertEqual(net.amps, before[2])
        self.assertAlmostEqual(_plane(dc, case).window([6.,6.], 12.), before[0].sum())

    def test_absent_or_unmatched_contour_is_read_only(self):
        dc, case, pitch = _board(_NECK)
        original = dc.members[0].power.copy()
        for shape in (s.Polygon(), s.box(0., 0., .1, .1)):
            case.original_copper = [shape]
            regions, stats = analyze(dc, case, pitch, 'balanced')
            self.assertFalse(regions)
            self.assertFalse(stats['candidates'])
            self.assertEqual(stats['skipped']['no_outline'], 1)
            np.testing.assert_array_equal(dc.members[0].power, original)


if __name__ == '__main__':
    unittest.main()
