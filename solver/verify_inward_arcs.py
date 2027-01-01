"""Adversarial PCB contours for one-sided chord reduction, in mm."""
from dataclasses import replace
import unittest

import numpy as np
import shapely as s
from shapely.affinity import rotate, translate

from adaptive.hybrid_arcs import compact_arcs
from adaptive.hybrid_patch import Patch
from adaptive.hybrid_quality import compact_rims


def artwork(*copper):
    domain = s.box(0., 0., 6., 5.)
    return Patch(domain.bounds, domain, list(copper), [35]*len(copper),
                 [], 25., 1.6, [], [], 0, None, None, None)


def rounded():
    # Unequal chords and small reversals from the intersection of two strokes.
    t = np.linspace(-.9, .9, 85)
    r = .14 + .000025*np.cos(np.arange(len(t))*np.pi/2)
    path = np.column_stack((3.+r*np.cos(t), 2.+r*np.sin(t)))
    return s.Polygon([(1., 1.), (3., 1.), *path, (3., 3.), (1., 3.)])


class InwardArcs(unittest.TestCase):
    def reduced(self, case, protected=()):
        snapshot = s.to_wkb(case.copper)
        new, stats = compact_arcs(case, .16, protected, inward=True)
        np.testing.assert_array_equal(snapshot, s.to_wkb(case.copper))
        self.assertIs(new.domain, case.domain)
        for a, b in zip(case.copper, new.copper):
            self.assertTrue(b.is_valid)
            if a.is_empty:
                self.assertTrue(b.is_empty)
                continue
            self.assertTrue(a.covers(b))
            self.assertEqual((b-a).area, 0.)
            self.assertLessEqual(b.area, a.area)
            self.assertEqual(s.get_num_geometries(a), s.get_num_geometries(b))
            for x, y in zip(s.get_parts(a), s.get_parts(b)):
                self.assertEqual(len(x.interiors), len(y.interiors))
                self.assertLessEqual(x.area-y.area, .001*x.area)
                self.assertLessEqual(s.hausdorff_distance(x.boundary, y.boundary, densify=.25), .001)
        return new, stats

    def test_rotations_reversals_and_open_arc(self):
        for angle in [0, 28, 113, 243]:
            with self.subTest(angle=angle):
                p = rotate(rounded(), angle, origin=(2., 2.))
                reverse = s.Polygon(np.roll(s.get_coordinates(p)[:-1][::-1], 25, axis=0))
                result, stats = self.reduced(artwork(p, reverse, s.Polygon()))
                self.assertTrue(result.copper[0].equals(result.copper[1]))
                self.assertGreater(stats['shared_arc_groups'], 0)
                self.assertLess(s.get_num_coordinates(result.copper[0]), .65*s.get_num_coordinates(p))
                self.assertAlmostEqual(stats['arc_removed_mm2'][0], p.area-result.copper[0].area)

    def test_concave_and_opposed_shared_boundary(self):
        p = rounded()
        negative = s.box(.1, .1, 5., 4.)-p
        for case in [artwork(negative), artwork(p, negative)]:
            self.assertIs(self.reduced(case)[0], case)

    def test_guards(self):
        p = rounded()
        region = s.box(3., 1.7, 3.5, 2.3)
        for case, protected in [(artwork(p), [region]),
                                (replace(artwork(p), sources=[(0, region, 1.)]), []),
                                (replace(artwork(p), foil=p), []),
                                (artwork(p, translate(p, xoff=.00001)), [])]:
            self.assertIs(self.reduced(case, protected)[0], case)
        cross = s.box(2.9, 1.96, 3.4, 2.04)
        for case, fixed in [(artwork(p, cross), []), (artwork(p), [cross])]:
            changed, _ = self.reduced(case, fixed)
            b = changed.copper[0]
            self.assertLess(s.get_num_coordinates(b), s.get_num_coordinates(p))
            self.assertTrue((p.boundary & cross.boundary).equals(b.boundary & cross.boundary))
            if fixed:
                self.assertTrue((p & cross).equals(b & cross))

    def test_local_island_budget(self):
        disc = s.Point(4.5, 2.).buffer(.03, quad_segs=48)
        case = artwork(s.MultiPolygon([rounded(), disc]))
        result, _ = self.reduced(case)
        self.assertLess(s.get_num_coordinates(result.copper[0].geoms[0]), s.get_num_coordinates(rounded()))
        self.assertTrue(result.copper[0].geoms[1].equals(disc))

    def test_contact_in_removed_sliver(self):
        shape = rounded()
        trial, _ = self.reduced(artwork(shape))
        point = (shape-trial.copper[0]).representative_point()
        for geometry in [point, s.LineString([point, translate(point, xoff=1.e-8)])]:
            result, _ = self.reduced(artwork(shape), [geometry])
            self.assertTrue(result.copper[0].covers(geometry))

    def test_via_rim_and_arc_share_one_budget(self):
        center = s.Point(3., 2.)
        hole = center.buffer(.16, quad_segs=24)
        annulus = center.buffer(.32, quad_segs=24)-hole
        case = artwork(annulus, s.Polygon(), annulus)
        case = replace(case, domain=case.domain-hole, vias=[(3., 2., .32)])
        protected, walls, _ = compact_rims(case, .16, inward=True, protected=[annulus])
        self.assertIs(protected, case)
        self.assertFalse(walls)
        edited, walls, info = compact_rims(case, .16, inward=True)
        self.assertLess(info['rim_vertices_after'], info['rim_vertices_before'])
        self.assertIn((3., 2.), walls)
        self.assertTrue(case.domain.covers(edited.domain))
        self.assertEqual(edited.vias, case.vias)
        final, _ = compact_arcs(edited, .16, inward=True, original=case.copper)
        for k in (0, 2):
            self.assertTrue(annulus.covers(final.copper[k]))
            self.assertLessEqual(annulus.area-final.copper[k].area, .001*annulus.area)
            self.assertTrue(final.copper[k].boundary.covers(final.domain.interiors[0]))
        self.assertTrue(final.copper[1].is_empty)
        # The discretized bore is slightly larger than the CAD bore. Use
        # a known through-layer temperature drop to catch accidental use of
        # that mesh radius for the conducting cross-section.
        from adaptive.hybrid_heat import axial_heat, build_heat
        for plating in (25., 12.5):
            expected = 385.*np.pi*plating*1.e-6*(.32e-3-plating*1.e-6)/1.53e-3
            for board, rim in [(case, {}), (final, walls)]:
                net = build_heat(board.domain, .16, board.copper, thickness_um=board.cu,
                                 dielectric_mm=[.7475, .7475], h=10., ambient_C=25.,
                                 vias=board.vias, walls=rim, plating_um=plating, monitor_vias=True)
                t = np.broadcast_to(np.array([[26.], [150.], [25.]]), net.C.shape)
                np.testing.assert_allclose(axial_heat(net, t, 1), [expected], rtol=1.e-10, atol=0.)

    def test_engine_gerber(self):
        # Uniform 10 A top strip with true area electrodes. Its analytical
        # resistance must not be changed by an unrelated bottom-layer arc.
        import engine
        from verify_mixed_primary import _project
        from verify_submodel import _gerber_rect, _gerber_region, _make_outline_gerber, _wrap_gerber
        outline = _make_outline_gerber([(0, 0), (20, 0), (20, 10), (0, 10)])
        top = _wrap_gerber([_gerber_rect(0., 4., 20., 6.)])
        bottom = _wrap_gerber([_gerber_region(s.get_coordinates(rounded())[:-1])])
        for electric in (False, True):
            for preset in ('fast', 'balanced'):
                with self.subTest(electric=electric, preset=preset):
                    data, cfg = _project(electric)
                    if electric:
                        cfg.pop('rects')
                    else:
                        data['thermal_smart_board'] = True
                    data.update(edge=dict(name='edge.gko', text=outline), hybrid_quality=preset,
                                files=[dict(name='top.gtl', text=top), dict(name='bottom.gbl', text=bottom)])
                    result = engine.run(data)
                    self.assertTrue(result['mixed_mesh']['active'])
                    geo = result['mixed_mesh']['geometry']
                    self.assertLess(geo['copper_vertices_after'], geo['copper_vertices_before'])
                    self.assertEqual(geo['arc_removed_mm2'][0], 0.)
                    self.assertGreater(geo['arc_removed_mm2'][1], 0.)
                    self.assertLess(abs(result['balance']), 1.e-7)
                    if electric:
                        # 20 mm minus two equipotential 0.1 mm contact strips.
                        r = 1.724e-8*.0198/(.002*35.e-6)
                        row = result['electrical']
                        np.testing.assert_allclose(row['effective_mOhm'], 1000*r, rtol=1.e-8)
                        np.testing.assert_allclose(row['copper_W'], 100*r, rtol=1.e-8)


if __name__ == '__main__':
    unittest.main()
