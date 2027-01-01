"""Check partial and shared copper arcs without running a board solve."""
from dataclasses import replace
from unittest.mock import patch
import unittest

import numpy as np
import shapely as s
from shapely.affinity import rotate

from adaptive.hybrid_patch import Patch
from adaptive.hybrid_quality import compact_arcs, compact_rims


BOX = s.box(0., 0., 4., 4.)
CENTER = s.Point(2., 2.)
PAD = CENTER.buffer(.3048, quad_segs=24)
HOLE = CENTER.buffer(.15, quad_segs=24)


def _case(*copper):
    return Patch(BOX.bounds, BOX-HOLE, list(copper), [35]*len(copper), [], 25., 1.6,
                 [(2., 2., .3)], [], 0, None, None, None)


class CopperArcs(unittest.TestCase):
    def test_quantized_circular_vertices(self):
        # Exporters round coordinates. Preserve the same displacement,
        # area, protection and clearance rules as for analytic artwork.
        pad = s.Polygon(np.round(s.get_coordinates(PAD), 6))
        case = _case(pad-HOLE, pad-HOLE)
        new, info = compact_arcs(case, .16)
        self.assertGreater(info['shared_arc_groups'], 0)
        self.assertLess(info['copper_vertices_after'], info['copper_vertices_before'])
        self.assertTrue(new.copper[0].equals(new.copper[1]))
        self.assertLessEqual(s.hausdorff_distance(new.copper[0], case.copper[0], densify=.2), .001)
        np.testing.assert_allclose(s.area(case.copper), s.area(new.copper), rtol=1.e-10)
        self.assertIs(compact_arcs(case, .16, protected=[BOX])[0], case)
        thin = _case(pad-HOLE, CENTER.buffer(.305, quad_segs=24)-HOLE)
        self.assertIs(compact_arcs(thin, .16)[0], thin)

    def test_shared_partial_winding_and_branch(self):
        # Two complete pad rims, one reversed and with a different seam.
        # A third layer joins the same path for just 70 chords.
        xy = s.get_coordinates(PAD)[:-1]
        reverse = s.Polygon(np.roll(xy[::-1], 33, axis=0))
        trace = s.Polygon([*xy[13:84], (3., xy[83, 1]), (3., xy[13, 1])])
        case = _case(PAD-HOLE, reverse-HOLE, trace-HOLE, BOX-PAD)
        original = s.to_wkb(case.copper)
        new, info = compact_arcs(case, .1)
        self.assertEqual(info['shared_arc_groups'], 2)
        self.assertLess(info['copper_vertices_after'], info['copper_vertices_before']-100)
        np.testing.assert_array_equal(original, s.to_wkb(case.copper))
        np.testing.assert_allclose(s.area(new.copper), s.area(case.copper), rtol=0., atol=1.e-12)
        a, b, c, anti = new.copper
        self.assertTrue(a.equals(b))
        self.assertTrue(a.exterior.equals(anti.interiors[0]))
        self.assertTrue(c.covers(a))
        self.assertTrue(c.exterior.intersection(a.exterior).length > 1.38)
        for pair in [xy[13:15], xy[82:84]]:
            self.assertTrue(c.exterior.covers(s.LineString(pair)))
        for region in (a, b, c):
            self.assertTrue(region.interiors[0].equals_exact(HOLE.exterior, 0., normalize=True))
        self.assertFalse(anti.intersects(HOLE))
        for old, changed in zip(case.copper, new.copper):
            error = s.hausdorff_distance(old.boundary, changed.boundary, densify=.2)
            self.assertLessEqual(error, info['max_arc_shift_mm']+1.e-12)
        self.assertLessEqual(info['max_arc_shift_mm'], .001)

    def test_thin_bridge_gap_and_near_coincidence(self):
        outer = CENTER.buffer(.305, quad_segs=24)
        for case in (_case(outer-PAD), _case((PAD-HOLE) | (BOX-outer)),
                     _case(PAD-HOLE, outer-HOLE),
                     _case(PAD-HOLE, rotate(PAD, 180./96, origin=CENTER)-HOLE)):
            new, info = compact_arcs(case, .16)
            self.assertIs(new, case)
            self.assertEqual(info['arc_groups'], 0)

    def test_crossings_contacts_and_footprints(self):
        diagonal = rotate(s.box(1., 1.94, 3., 2.08), 45., origin=CENTER)-HOLE
        case = _case(PAD-HOLE, diagonal, s.Polygon())
        large = s.box(1., 1., 3., 3.)
        self.assertIs(compact_arcs(case, .1, [large])[0], case)
        hot = replace(case, sources=[(0, large, 0.)])
        self.assertIs(compact_arcs(hot, .1)[0], hot)
        port = s.box(2.20, 1.9, 2.4, 2.08)
        new, info = compact_arcs(case, .0625, [port])
        self.assertGreater(info['arc_groups'], 0)
        self.assertLessEqual(info['max_arc_shift_mm'], .000625)
        self.assertTrue(diagonal.equals_exact(new.copper[1], 0.))
        self.assertTrue(new.copper[2].is_empty)
        self.assertTrue((PAD & port).equals(new.copper[0] & port))
        edge = diagonal.boundary
        self.assertTrue((PAD.exterior & edge).equals(new.copper[0].exterior & edge))

    def test_area_veto_is_atomic(self):
        case = _case(PAD-HOLE, PAD-HOLE)
        def wrong_area(path, *_):
            i = np.arange(0, len(path), 2)
            return i, path[i], .0001
        with patch('adaptive.hybrid_arcs._resample', wrong_area):
            new, info = compact_arcs(case, .1)
        self.assertIs(new, case)
        self.assertEqual(info['copper_vertices_after'], info['copper_vertices_before'])

    def test_bldc_artwork(self):
        import engine
        from adaptive.mixed_board import _footprints, _outline
        from benchmark_auto_hybrid import project

        d = project(True)
        raw, *_ = _outline(d, engine.board(d)[0])
        self.assertEqual(len(raw.vias), 307)
        raw.sources = [(0, p, 0.) for p in _footprints(d, raw)[1]]
        case, *_ = compact_rims(raw, .16)
        new, info = compact_arcs(case, .16, protected=raw.driven)
        self.assertGreater(info['copper_vertices_before']-info['copper_vertices_after'], 5000)
        self.assertGreater(info['shared_arc_groups'], 50)
        self.assertIs(new.domain, case.domain)
        for a, b in zip(case.copper, new.copper):
            self.assertTrue(b.is_valid)
            self.assertTrue((a.boundary & case.domain.boundary).equals(b.boundary & case.domain.boundary))
            np.testing.assert_array_equal(s.get_num_interior_rings(s.get_parts(a)),
                                          s.get_num_interior_rings(s.get_parts(b)))
            np.testing.assert_allclose(s.area(s.get_parts(a)), s.area(s.get_parts(b)), atol=1.e-9, rtol=0.)
        # The L2/L3 pad and the connected L4 arc use exactly the same knots.
        def pad_points(foil):
            xy = s.get_coordinates(foil)
            radius = np.linalg.norm(xy-[40.40002, 57.00003], axis=1)
            return set(map(tuple, xy[abs(radius-.3048) < .0011]))
        a, b, c = map(pad_points, new.copper[1:])
        self.assertEqual(a, b)
        self.assertTrue(20 < len(c) < len(a) < 96)
        # Four original track junction points also fall in the radial
        # tolerance band. They must remain distinct from the circular arc.
        before, _, trace = map(pad_points, case.copper[1:])
        self.assertEqual(len(before & trace), 71)
        self.assertEqual(c-a, trace-before)
        self.assertTrue(20 < len(a & c) < 71)


if __name__ == '__main__':
    unittest.main()
