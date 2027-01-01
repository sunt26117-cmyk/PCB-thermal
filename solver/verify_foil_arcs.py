"""Metamorphic and physical checks on the mixed, loaded-foil mesher."""
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import shapely as s
from shapely.affinity import rotate, scale, translate

from adaptive.hybrid_arcs import compact_arcs
from adaptive.hybrid_bores import curve_payload, curved_samples, curved_forward
from adaptive.hybrid_mesh import Mesh, _grade_junctions
from adaptive.mixed_board import _probe_matrix
from adaptive.foil_arcs import FoilArcs, attach
from verify_inward_arcs import artwork


def _slab(n, radius, span, depth, concave):
    t = np.linspace(-span, span, n+1)
    t += span/n*.23*np.sin(np.arange(n+1)*np.pi/4)
    v = radius*np.sin(t)
    y = radius*(np.cos(t)-np.cos(span))*(-1 if concave else 1)
    return s.Polygon([(-1.1,-depth), (1.1,-depth), (1.1,0.), *np.c_[v,y][::-1], (-1.1,0.)])


class FoilArcsTests(unittest.TestCase):
    def test_live_selection_survives_only_machine_precision_hole_repair(self):
        from adaptive.mixed_board import _outline
        from adaptive.hybrid_arcs import _loaded_islands
        # Preserve a genuine slot and an unrelated island when a zero-width
        # ring is removed on translation to board-local coordinates.
        needle = s.box(11., 14., np.nextafter(11., 12.), 15.)
        slot = s.box(12., 13., 12.000001, 16.)
        active = s.Polygon(s.box(10.,12.,14.,17.).exterior, [needle.exterior,slot.exterior])
        passive = s.box(14.1,12.,15.,17.)
        dom = s.box(0.,0.,6.,6.)
        idx = s.STRtree([passive,active])
        art = dict(_domain=dom, _drill_cut=s.Polygon(), _drill_index=s.STRtree([]),
                   _drill_owners=[], _slot_rims=[], origin_mm=(10.,12.),
                   _indexes=[(idx,None)], _island_groups=[[42,7]])
        cfg = dict(enabled=True, current_A=1., ports=[
            dict(layer=1,x_mm=x,y_mm=1.,w_mm=.2,h_mm=.2) for x in (.5,3.5)])
        d = dict(cu=[35], plate=20, thick=1.6, electrical=cfg)
        board = SimpleNamespace(plated_slots=[], width=.006, height=.006,
                                gap_thicknesses=lambda:np.empty(0))
        with patch('adaptive.mixed_board._geometry',return_value=(art,False)):
            case, *_ = _outline(d,SimpleNamespace(board=board,vias=[]))
        self.assertEqual(len(case.driven), 1)
        mask = _loaded_islands(s.get_parts(case.copper), case.driven)
        self.assertIsNotNone(mask)
        self.assertEqual(mask.tolist(), [False,True])
        self.assertFalse(case.driven[0].contains(s.Point(2.0000005,2.)))
        self.assertEqual(len(active.interiors), 2)
        # A missing group or an island union destroys the index identity.
        # A port still inside the selected island must not bypass protection.
        overlap = s.STRtree([s.box(13.9,12.,15.,17.),active])
        for tree, ids in [(idx,[42]), (overlap,[42,7])]:
            bad = dict(art, _indexes=[(tree,None)], _island_groups=[ids])
            with patch('adaptive.mixed_board._geometry',return_value=(bad,False)):
                guarded, *_ = _outline(d,SimpleNamespace(board=board,vias=[]))
            self.assertIs(guarded.driven[0], guarded.domain)

    def test_rotation_scale_translation_layer_count_and_winding(self):
        # The same interface in reverse order on a separate layer. Moving
        # it from an axis to a diagonal must not create different boundaries.
        for layers in (2, 4, 6):
            for angle in (0., 19., 83., 163., 270.):
                for ratio in (.65, 1.25):
                    for concave in (False, True):
                        with self.subTest(layers=layers, rotation=angle, scale=ratio, concave=concave):
                            p = _slab(88, 1.3, .55, .8, concave)
                            p = translate(rotate(scale(p, ratio, ratio, origin=(0.,0.)), angle,
                                                 origin=(0.,0.)), 3.17, 2.49)
                            case = artwork(p, *([s.Polygon()]*(layers-2)), p.reverse())
                            changed, meta = compact_arcs(case, .19*ratio,
                                                         adaptive=True, driven=[p])
                            self.assertGreater(meta['loaded_fits'], 0)
                            self.assertLess(meta['copper_vertices_after'], meta['copper_vertices_before'])
                            self.assertTrue(changed.copper[0].equals(changed.copper[-1]))
                            self.assertLessEqual(meta['max_arc_shift_mm'], .001)
                            extra = meta.get('foil_arc_reserve_mm2', [0.]*layers)
                            self.assertEqual(len(extra), layers)
                            self.assertAlmostEqual(extra[0], extra[-1])
                            self.assertLessEqual((p ^ changed.copper[0]).area+extra[0], .001*p.area)
                            self.assertLessEqual(s.hausdorff_distance(
                                p.boundary, changed.copper[0].boundary, densify=.1), .001)
                            self.assertTrue(all(c.is_empty for c in changed.copper[1:-1]))

    def test_pair_roundtrip_and_moving_probe(self):
        a = .14
        x, y = np.cos(a), np.sin(a)
        for angle in (0., 1.3, 3.12, -2.57):
            R = np.array([[np.cos(angle),-np.sin(angle)],[np.sin(angle),np.cos(angle)]])
            center = np.array([8.32, 5.461])
            xy = np.array([[x,-y],[x,y],[0,0],[1.5,0]]) @ R.T+center
            m = Mesh(xy, np.array([[0,1,2],[1,0,3]]), np.empty((0,4),int))
            plan = FoilArcs(xy[[[0,1]]], center[None], 0., np.zeros(2))
            m = attach(m, plan)
            self.assertEqual(len(curve_payload(m)['foil_arcs']), 2)
            cells = np.repeat([0,1], 3)
            expected = np.tile([[.2,.3,.5],[.49,.49,.02],[.6,.399,.001]], (2,1))
            q, grad, jac = curved_forward(m, cells, expected)
            val, g, valid = curved_samples(m, cells, q)
            self.assertTrue(valid.all() and (jac > 0.).all())
            np.testing.assert_allclose(val, expected, rtol=0, atol=1.e-12)
            np.testing.assert_allclose(g, grad, rtol=0, atol=1.e-11)
            h = SimpleNamespace(mesh=m, board=SimpleNamespace(layers=1), C=np.ones(4))
            pos = center+R[:,0]*.996
            row = _probe_matrix(h, [['Inside',1,*pos,.002,.002]]).toarray()[0]
            self.assertAlmostEqual(row.sum(), 1., places=12)
            self.assertAlmostEqual(row[3], 0., places=12)
            self.assertAlmostEqual(row[2], .004, delta=2.e-7)
            # A full square centred on the interface must see both triangles.
            pos = center+R[:,0]
            row = _probe_matrix(h, [['Across',1,*pos,.004,.004]]).toarray()[0]
            self.assertTrue((row > 0).all())
            self.assertAlmostEqual(row.sum(), 1., places=12)

    def test_junction_subdivision_shares_segments_and_respects_budget(self):
        for angle in (0., 45., 143., 270.):
            for r in (.1, 1., 10.):
                parts = np.array([s.LineString([(0.,0.), (r*x,r*y)]) for x,y in
                                  [(1.,0.),(-.6,0.),(.06,.024)]])
                parts = np.array([rotate(p,angle,origin=(0.,0.)) for p in parts])
                changed = _grade_junctions(parts,.2*r,100)
                self.assertGreater(s.get_num_coordinates(changed[0]), 2)
                np.testing.assert_allclose(s.length(changed),s.length(parts),atol=1.e-13)
                self.assertTrue(np.all(s.hausdorff_distance(changed,parts) < 1.e-12))
                self.assertIs(_grade_junctions(parts,.2*r,6),parts)

    def test_closed_loaded_pad_keeps_its_contour(self):
        pad = s.Point(3.,2.).buffer(.65,quad_segs=32)
        case = artwork(pad, pad)
        result, meta = compact_arcs(case, .2, adaptive=True, driven=[pad])
        self.assertTrue(result.copper[0].equals_exact(pad, 0.))
        self.assertEqual(meta['loaded_fits'], 0)


if __name__ == '__main__':
    unittest.main()
