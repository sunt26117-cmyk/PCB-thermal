"""Generated mm artwork. No user files, desktop GUI or board benchmark required."""
from dataclasses import replace
import unittest
from unittest.mock import patch

import numpy as np
import shapely as s
from shapely.affinity import rotate

from adaptive.hybrid_arcs import compact_arcs
from adaptive.hybrid_quality import compact_rims, triangle_quality
from verify_inward_arcs import artwork


def _cap(width, *, concave=False, n=81):
    # The straight part and the arc have different, nonuniform exporter steps.
    theta = .46*np.linspace(-1., 1., n)
    theta += .002*np.sin(np.arange(n)*np.pi/4)
    x = 3.+np.sin(theta)
    y = 3.+(-1 if concave else 1)*(np.cos(theta)-np.cos(.46))
    return s.Polygon([(1., 3.-width), (5., 3.-width), (5., 3.),
                      *np.column_stack((x, y))[::-1], (1., 3.)])


def _hole(d=.32, *, uneven=False):
    a = np.arange(96)*np.pi/48
    if uneven:
        a += .008*np.sin(7*a)
    bore = s.Polygon(np.column_stack((3.+d/2*np.cos(a), 2.+d/2*np.sin(a))))
    pad = s.box(1., .5, 5., 3.5)-bore
    case = artwork(pad, s.Polygon(), pad)
    return replace(case, domain=case.domain-bore, vias=[(3., 2., d)], plating=25.)


class Preprocess(unittest.TestCase):
    def test_tangent_line_arc_line_and_protected_sliver(self):
        t = np.linspace(-np.pi/2, 0, 44)
        wire = s.Polygon([(1., 3.4), *[(x, 1.5) for x in np.linspace(1., 3., 55)],
                          *np.c_[3.+.6*np.cos(t[1:]), 2.1+.6*np.sin(t[1:])],
                          *[(3.6, y) for y in np.linspace(2.1, 3.4, 34)[1:]]])
        for a in (0., 13., 92., 218.):
            p = rotate(wire, a, origin=(3., 2.5))
            case = artwork(p)
            out, stats = compact_arcs(case, .16, adaptive=True)
            self.assertGreater(stats['circle_fits'], 0)
            self.assertGreater(stats['line_fits'], 0)
            self.assertLess(stats['copper_vertices_after'], stats['copper_vertices_before']/2)
            q = out.copper[0]
            self.assertLessEqual((p ^ q).area, .001*p.area)
            self.assertAlmostEqual((q-p).area, stats['arc_added_mm2'][0], places=12)
            self.assertAlmostEqual((p-q).area, stats['arc_removed_mm2'][0], places=12)
            for sliver in (q-p, p-q):
                self.assertGreater(sliver.area, 0.)
                point = sliver.representative_point()
                guarded, _ = compact_arcs(case, .16, [point], adaptive=True)
                self.assertEqual(p.covers(point), guarded.copper[0].covers(point))
            self.assertIs(compact_arcs(case, .16, [p], adaptive=True)[0], case)

    def test_both_signs_and_shared_ring(self):
        for concave in (False, True):
            p = _cap(2., concave=concave)
            other = s.Polygon(np.roll(s.get_coordinates(p)[:-1][::-1], 27, axis=0))
            case = artwork(p, other)
            before = s.to_wkb(case.copper)
            new, meta = compact_arcs(case, .2, adaptive=True)
            np.testing.assert_array_equal(s.to_wkb(case.copper), before)
            a, b = new.copper
            self.assertTrue(a.equals(b))
            self.assertGreater(meta['shared_arc_groups'], 0)
            self.assertGreater(meta['circle_fits'], 0)
            self.assertLess(s.get_num_coordinates(a), 30)
            self.assertLessEqual((p ^ a).area, .001*p.area)
            self.assertGreater((a-p if concave else p-a).area, 0.)
            self.assertAlmostEqual(meta['arc_added_mm2'][0], (a-p).area, places=12)
            self.assertAlmostEqual(meta['arc_removed_mm2'][0], (p-a).area, places=12)
            dist = s.hausdorff_distance(p.boundary, a.boundary, densify=.05)
            self.assertLessEqual(dist, meta['max_arc_shift_mm']+1.e-12)
            self.assertGreater(dist, .001)
            self.assertLessEqual(meta['max_arc_shift_mm'], .005)

    def test_width_spacing_contact_and_cut(self):
        for width, gap in [(.127, .127), (.254, .127), (1., .005), (2., .127)]:
            p = _cap(width)
            q = s.box(1., p.bounds[3]+gap, 5., 4.7)
            case = artwork(s.MultiPolygon([p, q]))
            result, meta = compact_arcs(case, .2, adaptive=True)
            a, b = result.copper[0].geoms
            self.assertTrue(a.disjoint(b))
            self.assertTrue(q.equals_exact(b, 0.))
            self.assertLessEqual(meta['max_arc_shift_mm'], min(.005*width, .05*gap, .005)+1.e-12)
            self.assertGreater(meta['circle_fits'], 0)
            self.assertLessEqual((a ^ p).area, .001*p.area)
            region = s.box(2.7, 2.9, 3.1, 3.4)
            protected, _ = compact_arcs(case, .2, [region], adaptive=True)
            self.assertTrue((case.copper[0] & region).equals(protected.copper[0] & region))
            crossing = s.box(2.95, 2.9, 3.12, 3.2)
            cross, _ = compact_arcs(artwork(p, crossing), .2, adaptive=True)
            self.assertTrue((crossing.boundary & p.boundary).equals(
                cross.copper[0].boundary & crossing.boundary))

    def test_drill_unequal_chords_and_contact(self):
        case = _hole(uneven=True)
        new, walls, meta = compact_rims(case, .16, adaptive=True)
        self.assertIn((3., 2.), walls)
        self.assertLess(meta['rim_vertices_after'], 48)
        self.assertEqual(case.vias, new.vias)
        self.assertEqual(case.plating, new.plating)
        self.assertLessEqual(meta['max_rim_shift_mm'], .003)
        self.assertAlmostEqual(new.domain.area, case.domain.area, places=11)
        for k in [0, 2]:
            self.assertTrue(new.copper[k].boundary.covers(new.domain.interiors[0]))
        from adaptive.hybrid_heat import axial_heat, build_heat
        for plating in [12.5, 25.]:
            net = build_heat(new.domain, .16, new.copper, thickness_um=new.cu,
                             dielectric_mm=[.7475, .7475], h=10., ambient_C=25.,
                             vias=new.vias, walls=walls, plating_um=plating, monitor_vias=True)
            temp = np.broadcast_to(np.array([[26.], [150.], [25.]]), net.C.shape)
            target = 385.*np.pi*plating*1.e-6*(.32e-3-plating*1.e-6)/.00153
            np.testing.assert_allclose(axial_heat(net, temp, 1), [target], rtol=1.e-10, atol=0.)
        original = case.copper[0]
        for obstacle in [original & s.box(3., 0., 5., 4.),
                         s.box(1., .5, 5., 3.5)-s.Point(3., 2.).buffer(.161, quad_segs=24)]:
            partial = replace(case, copper=[original, obstacle, original])
            self.assertFalse(compact_rims(partial, .16, adaptive=True)[1])

    def test_annulus_shared_budget_and_guarded_drills(self):
        case = _hole()
        origin = s.Point(3., 2.)
        pad = origin.buffer(.38, quad_segs=24)-s.Polygon(case.domain.interiors[0])
        case = replace(case, copper=[pad, s.Polygon(), pad.reverse()])
        for locked in [replace(case, vias=[]), replace(case, vias=[(3., 2., .30)]),
                       replace(case, sources=[(0, s.box(2.8, 1.95, 3.5, 2.05), .5)])]:
            self.assertFalse(compact_rims(locked, .16, adaptive=True)[1])
        first, walls, rims = compact_rims(case, .16, adaptive=True)
        final, arcs = compact_arcs(first, .16, adaptive=True, original=case.copper)
        self.assertEqual(len(walls), 1)
        self.assertLess(rims['rim_vertices_after'], 96)
        self.assertLess(arcs['copper_vertices_after'], arcs['copper_vertices_before'])
        self.assertTrue(final.copper[0].equals(final.copper[2]))
        self.assertTrue(final.copper[0].boundary.covers(final.domain.interiors[0]))
        changed = (pad ^ final.copper[0]).area
        self.assertLessEqual(changed, .001*pad.area)
        self.assertAlmostEqual(changed, rims['rim_changed_mm2'][0]+arcs['arc_added_mm2'][0]
                               +arcs['arc_removed_mm2'][0], places=12)
        self.assertTrue(final.copper[1].is_empty)

    def test_pulse_and_temperature_iterations_share_processed_artwork(self):
        from verify_mixed_primary import _project
        from verify_submodel import _gerber_rect, _gerber_region, _make_outline_gerber, _wrap_gerber
        from adaptive import mixed_board, mixed_primary
        import engine
        d, cfg = _project()
        cfg.pop('rects')
        cfg.update(alpha_per_K=.00393)
        edge = _make_outline_gerber([(0, 0), (20, 0), (20, 10), (0, 10)])
        d.update(runMode='pulse', heat=.2, cool=.2, steps=4, hybrid_quality='balanced',
                 edge=dict(name='edge.gko', text=edge),
                 files=[dict(name='top.gtl', text=_wrap_gerber([_gerber_rect(0., 4., 20., 6.)])),
                        dict(name='bottom.gbl', text=_wrap_gerber([
                            _gerber_region(s.get_coordinates(_cap(2.))[:-1])]))])
        mixed_primary._worker.last = None
        self.addCleanup(setattr, mixed_primary._worker, 'last', None)
        with patch.object(mixed_board, 'compact_arcs', wraps=compact_arcs) as fit:
            result = engine.run(d)
            self.assertEqual(fit.call_count, 1)
        mesh = result['mixed_mesh']
        self.assertTrue(mesh['active'])
        self.assertGreater(mesh['geometry']['circle_fits'], 0)
        self.assertGreater(mesh['backend']['electric']['calls'], 1)
        self.assertGreater(mesh['backend']['thermal']['calls'], 1)
        self.assertLess(abs(result['transient_balance_W']), 1.e-7)
        self.assertLess(abs(result['electrical']['power_error_W']), 1.e-8)


    def test_dc_and_reuse(self):
        from verify_mixed_primary import _project
        from adaptive import mixed_board, mixed_primary
        import engine
        data, cfg = _project()
        data.update(cu=[35]*4, hybrid_quality='balanced')
        cfg['rects'] = [dict(cfg['rects'][0], layer=k) for k in (1, 4)]
        cfg['via_arrays'] = [dict(nx=1, ny=1, x_mm=10, y_mm=5, w_mm=1, h_mm=1, diameter_mm=.4)]
        cfg['ports'] = [dict(via_index=0, layer=k) for k in (1, 4)]
        mixed_primary._worker.last = None
        self.addCleanup(setattr, mixed_primary._worker, 'last', None)
        with patch.object(mixed_board, 'compact_arcs', wraps=compact_arcs) as fit:
            out = engine.run(data)
            self.assertEqual(fit.call_count, 1)
            meta = out['mixed_mesh']['geometry']
            self.assertLess(meta['rim_vertices_after'], meta['rim_vertices_before'])
            self.assertIn('min_angle_deg', meta)
            self.assertIn('min_area_mm2', meta)
            area = np.pi*data['plate']*1.e-6*(.4e-3-data['plate']*1.e-6)
            r = 1.724e-8*(data['thick']-.035)*1.e-3/area
            np.testing.assert_allclose(out['electrical']['effective_mOhm'], r*1.e3, rtol=1.e-9)
            self.assertLess(abs(out['balance']), 1.e-7)
            if mixed_primary._worker.last is not None:
                repeated = engine.run(data)
                self.assertTrue(repeated['mixed_mesh']['mesh_reused'])
                self.assertEqual(fit.call_count, 1)

    def test_triangle_scale(self):
        from adaptive.hybrid_mesh import Mesh
        for f in [.01, 1., 10.]:
            xy = np.array([[0., 0.], [1., 0.], [0., .01], [0., .001], [.001, 0.]])*f
            mesh = Mesh(xy, np.array([[0, 1, 2], [0, 4, 3]]), np.empty((0, 4), int))
            stats = triangle_quality(mesh, f)
            self.assertAlmostEqual(stats['min_area_mm2'], 5.e-7*f*f)
            self.assertAlmostEqual(stats['min_angle_deg'], np.degrees(np.arctan(.01)))
            self.assertEqual(stats['acute_triangles'], 1)
            self.assertEqual(stats['tiny_triangles'], 1)

    def test_veto_new_acute_or_tiny_controls(self):
        from adaptive.hybrid_fans import acceptable_stars
        good = np.array([[0., 0.], [1., 0.], [0., 1.]])
        before = np.repeat(good[None], 3, axis=0)
        after = np.stack((good, good*[1., .03], good*.001))
        np.testing.assert_array_equal(acceptable_stars(before, after, [0, 1, 2], [0, 1, 2]),
                                      [True, False, False])


if __name__ == '__main__':
    unittest.main()
