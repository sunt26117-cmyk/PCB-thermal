"""Generated two-foil Gerber and Excellon counterexamples for loaded contour fits."""
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import shapely as s

import engine
from adaptive import mixed_board, mixed_primary
from adaptive.current_sections import _Plane
from adaptive.foil_arcs import FoilArcs, attach
from adaptive.hybrid_fem import operators, sampling
from adaptive.hybrid_mesh import Mesh
from adaptive.hybrid_quality import triangle_quality
from electrical.mixed_dc import ConnectivityError
from verify_mixed_primary import _project
from verify_submodel import (_gerber_rect, _gerber_region, _make_excellon,
                             _make_outline_gerber, _wrap_gerber)


def _shoulder(n=96):
    # The top foil can share the lower edge and drill rings, yet its y=7
    # upper edge meets this shoulder at the two endpoints only.
    a = np.arcsin(3/8)
    t = np.linspace(-a, a, n+1) + .0004*np.sin(np.arange(n+1)*np.pi/4)
    return np.c_[10+8*np.sin(t), 7+8*(np.cos(t)-np.cos(a))]


def _cap(n):
    return _gerber_region([(0, 3), (20, 3), (20, 7), *_shoulder(n)[::-1], (0, 7)])


STRIP = _gerber_rect(0, 3, 20, 7)
CAP = _cap(96)


def _board(top, bottom, holes=()):
    data, cfg = _project()
    cfg.pop('rects')
    cfg['ports'] = [dict(p, layer=k, h_mm=4.) for k, p in enumerate(cfg['ports'], 1)]
    edge = _make_outline_gerber([(0, 0), (20, 0), (20, 10), (0, 10)])
    data.update(fields=False, edge=dict(name='board.gko', text=edge),
                files=[dict(name='top.gtl', text=_wrap_gerber(top)),
                       dict(name='bottom.gbl', text=_wrap_gerber(bottom))])
    if holes:
        data.update(pth=True, drill=dict(name='board.drl', plated=True,
                                         text=_make_excellon(holes).replace('0.400', '0.320')))
    return data, cfg


def _build(data):
    return mixed_board.build(data, engine.board(data)[0])


def _barrel_resistance(data):
    plate = data['plate']*1.e-6
    area = np.pi*plate*(.32e-3-plate)
    return 1.724e-8*(data['thick']-.035)*1.e-3/area


def _pair(q, angle=.1):
    # The inner cell is a unit circular sector. Its neighbour loses
    # precisely the circular segment gained by the inner cell.
    x, y = np.cos(angle), np.sin(angle)
    xy = np.array([[x, -y], [x, y], [0., 0.], [q, 0.]])
    mesh = Mesh(xy, np.array([[0, 1, 2], [1, 0, 3]]), np.empty((0, 4), int))
    plan = FoilArcs(xy[[[0, 1]]], np.zeros((1, 2)), 0., np.zeros(1))
    return attach(mesh, plan)


class FoilInterface(unittest.TestCase):
    def test_sector_heat_transfer_and_tangent_veto(self):
        a, q = .1, 1.5
        for gap in (-1.e-5, 0., 1.e-5):
            self.assertIsNone(_pair((1+gap)/np.cos(a)).curves)
        mesh = _pair(q, a)
        op = operators(mesh)
        np.testing.assert_allclose(op.areas, [a, q*np.sin(a)-a], atol=1.e-13, rtol=0.)
        self.assertAlmostEqual(sum(mesh.curves.length), 4*a)
        stats = triangle_quality(mesh, 1.)
        self.assertAlmostEqual(stats['min_area_mm2'], min(op.areas))
        self.assertAlmostEqual(stats['min_angle_deg'], np.degrees(2*a))
        self.assertAlmostEqual(stats['min_edge_mm'], 2*a)
        # With the two apex temperatures fixed and mirror symmetry, the
        # interface endpoints share one unknown. Integrating the radial
        # gradients gives a and 1/2 integral dtheta/(q cos(theta)-1).
        inner = 4*a
        outer = 2*np.arctanh(np.tan(a/2)*np.sqrt((q+1)/(q-1)))/np.sqrt(q*q-1)
        common = inner/(inner+outer)
        watts = common*outer
        temp = np.array([common, common, 1., 0.])
        np.testing.assert_allclose(op.stiffness([4., 1.]) @ temp, [0., 0., watts, -watts], atol=1.e-12)
        # The strip between chord and arc belongs to the inner triangle.
        rows = sampling(mesh, [[.997, 0.], [1., 0.], [1.02, 0.]]).toarray()
        np.testing.assert_allclose(rows[:, 2:], [[.003, 0.], [0., 0.], [0., .04]], atol=1.e-12)

    def test_window_inside_segment_and_cut_retry(self):
        # V=1-r on the inner sector gives exactly one watt per square mm.
        mesh = _pair(1.5)
        op = operators(mesh)
        v = np.array([0., 0., 1., 0.])
        net = SimpleNamespace(mesh=mesh, op=op, n=4, groups=np.arange(4), terminals=[],
                              vias=SimpleNamespace(nodes=np.empty(0, int)), voltage=v,
                              foil=np.ones(2), foil_rho=np.ones(2), foil_loss=op.energy(v, 1.))
        plane = _Plane(net, np.array([0]), s.box(0., -.1, 1., .1))
        x = .997
        self.assertAlmostEqual(plane.window([x, 0.], .002), .002**2, places=13)
        # All vertices lie inside this second square, but the arc tip does not.
        segment = np.arccos(x)-x*np.sqrt(1-x*x)
        self.assertAlmostEqual(plane.window([x-.5, 0.], 1.), .1-segment, places=12)
        self.assertIsNone(plane.section([x, 0.], [1., 0.]))


class LoadedContours(unittest.TestCase):
    def test_live_contour_mesh_quality_and_cache_on_identical_gerber(self):
        # Same indexed copper and plated holes. Only the contour policy
        # changes, including a return to the reference in the same worker.
        holes = [(x, y) for y in (4., 5., 6.) for x in (9., 10., 11.)]
        d, _ = _board([STRIP], [CAP], holes)
        ref, trial, repeat = [engine.run(dict(d, fields=True, hybrid_quality='fast',
                                              mixed_loaded_contours=value))
                              for value in (False, True, False)]
        for result in (ref, trial, repeat):
            self.assertTrue(result['mixed_mesh']['active'])
            self.assertTrue(result['electrical']['resolved'])
        old, new, again = [r['mixed_mesh']['geometry'] for r in (ref,trial,repeat)]
        self.assertEqual(old['triangles'], again['triangles'])
        self.assertEqual(old['acute_triangles'], again['acute_triangles'])
        self.assertEqual(again['foil_arc_edges'], 0)
        self.assertGreater(new['foil_arc_edges'], 0)
        self.assertLess(new['triangles'], old['triangles'])
        self.assertLess(2*new['acute_triangles'], old['acute_triangles'])
        self.assertGreater(new['min_angle_deg'], old['min_angle_deg'])
        self.assertEqual(new['curved_vias'], len(holes))
        self.assertAlmostEqual(repeat['peak_ref_C'], ref['peak_ref_C'], places=7)
        self.assertLess(abs(trial['peak_ref_C']-ref['peak_ref_C']), .01)
        for key in ('max_drop_mV', 'copper_W'):
            np.testing.assert_allclose(trial['electrical'][key], ref['electrical'][key],
                                       rtol=1.e-3, atol=0.)

    def setUp(self):
        mixed_primary._worker.last = None
        self.addCleanup(setattr, mixed_primary._worker, 'last', None)

    def test_shoulder_and_barrels_against_locked_artwork(self):
        holes = [(x, y) for y in (4., 5., 6.) for x in (9., 10., 11.)]
        # Manual holes have no reliable SI groups. They give an independent
        # locked reference with exactly the same foil and drill coordinates.
        ref, _ = _board([STRIP], [CAP])
        ref['vias'] = [[x, y, .32] for x, y in holes]
        locked = engine.run(ref)
        self.assertEqual(locked['mixed_mesh']['geometry']['arc_groups'], 0)
        data, _ = _board([STRIP], [CAP], holes)
        out = engine.run(data)
        meta = out['mixed_mesh']['geometry']
        self.assertGreater(meta['loaded_fits'], 0)
        self.assertGreater(meta['circle_fits'], 0)
        self.assertLess(meta['copper_vertices_after'], meta['copper_vertices_before'])
        self.assertEqual(meta['curved_vias'], len(holes))
        self.assertLess(abs(out['balance']), 1.e-7)
        before, after = locked['electrical'], out['electrical']
        for key in ('effective_mOhm', 'copper_W'):
            np.testing.assert_allclose(after[key], before[key], rtol=1.e-3)
        self.assertLess(after['projection_error_W'], 1.e-10)
        self.assertLess(after['kcl_error_A'], 1.e-8)
        self.assertLess(after['power_error_W'], 1.e-9)

        def currents(result):
            return {(v['x_mm'], v['y_mm']): v['segments_A'][0] for v in result['vias']}

        target, actual = currents(before), currents(after)
        self.assertEqual(set(actual), set(holes))
        self.assertAlmostEqual(sum(actual.values()), 10., places=8)
        np.testing.assert_allclose([actual[h] for h in holes], [target[h] for h in holes], rtol=.005)

    def test_cold_foil_switch_and_direct_via_ports(self):
        # Keep the original chords below half of the balanced pitch too.
        data, cfg = _board([STRIP], [_cap(192)], [(10., 5.)])
        cfg.update(action='dc', ports=[dict(layer=k, via_index=0) for k in (1, 2)])
        resistance = _barrel_resistance(data)
        for preset, enabled in [('fast', True), ('balanced', True), ('fast', False), ('fine', True)]:
            with self.subTest(preset=preset, enabled=enabled):
                out = engine.run(dict(data, hybrid_quality=preset, mixed_loaded_contours=enabled))
                meta = out['mixed_mesh']['geometry']
                self.assertEqual(meta.get('loaded_fits', 0) > 0, enabled and preset != 'fine')
                self.assertEqual(out['mixed_mesh']['backend']['thermal']['calls'], 0)
                row = out['electrical']
                np.testing.assert_allclose(row['resistance_ohm'], resistance, rtol=1.e-9)
                np.testing.assert_allclose(row['copper_W'], 100.*resistance, rtol=1.e-9)
                np.testing.assert_allclose(row['vias'][0]['rim_contact'], [1., 1.], atol=1.e-8)

    def test_physical_area_budget_and_junctions(self):
        data, _ = _board([STRIP], [CAP], [(10., 5.)])
        system = _build(data)
        case, g = system.case, system.stats['geometry']
        old, new = case.original_copper, case.copper
        self.assertGreater(g['arc_added_mm2'][1] + g['arc_removed_mm2'][1], 0.)
        heat = system.heat
        self.assertAlmostEqual(heat.op.areas.sum(), 200.-np.pi*.16**2, places=10)
        curves = heat.integration_mesh.curves
        self.assertGreater(g['foil_arc_edges'], 0)
        self.assertEqual(curves.foil.sum(), 2*g['foil_arc_edges'])
        self.assertTrue((old[0].boundary & old[1].boundary).difference(s.box(9, 4, 11, 6)).equals(
            (new[0].boundary & new[1].boundary).difference(s.box(9, 4, 11, 6))))
        for k in range(2):
            a, = s.get_parts(old[k])
            b, = s.get_parts(new[k])
            self.assertTrue(b.is_valid)
            self.assertEqual(len(b.interiors), 1)
            self.assertTrue(b.interiors[0].equals(case.domain.interiors[0]))
            # The inscribed polygon in the integration mesh carries a real
            # circular wall. Use the drilled area, not the auxiliary polygon.
            rim = np.pi*.16**2 - s.Polygon(a.interiors[0]).area
            p, q = s.Polygon(a.exterior), s.Polygon(b.exterior)
            self.assertAlmostEqual(g['rim_changed_mm2'][k], rim, places=11)
            self.assertAlmostEqual(g['arc_added_mm2'][k], (q-p).area, places=11)
            self.assertAlmostEqual(g['arc_removed_mm2'][k], (p-q).area, places=11)
            reserve = g.get('foil_arc_reserve_mm2', [0., 0.])[k]
            self.assertGreaterEqual(reserve, 0.)
            self.assertLessEqual((p ^ q).area + rim + reserve, .001*a.area)
            # The accepted physical foil area can differ from the chord
            # partition only by the circular segments charged to this layer.
            actual = heat.op.areas[heat.fill[k]].sum()
            self.assertLessEqual(abs(actual - (q.area-np.pi*.16**2)), reserve+1.e-10)

    def test_published_arcs_follow_the_thermal_and_electric_cells(self):
        data, cfg = _board([STRIP], [CAP], [(10., 5.)])
        data['fields'] = True
        for action in ('coupled', 'dc'):
            cfg['action'] = action
            out = engine.run(data)
            window, = out['auto_hybrid']['windows']
            count = out['mixed_mesh']['geometry']['foil_arc_edges']
            self.assertGreater(count, 0)
            for key in (('thermal', 'electric') if action == 'coupled' else ('electric',)):
                mesh = window[key]
                self.assertEqual(len(mesh['foil_arcs']), (2 if key == 'thermal' else 1)*count)
                edges = set()
                for cell, side, cx, cy in mesh['foil_arcs']:
                    tri = mesh['tri'][cell]
                    a, b = tri[side], tri[(side+1) % 3]
                    endpoints = np.array([mesh['xy'][a], mesh['xy'][b]])
                    self.assertGreaterEqual(endpoints[:, 1].min(), 7.)
                    radius = np.linalg.norm(endpoints-[cx, cy], axis=1)
                    self.assertAlmostEqual(radius[0], radius[1], places=10)
                    edges.add((a, b, cx, cy))
                if key == 'thermal':
                    self.assertEqual(edges, {(b, a, cx, cy) for a, b, cx, cy in edges})

    def test_shared_edit_with_underreported_area_rolls_back(self):
        data, cfg = _board([CAP], [CAP])
        cfg['ports'][1]['layer'] = 1
        raw, *_ = mixed_board._outline(data, engine.board(data)[0])
        before = s.to_wkb(raw.copper)
        result, info = mixed_board.compact_arcs(raw, .2, driven=raw.driven, adaptive=True)
        self.assertGreater(info['shared_arc_groups'], 0)
        self.assertTrue(result.copper[0].equals(result.copper[1]))

        def wrong_cost(path, *args, **kwargs):
            # The straight chord removes more than 2 mm² of loaded copper.
            return path[[0, -1]], 0., 'line', 0.

        with patch('adaptive.hybrid_curves._piece', side_effect=wrong_cost) as proposal:
            result, info = mixed_board.compact_arcs(raw, .2, driven=raw.driven, adaptive=True)
        self.assertTrue(proposal.called)
        self.assertEqual(info['arc_groups'], 0)
        np.testing.assert_array_equal(s.to_wkb(result.copper), before)
        np.testing.assert_array_equal(s.to_wkb(raw.copper), before)

    def test_port_source_probe_and_interlayer_crossing(self):
        data, cfg = _board([CAP], [_gerber_rect(9.95, 6, 10.05, 9)])
        cfg['ports'][1] = dict(layer=1, x_mm=8.5, y_mm=7.44, w_mm=.4, h_mm=.2)
        data.update(probes=[['P', 1, 11.5, 7.44, .4, .2]],
                    sources=[['Q', 1, 10.7, 7.55, .4, .2, .05]])
        case = _build(data).case
        p, cross = case.original_copper
        q, other = case.copper
        self.assertTrue((p.boundary & cross.boundary).equals(q.boundary & other.boundary))
        for x, y in [(8.5, 7.44), (11.5, 7.44), (10.7, 7.55)]:
            pad = s.box(x-.2, y-.1, x+.2, y+.1)
            self.assertTrue(0 < (p & pad).area < pad.area)
            self.assertTrue((p & pad).equals(q & pad))

    def test_unknown_connectivity_with_a_full_plane(self):
        # An entire foil equals the fallback domain. Matching that geometry
        # alone would misclassify the connected lower shoulder as unloaded.
        data, _ = _board([_gerber_rect(0, 0, 20, 10)], [CAP])
        data['vias'] = [[10., 5., .32]]
        system = _build(data)
        case = system.case
        self.assertTrue(case.original_copper[0].equals(case.driven[0]))
        self.assertEqual(system.stats['geometry']['arc_groups'], 0)
        old, = s.get_parts(case.original_copper[1])
        new, = s.get_parts(case.copper[1])
        self.assertTrue(old.exterior.equals_exact(new.exterior, 0.))
        data['electrical']['action'] = 'dc'
        meta = engine.run(data)['mixed_mesh']['geometry']
        self.assertEqual(meta.get('arc_groups', 0), 0)

    def test_thin_bridge_and_nearby_independent_network(self):
        edge = _shoulder()
        bridge = _gerber_region([*edge, *(edge-[0., .08])[::-1]])
        adjacent = _gerber_region([*(edge+[0., .04]), (13, 9), (7, 9)])
        for top in ([_gerber_rect(0, 3, 7, 7), bridge, _gerber_rect(13, 3, 20, 7)],
                    [CAP, adjacent]):
            separate = len(top) == 2
            with self.subTest(separate=separate):
                data, cfg = _board(top, [_gerber_rect(3, 1, 4, 2)])
                cfg['ports'][1]['layer'] = 1
                if separate:
                    # Resolve the 40 um gap in the independent DC conflict check.
                    cfg['pixel_mm'] = .025
                    ports = [dict(layer=1, x_mm=x, y_mm=8.5, w_mm=.2, h_mm=.6) for x in (8., 12.)]
                    cfg['additional_networks'] = [dict(name='Rail', current_A=1., ports=ports)]
                case = _build(data).case
                self.assertEqual(s.get_num_geometries(case.copper[0]), 2 if separate else 1)
                self.assertTrue(case.original_copper[0].equals(case.copper[0]))
                if separate:
                    for action in ('coupled', 'dc'):
                        cfg['action'] = action
                        out = engine.run(data)
                        self.assertEqual(out['mixed_mesh']['geometry']['arc_groups'], 0)
                        rows = out['electrical']['networks']
                        np.testing.assert_allclose([r['ports'][0]['current_A'] for r in rows], [10., 1.])

    def test_partial_wall_contact_and_open_circuit(self):
        # A horizontal copper edge through the drill centre covers half
        # the top rim. The entire imposed current must cross the one barrel.
        for action in ('coupled', 'dc'):
            with self.subTest(action=action):
                data, cfg = _board([STRIP], [CAP], [(10., 7.)])
                cfg['action'] = action
                out = engine.run(data)
                self.assertEqual(out['mixed_mesh']['geometry']['fitted_drills'], 0)
                via, = out['electrical']['vias']
                np.testing.assert_allclose(via['rim_contact'], [.5, 1.], atol=1.e-8, rtol=0.)
                np.testing.assert_allclose(via['segments_A'], [10.], atol=1.e-8, rtol=0.)
                np.testing.assert_allclose(via['copper_W'], 100.*_barrel_resistance(data), rtol=1.e-9)
                # Both contours coincide, but no common edge in projection
                # is a plated connection across the dielectric.
                data, cfg = _board([CAP], [CAP])
                cfg['action'] = action
                with self.assertRaises(ConnectivityError):
                    engine.run(data)

    def test_return_at_tapered_finger_is_not_a_tangent_continuation(self):
        # Walking around the short end is only slightly longer than the
        # true width across this trace. The two walls run in opposite directions.
        top = _shoulder()
        bottom = top.copy()
        bottom[:, 1] -= np.linspace(.11, .08, len(top))
        finger = _gerber_region([*top, *bottom[::-1]])
        data, cfg = _board([_gerber_rect(0, 3, 7, 7), finger], [_gerber_rect(3, 1, 4, 2)])
        cfg['ports'][1] = dict(layer=1, x_mm=12.5, y_mm=7.14, w_mm=.05, h_mm=.2)
        case = _build(data).case
        # The outer half is below 100 um wide. Leave both sides in place.
        tip = s.box(10, 6, 13, 8)
        self.assertTrue((case.original_copper[0] & tip).equals(case.copper[0] & tip))

    def test_direct_reversal_at_a_powered_tip(self):
        # Here the two sides meet without even a short end cap. At the
        # terminal the foil is only 40 um wide, with the pad wholly inside.
        x = np.linspace(7., 10., 97)
        y = 7.+.5*(10.-x)+.025*(10.-x)**2
        taper = _gerber_region([(0, 3), (7, 3), (7, 7), *np.c_[x, y][::-1], (0, y[0])])
        data, cfg = _board([taper], [_gerber_rect(3, 1, 4, 2)])
        cfg['ports'][1] = dict(layer=1, x_mm=9.92, y_mm=7.02, w_mm=.02, h_mm=.02)
        case = _build(data).case
        tip = s.box(9.85, 6.9, 10., 7.1)
        self.assertTrue((case.original_copper[0] & tip).equals(case.copper[0] & tip))


if __name__ == '__main__':
    unittest.main()
