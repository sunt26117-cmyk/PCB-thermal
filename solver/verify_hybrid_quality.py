"""Offline checks for drill simplification and temperature constraints."""
from dataclasses import replace
import unittest

import numpy as np
import shapely as s
from shapely.affinity import rotate

from adaptive.hybrid_heat import build_heat
from adaptive.hybrid_patch import Patch, heater_power, transfer
from adaptive.hybrid_quality import compact_rims, macro_mesh
from electrical.hybrid import build_electric
from verify_hybrid_mesh import _verify


BOX = s.box(0., 0., 10., 8.)
CENTER = s.Point(5., 4.)
HOLE = CENTER.buffer(.3, quad_segs=24)


def _case():
    board = BOX-HOLE
    pad = CENTER.buffer(1., quad_segs=16)
    # A continuous barrel links planes 0-1-3. Plane 2 has an antipad.
    # Nearly aligned artwork away from the hole gives real short edges.
    copper = [board, (pad-HOLE) | s.box(1.1, 2.1, 2.2, 6.1),
              (board-pad)-s.box(1.105, 2.1, 2.205, 6.1), board]
    return Patch(BOX.bounds, board, copper, [70, 35, 35, 70], [.1968, .9964, .1968],
                 25., 1.6, [(5., 4., .6)], [], 0, board,
                 CENTER.buffer(.58, quad_segs=16), s.box(8., 1., 8.5, 1.5))


class HybridQuality(unittest.TestCase):
    def test_shared_drill(self):
        case = _case()
        original = [case.domain, *case.copper, case.foil, case.source, case.sink]
        saved = s.to_wkb(original)
        new, walls, info = compact_rims(case, .25)
        changed = [new.domain, *new.copper, new.foil, new.source, new.sink]
        np.testing.assert_array_equal(saved, s.to_wkb([case.domain, *case.copper, case.foil,
                                                       case.source, case.sink]))
        self.assertEqual(info['rim_vertices_before'], 96)
        self.assertLess(info['rim_vertices_after'], 96)
        self.assertEqual(walls[(5., 4.)][1], info['rim_vertices_after'])
        self.assertLessEqual(info['max_rim_shift_mm'], .005)
        self.assertTrue(s.is_valid(changed).all())
        np.testing.assert_allclose(s.area(changed), s.area(original), rtol=0., atol=1.e-11)
        self.assertTrue(new.source.equals_exact(case.source, 0.))
        self.assertTrue(new.sink.equals_exact(case.sink, 0.))
        rim = new.domain.interiors[0]
        self.assertLessEqual(s.hausdorff_distance(HOLE.boundary, rim), info['max_rim_shift_mm']+1.e-9)
        for surface in (new.copper[0], new.copper[1], new.copper[3], new.foil):
            self.assertTrue(surface.boundary.covers(rim))

    def test_unsafe_contacts(self):
        case = _case()
        # Equal vertex count and radius are insufficient to identify shared
        # geometry. Rotating half a facet produces genuine partial contacts.
        rotated = rotate(HOLE, 180./96, origin=CENTER)
        self.assertGreater((HOLE ^ rotated).area, 1.e-5)
        for other in (BOX-rotated, BOX-CENTER.buffer(.303, quad_segs=24),
                      case.domain & s.box(5., 1., 9., 7.)):
            candidate = replace(case, copper=[*case.copper[:3], other])
            new, walls, info = compact_rims(candidate, .25)
            self.assertFalse(walls)
            self.assertEqual(info['rim_vertices_after'], 96)
            self.assertTrue(new.domain.equals(case.domain))
            self.assertTrue(new.copper[3].equals(other))
        heated = replace(case, sources=[(0, s.box(5., 2., 6., 6.), 1.)])
        self.assertFalse(compact_rims(heated, .25)[1])

    def test_drill_center_roundoff(self):
        # The mean of all polygon vertices and the centre from drill bounds
        # can round to opposite sides of a half-unit in the last decimal.
        x = 3.0000000005
        board = BOX-s.Point(x, 4.).buffer(.3, quad_segs=24)
        case = Patch(BOX.bounds, board, [board, board], [35, 35], [1.53], 25., 1.6,
                     [(x, 4., .6)], [], 0, None, None, None)
        new, walls, _ = compact_rims(case, .25)
        self.assertTrue(walls)
        args = dict(domain=new.domain, pitch=.5, copper=new.copper, thickness_um=new.cu,
                    dielectric_mm=new.gaps, h=0., ambient_C=25., walls=walls)
        net = build_heat(**args, vias=new.vias)
        bare = build_heat(**args)
        n = len(net.mesh.xy)
        g = 385*np.pi*(.3**2-.275**2)*1.e-6/((1.53+.0175)*1.e-3)
        self.assertAlmostEqual(float((net.K-bare.K)[:n, n:].sum()), -g, places=12)

    def test_barrel_and_projection(self):
        case, walls, _ = compact_rims(_case(), .25)
        levels = np.ones((32, 40), int)
        levels[10:22, 14:26] = 0
        args = dict(domain=case.domain, pitch=.25, copper=case.copper,
                    thickness_um=case.cu, dielectric_mm=case.gaps, h=10., ambient_C=25.,
                    levels=levels, walls=walls, plating_um=case.plating)
        net = build_heat(**args, vias=case.vias)
        plain = build_heat(**args)
        sheet = build_electric(case.foil, .5, case.source, case.sink)
        M = transfer(sheet, net, 0)
        heater = [(1, s.box(1.1, 2.1, 1.11, 3.1), .5)]
        power = heater_power(net, heater)
        source = sheet.solve(4., 25.).power_W
        before = net.mesh
        films = net.g.sum(axis=1)
        self.assertGreater(net.reduce_slivers(.04), 0)
        self.assertIs(net.integration_mesh, before)
        self.assertEqual(net.reduce_slivers(.04), 0)
        plain.reduce_slivers(.04)
        _verify(net.mesh, case.domain)
        np.testing.assert_array_equal(net.mesh.xy, plain.mesh.xy)
        np.testing.assert_allclose(net.g.sum(axis=1), films, rtol=1.e-13)
        np.testing.assert_allclose(net.K @ np.ones(net.C.size), net.g.ravel(), atol=1.e-12)
        np.testing.assert_allclose(net.fill @ net.op.areas, s.area(case.copper), rtol=0., atol=1.e-7)
        # The effective polygon radius must not replace the physical drill
        # diameter in k*A/length. The antipad layer carries no barrel flux.
        n = len(net.mesh.xy)
        delta = net.K-plain.K
        blocks = (delta @ np.repeat(np.eye(4), n, axis=0)).reshape(4, n, 4).sum(axis=1)
        area = np.pi*(.3**2-.275**2)*1.e-6
        slab = np.array([.1684, .6316, .6316, .1684])*1.e-3
        np.testing.assert_allclose((net.C-plain.C).sum(axis=1), area*8960*385*slab,
                                   atol=1.e-17, rtol=1.e-12)
        g1, g2 = 385*area/(np.array([.1968+.02625, .9964+.0175+.1968+.02625])*1.e-3)
        expected = [[g1, -g1, 0., 0.], [-g1, g1+g2, 0., -g2],
                    [0., 0., 0., 0.], [0., -g2, 0., g2]]
        np.testing.assert_allclose(blocks, expected, rtol=0., atol=1.e-12)
        rim = case.domain.interiors[0]
        on_wall = s.dwithin(rim, s.points(net.mesh.xy), 1.e-8)
        np.testing.assert_allclose(net.C[:, ~on_wall], plain.C[:, ~on_wall], atol=2.e-12, rtol=0.)
        self.assertTrue(on_wall.any() and np.isnan(net.cut_C[:, on_wall]).all())
        old_wall = s.dwithin(rim, s.points(before.xy), 1.e-8)
        np.testing.assert_array_equal(before.xy[old_wall], net.mesh.xy[on_wall])
        # The two transfers and all source integrations still use the
        # original material cells despite the smaller temperature space.
        np.testing.assert_allclose((transfer(sheet, net, 0)-M).data, 0., atol=1.e-14)
        np.testing.assert_array_equal(heater_power(net, heater), power)
        power[0] += M @ source
        T = net.solve(power)
        self.assertLess(net.balance_W, 1.e-10)
        nodal = net.mean.T @ (M @ source)
        self.assertAlmostEqual(float(nodal.sum()), float(source.sum()), places=12)
        self.assertAlmostEqual(float(nodal @ T[0]), float(source @ (M.T @ (net.mean @ T[0]))),
                               places=11)
        with self.assertRaises(ValueError):
            net.sample(T, [[5., 4.]])

    def test_constrained_affine_solution(self):
        # Conductivity varies with X only, so a common affine Y profile
        # solves both layers exactly despite the near-coincident cuts.
        copper = [s.box(0., 0., x, 8.) for x in (2.0001, 2.005)]
        levels = np.full((32, 40), 2, int)
        levels[:, :15] = 0

        def ramp(layer, xy):
            return 25. + .7*xy[:, 1]

        net = build_heat(BOX, .25, copper, thickness_um=[35, 35], dielectric_mm=[1.53],
                         h=0., ambient_C=25., cut_C=ramp, levels=levels)
        before = net.mesh
        macro, P = macro_mesh(before, net.fill, .04)
        self.assertIsNotNone(P)
        self.assertTrue((P.data >= 0).all())
        np.testing.assert_allclose(P.sum(axis=1).A1, 1., rtol=0., atol=1.e-13)
        np.testing.assert_allclose(P @ macro.xy, before.xy, rtol=0., atol=1.e-10)
        np.testing.assert_array_equal(macro.xy[macro.quad], before.xy[before.quad])
        _verify(macro, BOX)
        # Warm the factorization to exercise its invalidation on reduction.
        power = np.zeros_like(net.fill)
        net.solve(power)
        self.assertGreater(net.reduce_slivers(.04), 0)
        np.testing.assert_allclose(net.mean @ net.mesh.xy, net.op.mean @ before.xy, atol=1.e-10)
        T = net.solve(power)
        for k, layer in enumerate(T):
            np.testing.assert_allclose(layer, ramp(k, net.mesh.xy), rtol=0., atol=2.e-10)
        self.assertLess(net.balance_W, 1.e-10)

    def test_slot_and_transient_capacity(self):
        left, right = s.box(1.2, 1.2, 4.997, 6.8), s.box(5.003, 1.2, 8.8, 6.8)
        copper = [s.MultiPolygon([left, right]), s.box(1.201, 1.201, 8.801, 6.801)]
        net = build_heat(BOX, .25, copper, thickness_um=[35, 35], dielectric_mm=[1.53],
                         h=0., ambient_C=25., cut_C=None, levels=np.ones((32, 40), int))
        before = net.mesh
        capacity = net.C.sum(axis=1)
        self.assertGreater(net.reduce_slivers(.04), 0)
        # A 6 um gap in the top foil is smaller than the 40 um threshold.
        # Do not join its opposite edges even where the other foil is solid.
        def walls(mesh):
            x, y = mesh.xy.T
            return mesh.xy[(abs(x-5.) < .004) & (y > 1.3) & (y < 6.7)]

        self.assertEqual(len(np.unique(walls(before)[:, 0])), 2)
        np.testing.assert_array_equal(walls(before), walls(net.mesh))
        np.testing.assert_allclose(net.C.sum(axis=1), capacity, rtol=1.e-13)
        self.assertTrue((net.C > 0).all())
        np.testing.assert_allclose(net.K @ np.ones(net.C.size), net.g.ravel(), atol=1.e-12)
        np.testing.assert_allclose((net.K-net.K.T).data, 0., atol=1.e-12)
        power = heater_power(net, [(0, left, .7), (1, right, .2)])
        previous = None
        for dt in (.01, .01, .05):
            T = net.solve(power, previous_C=previous, dt=dt)
            old = 25. if previous is None else previous
            self.assertAlmostEqual(float(np.sum(net.C*(T-old))/dt), .9, places=10)
            self.assertLess(net.balance_W, 1.e-10)
            previous = T


if __name__ == '__main__':
    unittest.main(verbosity=2)
