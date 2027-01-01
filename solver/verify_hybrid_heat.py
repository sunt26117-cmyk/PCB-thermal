"""CPU checks for layered mixed-element heat conduction and boundary fluxes."""
import unittest
from unittest.mock import patch

import numpy as np
import shapely as s

from adaptive.hybrid_heat import build_heat


STACK = dict(thickness_um=[70, 35, 35, 70], dielectric_mm=[.1968, .9964, .1968])
BOX = s.box(0, 0, 10, 8)


class HybridHeat(unittest.TestCase):

    def test_affine_patch(self):
        """A nonuniform cut on a homogeneous slab has an exact affine solution."""
        def ramp(layer, xy):
            return 31. + xy[:, 0]*1.5 - xy[:, 1]*.5

        for tri in (False, True):
            net = build_heat(BOX, .85, [BOX], thickness_um=[35], dielectric_mm=[],
                             h=0., ambient_C=24., origin=(.16, .31), cut_C=ramp,
                             triangulate=tri)
            self.assertTrue(len(net.mesh.tri))
            self.assertEqual(bool(len(net.mesh.quad)), not tri)
            t = net.solve(np.zeros_like(net.fill))
            np.testing.assert_allclose(t[0], ramp(0, net.mesh.xy), atol=2.e-10, rtol=0)
            points = np.array([[.1, .6], [3.4, 4.3], [10., 7.]])
            np.testing.assert_allclose(net.sample(t, points)[0], ramp(0, points), atol=2.e-10, rtol=0)
            self.assertLess(net.balance_W, 1.e-10)

    def test_refinement(self):
        """Sine-mode Poisson problem with exact zero-rise cuts on all four edges."""
        def wave(xy):
            return np.prod(np.sin(np.pi*xy/[10., 8.]), axis=1)

        for tri in (False, True):
            errors = []
            for pitch in (1., .5, .25):
                net = build_heat(BOX, pitch, [BOX], thickness_um=[35], dielectric_mm=[],
                                 h=0., ambient_C=25., origin=(.17, .28), triangulate=tri)
                source = 35.e-6*385*np.pi**2*(1./10**2 + 1./8**2)*wave(net.op.mean @ net.mesh.xy)
                t = net.solve((source*net.op.areas)[None, :])
                errors.append(np.max(np.abs(t[0]-25.-wave(net.mesh.xy))))
            self.assertLess(errors[-1], .0012)
            self.assertTrue(all(coarse > 3*fine for coarse, fine in zip(errors, errors[1:])), errors)

    def test_uniform_four_layer(self):
        """Compare every node against an independent four-temperature circuit."""
        h = 220.
        net = build_heat(BOX, .75, [BOX, BOX, s.Polygon(), BOX], h=h,
                         ambient_C=25., cut_C=None, **STACK)
        a = BOX.area*1.e-6
        gap = np.array(STACK['dielectric_mm'])*1.e-3
        foil = np.array(STACK['thickness_um'])*1.e-6
        bare = np.array([0., 0., 35.e-6, 0.])
        resin = bare + .5*(np.r_[gap, 0.] + np.r_[0., gap])
        c = a*((foil-bare)*8960*385 + resin*1850*900)
        through = a*.3 / (gap + .5*(bare[:-1] + bare[1:]))
        film = a*h / (1 + h*foil[0]/(2*385))
        G = np.diag(np.r_[through, film] + np.r_[film, through])
        G -= np.diag(through, 1) + np.diag(through, -1)
        np.testing.assert_allclose(net.C.sum(axis=1), c, rtol=2.e-13)
        np.testing.assert_allclose(net.K @ np.ones(net.C.size), net.g.ravel(), atol=1.e-14)
        np.testing.assert_allclose((net.K-net.K.T).data, 0., atol=1.e-14)
        q = np.array([.3, .15, 0., .05])
        watts = q[:, None] * net.op.areas / BOX.area
        old = np.zeros(4)
        prev = None
        for dt in (.02, .02, .1, None):
            mass = c / dt if dt else np.zeros(4)
            expected = np.linalg.solve(G + np.diag(mass), q + old*mass)
            t = net.solve(watts, prev if dt else None, dt)
            np.testing.assert_allclose(t-25., np.broadcast_to(expected[:, None], t.shape),
                                       atol=2.e-10, rtol=0)
            self.assertAlmostEqual(net.storage_W, mass @ (expected-old), places=10)
            self.assertLess(net.balance_W, 1.e-10)
            self.assertEqual(net.cut_W, 0.)
            prev, old = t, expected

    def test_hole_via_and_antipad(self):
        hole = s.Point(5., 4.).buffer(.3, quad_segs=24)
        board = BOX - hole
        pad = s.Point(5., 4.).buffer(1., quad_segs=12)
        copper = [board, pad-hole, board-pad, board]
        kwargs = dict(domain=board, pitch=.75, copper=copper, h=10., ambient_C=25., **STACK)
        net = build_heat(**kwargs, vias=[(5., 4., .6)])
        reference = build_heat(**kwargs)
        np.testing.assert_allclose(net.fill @ net.op.areas, [p.area for p in copper], atol=1.e-7)
        difference = net.K-reference.K
        n = len(net.mesh.xy)
        blocks = (difference @ np.repeat(np.eye(4), n, axis=0)).reshape(4, n, 4).sum(axis=1)
        annulus = np.pi*(.3**2 - .275**2)*1.e-6
        slab = np.array([.1684, .6316, .6316, .1684])*1.e-3
        np.testing.assert_allclose((net.C-reference.C).sum(axis=1), annulus*8960*385*slab,
                                   atol=1.e-17, rtol=1.e-12)
        # The insulated third layer is bypassed by the continuous barrel.
        lengths = np.array([.1968+.02625, .9964+.0175+.1968+.02625])*1.e-3
        g1, g2 = 385*annulus/lengths
        expected = [[g1, -g1, 0., 0.], [-g1, g1+g2, 0., -g2],
                    [0., 0., 0., 0.], [0., -g2, 0., g2]]
        np.testing.assert_allclose(blocks, expected, atol=1.e-12)
        rim = s.dwithin(hole.boundary, s.points(net.mesh.xy), 1.e-8)
        # The legacy rim contact trace is sampled 1.e-9 mm outside the hole.
        np.testing.assert_allclose(net.C[:, ~rim], reference.C[:, ~rim], atol=2.e-12, rtol=0.)
        self.assertTrue(rim.any() and np.isnan(net.cut_C[:, rim]).all())
        q = np.zeros(net.fill.shape)
        q[0] = net.op.areas/board.area
        t = net.solve(q)
        self.assertLess(net.balance_W, 1.e-9)
        self.assertGreater(net.cut_W, 0.)
        self.assertGreater(t[3, rim].mean(), reference.solve(q)[3, rim].mean())
        with self.assertRaises(ValueError):
            net.sample(t, [[5., 4.]])
        # One valid via must not hide a second barrel with no metal contact.
        with self.assertRaisesRegex(ValueError, 'Via 1'):
            build_heat(**dict(kwargs, copper=[board, pad-hole, s.Polygon(), s.Polygon()]),
                       vias=[(5., 4., .6), (2., 2., .6)])

    def test_memory_guard(self):
        params = dict(domain=BOX, pitch=1., copper=[BOX]*4, h=10., ambient_C=25., **STACK)
        net = build_heat(**params)
        with patch('pcbthermal.memory.check_desktop_budget', return_value=(False, {})), \
                patch('pcbthermal.fvm.lu_factor', side_effect=AssertionError('LU allocated')):
            with self.assertRaises(ValueError):
                net.solve(np.zeros_like(net.fill))

    def test_adiabatic_and_hot_cut(self):
        params = dict(domain=BOX, pitch=1., copper=[BOX], thickness_um=[35],
                      dielectric_mm=[], ambient_C=25.)
        net = build_heat(**params, h=0., cut_C=None)
        watts = net.op.areas[None, :]/BOX.area
        with self.assertRaises(ValueError):
            net.solve(watts)
        t = net.solve(watts, dt=.05)
        self.assertAlmostEqual(net.storage_W, 1.)
        self.assertAlmostEqual(float(t.mean()), 25. + .05/net.C.sum())
        with self.assertRaises(ValueError):
            net.solve(watts, t, 0.)
        with self.assertRaises(ValueError):
            net.solve(watts[0])
        net = build_heat(**params, h=100., cut_C=40.)
        net.solve(np.zeros_like(watts))
        self.assertLess(net.cut_W, 0.)
        self.assertAlmostEqual(net.convection_W, -net.cut_W)


if __name__ == '__main__':
    unittest.main(verbosity=2)
