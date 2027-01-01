"""Exact local radiative flux and moving hotspots on both whole-board meshes."""
from contextlib import closing
from types import SimpleNamespace
import unittest

import numpy as np
import shapely as s

from adaptive import mixed_primary
from adaptive.boundaries import FrozenFactor
from adaptive.coupled import CoupledNetwork
from adaptive.hybrid_heat import build_heat
from adaptive.mixed_backend import Backend
from adaptive.quadtree import build
from pcbthermal.model import Problem
from thermal_ports import extend


def coupon(mixed, backend, enclosed=False):
    p = Problem.new(100, 100, 2, ambient=25., h_top=7., h_bottom=6., h_side=3.)
    data = dict(nonlinear=dict(enabled=True, convectionInputMode='conv_only',
                               radiation=dict(enabled=True, emissivity=.9)))
    if enclosed:
        data.update(sources=[], thick=1.6, environment=dict(
            mode='metal', length=110., width=110., height=10., wall=1., density=2700.,
            specific=900., conductivity=200., inside=8., outside=15.))
    if mixed:
        h = build_heat(s.box(0, 0, 100, 100), 10., [s.Polygon(), s.Polygon()],
                       thickness_um=[35, 35], dielectric_mm=[1.53], h=0., ambient_C=25.,
                       board_template=p.board, full_board=True, cut_C=None)
        system = SimpleNamespace(heat=h, case=SimpleNamespace(vias=[]), pitch=10.)
        net = mixed_primary.Network(system, p, data, backend)
        coords = h.mesh.xy
    else:
        mesh = build(p, 10., 0, max_extra_level=0)
        net = CoupledNetwork(p, mesh, False, mesh.shape)
        net.attach_boundary(data, [])
        coords = mesh.centers*1000
    return net, data, np.argsort(np.linalg.norm(coords-50., axis=1))[:2]


class LocalRadiation(unittest.TestCase):
    def test_hotspot(self):
        # One interior 1 cm² degree of freedom at 150°C on a 100 cm² face.
        expected = .9*5.670374419e-8*1.e-4*(423.15**4-298.15**4)
        for mixed in (False, True):
            with self.subTest(mixed=mixed), closing(Backend('direct')) as backend:
                net, _, ids = coupon(mixed, backend)
                rhs = np.zeros((net.C.size, 1))
                rhs[ids[0]] = 1.
                with closing(FrozenFactor(net, 0)) as factor:
                    for i in ids:
                        state = np.zeros(net.C.size)
                        state[i] = 125.
                        k, g, _, _, sig = net.boundary.system(net.K, net.g_amb.ravel(), state)
                        flux = net.boundary.flux(state)
                        q = g @ state - 7.*1.e-4*125.
                        print('mixed', mixed, 'index', i, 'matrix W', q,
                              'flux W', flux['radiation_W'], 'expected W', expected)
                        self.assertAlmostEqual(q, expected, delta=1.e-12)
                        self.assertAlmostEqual(flux['radiation_W'], expected, delta=1.e-12)
                        np.testing.assert_allclose(k @ np.ones_like(g), g, atol=1.e-12)
                        np.testing.assert_allclose((k-k.T).data, 0., atol=1.e-14)
                        np.linalg.cholesky(k.toarray())
                        # A moved hotspot can leave every face average unchanged.
                        x = factor.solve(k, rhs, sig)
                        np.testing.assert_allclose(k @ x, rhs, atol=1.e-10)

    def test_inner_wall_link(self):
        for mixed in (False, True):
            with self.subTest(mixed=mixed), closing(Backend('direct')) as backend:
                net, data, ids = coupon(mixed, backend, enclosed=True)
                n = net.C.size
                base, _, _, ground, aux, _ = extend(
                    net, data, np.zeros((n, 1)), dict(notes=[], w=100., h=100.))
                air, wall, _ = aux
                for reference, patch in ((25., 150.), (45., 150.), (45., 20.)):
                    state = np.full(len(ground), reference-25.)
                    state[air] = 5.
                    state[ids[0]] = patch-25.
                    k, g, *_ = net.boundary.system(base, ground, state)
                    expected = .9*5.670374419e-8*1.e-4*((patch+273.15)**4-(reference+273.15)**4)
                    q = -k[wall, :n].toarray().ravel() @ (state[:n]-state[wall])
                    flux = net.boundary.flux(state)
                    self.assertAlmostEqual(q, expected, delta=1.e-12)
                    self.assertAlmostEqual(flux['radiation_W'], expected, delta=1.e-12)
                    np.testing.assert_allclose(k @ np.ones_like(g), g, atol=1.e-11)
                    np.testing.assert_allclose((k-k.T).data, 0., atol=1.e-14)
                    np.linalg.cholesky(k.toarray())


if __name__ == '__main__':
    unittest.main()
