"""Check mixed PCB to STEP tile projection and elimination of the air row only."""
from contextlib import closing
from math import sqrt
import unittest

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import spsolve
import shapely as s

import engine
from adaptive.boundaries import FrozenFactor
from adaptive.mixed_backend import Backend
from adaptive.mixed_board import build
from adaptive.mixed_primary import Network
from thermal_ports import extend
from verify_ecu_thermal import payload
from verify_submodel import _gerber_rect, _gerber_region, _make_outline_gerber, _wrap_gerber


def rotated_board():
    d = payload(pads=[[1, 10., 5., 6., 6., 2000.], [2, 9.23, 4.1, 2.7, 2.43, 1560.]])
    top = _gerber_region([(1, 1), (18, 1.45), (12, 8.5), (1, 8.5)])
    bottom = _gerber_rect(0, 0, 20, 10)
    d.update(files=[dict(name='upper.GTL', text=_wrap_gerber([top])),
                    dict(name='lower.GBL', text=_wrap_gerber([bottom]))],
             edge=dict(text=_make_outline_gerber([(0, 0), (20, 0), (20, 10), (0, 10)])),
             hybrid_quality='fast', packages={'Q': [[1., .03]]})
    # Rotation about the contact centre. The upper pad becomes a diamond
    # around a tile corner, the offset lower pad crosses unrelated tiles.
    d['ecu'].update(rotation_deg=45., offset_mm=[10-5/sqrt(2), 5-15/sqrt(2), 0.])
    return d


class Projection(unittest.TestCase):
    def setUp(self):
        d = self.data = rotated_board()
        problem, _ = engine.board(d)
        backend = self.backend = Backend('direct')
        self.addCleanup(backend.close)
        system = build(d, problem, backend=backend)
        self.net = Network(system, problem, d, backend)
        self.info = dict(w=20., h=10., notes=[])
        self.K, self.C, self.Q, self.g, self.aux, self.border = extend(
            self.net, d, system.unit.copy(), self.info)

    def test_rotated_tim(self):
        net, k = self.net, self.K
        h = net.system.heat
        mesh = h.integration_mesh
        self.assertTrue(len(mesh.tri) and len(mesh.quad))
        polygons = np.concatenate([s.polygons(mesh.xy[c]) for c in (mesh.tri, mesh.quad)])
        n = h.C.shape[1]
        for layer, wall in enumerate(net.ecu.parts):
            _, x, y, w, height, film = self.data['pads'][layer]
            rect = s.box(x-w/2, y-height/2, x+w/2, y+height/2)
            area = s.area(s.intersection(polygons, rect))
            self.assertAlmostEqual(area.sum(), w*height, delta=1.e-10)
            # Both sides of the TIM must be excluded from convection, even
            # in a linear solve with nonlinear settings switched off.
            np.testing.assert_allclose(h.open_area[layer]*1.e6, s.area(polygons)-area, atol=1.e-11)
            links = -k[layer*n:(layer+1)*n, wall.inner]
            self.assertTrue(links.nnz and np.all(links.data >= 0.))
            self.assertFalse(k[(1-layer)*n:(2-layer)*n, wall.inner].nnz)
            g_per_mm2 = 1.e-6/(1./film + .0005/(.25 if layer == 0 else 200.))
            # Independently recover the board and shell marginals from K.
            np.testing.assert_allclose(np.asarray(links.sum(axis=1)).ravel(),
                                       (h.mean.T @ area)*g_per_mm2, rtol=1.e-10, atol=1.e-14)
            tiles = (wall.area-wall.open)*1.e6
            self.assertAlmostEqual(tiles.sum(), w*height, delta=1.e-10)
            np.testing.assert_allclose(np.asarray(links.sum(axis=0)).ravel(),
                                       tiles*g_per_mm2, rtol=1.e-10, atol=1.e-14)
            if layer == 0:
                # Four main tiles and eight triangular slivers.
                tip = .5*(3*sqrt(2)-4)**2
                expected = np.zeros((6, 8))
                expected[1:5, 3:5] = expected[2:4, 2:6] = tip
                expected[2:4, 3:5] = 9-2*tip
                np.testing.assert_allclose(tiles, expected.ravel(), atol=1.e-11, rtol=0.)
        np.testing.assert_allclose((k-k.T).data, 0., atol=1.e-13)
        np.testing.assert_allclose(k @ np.ones_like(self.g), self.g, atol=1.e-11)
        rise = spsolve(k.tocsc(), self.Q.ravel()*.1)
        self.assertAlmostEqual(self.g @ rise, .1, delta=1.e-10)
        net.audit_heat_flow(rise, None)
        contact = net.ecu.sink(rise)
        self.assertAlmostEqual(net.heat_flow['pad_W'], contact, delta=1.e-11)
        flux = net.boundary.flux(rise)
        self.assertAlmostEqual(flux['heatsink_W'], contact, delta=1.e-11)
        self.assertAlmostEqual(flux['convection_W']+contact, .1, delta=1.e-10)

    def test_hole_under_tim(self):
        # A missing patch of substrate cannot be repaired by rescaling the
        # remaining triangle/quad weights to the nominal pad area.
        d = dict(self.data, drill=dict(name='NPTH.drl', plated=False,
                 text='M48\nMETRIC,LZ,0000.00000\nT01C0.80000\n%\nG90\nT01\nX12.0Y7.0\nM30\n'))
        problem, _ = engine.board(d)
        system = build(d, problem, backend=self.backend)
        net = Network(system, problem, d, self.backend)
        with self.assertRaisesRegex(ValueError, '面积不守恒|孔槽'):
            extend(net, d, system.unit.copy(), dict(w=20., h=10., notes=[]))

    def test_variable_wall_flux(self):
        # Exercise the incremental film assembly with a nonuniform wall,
        # different air temperature and two unequal PCB face temperatures.
        d = dict(self.data, nonlinear=dict(enabled=True, convectionInputMode='conv_only',
                 autoNaturalConv=True, radiation=dict(enabled=True, emissivity=.9)))
        net = Network(self.net.system, self.net.problem, d, self.backend)
        base, c, _, ground, _, _ = extend(net, d, net.system.unit.copy(), dict(w=20., h=10., notes=[]))
        n = net.C.size
        air = net.ecu.air
        state = np.linspace(5., 33., len(c))
        state[:n] = np.linspace(60., 20., n)
        state[air] = 10.
        k, g, *_ = net.boundary.system(base, ground, state)
        flux = net.boundary.flux(state)
        np.testing.assert_allclose(k @ np.ones_like(g), ground, atol=1.e-11)
        np.testing.assert_allclose((k-k.T).data, 0., atol=1.e-13)
        flow = -k[:n, air].toarray().ravel() @ (state[:n]-state[air])
        self.assertAlmostEqual(flow, flux['convection_W'], delta=1.e-11)
        # Remove unchanged TIM branches. Every radiation branch connects
        # one PCB vertex to the tile that faces it.
        delta = (base[:n, net.ecu.start:air]-k[:n, net.ecu.start:air]).tocoo()
        target = delta.col+net.ecu.start
        np.testing.assert_array_equal(target, net.ecu.radiation[delta.row])
        rad = delta.data @ (state[delta.row]-state[target])
        self.assertGreater(rad, 0.)
        self.assertAlmostEqual(rad, flux['radiation_W'], delta=1.e-11)
        self.assertAlmostEqual(flow+rad, sum(flux[key] for key in ('top_W', 'bottom_W', 'side_W')),
                               delta=1.e-11)

    def test_air_schur(self):
        n = len(self.C)
        self.assertEqual(self.border, 1)
        self.assertEqual(self.aux, [self.net.C.size, n-1])
        self.assertEqual(self.info['aux_names'], ['Tj_Q', 'Air'])
        self.assertEqual(self.net.ecu.air, n-1)
        self.assertEqual(n, self.net.C.size+1+len(self.net.ecu.cap))
        self.assertEqual(np.flatnonzero(self.Q).tolist(), [self.net.C.size])
        self.assertAlmostEqual(self.Q.sum(), 1.)
        # A second RHS drives both the air and the last physical wall row.
        rhs = np.column_stack((self.Q.ravel()*.1, np.zeros(n)))
        rhs[-2:, 1] = [.05, .02]
        with closing(self.net.factor(self.K)) as lu:
            self.assertEqual(lu.small.shape, (1, 1))
            self.assertEqual(lu.board.matrix.shape, (n-1, n-1))
            np.testing.assert_allclose(lu.solve(rhs), spsolve(self.K.tocsc(), rhs),
                                       rtol=1.e-9, atol=1.e-10)
        with closing(FrozenFactor(self.net, self.border)) as step:
            sig = self.net.boundary.system(self.K, self.g, np.zeros(n))[-1]
            for dt in (.05, .013):
                a = self.K+sparse.diags(self.C/dt)
                x = step.solve(a, rhs, sig)
                self.assertEqual(step.factor.small.shape, (1, 1))
                self.assertEqual(step.factor.board.matrix.shape, (n-1, n-1))
                np.testing.assert_allclose(x, spsolve(a.tocsc(), rhs), rtol=1.e-9, atol=1.e-11)
                np.testing.assert_allclose(a @ x, rhs, atol=1.e-10)


if __name__ == '__main__':
    unittest.main(verbosity=2)
