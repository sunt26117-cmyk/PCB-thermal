"""Small P1/Q1 thermal checks for plated slots cut from real drill syntax."""
from types import SimpleNamespace
import unittest

import numpy as np
import shapely as s

from adaptive.hybrid_heat import build_heat
from adaptive.mixed_board import _control_mesh
from adaptive.mixed_primary import Boundary
from physics_nonlinear import h_natural_vertical
from verify_slot_thermal import ARC, STRAIGHT, fixture


def stack(layers, moves, *, slivers=False):
    board = fixture(layers, moves=moves).board
    rims = tuple((slot, s.LinearRing(slot.ring*1000)) for slot in board.plated_slots)
    domain = s.Polygon(board.mesh_rings[0]*1000, holes=[rim for _, rim in rims])
    copper = [domain]*layers
    if layers > 2:
        copper[1] = s.Polygon()  # Liner continues through bare resin.
    if slivers:
        copper = [s.box(0., .3, 1.9+i*1.e-4, 3.7) for i in range(layers)]
    kwargs = dict(domain=domain, pitch=.9, origin=(.11, .17), copper=copper,
                  thickness_um=np.asarray(board.copper_thickness)*1.e6,
                  dielectric_mm=board.gap_thicknesses()*1000, thickness_mm=board.thickness*1000,
                  ambient_C=board.ambient, h=0., board_template=board, plating_um=20.,
                  cut_C=None, full_board=True, triangulate=moves == ARC)
    return build_heat(**kwargs, slot_rims=rims), build_heat(**kwargs), domain


class MixedSlotHeat(unittest.TestCase):
    def check_balance(self, heat):
        watts = np.zeros(heat.fill.shape)
        watts[0] = .3*heat.op.areas/heat.op.areas.sum()
        for dt in (None, .01):
            rise = heat.solve(watts, dt=dt) - heat.board.ambient
            storage = np.sum(heat.C*rise)/dt if dt else 0.
            self.assertAlmostEqual(.3, np.sum(heat.g*rise) + storage, places=9)
            self.assertLess(heat.residual_W, 1.e-9)
            self.assertGreater(rise.max(), 0.)

    def test_liner(self):
        for layers, moves in ((1, STRAIGHT), (2, STRAIGHT), (4, STRAIGHT), (2, ARC)):
            with self.subTest(layers=layers, arc=moves == ARC):
                h, bare, domain = stack(layers, moves)
                b, mat = h.board, h.board.materials
                rim, = h.slot_edges
                self.assertFalse(bare.slot_edges)
                np.testing.assert_array_equal(h.side_g, bare.side_g)
                np.testing.assert_allclose(h.side_g.sum(), domain.length*1.e-3*b.thickness*b.h_side,
                                           rtol=1.e-8)
                np.testing.assert_allclose((h.K-h.K.T).data, 0., atol=1.e-14)
                np.testing.assert_allclose(h.K @ np.ones(h.C.size), h.g.ravel(), atol=1.e-13)
                np.linalg.cholesky(h.K.toarray())
                # Subtract the same opening without plating. Check each strip
                # against the analytical conductances and lumped thermal mass.
                p = .004 + np.pi*.0008 if moves == STRAIGHT else rim.slot.perimeter
                area = 20.e-6*(p-np.pi*20.e-6) if moves == STRAIGHT else rim.slot.copper_area(20.e-6)
                chord = np.linalg.norm(h.mesh.xy[rim.a]-h.mesh.xy[rim.b], axis=1)
                length = p*chord/chord.sum()
                section = area*(length+np.roll(length, 1))/(2*p)
                slab = b.slab_thicknesses()[:, None]
                capacity = np.zeros_like(h.C)
                capacity[:, rim.a] = mat.cp_copper*mat.rho_copper*slab*section
                np.testing.assert_allclose(h.C-bare.C, capacity, atol=1.e-17, rtol=1.e-12)
                delta = (h.K-bare.K).toarray()
                n = h.C.shape[1]
                offset = n*np.arange(layers)[:, None]
                i = offset+rim.a
                tangent = mat.k_copper*slab*area/(p*length)
                np.testing.assert_allclose(-delta[i, offset+rim.b], tangent, atol=1.e-14)
                if layers > 1:
                    foil = np.asarray(b.copper_thickness)
                    distance = b.gap_thicknesses() + (foil[:-1]+foil[1:])/4.
                    axial = mat.k_copper*section/distance[:, None]
                    np.testing.assert_allclose(-delta[i[:-1], i[1:]], axial, atol=1.e-14)
                self.check_balance(h)

    def test_dynamic_films_and_constraints(self):
        moves = STRAIGHT+"\nM16\nG00X4000Y2000\nM15\nG01X6000"
        for reduced in (False, True):
            with self.subTest(reduced=reduced):
                h, bare, domain = stack(2, moves, slivers=reduced)
                self.assertEqual(len(h.slot_edges), 2)
                liner = h.K-bare.K
                if reduced:
                    mass = h.C.ravel()
                    self.assertGreater(h.reduce_slivers(.01, reducer=_control_mesh), 0)
                    bare.reduce_slivers(.01, reducer=_control_mesh)
                    p = h.prolong
                    liner = p.T @ liner @ p
                    np.testing.assert_allclose(h.C.ravel(), p.T @ mass, atol=1.e-15)
                config = dict(nonlinear=dict(enabled=True, autoNaturalConv=True, radiation=dict(enabled=True),
                              convectionInputMode='conv_only', copperK=dict(enabled=not reduced, level=2)))
                t = np.linspace(20., 65., h.C.size)
                matrices = []
                for net in (h, bare):
                    system = SimpleNamespace(heat=net, case=SimpleNamespace(vias=()))
                    boundary = Boundary(system, SimpleNamespace(board=net.board), config)
                    k, g, eff, _, _ = boundary.system(net.K, net.g.ravel(), t)
                    matrices.append(k)
                    np.testing.assert_allclose(k @ np.ones_like(g), g, atol=1.e-12)
                    np.testing.assert_allclose(boundary.side.sum(), domain.length*1.e-3*net.board.thickness,
                                               rtol=1.e-8)
                    flux = boundary.flux(t)
                    # The reported film is an area mean. Heat flow needs the
                    # local fourth power on the original slot and perimeter nodes.
                    board = net.board
                    rise = t.reshape(net.C.shape)
                    if reduced:
                        rise = (net.prolong_xy @ rise.T).T
                    area = boundary.side
                    self.assertEqual(rise.shape, area.shape)
                    mean_rise = np.average(net.op.mean @ rise.mean(axis=0), weights=net.op.areas)
                    conv = h_natural_vertical(board.ambient + mean_rise, board.ambient,
                                              max(board.total_thickness(), .005))
                    ambient_K = board.ambient + 273.15
                    radiation = .9 * 5.670374419e-8 * ((ambient_K + rise)**4 - ambient_K**4)
                    # All fixture temperatures are strictly above ambient.
                    mean_h = conv + np.sum(area * radiation / rise) / area.sum()
                    self.assertAlmostEqual(eff['h_side_eff'], mean_h)
                    self.assertAlmostEqual(flux['side_W'], np.sum(area * (conv * rise + radiation)))
                    self.assertAlmostEqual(g @ t, flux['top_W']+flux['bottom_W']+flux['side_W'])
                np.testing.assert_allclose((matrices[0]-matrices[1]-liner).data, 0., atol=1.e-12)
                self.check_balance(h)


if __name__ == '__main__':
    unittest.main(verbosity=2)
