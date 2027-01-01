"""Small analytical storage and transient checks for mixed plated through holes."""
import unittest
from unittest.mock import patch

import numpy as np
import shapely as s

from adaptive.hybrid_heat import build_heat
from pcbthermal.model import Board, Dielectric


class ViaCapacity(unittest.TestCase):
    def test_complete_wall_through_antipads_and_partial_contacts(self):
        # Asymmetric stack with two different drills. Only half the first rim
        # connects to the bottom foil. An antipad isolates the third layer.
        vias = [(1.5, 2., .6), (4.5, 2., .4)]
        holes = [s.Point(x, y).buffer(d/2, quad_segs=24) for x, y, d in vias]
        board = s.box(0., 0., 6., 4.) - s.union_all(holes)
        copper = [board, board-s.box(1., 1., 2., 3.), s.Polygon(), board & s.box(1.5, 0., 6., 4.)]
        gap = np.array([.2, .9, .3])
        foil = np.array([35., 70., 25., 70.])
        b = Board(width=.006, height=.004, layers=4, copper_thickness=list(foil*1.e-6),
                  dielectrics=[Dielectric(d*1.e-3) for d in gap], h_top=0., h_bottom=0., h_side=None)
        b.materials.rho_copper, b.materials.cp_copper = 8890., 390.
        args = dict(domain=board, pitch=.55, copper=copper, thickness_um=foil, dielectric_mm=gap,
                    board_template=b, full_board=True, ambient_C=25., h=0., cut_C=None,
                    plating_um=20., monitor_vias=True)
        h = build_heat(**args, vias=vias)
        bare = build_heat(**args)
        slab = np.array([.135, .620, .625, .220])*1.e-3
        added = h.C - bare.C
        self.assertTrue((added >= 0.).all())
        for i, (_, _, d) in enumerate(vias):
            select = (h.mesh.xy[:, 0] > 3.) == i
            area = np.pi*20.e-6*(d*1.e-3-20.e-6)
            np.testing.assert_allclose(added[:, select].sum(axis=1), area*8890.*390.*slab,
                                       rtol=1.e-12, atol=1.e-17)
        # The existing laminate already excludes the entire opening including
        # any removed foil. Check the remaining board independently.
        metal = foil*1.e-6*s.area(copper)*1.e-6
        resin = slab*board.area*1.e-6 - metal
        np.testing.assert_allclose(bare.C.sum(axis=1), 8890.*390.*metal+1850.*900.*resin, atol=1.e-11)
        np.testing.assert_array_equal(h.g, bare.g)
        self.assertAlmostEqual(h.via_capacity_J_K, added.sum(), places=14)
        self.assertEqual(bare.via_capacity_J_K, 0.)

    def test_true_arc_storage_and_adiabatic_step(self):
        via = (1.5, 1.5, .6)
        domain = s.box(0., 0., 3., 3.) - s.Point(*via[:2]).buffer(.3, quad_segs=4)
        args = dict(domain=domain, pitch=1., copper=[domain]*2, thickness_um=[35., 35.],
                    dielectric_mm=[1.53], ambient_C=25., h=0., cut_C=None,
                    curved_rims={via[:2]: (.3, 16)})
        area = (9.-np.pi*.3**2)*1.e-6
        wall = np.pi*25.e-6*(.6e-3-25.e-6)*.0016*8960.*385.
        board = area*(70.e-6*8960.*385. + 1.53e-3*1850.*900.)
        for tri in (False, True):
            with self.subTest(triangulate=tri):
                h = build_heat(**args, vias=[via], triangulate=tri)
                plain = build_heat(**args, triangulate=tri)
                self.assertAlmostEqual(plain.C.sum(), board, places=12)
                self.assertAlmostEqual(h.C.sum(), board+wall, places=12)
                # Each physical arc contributes half to either endpoint.
                radius = np.linalg.norm(h.mesh.xy-via[:2], axis=1)
                ids = np.flatnonzero(np.abs(radius-.3) < 1.e-8)
                self.assertGreaterEqual(len(ids), 16)
                off_wall = np.abs(radius-.3) >= 1.e-8
                np.testing.assert_array_equal((h.C-plain.C)[:, off_wall], 0.)
                np.testing.assert_allclose((h.K-plain.K)[np.tile(off_wall, 2)].data, 0., atol=1.e-15)
                theta = np.arctan2(*(h.mesh.xy[ids]-via[:2]).T[::-1])
                order = np.argsort(theta)
                arc = np.diff(theta[order], append=theta.min()+2*np.pi)
                each = wall*.5*(arc+np.roll(arc, 1))/(4*np.pi)
                for row in h.C-plain.C:
                    np.testing.assert_allclose(row[ids[order]], each, atol=1.e-13, rtol=1.e-7)
                watts = np.zeros(h.fill.shape)
                watts[0] = .25*h.op.areas/h.op.areas.sum()
                temp = h.solve(watts, dt=.02)
                self.assertAlmostEqual(np.sum(h.C*(temp-25.)), .25*.02, places=12)
                self.assertAlmostEqual(h.storage_W, .25, places=11)
                self.assertLess(h.balance_W, 1.e-11)
                self.assertGreater(np.sum((h.C-plain.C)*(temp-25.)), 0.)

    def test_passive_single_plane_and_duplicate(self):
        via = (1., 1., .5)
        board = s.box(0., 0., 2., 2.) - s.Point(1., 1.).buffer(.25, quad_segs=24)
        args = dict(domain=board, pitch=.4, copper=[board], thickness_um=[35.], dielectric_mm=[],
                    thickness_mm=1.6, ambient_C=25., h=0., cut_C=None)
        bare = build_heat(**args)
        h = build_heat(**args, passive_vias=[via])
        self.assertFalse(h.barrel_strips)
        self.assertEqual((h.K-bare.K).nnz, 0)
        expected = np.pi*25.e-6*(.5e-3-25.e-6)*.0016*8960.*385.
        self.assertAlmostEqual((h.C-bare.C).sum(), expected, places=14)
        with self.assertRaisesRegex(ValueError, 'Repeated via centre'):
            build_heat(**args, vias=[via], passive_vias=[via])
        with self.assertRaisesRegex(ValueError, 'Via 0'):
            build_heat(**dict(args, domain=board.envelope), passive_vias=[via])

    def test_active_passive_and_unplated_drills(self):
        active, passive, npth = [(float(i), 1., .4) for i in (1, 3, 5)]
        holes = [s.Point(x, y).buffer(d/2, quad_segs=24) for x, y, d in (active, passive, npth)]
        domain = s.box(0., 0., 6., 2.) - s.union_all(holes)
        args = dict(domain=domain, pitch=.4, copper=[domain, domain & s.box(0., 0., 2., 2.)],
                    thickness_um=[35., 35.], dielectric_mm=[1.53], h=0., cut_C=None,
                    ambient_C=25., monitor_vias=True, vias=[active])
        first = build_heat(**args)
        both = build_heat(**args, passive_vias=[passive])
        self.assertEqual((first.K-both.K).nnz, 0)
        np.testing.assert_array_equal(both.barrel_strips[0][2], 0)
        x = both.mesh.xy[:, 0]
        np.testing.assert_array_equal((both.C-first.C)[:, (x < 2.) | (x > 4.)], 0.)
        wall = np.pi*25.e-6*(.4e-3-25.e-6)*.0016*8960.*385.
        self.assertAlmostEqual((both.C-first.C).sum(), wall, places=14)
        self.assertAlmostEqual(both.via_capacity_J_K, 2.*wall, places=14)
        # Side films remain on the exterior and NPTH only.
        b = Board(width=.006, height=.002, h_top=0., h_bottom=0., h_side=12.)
        exposed = build_heat(**args, passive_vias=[passive], board_template=b, full_board=True)
        self.assertAlmostEqual(exposed.side_g.sum(), 12.*.0016*(16.+holes[2].length)*1.e-3, places=11)

    def test_coupled_pulse_cache_and_plating_change(self):
        from adaptive import mixed_primary
        from verify_mixed_primary import _project

        d, cfg = _project()
        d.update(fields=False, runMode='pulse', heat=.02, cool=.02, steps=4,
                 submodel=dict(reuse_cache=True), mixed_curved_vias=True)
        cfg['rects'] = [dict(cfg['rects'][0], layer=k) for k in (1, 2)]
        cfg['via_arrays'] = [dict(nx=1, ny=1, x_mm=10, y_mm=5, w_mm=1, h_mm=1, diameter_mm=.4)]
        cfg['ports'] = [dict(via_index=0, layer=k) for k in (1, 2)]
        with patch.dict('os.environ', PCB_THERMAL_NATIVE_64BIT='1'), \
                patch.object(mixed_primary._worker, 'last', None, create=True):
            outputs = [mixed_primary.run(dict(d, plate=t)) for t in (25., 25., 30.)]
        for result, plating in zip(outputs, (25., 25., 30.)):
            self.assertLess(abs(result['transient_balance_W']), 1.e-9)
            self.assertLess(result['electrical']['mapping_max_error_W'], 1.e-10)
            geometry = result['mixed_mesh']['geometry']
            self.assertEqual(geometry['curved_vias'], 1)
            wall = np.pi*plating*(400.-plating)*1.e-12*d['thick']*1.e-3*8960.*385.
            self.assertAlmostEqual(geometry['via_capacity_J_K'], wall, places=14)
        first, reused, changed = (r['mixed_mesh'] for r in outputs)
        self.assertTrue(reused['mesh_reused'])
        self.assertEqual(first['capacity_J_K'], reused['capacity_J_K'])
        self.assertFalse(changed['mesh_reused'])
        extra = np.pi*(30.*370.-25.*375.)*1.e-12*d['thick']*1.e-3*8960.*385.
        self.assertAlmostEqual(changed['capacity_J_K']-first['capacity_J_K'], extra, places=12)
        self.assertLess(outputs[-1]['electrical']['via_W'], outputs[0]['electrical']['via_W'])


if __name__ == '__main__':
    unittest.main(verbosity=2)
