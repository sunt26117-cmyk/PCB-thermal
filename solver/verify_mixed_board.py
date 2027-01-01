"""Whole-board mixed geometry, exact source/probe maps and physical films."""
import json
import unittest
from unittest.mock import patch

import numpy as np
import shapely as s

import engine
from adaptive.mixed_board import build, _control_mesh
from adaptive.hybrid_heat import build_heat
from adaptive.hybrid_mesh import _clip_runs, _graded_lines, _balanced_steps
from verify_electrical import fixture
from verify_submodel import _base_payload


def board(**extra):
    d = _base_payload(width=24, height=16, cu=[35, 35], run_mode='steady')
    d.update(sources=[['Q1', 1, 12., 8., 2., 2., .3]])
    d.update(extra)
    return d


def model(d, **options):
    return build(d, engine.board(d)[0], **options)


class Board(unittest.TestCase):
    def test_roundoff_needle_and_real_clearance(self):
        from adaptive.mixed_board import _local_metal
        tiny = s.box(2., 1., np.nextafter(2., 3.), 3.)
        real = s.box(3., 1., 3.000001, 3.)
        foil = s.Polygon(s.box(0., 0., 4., 4.).exterior, [tiny.exterior, real.exterior])
        cleaned = _local_metal(foil, 0., 0.)
        self.assertEqual(len(s.get_parts(cleaned)[0].interiors), 1)
        self.assertFalse(cleaned.contains(s.Point(3.0000005, 2.)))
        # An invalid ring with a retraced line has the same material area.
        spur = s.Polygon([(0,0),(2,0),(2,2),(1,2),(1,3),(1,2),(0,2)])
        self.assertFalse(spur.is_valid)
        self.assertTrue(_local_metal(spur, 0., 0.).equals(s.box(0., 0., 2., 2.)))
        with self.assertRaises(ValueError):
            _local_metal(s.Polygon([(0,0),(1,1),(0,1),(1,0)]), 0., 0.)

    def test_same_coordinate_convention_as_mesh(self):
        from adaptive.hybrid_heat import _island_fill
        parts = np.array([s.box(0., 0., 1.+3.e-9, 1.), s.box(2., 0., 3., 1.)])
        # The edge is at x=1 in the FEM mesh. A sub-grid sliver on the
        # resin side must not be reported as its own copper island.
        centers = s.STRtree(s.points([.5, 1.+1.e-9, 2.5], [.5, .5, .5]))
        empty = np.array([], int)
        mask = _island_fill(parts, np.array([1., 1.e-12, 1.]), centers, (empty, empty), 0)
        self.assertEqual(mask.tolist(), [True, False, True])
        # The same fallback must still reject a real component break.
        centers = s.STRtree(s.points([.25, .75, 2.5], [.5, .5, .5]))
        with self.assertRaisesRegex(ValueError, '连通性'):
            _island_fill(parts, np.array([.5, .5, 1.]), centers, (empty, empty), 0)

    def test_run_clipping_matches_box_union(self):
        rng = np.random.default_rng(19)
        xy = rng.uniform([0., 0.], [14., 10.], size=(1500, 2))
        radius = rng.uniform(.02, .2, size=(len(xy), 1))
        low, high = xy-radius, xy+radius
        target = np.full((40, 56), 2, np.uint8)
        target[8:20, 12:34] = 0
        grid = np.array(list(_graded_lines((0., 0., 14., 10.), np.zeros(2),
                                          .25, _balanced_steps(target))))
        reference = s.difference(grid, s.union_all(s.box(*low.T, *high.T)))
        clipped = _clip_runs(grid, low, high)
        np.testing.assert_allclose(s.length(s.symmetric_difference(clipped, reference)), 0.)

    def test_nearly_coincident_layers(self):
        area = s.box(0., 0., 4., 4.)
        copper = [s.box(0., .3, 1.9+delta, 3.7) for delta in (0., 1.e-6)]
        h = build_heat(area, .5, copper, thickness_um=[35, 35], dielectric_mm=[1.53],
                       h=20., ambient_C=25., cut_C=None)
        old = h.K.max()
        total = h.C.sum(), h.g.sum()
        original = h.mesh
        self.assertGreater(h.reduce_slivers(.001, reducer=_control_mesh), 0)
        self.assertLess(h.K.max(), old/100)
        self.assertIs(original, h.integration_mesh)
        np.testing.assert_allclose([h.C.sum(), h.g.sum()], total, rtol=1.e-12)
        np.testing.assert_allclose(h.mean @ h.mesh.xy, h.op.mean @ original.xy, atol=1.e-12)
        np.testing.assert_allclose(h.fill @ h.op.areas, s.area(copper), atol=1.e-12)
        np.testing.assert_allclose(h.mean @ np.ones(len(h.mesh.xy)), 1., atol=1.e-12)

    def test_no_cut_and_real_side_film(self):
        d = board(vias=[[3., 4., .6]])
        system = model(d)
        heat = system.heat
        self.assertTrue(np.isnan(heat.cut_C).all())
        self.assertTrue(len(heat.mesh.tri) and len(heat.mesh.quad))
        self.assertEqual(system.case.via_indices, [0])
        self.assertEqual(len(system.case.domain.interiors), 1)
        from adaptive.hybrid_bores import chord_areas
        self.assertIsNotNone(heat.integration_mesh.curves)
        self.assertAlmostEqual(chord_areas(heat.integration_mesh, heat.op.areas).sum(),
                               system.case.domain.area, places=7)
        self.assertAlmostEqual(heat.op.areas.sum(), 24.*16.-np.pi*.3**2, places=10)
        through = system.project(np.ones_like(heat.C), 12, 10)
        np.testing.assert_allclose(through, 1.)
        # No side film on the plated rim.
        self.assertAlmostEqual(heat.side_g.sum(), 8.*.0016*2*(.024+.016), places=13)
        np.testing.assert_allclose(heat.K @ np.ones(heat.C.size), heat.g.ravel(), atol=1.e-12)
        T = heat.solve(system.base)
        self.assertGreater(T.max(), d['ambient'])
        self.assertEqual(heat.cut_W, 0.)
        self.assertAlmostEqual(heat.convection_W, .3, places=9)
        heat.solve(system.base, dt=.01)
        self.assertGreater(heat.storage_W, 0.)
        self.assertAlmostEqual(heat.storage_W+heat.convection_W, .3, places=9)
        json.dumps(system.stats, allow_nan=False)

    def test_constant_plate(self):
        d = board(cu=[35], side=0., sources=[['H', 1, 12., 8., 24., 16., .2]])
        system = model(d)
        heat = system.heat
        expected = d['ambient']+.2/heat.g.sum()
        np.testing.assert_allclose(heat.solve(system.base), expected, atol=1.e-8)

    def test_conservative_sources(self):
        d = board(sources=[['Q1', 1, 12., 8., 6., 4., .5], ['R', 2, 2., 3., 2., 1., 0.]],
                  sourcePads={'Q1': [dict(dx=-2., dy=0., w=1., h=2., weight=1.),
                                     dict(dx=2., dy=0., w=1., h=2., weight=3.)]})
        system = model(d)
        h = system.heat
        self.assertEqual(system.unit.shape, (h.C.size, 2))
        np.testing.assert_allclose(system.unit.sum(axis=0), 1., atol=1.e-13)
        np.testing.assert_allclose(system.unit @ [.5, 0.], (h.mean.T @ system.base.T).T.ravel(),
                                   atol=1.e-14)
        x = h.mesh.xy[:, 0]
        left = system.unit[:, 0].reshape(h.C.shape)[0, x < 12.].sum()
        self.assertAlmostEqual(left, .25)
        self.assertEqual([pad['share'] for pad in system.ports[0]['pad_shares']], [.25, .75])
        d['sourcePads']['Q1'][1]['dx'] = -2.
        with self.assertRaisesRegex(ValueError, '重叠'):
            model(d)

    def test_exact_probes_and_display(self):
        # A probe wholly within one coarse element must sample the actual
        # footprint, not the whole element or its closest display pixel.
        d = board(probes=[['a', 1, 2.31, 1.44, .01, .02], ['b', 2, 12., 8., 3.1, 2.9]])
        m = model(d)
        x, y = m.heat.mesh.xy.T
        fields = np.stack([2*x-y, x+3*y])
        expected = [2*2.31-1.44, 12.+3*8.]
        np.testing.assert_allclose(m.probes @ fields.ravel(), expected, atol=1.e-10)
        batch = np.stack([fields, 2*fields])
        np.testing.assert_allclose(m.sample(batch, d['probes']), [expected, np.multiply(expected, 2)])
        x, y = np.meshgrid(1.+np.arange(12)*2, 1.+np.arange(8)*2)
        grid = m.project(batch, 12, 8)
        self.assertEqual(grid.shape, (2, 2, 8, 12))
        np.testing.assert_allclose(grid[0], np.stack([2*x-y, x+3*y]), atol=1.e-10)
        np.testing.assert_allclose(m.project(batch+2, 12, 8), grid+2, atol=1.e-10)

    def test_electrodes_and_copper_only(self):
        d, cfg = fixture()
        d.update(copperOnly=True, sources=[['D', 1, 8., 5., 2., 4., .1]])
        m = model(d)
        heat = m.heat
        self.assertEqual(m.ports[0]['raw'], .5)
        self.assertEqual(m.base[~heat.fill].sum(), 0.)
        self.assertAlmostEqual(m.base.sum(), .1)
        xy = heat.op.mean @ heat.integration_mesh.xy
        for port in cfg['ports']:
            x = port['x_mm']
            mask = (np.abs(xy[:, 0]-x) < .05) & heat.fill[0]
            self.assertAlmostEqual(heat.op.areas[mask].sum(), .2)
        d['sources'][0][3] = 2.
        other = model(d)
        self.assertFalse(other.ports[0]['copperOnly'])
        self.assertTrue(other.stats['warnings'])

    def test_grades_and_feedback(self):
        d = board()
        meshes = [model(dict(d, hybrid_quality=preset)) for preset in ('fast', 'balanced', 'fine')]
        self.assertTrue(meshes[0].pitch > meshes[1].pitch > meshes[2].pitch)
        m = meshes[1]
        self.assertEqual(m.levels.min(), 0)
        self.assertGreater(m.levels.max(), 1)
        self.assertLess(len(m.heat.mesh.xy), m.levels.size/4)
        self.assertIsNone(m.feedback(T=np.ones_like(m.heat.C)))
        xy = m.heat.op.mean @ m.heat.integration_mesh.xy
        idx = np.argmin(np.linalg.norm(xy - [3., 4.], axis=1))
        q = np.zeros_like(m.base)
        q[0, idx] = 1.
        feedback = m.feedback(element_W=q)
        self.assertGreater(feedback['refined_cells'], 0)
        other = model(d, feedback=feedback)
        self.assertTrue((other.levels <= m.levels).all())
        self.assertGreater(len(other.heat.mesh.xy), len(m.heat.mesh.xy))
        self.assertAlmostEqual(other.base.sum(), m.base.sum())
        gradient = np.broadcast_to(5.*m.heat.mesh.xy[:, 0], m.heat.C.shape)
        self.assertAlmostEqual(m.feedback(T=gradient)['max_gradient_K_mm'], 5., places=6)

    def test_notch_and_unplated_hole(self):
        # Exercise the same SI index path as an imported nonrectangular board.
        from adaptive.auto_hybrid import _geometry
        d = board()
        p, _ = engine.board(d)
        art, _ = _geometry(d, p)
        notch = s.box(0., 13., 4., 16.)
        domain = art['_domain'].difference(notch)
        hole = s.box(1., 1., 2., 3.)
        metal = domain.difference(hole)
        art.update(_domain=domain, _drill_cut=hole, _drill_index=s.STRtree([hole]), _drill_owners=[''],
                   _indexes=[(s.STRtree([metal]), None) for _ in p.board.copper_thickness])
        with patch('adaptive.mixed_board._geometry', return_value=(art, False)):
            m = build(d, p)
        self.assertAlmostEqual(m.heat.op.areas.sum(), metal.area)
        self.assertAlmostEqual(m.heat.side_g.sum(), metal.length*.001*.0016*8., places=12)
        self.assertTrue(np.isnan(m.heat.cut_C).all())
        view = m.project(np.ones_like(m.heat.C), 24, 16)
        self.assertTrue(np.isnan(view[:, 1:3, 1]).all())
        self.assertTrue(np.isnan(view[:, 13:, :4]).all())
        self.assertTrue(np.isfinite(view[:, :, 4:]).all())

    def test_static_contact(self):
        d = board(pads=[[2, 18., 8., 3., 2., 200.]])
        m = model(d)
        self.assertAlmostEqual(m.heat.pad_g[-1].sum(), 6.e-6*200.)
        self.assertAlmostEqual(m.heat.pad_g[0].sum(), 0.)
        d.update(nonlinear={'enabled': True, 'copperK': {'enabled': True}})
        m = model(d)
        self.assertIs(m.heat.mesh, m.heat.integration_mesh)

    def test_invalid_ports(self):
        d = board()
        with self.assertRaisesRegex(ValueError, '重复'):
            model(dict(d, sources=d['sources']*2))
        with self.assertRaisesRegex(ValueError, '板框'):
            model(dict(d, probes=[['P', 2, 0., 5., 1., 1.]]))
        with self.assertRaisesRegex(ValueError, '功率'):
            model(dict(d, sources=[['H', 1, 10., 10., 1., 1., -1.]]))
        with self.assertRaisesRegex(ValueError, '板材'):
            model(dict(d, vias=[[12., 8., .6]], probes=[['P', 2, 12., 8., .02, .02]]))


if __name__ == '__main__':
    unittest.main()
