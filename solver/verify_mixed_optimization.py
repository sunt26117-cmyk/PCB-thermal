"""Regression checks for the primary mixed solver's load and mesh optimizations."""
import unittest
from functools import partial
from unittest.mock import patch

import numpy as np
import shapely as s

from adaptive.hybrid_fem import sampling
from adaptive.hybrid_heat import axial_heat, build_heat
from adaptive.hybrid_mesh import _GRID, _grid_hits
from adaptive.mixed_board import _control_mesh
from adaptive.mixed_backend import Backend
from pcbthermal import viawell
from pcbthermal.model import Via
from verify_mixed_board import board, model


class Optimization(unittest.TestCase):
    def test_passive_and_current_carrying_barrels(self):
        system = model(board(hybrid_quality='balanced', vias=[[3., 4., .6], [20., 12., .6]]))
        heat = system.heat
        cold = np.zeros_like(heat.C)
        self.assertIsNone(system.feedback(cold))
        # A uniform layer-to-layer drop has no in-plane gradient. Only
        # the measured barrel heat can cause a finer halo in this case.
        hot = cold.copy()
        hot[0] += 5.
        b = heat.board
        depth = viawell.barrel_length(b, b.gap_thicknesses())[0]
        g = b.materials.k_copper * Via(.003, .004, .0006).copper_area(b.via_plating)/depth
        np.testing.assert_allclose(axial_heat(heat, hot, 2), 5*g, rtol=1.e-10)
        update = system.feedback(hot)
        self.assertEqual(update['loaded_vias'], 2)
        self.assertAlmostEqual(update['max_axial_W'], 5*g)
        for key, value in [('peak_A', 2.), ('copper_W', .0012)]:
            update = system.feedback(cold, vias=[dict(via_index=1, **{key:value})])
            self.assertEqual(update['loaded_vias'], 1)
            self.assertEqual(update['max_axial_W'], 0.)
            x, y = np.floor([20./system.pitch, 12./system.pitch]).astype(int)
            self.assertEqual(update['levels'][y, x], 0)
        np.testing.assert_allclose(heat.K @ np.ones(heat.C.size), heat.g.ravel(), atol=1.e-12)

    def test_display_matches_fem_at_drilled_pixel_centres(self):
        for curved in (False, True):
            self.check_display_drill(curved)

    def check_display_drill(self, curved):
        sys = model(board(vias=[[3., 4., .6]], mixed_curved_vias=curved))
        mesh = sys.heat.mesh
        self.assertEqual(mesh.curves is not None, curved)
        t = np.random.default_rng(31).normal(size=sys.heat.C.shape)
        for nx, ny in [(120, 80), (79, 37)]:
            x, y = np.meshgrid((np.arange(nx)+.5)*24/nx, (np.arange(ny)+.5)*16/ny)
            xy = np.c_[x.ravel(), y.ravel()]
            outside = ~s.intersects_xy(sys.case.domain, *xy.T)
            self.assertTrue(outside.any())
            if curved:
                a, b = (xy-[3., 4.]).T
                inside = np.hypot(a, b) < .3
                angle = np.arctan2(b[inside], a[inside])
                xy[inside] = [3., 4.] + .3*np.c_[np.cos(angle), np.sin(angle)]
            else:
                line = s.shortest_line(s.points(xy[outside]), sys.case.domain)
                xy[outside] = s.get_coordinates(s.get_point(line, -1))
            expected = (sampling(mesh, xy) @ t.T).T
            np.testing.assert_allclose(sys.project(t, nx, ny).reshape(2, -1), expected, atol=1.e-10)

    def test_grid_intersections(self):
        y = np.arange(2100)*.1
        lines = s.multilinestrings(s.linestrings(np.stack((np.c_[0*y, y], np.c_[0*y+5, y+.08]), axis=1)))
        runs = np.array([s.MultiLineString([[(1., .01), (1., 200.)], [(4., .01), (4., 200.)]])])
        expected = s.get_coordinates(s.intersection(runs, lines, grid_size=_GRID))
        np.testing.assert_array_equal(np.unique(_grid_hits(runs, lines), axis=0),
                                      np.unique(expected, axis=0))

    def test_remote_trace_reduction_preserves_integrals(self):
        domain = s.box(0., 0., 6., 6.)
        pad = s.Point(3., 3.).buffer(1., quad_segs=64)
        levels = np.full((30, 30), 2, np.uint8)
        heat = build_heat(domain, .2, [pad, domain], thickness_um=[35, 35],
                          dielectric_mm=[1.53], h=12., ambient_C=25., levels=levels)
        old = heat.C.sum(), heat.g.sum()
        original = heat.mesh
        protected, p = _control_mesh(original, heat.fill, .001, remote=(.2, levels, [pad]))
        self.assertIsNone(p)
        reduced = heat.reduce_slivers(.001, reducer=partial(_control_mesh, remote=(.2, levels, [])))
        self.assertGreater(reduced, 0)
        np.testing.assert_allclose([heat.C.sum(), heat.g.sum()], old, rtol=1.e-12)
        np.testing.assert_allclose(heat.mean @ heat.mesh.xy, heat.op.mean @ original.xy, atol=1.e-9)
        np.testing.assert_allclose(heat.K @ np.ones(heat.C.size), heat.g.ravel(), atol=1.e-12)
        self.assertEqual((heat.K-heat.K.T).nnz, 0)
        self.assertTrue(np.all(heat.C > 0.))

        # Plan the same constrained space before stiffness assembly. Integration
        # and independent solve DOFs must not be billed as the same arrays.
        backend = Backend()
        plan = partial(_control_mesh, threshold=.001, remote=(.2, levels, []))
        args = dict(domain=domain, pitch=.2, copper=[pad, domain], thickness_um=[35, 35],
                    dielectric_mm=[1.53], h=12., ambient_C=25., levels=levels,
                    plan_controls=plan, backend=backend)
        with patch.object(backend, 'check_layer_nodes', side_effect=MemoryError('control budget')) as guard, \
                patch('adaptive.hybrid_fem.Operators.stiffness', side_effect=AssertionError('too late')):
            with self.assertRaisesRegex(MemoryError, 'control budget'):
                build_heat(**args)
        guard.assert_called_once_with(heat.C.size)
        with patch.object(backend, 'check_assembly', wraps=backend.check_assembly) as assembly:
            planned = build_heat(**args)
        self.assertEqual(assembly.call_args.args[0], 2*len(original.xy))
        self.assertEqual((planned.K != heat.K).nnz, 0)
        np.testing.assert_array_equal(planned.C, heat.C)


if __name__ == '__main__':
    unittest.main()
