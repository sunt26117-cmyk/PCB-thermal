"""Independent checks of circular-hole geometry and curved finite elements."""
import math
import unittest

import numpy as np
import shapely as s

from adaptive.hybrid_mesh import Mesh
from adaptive.hybrid_fem import operators, sampling


def ring(n=8, r=.16, phase=.14, outer=.38):
    """Inscribed chords with one opposite vertex per arc, independent of GEOS."""
    t = phase+np.arange(n)*2*math.pi/n
    def points(angle, radius):
        return radius*np.c_[np.cos(angle), np.sin(angle)]
    xy = np.vstack((points(t, r), points(t+math.pi/n, outer)))
    i = np.arange(n)
    tri = np.vstack((np.c_[(i+1)%n, i, i+n], np.c_[i+n, i, (i-1)%n+n]))
    return Mesh(xy, tri, np.empty((0, 4), int))


class CurvedBores(unittest.TestCase):
    def test_material_area_and_rigid_mode(self):
        from adaptive.hybrid_bores import attach_bores
        for n in (8, 12, 16):
            m = attach_bores(ring(n), {(0., 0.):(.16, n)})
            op = operators(m)
            area = n*.38**2*math.sin(2*math.pi/n)/2 - math.pi*.16**2
            self.assertAlmostEqual(op.areas.sum(), area, delta=1.e-11*area)
            self.assertAlmostEqual(m.curves.length.sum(), math.pi*.32, places=12)
            A = op.stiffness(1.).toarray()
            np.testing.assert_allclose(A, A.T, atol=1.e-13, rtol=0)
            np.testing.assert_allclose(A.sum(axis=0), 0., atol=2.e-13)
            self.assertGreater(np.linalg.eigvalsh(A)[1], 0.)
            self.assertGreater(op.mean.data.min(), 0.)
            np.testing.assert_allclose(op.mean.sum(axis=1), 1., atol=2.e-14, rtol=0)

    def test_radial_stiffness_and_nearly_tangent_counterexample(self):
        from adaptive.hybrid_bores import attach_bores
        # For N_P = 1-u, integration in polar angle reduces to
        # 1/2 integral dθ/(q cos θ - 1), q = distance(P,C)/radius.
        for n, clearance in ((8, .34), (12, .021), (16, .23)):
            q = (1.+clearance)/math.cos(math.pi/n)
            m = attach_bores(ring(n, r=1., outer=q), {(0., 0.):(1., n)})
            k = operators(m).blocks[0][1]
            expected = 2*math.atanh(math.tan(math.pi/(2*n))*math.sqrt((q+1)/(q-1)))/math.sqrt(q*q-1.)
            np.testing.assert_allclose(k[:n, 2, 2], expected, rtol=1.e-10, atol=0.)
        for delta in (1.1e-5, 0., -.001):
            q = (1.+delta)/math.cos(math.pi/8)
            with self.assertRaisesRegex(ValueError, '切线'):
                attach_bores(ring(r=1., outer=q), {(0., 0.):(1., 8)})

    def test_trace_inverse_energy_and_void(self):
        from adaptive.hybrid_bores import attach_bores, curved_forward, curved_samples
        m = attach_bores(ring(phase=3.1), {(0., 0.):(.16, 8)})
        c = m.curves
        ids = np.repeat(c.cell, 7)
        basis = np.random.default_rng(220).dirichlet([1., 1., 1.], len(ids))
        x, grad, det = curved_forward(m, ids, basis)
        self.assertGreater(det.min(), 0.)
        a, _, inside = curved_samples(m, ids, x)
        self.assertTrue(inside.all())
        np.testing.assert_allclose(a, basis, rtol=0., atol=2.e-13)
        np.testing.assert_allclose(grad.sum(axis=1), 0., rtol=0., atol=1.e-13)
        # Independent finite differences of the inverse recover actual gradients.
        for j, step in enumerate(1.e-7*np.eye(2)):
            up = curved_samples(m, ids, x+step)[0]
            down = curved_samples(m, ids, x-step)[0]
            np.testing.assert_allclose((up-down)/2.e-7, grad[:, :, j], atol=2.e-8, rtol=1.e-7)
        a, b = m.xy[m.tri[0, :2]]
        wall = .16*(a+b)/np.linalg.norm(a+b)
        self.assertGreater(np.linalg.norm(wall-(a+b)*.5), .01)
        row = sampling(m, [wall]).toarray()[0]
        np.testing.assert_allclose(row[m.tri[0]], [.5, .5, 0.], atol=1.e-12)
        with self.assertRaises(ValueError):
            sampling(m, [wall*.99])

    def test_clipped_probe_and_true_tangent_angles(self):
        from adaptive.hybrid_bores import attach_bores, clipped_integral
        from adaptive.hybrid_quality import triangle_quality
        from adaptive.mixed_board import _probe_matrix
        from types import SimpleNamespace
        m = attach_bores(ring(phase=-math.pi/8), {(0., 0.):(.16, 8)})
        # Intersect a narrow strip centered on the middle of a circular arc.
        a = .016
        x0, x1 = .154, .2
        moments = clipped_integral(m, 0, np.array([x0, -a]), np.array([x1, a]))
        expected = 2*a*x1-(a*math.sqrt(.16**2-a*a)+.16**2*math.asin(a/.16))
        self.assertAlmostEqual(moments.sum(), expected, delta=1.e-10*expected)
        self.assertAlmostEqual(moments[0], moments[1], places=14)
        heat = SimpleNamespace(mesh=m, C=np.ones((1,len(m.xy))), board=SimpleNamespace(layers=1))
        p = _probe_matrix(heat, [['edge', 1, .177, 0., .046, 2*a]])
        np.testing.assert_allclose(p.toarray()[0, m.tri[0]], moments/expected, atol=2.e-11, rtol=0.)
        with self.assertRaisesRegex(ValueError, '测温区'):
            _probe_matrix(heat, [['void', 1, .154, 0., .001, .001]])
        stats = triangle_quality(m, .2)
        self.assertAlmostEqual(stats['min_area_mm2'], operators(m).areas.min(), places=14)

    def test_collar_rejects_tiny_island_or_touching_contact(self):
        from adaptive.bore_plan import plan_bores
        from adaptive.hybrid_quality import compact_rims
        from verify_inward_arcs import artwork
        for rd, expected in ((.128, False), (.24, True)):
            drill = s.Point(1., 1.).buffer(.1, quad_segs=24)
            copper = s.Point(1., 1.).buffer(rd, quad_segs=24)-drill
            case = artwork(copper, copper)
            case.domain = s.box(0, 0, 2, 2)-drill
            case.vias = [(1., 1., .2)]
            case.via_indices, case.driven_vias = [0], {0}
            reservation = {}
            new, walls, g = compact_rims(case, .1, adaptive=True, reservations=reservation)
            self.assertTrue(walls)
            new.via_indices, new.driven_vias = [0], {0}
            _, _, curved = plan_bores(new, walls, [], 'fast', {}, .1, g, reservation)
            self.assertEqual(bool(curved), expected)
            self.assertLessEqual(g['rim_changed_mm2'][0], .001*copper.area)
            if not expected:
                self.assertEqual(g['curved_excluded']['island_or_displacement_budget'], 1)
                self.assertGreater(math.pi*.1**2-drill.area, .001*copper.area)
        protected = [s.box(1.09, .99, 1.16, 1.01)]
        self.assertFalse(plan_bores(new, walls, protected, 'fast', {}, .1, g, reservation)[2])

    def test_balanced_current_feedback_replaces_only_loaded_rim(self):
        import engine
        from adaptive.mixed_board import build
        from verify_mixed_board import board
        d = board(vias=[[3., 4., .32], [20., 12., .32]], hybrid_quality='balanced')
        problem = engine.board(d)[0]
        first = build(d, problem)
        self.assertEqual(first.stats['geometry']['curved_segments'], {'8':2})
        before = first.heat.C.sum()
        update = first.feedback(np.zeros_like(first.heat.C), vias=[dict(via_index=1, peak_A=2.1)])
        second = build(d, problem, previous=first, feedback=update)
        self.assertEqual(second.stats['geometry']['curved_segments'], {'8':1, '16':1})
        self.assertEqual(second.case.curved_rims[(20.,12.)][1], 16)
        self.assertAlmostEqual(second.heat.C.sum(), before, delta=1.e-10*before)

    def test_cold_and_pulse_use_same_real_circles(self):
        from verify_mixed_primary import _project
        import engine
        d, cfg = _project()
        d.update(cu=[35]*4, runMode='pulse', heat=.02, cool=.01, steps=4, hybrid_quality='fast')
        cfg.update(rects=[dict(cfg['rects'][0], layer=k, h_mm=4) for k in (1,4)],
                   ports=[dict(p,layer=k,h_mm=4) for k,p in zip((1,4),cfg['ports'])],
                   via_arrays=[dict(nx=3,ny=3,x_mm=10.,y_mm=5.,w_mm=3.,h_mm=3.,diameter_mm=.32)])
        for action in ('dc', 'coupled'):
            cfg.update(action=action)
            out = engine.run(d)
            self.assertTrue(out['mixed_mesh']['active'])
            self.assertEqual(out['mixed_mesh']['geometry']['curved_segments'], {'8':9})
            self.assertLess(out['electrical']['power_error_W'], 1.e-9)
            self.assertLess(out['electrical']['kcl_error_A'], 1.e-8)
            if action == 'coupled':
                self.assertLess(abs(out['transient_balance_W']), 1.e-8)
                thermal = out['auto_hybrid']['windows'][0]['thermal']
                self.assertEqual(len(thermal['curved_edges']), 72)
                self.assertAlmostEqual(out['mixed_mesh']['geometry']['via_capacity_J_K'],
                                       9*math.pi*25e-6*295e-6*.0016*8960*385, places=13)


if __name__ == '__main__':
    unittest.main()
