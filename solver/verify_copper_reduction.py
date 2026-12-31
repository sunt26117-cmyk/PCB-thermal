"""Compare constrained k(T) boards with identical, unconstrained integration cells."""
from functools import partial
from types import SimpleNamespace
import unittest

import numpy as np
import shapely as s

import engine
from adaptive import mixed_board, mixed_primary
from adaptive.hybrid_heat import build_heat
from verify_slot_electrical import fixture
from verify_submodel import _gerber_rect, _wrap_gerber


def project(level, mode):
    d = fixture()
    # Two superposed foil edges 0.1 µm apart, and a real same-layer
    # clearance of exactly that width on the remote part of the top face.
    d['files'][0]['text'] = _wrap_gerber([_gerber_rect(0., 0., 10., 6.7300),
                                        _gerber_rect(0., 7., 4.9210, 8.),
                                        _gerber_rect(4.9211, 7., 10., 8.)])
    d['files'][1]['text'] = _wrap_gerber([_gerber_rect(0., 0., 10., 6.7301)])
    d.update(runMode=mode, heat=.04, cool=.01, steps=4, fields=True,
             sources=[['Q', 1, 2., 3.5, .8, .8, .1]], copperOnly=True,
             probes=[['T1', 1, 2., 3.5, .8, .8], ['T2', 2, 7., 4., .2, .2]],
             hybrid_primary=True, hybrid_quality='fast', mixed_backend='direct',
             nonlinear=dict(enabled=True, relax=1., tolT=1.e-7, tolP=1.e-7,
                            copperK=dict(enabled=True, level=level), autoNaturalConv=True,
                            radiation=dict(enabled=True), convectionInputMode='conv_only'))
    el = d['electrical']
    el.update(thermal_mode='smart', alpha_per_K=.00393)
    if mode == 'pulse':
        el.update(auto_time_step=True, current_profile=[dict(time_s=0., scale=.5),
                                                      dict(time_s=.013, scale=1.)])
    return d


class CopperReduction(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        d = project(2, 'steady')
        problem, _ = engine.board(d)
        cls.full = mixed_board.build(dict(d, mixed_copper_reduction=False), problem)
        cls.small = mixed_board.build(d, problem)

    def test_remote_copper_arc_keeps_its_own_temperature(self):
        # A shallow copper bend can interpolate through a resin vertex
        # when its fan is retriangulated. A straight run still compacts.
        mesh = SimpleNamespace(xy=np.array([[.1, .1], [.12, .101], [.14, .1],
                                            [.1, .2], [.12, .2], [.14, .2]]))
        left, right = np.array([0, 1, 3, 4]), np.array([1, 2, 4, 5])
        for fast in (True, False):
            candidates = mixed_board._smooth_controls(
                mesh, left, right, .125, np.full((3, 3), 2), [], fast, protect_arcs=True)
            np.testing.assert_array_equal(candidates, [4])

    def test_close_samples_on_one_trace(self):
        # A shallow bend yields chords from the three near-duplicate
        # vertices to the next point on their own outline. Mistaking those
        # chords for gaps leaves a diagonal over 50,000 W/K in this mesh.
        domain = s.box(0., 0., 4., 4.)
        foil = s.Polygon([(0., 1.007), (1., 1.007), (1.0000001, 1.007),
                          (1.0000002, 1.007), (1.005, 1.0071), (4., 1.0071),
                          (4., 4.), (0., 4.)])
        h = build_heat(domain, .5, [foil, domain], thickness_um=[35, 35],
                       dielectric_mm=[1.53], h=10., ambient_C=25., cut_C=None,
                       origin=(.01, .02))
        old = h.K.max()
        reducer = partial(mixed_board._control_mesh, guard_gaps=True)
        self.assertGreater(h.reduce_slivers(.001, reducer=reducer), 0)
        self.assertLess(h.K.max(), old/1000.)
        near = np.linalg.norm(h.mesh.xy-[1., 1.007], axis=1) < 1.e-6
        self.assertTrue(near.any(), 'a near-coincident cluster must retain a control vertex')
        self.assertIsNone(h.prolong)  # No full-stack barrel or slot map needed.
        np.testing.assert_allclose(h.prolong_xy @ h.mesh.xy, h.integration_mesh.xy, atol=1.e-12)
        np.testing.assert_allclose(h.fill @ h.op.areas, [foil.area, domain.area], atol=1.e-12)

    def test_physical_cells_and_transfers(self):
        h, full = self.small.heat, self.full.heat
        p = h.prolong_xy
        self.assertIsNone(full.prolong_xy)
        self.assertLess(h.C.size, full.C.size)
        for attr in ('xy', 'tri', 'quad'):
            np.testing.assert_array_equal(getattr(h.integration_mesh, attr), getattr(full.mesh, attr))
        np.testing.assert_array_equal(h.fill, full.fill)
        np.testing.assert_array_equal(self.small.base, self.full.base)
        np.testing.assert_allclose(p @ h.mesh.xy, full.mesh.xy, atol=1.e-12, rtol=0.)
        np.testing.assert_allclose(p.sum(axis=1).A1, 1., atol=1.e-13, rtol=0.)
        self.assertTrue(np.all(p.data >= 0.))
        self.assertTrue(np.all(h.C > 0.))
        np.testing.assert_allclose(h.C.T, p.T @ full.C.T, rtol=1.e-13)
        np.testing.assert_allclose(h.C.sum(axis=1), full.C.sum(axis=1), rtol=1.e-13)
        np.testing.assert_allclose(h.g.T, p.T @ full.g.T, atol=1.e-15)
        np.testing.assert_allclose(h.K @ np.ones(h.C.size), h.g.ravel(), atol=1.e-12)
        np.testing.assert_allclose(self.small.unit, h.prolong.T @ self.full.unit, atol=1.e-14)
        self.assertAlmostEqual(self.small.unit.sum(), 1., places=13)

        # A nonaffine field distinguishes averaging on the control fans
        # from integration on the physical triangles followed by projection.
        rng = np.random.default_rng(25)
        t = rng.uniform(25., 90., h.C.shape)
        restored = (p @ t.T).T
        for size in ((53, 41), (53, 41), (86, 73)):
            np.testing.assert_allclose(self.small.project(t, *size), self.full.project(restored, *size),
                                       rtol=0., atol=1.e-11, equal_nan=True)
        np.testing.assert_allclose(h.mean @ t.T, full.mean @ restored.T, atol=1.e-12, rtol=0.)
        extra = [['edge', 2, 5., 6.73, .7, .5]]
        np.testing.assert_allclose(self.small.sample(t, extra), self.full.sample(restored, extra),
                                   atol=1.e-12, rtol=0.)
        q = rng.random(h.fill.shape)
        q /= q.sum()
        nodal = h.mean.T @ q.T
        self.assertAlmostEqual(nodal.sum(), q.sum(), places=13)
        self.assertAlmostEqual(np.sum(nodal*t.T), np.sum(q.T*(full.mean @ restored.T)), places=12)

        # The slot liner and the two sides of a real gap retain independent
        # unknowns even though the superposed foil edges are constrained.
        kept = np.diff(p.indptr) == 1
        slot, = h.slot_edges
        self.assertTrue(kept[slot.a].all() and kept[slot.b].all())
        x, y = full.mesh.xy.T
        gap = (x > 4.92) & (x < 4.93) & (y >= 7.)
        self.assertGreaterEqual(gap.sum(), 4)
        self.assertTrue(kept[gap].all())
        overlay = (y > 6.729) & (y < 6.731)
        self.assertTrue((~kept & overlay).any())
        np.testing.assert_array_equal(np.unique(x[overlay & kept]), np.unique(x[overlay]))

    def compare(self, level, mode):
        d = project(level, mode)
        reference = mixed_primary.run(dict(d, mixed_copper_reduction=False))
        result = mixed_primary.run(d)
        self.assertEqual(reference['mixed_mesh']['geometry']['constrained_xy'], 0)
        self.assertGreater(result['mixed_mesh']['geometry']['constrained_xy'], 0)
        for row in (reference, result):
            self.assertTrue(row['mixed_mesh']['active'])
            self.assertTrue(row['nonlinear_log']['converged'])
            self.assertLess(row['balance'], 1.e-7)
            self.assertLess(row['transient_balance_W'], 1.e-7)
            report = row['electrical']
            self.assertTrue(report['resolved'])
            self.assertLess(report['mapping_max_error_W'], 1.e-10)
            self.assertLess(report['power_error_W'], 1.e-8)
            self.assertLess(report['kcl_error_A'], 1.e-7)
            slot, = report['plated_slots']
            np.testing.assert_allclose(slot['axial_A'], [4.], atol=1.e-8, rtol=0.)
        self.assertEqual(result['verdict'], reference['verdict'])
        self.assertAlmostEqual(result['peak_ref_C'], reference['peak_ref_C'], delta=.002)
        np.testing.assert_allclose(result['steady'], reference['steady'], atol=.002, rtol=0.)
        np.testing.assert_allclose(result['z'], reference['z'], atol=.002, rtol=0.)
        for key in ('copper_W', 'max_drop_mV'):
            np.testing.assert_allclose(result['electrical'][key], reference['electrical'][key],
                                       rtol=1.e-5)
        def field(row):
            window, = row['auto_hybrid']['windows']
            return np.asarray(window['thermal']['temperature_C']).T
        np.testing.assert_allclose(self.small.heat.prolong_xy @ field(result), field(reference),
                                   rtol=0., atol=.015)
        return result, reference

    def test_layer_law_steady(self):
        self.compare(1, 'steady')

    def test_local_law_automatic_pulse(self):
        result, reference = self.compare(2, 'pulse')
        for row in (result, reference):
            auto = row['nonlinear_log']['transient']['auto_time_step']
            self.assertGreater(auto['steps'], 0)
            self.assertLessEqual(auto['max_indicator_K'], auto['target_K'])
        current, full = (np.asarray(r['electrical']['history']) for r in (result, reference))
        np.testing.assert_allclose(current[:, 0], full[:, 0], atol=1.e-11, rtol=0.)
        np.testing.assert_allclose(current[:, 1:], full[:, 1:], atol=1.e-8, rtol=0.)
        for t in (.013, .04, .05):
            self.assertLess(np.min(np.abs(current[:, 0]-t)), 1.e-11)


if __name__ == '__main__':
    unittest.main(verbosity=2)
