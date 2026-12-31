"""Offline comparisons on fixed integration meshes near a heated foil edge."""
from functools import partial
from types import SimpleNamespace
import unittest

import numpy as np
import shapely as s

from adaptive.hybrid_heat import build_heat
from adaptive.mixed_board import _control_mesh, _injections, _loads


def strips():
    # The two copper boundaries are 10 nm apart on different layers.
    domain = s.box(0., 0., 2., 2.)
    copper = [s.box(0., 0., 2., edge) for edge in (.975, .97501)]
    return build_heat(domain, .1, copper, thickness_um=[35, 35],
                      dielectric_mm=[1.53], h=10., ambient_C=25.)


class ThermalControls(unittest.TestCase):
    def test_heated_trace_against_full_dofs(self):
        region = s.box(.2, .4, 1.8, 1.6)
        rows = [('Q', 1, 1., 1., 1.6, 1.2, .5)]
        x, y = np.meshgrid(np.arange(.35, 1.65, .04), np.arange(.875, 1.15, .01))
        points = np.c_[x.ravel(), y.ravel()]
        samples = []
        for sources in (None, [], [(0, region, .5)]):
            h = strips()
            original = h.mesh
            capacity = h.C.sum()
            if sources is not None:
                reducer = partial(_control_mesh, sources=sources)
                self.assertGreater(h.reduce_slivers(.001, reducer=reducer), 0)
            ports = [dict(copperOnly=False)]
            q, unit = _injections(h, rows, [[(region, 1.)]], ports)
            self.assertIs(h.integration_mesh, original)
            self.assertAlmostEqual(unit.sum(), 1., places=12)
            self.assertAlmostEqual(q.sum(), .5, places=12)
            self.assertAlmostEqual(h.C.sum(), capacity, places=13)
            self.assertTrue(np.all(h.C > 0.))
            self.assertEqual((h.K-h.K.T).nnz, 0)
            np.linalg.cholesky(h.K.toarray())
            np.testing.assert_allclose(h.mean @ h.mesh.xy, h.op.mean @ original.xy, atol=1.e-12)
            if sources is None:
                initial = q
            else:
                np.testing.assert_array_equal(q, initial)
            samples.append(h.sample(h.solve(q), points))
            self.assertLess(h.balance_W, 1.e-9)
        full, old, guarded = samples
        error = np.max(np.abs(guarded-full))
        self.assertLess(error, .3)
        self.assertLess(error, .2*np.max(np.abs(old-full)))

    def test_keep_only_one_side_on_loaded_layer(self):
        h = strips()
        region = s.box(.2, .4, 1.8, 1.6)
        for k in (0, 1):
            stats = {}
            reduced, p = _control_mesh(h.mesh, h.fill, .001, sources=[(k, region, .5)],
                                       diagnostics=stats)
            self.assertGreater(stats['heated_trace_pairs'], 0)
            np.testing.assert_allclose(p @ reduced.xy, h.mesh.xy, atol=1.e-12)
            np.testing.assert_allclose(p.sum(axis=1).A1, 1., atol=1.e-12)
            self.assertTrue(np.all(p.data >= 0.))
            x, y = h.mesh.xy.T
            retained = np.diff(p.indptr) == 1
            for layer, edge in enumerate((.975, .97501)):
                hit = (abs(x-1.) < .6) & (abs(y-edge) < 1.e-8)
                self.assertTrue(hit.any())
                self.assertTrue(np.all(retained[hit] == (layer == k)))

        # Neither mere edge contact nor an idle source changes the reducer.
        base, _ = _control_mesh(h.mesh, h.fill, .001)
        for bounds, watts in ((region, 0.), (s.box(.2, .4, 1.8, .975), .5)):
            result, _ = _control_mesh(h.mesh, h.fill, .001, sources=[(0, bounds, watts)])
            np.testing.assert_array_equal(result.xy, base.xy)
            np.testing.assert_array_equal(result.tri, base.tri)

    def test_nominal_source_shares_exclude_holes(self):
        hole = s.box(.2, .3, .3, .4)
        domain = s.box(0., 0., 2., 2.)-hole
        copper = [s.box(0., 0., 1., 2.)-hole, domain]
        case = SimpleNamespace(copper=copper, domain=domain, vias=[], sources=[])
        rows = [('Q', 1, 1., 1., 2., 2., 2.), ('P', 2, 1., 1., 2., 2., .5),
                ('idle', 1, 1., 1., 2., 2., 0.)]
        pads = [dict(dx=x, dy=0., w=.2, h=.2, weight=w) for x, w in [(-.5, 3.), (.5, 1.)]]
        ports, parts = _loads(dict(sources=rows, sourcePads={'P': pads}), case)
        heat = build_heat(domain, .1, copper, thickness_um=[35, 35],
                          dielectric_mm=[1.53], h=10., ambient_C=25.)
        q, unit = _injections(heat, rows, parts, ports)
        np.testing.assert_allclose(unit.sum(axis=0), 1., atol=1.e-12)
        self.assertAlmostEqual(q.sum(), 2.5)
        for k, (cu, resin) in enumerate([(1.99, 2.), (.08, 0.), (1.99, 2.)]):
            port = ports[k]
            self.assertAlmostEqual(port['heated_copper_mm2'], cu)
            self.assertAlmostEqual(port['heated_resin_mm2'], resin)
            self.assertAlmostEqual(port['source_copper_W'], rows[k][-1]*cu/(cu+resin))
            self.assertAlmostEqual(port['source_resin_W'], rows[k][-1]*resin/(cu+resin))
        x = (heat.op.mean @ heat.integration_mesh.xy)[:, 0]
        self.assertAlmostEqual(q[1, x < 1.].sum(), .375)
        self.assertAlmostEqual(q[1, x > 1.].sum(), .125)


if __name__ == '__main__':
    unittest.main()
