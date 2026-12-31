"""Cut-by-cut barrel flux, antipad bypass, and conservative optional halo selection."""
import json
import unittest
from types import SimpleNamespace

import numpy as np
import shapely as s

from adaptive.flow_audit import measure, relaxed_vias
from adaptive.hybrid_heat import build_heat
from verify_hybrid_heat import BOX, STACK


class FlowAuditTests(unittest.TestCase):
    def test_selection(self):
        xs = [5., 12., 18., 19., 25., 32., 40., 47., 54., 61.]
        bores = [s.Point(x, 8.).buffer(.2) for x in xs]
        domain = s.box(0., 0., 68., 16.) - s.union_all(bores)
        # Through-plane clearance at x=32 and an incomplete contact at x=40.
        foil = domain - s.Point(32., 8.).buffer(.4) - s.box(40., 8., 40.6, 8.25)
        foil -= s.box(60.96, 8.19, 61.02, 8.28)
        case = SimpleNamespace(vias=[(x, 8., .4) for x in xs],
                               via_indices=[7, 9, 11, 12, 20, 25, 28, 30, 33, 38],
                               driven_vias={9}, copper=[domain, foil, domain], domain=domain)
        cfg = dict(enabled=True, additional_networks=[dict(ports=[dict(via_index=30)])])
        protected = [s.box(53., 7., 55., 9.), s.Point(25., 10.)]
        for preset in ('fast', 'fine'):
            self.assertEqual(relaxed_vias(case, .1, preset, cfg, protected), set())
        self.assertEqual(relaxed_vias(case, .1, 'balanced', cfg, protected), {7})

    def test_empty_and_missing_monitor(self):
        case = SimpleNamespace(via_indices=[])
        heat = SimpleNamespace(C=np.ones((1, 2)), pad_g=np.array([[.1, .2], [.3, .4]]),
                               barrel_strips=[], prolong=None)
        system = SimpleNamespace(case=case, heat=heat)
        report = measure(system, np.array([[-2., -4.]]))
        self.assertEqual(report['vias'], [])
        self.assertEqual(report['sections'], [])
        self.assertAlmostEqual(report['pad_W'], -3.2)
        case.via_indices = [0]
        with self.assertRaisesRegex(ValueError, 'strip operators'):
            measure(system, heat.C)

    def test_barrel_and_pad(self):
        hole = s.Point(5., 4.).buffer(.3, quad_segs=24)
        board = BOX - hole
        pad = s.Point(5., 4.).buffer(1., quad_segs=12)
        copper = [board, pad-hole, board-pad, board]
        h = build_heat(board, .75, copper, h=10., ambient_C=25., cut_C=None,
                       vias=[(5., 4., .6)], contacts=[(0, pad, 120., True)],
                       monitor_vias=True, **STACK)
        system = SimpleNamespace(heat=h, case=SimpleNamespace(via_indices=[7]))
        # Independent conductance of two joined segments, with L3 insulated.
        area = np.pi*(.3**2 - .275**2)*1.e-6
        g1, g2 = 385*area / (np.array([.22305, 1.23695])*1.e-3)
        for compressed in (False, True):
            if compressed:
                self.assertGreater(h.reduce_slivers(.4), 0)
                self.assertIsNotNone(h.prolong)
            t = np.broadcast_to(np.array([3., 2., -12., 4.])[:, None], h.C.shape)
            report = measure(system, t)
            json.dumps(report, allow_nan=False)
            expected = [g1, -2*g2, -2*g2]
            via, = report['vias']
            self.assertEqual(via['via_index'], 7)
            np.testing.assert_allclose(via['net_W'], expected, rtol=1.e-12)
            np.testing.assert_allclose(via['absolute_W'], np.abs(expected), rtol=1.e-12)
            self.assertAlmostEqual(report['top_vias'][0]['max_absolute_W'], max(np.abs(expected)))
            self.assertAlmostEqual(report['pad_W'], 120.*3*(pad-hole).area*1.e-6)
            # The trace runs equal positive and negative strip currents around
            # the rim; taking abs after summing would erase physical exchange.
            t = np.zeros_like(h.C)
            t[0] = h.mesh.xy[:,0]-5.
            first = measure(system, t)['sections'][0]
            self.assertAlmostEqual(first['net_W'], 0.)
            self.assertGreater(first['absolute_W'], .1*g1)


if __name__ == '__main__':
    unittest.main()
