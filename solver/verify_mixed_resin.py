"""Offline checks for local whole-board refinement at a heated copper edge."""
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import shapely as s

from adaptive.hybrid_grading import resin_detail
from adaptive.hybrid_heat import build_heat
from adaptive.hybrid_mesh import build_mesh, element_geometry
from adaptive.mixed_board import _loads, _injections
from verify_hybrid_mesh import _verify


def strip():
    domain = s.box(0., 0., 2.56, 2.56)
    return SimpleNamespace(bounds=domain.bounds, domain=domain, cu=[35, 35], vias=[],
                           copper=[s.box(0., 0., 1.28, 2.56), domain], sources=[])


class Resin(unittest.TestCase):
    def test_strip_without_cell_centres(self):
        # A .07 mm heated strip misses every .16 mm cell centre.
        case = strip()
        rows = [['Q', 1, 1.075, 1.28, .55, .96, 1.]]
        ports, parts = _loads(dict(sources=rows), case)
        levels = np.zeros((16, 16), np.uint8)
        protected, detail, stats = resin_detail(case, .16, levels)
        self.assertEqual(stats['resin_hits'], 6)
        self.assertEqual(stats['resin_min_mm'], .04)
        self.assertFalse(stats['resin_limited'])
        self.assertEqual(np.count_nonzero(detail == 2), 3*8)
        self.assertEqual(np.count_nonzero(detail), 5*10)
        np.testing.assert_array_equal(levels, protected)

        def solve(pitch, target=None, extra=None):
            h = build_heat(case.domain, pitch, case.copper, thickness_um=case.cu,
                           dielectric_mm=[1.53], h=20., ambient_C=25.,
                           levels=target, detail=extra)
            q, unit = _injections(h, rows, parts, ports)
            self.assertAlmostEqual(q[~h.fill].sum(), .07/.55, places=11)
            self.assertAlmostEqual(unit.sum(), 1., places=12)
            peak = h.solve(q).max()
            self.assertLess(h.balance_W, 1.e-9)
            return peak, len(h.mesh.xy)

        original, n = solve(.16, levels)
        local, m = solve(.16, protected, detail)
        fine, k = solve(.04)
        self.assertLess(abs(local-fine), .1)
        self.assertLess(abs(local-fine), .2*abs(original-fine))
        self.assertLess(n, m)
        self.assertLessEqual(m, n+stats['resin_extra_nodes'])
        self.assertLess(m, k/4)

    def test_only_mixed_device_power(self):
        for options in [dict(copperOnly=True), dict(layer=2), dict(watts=.01),
                        dict(watts=0.), dict(x=1.9),
                        dict(sourcePads={'Q': [dict(dx=0., dy=0., w=.55, h=.96)]})]:
            case = strip()
            rows = [['Q', options.pop('layer', 1), options.pop('x', 1.075),
                     1.28, .55, .96, options.pop('watts', 1.)]]
            _loads(dict(sources=rows, **options), case)
            case.sources.append((0, s.box(.8, .8, 1.35, 1.76), 1.))
            levels = np.full((16, 16), 3, np.uint8)
            target, detail, stats = resin_detail(case, .16, levels)
            self.assertIs(target, levels)
            self.assertIsNone(detail)
            self.assertEqual(stats['resin_extra_nodes'], 0)
            self.assertFalse(stats['resin_limited'])

    def test_drill_and_transitions(self):
        # A slightly offset annular pad exercises release of near-coincident
        # synthetic lines and restoration of the fine pitch along CAD edges.
        hole = s.Point(1.283, 1.28).buffer(.145, quad_segs=3)
        land = s.Point(1.283, 1.28).buffer(.245, quad_segs=3)
        domain = s.box(0., 0., 20.48, 10.24)-hole
        foil = (s.box(0., 0., 1.283, 2.56) | land)-hole
        area = s.box(.8, .8, 1.55, 1.76)
        case = SimpleNamespace(bounds=domain.bounds, domain=domain, cu=[35], copper=[foil],
                               sources=[(0, area, 1.)], device_count=1)
        levels = np.full((64, 128), 4, np.uint8)
        protected, detail, stats = resin_detail(case, .16, levels)
        np.testing.assert_array_equal(levels, 4)
        self.assertEqual(protected[-1, -1], 4)
        self.assertEqual(detail.shape, levels.shape)
        mesh = build_mesh(domain, .16, interfaces=[foil], levels=protected, detail=detail)
        _verify(mesh, domain, [foil])
        elements = element_geometry(mesh)
        hot = s.area(s.intersection(elements, (area & domain)-foil)) > 1.e-9
        self.assertLessEqual(s.area(elements[hot]).max(), stats['resin_min_mm']**2+1.e-10)
        widths = np.ptp(mesh.xy[mesh.quad], axis=1)[:, 0]
        self.assertAlmostEqual(widths.max(), 16*.16)
        self.assertAlmostEqual(widths.min(), .04)

    def test_limits(self):
        case = strip()
        _loads(dict(sources=[['Q', 1, 1.075, 1.28, .55, .96, 1.]]), case)
        levels = np.zeros((32, 32), np.uint8)
        _, detail, stats = resin_detail(case, .08, levels)
        self.assertTrue(stats['resin_limited'])
        self.assertEqual(detail.max(), 1)
        _, detail, stats = resin_detail(case, .08, levels, depth=0)
        self.assertIsNone(detail)
        self.assertTrue(stats['resin_limited'])
        levels = np.zeros((16, 16), np.uint8)
        with patch('adaptive.hybrid_mesh._partition', side_effect=AssertionError('over budget')):
            for bad in [levels[:1], levels+3, np.eye(16, dtype=int)*2]:
                with self.assertRaises(ValueError):
                    build_mesh(case.domain, .16, levels=levels, detail=bad)
            with patch('adaptive.hybrid_mesh._MAX_NODES', 500), self.assertRaises(ValueError):
                build_mesh(case.domain, .16, levels=levels, detail=levels+2)


if __name__ == '__main__':
    unittest.main(verbosity=2)
