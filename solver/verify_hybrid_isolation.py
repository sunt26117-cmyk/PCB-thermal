"""Gerber copper connectivity on each automatic hybrid mesh size preset."""
import unittest
from unittest.mock import patch
import numpy as np
import scipy.sparse as sp
import shapely as s

from adaptive.auto_window import select_window
from adaptive.hybrid_heat import build_heat
from adaptive.hybrid_mesh import build_mesh, element_geometry
from adaptive.hybrid_patch import CoupledPatch, geometry_patch
from adaptive.hybrid_quality import compact_rims
from electrical.hybrid import build_electric
from pcbthermal.model import Board
from signal_integrity.geometry import build
from verify_hybrid_mesh import _verify
from verify_submodel import (_gerber_rect, _gerber_region, _make_excellon, _make_outline_gerber,
                             _wrap_gerber)


def artwork(gap):
    # Two horizontal lands, a corner-only contact, two parallel oblique
    # traces and a via pad inside an isolated guard. No net labels.
    def strip(y):
        return _gerber_region([(.3, y), (2.7, y+.96), (2.7, y+1.36), (.3, y+.4)])

    top = _wrap_gerber([
        _gerber_rect(.3, .3, 1.5, 1.5), _gerber_rect(1.5+gap, .3, 2.7, 1.5),
        _gerber_rect(3.2, .3, 3.9, 1.), _gerber_rect(3.9, 1., 4.6, 1.7),
        strip(2.), strip(2.4+gap*np.hypot(1., .4)),
        _gerber_rect(3.1, 2.4, 4.7, 4.),
        f'%ADD11C,{.8+2*gap:.4f}*%%ADD12C,0.8000*%',
        '%LPC*%D11*X39000Y32000D03*%LPD*%D12*X39000Y32000D03*'])
    bottom = _wrap_gerber([_gerber_rect(.303, .303, 4.703, 4.003)])
    return dict(cu=[35, 35], thick=1.6, plate=25.,
                edge=dict(text=_make_outline_gerber([(0., 0.), (5., 0.), (5., 5.), (0., 5.)])),
                files=[dict(name='top.GTL', text=top), dict(name='bottom.GBL', text=bottom)],
                drill=dict(name='via.drl', text=_make_excellon([(3.9, 3.2)]), plated=True))


def pad(x, y):
    return s.box(x-.05, y-.05, x+.05, y+.05)


def components(mesh, active):
    """Label copper faces by full shared edges. A common corner is insufficient."""
    faces = (mesh.tri[active[:len(mesh.tri)]], mesh.quad[active[len(mesh.tri):]])
    edges = np.vstack([np.c_[v.ravel(), np.roll(v, -1, axis=1).ravel()] for v in faces])
    _, edge = np.unique(np.sort(edges, axis=1), axis=0, return_inverse=True)
    sides = np.repeat([3, 4], [len(v) for v in faces])
    owner = np.repeat(np.arange(active.sum()), sides)
    incidence = sp.csr_matrix((np.ones(len(edges), bool), (owner, edge.ravel())))
    return sp.csgraph.connected_components(incidence @ incidence.T, directed=False)


def centers(mesh):
    return np.vstack([mesh.xy[c].mean(axis=1) for c in (mesh.tri, mesh.quad)])


class HybridIsolation(unittest.TestCase):
    def check_components(self, mesh, active, metal, areas=None):
        parts = s.get_parts(metal)
        count, labels = components(mesh, active)
        self.assertEqual(count, len(parts))
        # A correct total count alone could hide a broken trace plus a short.
        xy = centers(mesh)[active]
        found = set()
        for island in parts:
            inside = s.contains_xy(island, *xy.T)
            ids = np.unique(labels[inside])
            self.assertEqual(len(ids), 1, island.bounds)
            found.add(int(ids[0]))
            if areas is not None:
                self.assertAlmostEqual(float(areas[active][inside].sum()), island.area, delta=2.e-7)
        self.assertEqual(len(found), count)

    def check_case(self, d, board, gap, preset):
        source, sink = pad(.55, 2.3), pad(2.45, 3.06)
        selection = dict(bounds_mm=s.total_bounds([source, sink]), current_A=2.)
        cfg, _ = select_window(dict(d, hybrid_quality=preset), board, selection)
        quality = cfg['quality']
        pitch, ep = cfg['pitch_mm'], cfg['electric_pitch_mm']
        self.assertEqual(quality['preset'], preset)
        self.assertEqual(quality['pitch_mm'], pitch)
        self.assertEqual(quality['electric_pitch_mm'], ep)
        self.assertAlmostEqual(quality['triangle_mm'], .16*pitch)
        if preset == 'fast' and gap == .02:
            # The triangle size recommendation may exceed a real clearance.
            self.assertGreater(quality['triangle_mm'], gap)

        case = geometry_patch(d, board, cfg)
        self.assertEqual(len(case.vias), 1)
        self.assertEqual([len(s.get_parts(m)) for m in case.copper], [8, 1])
        top = case.copper[0]
        for name, a, b in [('straight', pad(.8, .8), pad(2., .8)),
                           ('diagonal', source, pad(2.45, 3.54)),
                           ('corner', pad(3.5, .6), pad(4.2, 1.4)),
                           ('annulus', pad(4.2, 3.2), pad(4.5, 3.2))]:
            with self.subTest(pair=name):
                first, second = [next(m for m in s.get_parts(top) if m.covers(p)) for p in (a, b)]
                # Gerber XY precision is 0.1 um. The annulus follows chords.
                self.assertAlmostEqual(first.distance(second), 0. if name == 'corner' else gap,
                                       delta=1.e-4)
                with self.assertRaisesRegex(ValueError, 'disconnected'):
                    build_electric(top, ep, a, b)
        with self.assertRaisesRegex(ValueError, 'multiple'):
            build_electric(top, ep, s.box(1.4, .6, 1.6, .8), pad(2., .8))

        # Give the DC solver the full plane including all floating islands.
        case.layer, case.foil, case.source, case.sink = 0, top, source, sink
        case.board_template = Board(width=.005, height=.005, layers=2)
        sim = CoupledPatch(case, pitch, electric_pitch=ep, load_current_A=2.)
        heat = sim.heat
        reduced = compact_rims(case, min(pitch, ep))[0]
        _verify(heat.integration_mesh, reduced.domain, reduced.copper)
        self.assertGreater(len(heat.mesh.tri), 0)
        self.assertGreater(len(heat.mesh.quad), 0)
        for k, metal in enumerate(reduced.copper):
            # Material integration keeps every physical triangle even when
            # the temperature solve contracts a short edge.
            self.check_components(heat.integration_mesh, heat.fill[k], metal, heat.op.areas)
            if heat.mesh is not heat.integration_mesh:
                active = s.contains_xy(metal, *centers(heat.mesh).T)
                self.check_components(heat.mesh, active, metal)

        trace, = [g for g in s.get_parts(top) if g.covers(source)]
        coverage = s.union_all(element_geometry(sim.electric.mesh))
        self.assertLess(coverage.symmetric_difference(trace).area, 1.e-7)
        heated = s.contains_xy(trace, *centers(heat.integration_mesh).T)
        self.assertEqual(sim.M[~heated].nnz, 0)
        np.testing.assert_allclose(sim.M.sum(axis=0).A1, 1., atol=1.e-12, rtol=0.)
        temp, result = sim.solve(2.)
        self.assertGreater(result['joule_W'], 0.)
        self.assertLess(result['balance_W'], 1.e-9)
        # Thermal diffusion through resin and the backing plane is physical.
        adjacent = heat.sample(temp, [[2.45, 3.54]])
        self.assertGreater(adjacent[0, 0], heat.board.ambient)

    def test_isolation(self):
        for gap in (.02, .05):
            d = artwork(gap)
            board = build(d)
            for preset in ('fast', 'balanced', 'fine'):
                with self.subTest(preset=preset, gap_mm=gap):
                    self.check_case(d, board, gap, preset)

    def test_runtime_guard(self):
        # Simulate the regression of dropping CAD cuts on a 1 mm grid.
        # Both total area AND individual component areas still match.
        domain = s.box(0., 0., 5., 1.)
        uncut = build_mesh(domain, 1.)
        bridge = s.MultiPolygon([s.box(.9, 0., 1.9, 1.), s.box(2.1, 0., 3.1, 1.)])
        neck = s.union_all([s.box(0., 0., 1., 1.), s.box(1., 0., 2., .1), s.box(2., 0., 2.9, 1.)])
        split = s.MultiPolygon([neck, s.box(4., 0., 5., 1.)])
        for foil in (bridge, split):
            kw = dict(thickness_um=[35.], dielectric_mm=[], thickness_mm=1.6, h=10., ambient_C=25.)
            with patch('adaptive.hybrid_heat.build_mesh', return_value=uncut):
                plain = build_heat(domain, 1., [foil], **kw)
                self.assertAlmostEqual(plain.op.areas[plain.fill[0]].sum(), foil.area)
                with self.assertRaisesRegex(ValueError, '铜岛连通性'):
                    build_heat(domain, 1., [foil], board_template=Board(width=.005, height=.001, layers=1),
                               **kw)


if __name__ == '__main__':
    unittest.main(verbosity=2)
