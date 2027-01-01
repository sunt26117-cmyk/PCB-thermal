"""Small synthetic foils for shared contours and thermal material integration."""
from types import SimpleNamespace
import unittest

import numpy as np
import scipy.sparse as sp
import shapely as s

from adaptive.hybrid_heat import build_heat
from adaptive.mixed_board import _injections
from adaptive.mixed_conductivity import CopperIncrement
from adaptive.mixed_primary import Boundary
from verify_inward_arcs import artwork


def _cap(count, offset=0., *, y0=1., straight=False):
    """A 1.2 mm open shoulder between two long straight runs."""
    a = np.arcsin(.6/2.)
    t = np.linspace(-a, a, count+1)
    x = 3.+2.*np.sin(t)
    y = np.full(len(t), 3.+offset)
    if not straight:
        y += 2.*(np.cos(t)-np.cos(a))
    return s.Polygon([(1., y0), (5., y0), (5., 3.), *np.c_[x, y][::-1], (1., 3.)])


def _weighted_board():
    # Two columns of cells contain metal on neither electrical layer.
    # Some must contribute to the thermal update nevertheless.
    heat = build_heat(s.box(0., 0., 4., 3.), 1., [s.box(0., 0., 2., 3.)]*2,
                      thickness_um=[35, 70], dielectric_mm=[.6], h=10., ambient_C=25.,
                      full_board=True, cut_C=None)
    heat.thermal_fill = np.where(heat.fill, [[.85], [.95]], [[.05], [.25]])
    return heat


class ThermalFraction(unittest.TestCase):
    def test_local_and_average_copper_updates_use_material_weights(self):
        heat = _weighted_board()
        board = heat.board
        original = heat.fill.copy()
        for local in (False, True):
            change = CopperIncrement(heat, board, local)
            count = heat.fill.shape[1] if local else 1
            delta = np.array([[1.], [-1.]])*np.linspace(8., 24., count)
            actual = change.apply(heat.K, board.materials.k_copper+delta, None)
            blocks = []
            for k, t in enumerate(board.copper_thickness):
                sheet = t*delta[k]*heat.thermal_fill[k]
                blocks.append(heat.op.stiffness(np.maximum(sheet, 0.)) -
                              heat.op.stiffness(np.maximum(-sheet, 0.)))
            expected = sp.block_diag(blocks, format='csr')
            np.testing.assert_allclose((actual-heat.K-expected).data, 0., atol=1.e-14)
            np.testing.assert_allclose((actual-heat.K).sum(axis=1), 0., atol=1.e-14)
        np.testing.assert_array_equal(heat.fill, original)
        self.assertEqual(heat.fill.dtype, np.dtype(bool))

    def test_surface_films_and_local_radiation(self):
        heat = _weighted_board()
        board = heat.board
        system = SimpleNamespace(heat=heat, case=SimpleNamespace(vias=[]))
        for local in (False, True):
            cfg = dict(enabled=True, autoNaturalConv=True, convectionInputMode='conv_only',
                       radiation=dict(enabled=local))
            boundary = Boundary(system, SimpleNamespace(board=board), dict(nonlinear=cfg))
            coeff, face, _, radiant, _ = boundary._films(np.full_like(heat.C, 40.), 0., 0.)
            for i, k in enumerate((0, -1)):
                # Uniform face temperatures make both branches independently
                # integrable with the same series half-copper resistance.
                area = heat.op.areas*1.e-6
                h = coeff[i]+coeff[i+3]
                r = board.copper_thickness[k]/(2*board.materials.k_copper)
                copper = heat.thermal_fill[k] @ area
                expected = h*(area.sum()-copper+copper/(1.+h*r))
                self.assertAlmostEqual(face[i].sum(), expected, places=15)
                if local:
                    self.assertAlmostEqual(radiant[i].sum(), expected*coeff[i+3]/h, places=15)


def _interlayer_W_K(board, domain, copper):
    """Parallel vertical columns for bare/bare, copper/bare, bare/copper and both."""
    a, b = copper
    both = (a & b).area
    t, u = np.asarray(board.copper_thickness)*.5
    gap, = board.gap_thicknesses()
    kz, = board.gap_properties()[0]
    return 1.e-6*kz*(both/gap + (a.area-both)/(gap+u) + (b.area-both)/(gap+t)
                     + (domain.area-a.area-b.area+both)/(gap+t+u))


class SharedGuards(unittest.TestCase):
    def test_gerber_passive_pair_and_independent_power_rail(self):
        import engine
        from verify_loaded_contour_guards import _board
        from verify_submodel import _gerber_rect, _gerber_region
        top, bottom = [_gerber_region(s.get_coordinates(_cap(n))[:-1]) for n in (96, 97)]
        data, cfg = _board([top, _gerber_rect(0., 4., 20., 6.)], [bottom])
        cfg['ports'] = [dict(p, layer=1, h_mm=2.) for p in cfg['ports']]
        # The separate 10 A rail has 19.8 mm between equipotential pads.
        resistance = 1.724e-8*.0198/(.002*35.e-6)
        for action in ('dc', 'coupled'):
            with self.subTest(action=action):
                cfg['action'] = action
                result = engine.run(data)
                geometry = result['mixed_mesh']['geometry']
                self.assertGreater(geometry['shared_fits'], 0)
                self.assertLess(geometry['copper_vertices_after'], geometry['copper_vertices_before'])
                self.assertEqual(geometry['loaded_fits'], 0)
                dc = result['electrical']
                np.testing.assert_allclose(dc['resistance_ohm'], resistance, rtol=1.e-9)
                np.testing.assert_allclose(dc['copper_W'], 100.*resistance, rtol=1.e-9)
                self.assertLess(dc['kcl_error_A'], 1.e-8)
                if action == 'coupled':
                    self.assertLess(abs(result['balance']), 1.e-8)

    def assert_locked(self, case, protected=()):
        from adaptive.shared_contours import align
        before = s.to_wkb(case.copper)
        new, stats = align(case, .2, protected=protected)
        self.assertEqual(stats.get('shared_fits', 0), 0)
        np.testing.assert_array_equal(s.to_wkb(case.copper), before)
        np.testing.assert_array_equal(s.to_wkb(new.copper), before)

    def test_driven_unknown_pad_probe_and_heat_source(self):
        a, b = _cap(96), _cap(97, .0001)
        pad = s.box(2.3, 2.9, 3.7, 3.2)
        for lock in ('driven', 'unknown', 'foil', 'source', 'probe'):
            with self.subTest(lock=lock):
                case = artwork(a, b)
                if lock == 'driven':
                    case.driven = [a]
                elif lock == 'unknown':
                    case.driven = [case.domain]
                elif lock == 'foil':
                    case.foil = pad
                elif lock == 'source':
                    case.sources = [(1, pad, .1)]
                self.assert_locked(case, [pad] if lock == 'probe' else ())

    def test_short_runs_closed_pads_and_distinct_endpoints(self):
        for n, offset in ((11, .0001), (96, .003)):
            with self.subTest(count=n, offset=offset):
                self.assert_locked(artwork(_cap(n), _cap(n, offset)))
        center = s.Point(3., 2.)
        self.assert_locked(artwork(center.buffer(.8, quad_segs=24),
                                   center.buffer(.8001, quad_segs=24)))

    def test_small_islands_cannot_borrow_a_remote_planes_budget(self):
        plane = s.box(.1, .1, 5.9, 2.5)
        a = _cap(96, y0=2.999, straight=True)
        b = _cap(65, .0001, y0=2.999, straight=True)
        # Averaging these boundaries could pass the whole-layer area test.
        self.assertGreater((a ^ b).area, .001*(a.area+b.area))
        self.assertLess((a ^ b).area, .001*plane.area)
        self.assert_locked(artwork(s.MultiPolygon([plane, a]), s.MultiPolygon([plane, b])))

    def test_endpoint_mean_and_remaining_arc_budget(self):
        from adaptive.shared_contours import align
        # Pairwise differences are under 1 µm, yet the outlier would move
        # 0.6 µm to the common endpoint, exceeding the endpoint limit.
        self.assert_locked(artwork(_cap(96), _cap(97), _cap(98, .0009)))
        case = artwork(_cap(96), _cap(97, .0001))
        shared, stats = align(case, .2)
        self.assertGreater(stats['shared_fits'], 0)
        delta = s.area(s.symmetric_difference(case.copper, shared.copper))
        # Only half the circular caps would fit the remaining allowance.
        # Even if their signed area cancels the chord error, keep both old.
        case.contour_spare = delta+.5*shared.foil_arcs.reserve
        self.assert_locked(case)

    def test_crossing_and_same_layer_gap(self):
        from adaptive.shared_contours import align
        a, b = _cap(96), _cap(97, .0001)
        # A long lead can pivot when the shoulder endpoint moves. Check
        # crossings on both leads as well as on the arc itself.
        for x in (2.9, 1.2, 4.2):
            with self.subTest(crossing=x):
                blocker = s.box(x, 2.8, x+.2, 3.3)
                cross, _ = align(artwork(a, b, blocker), .2)
                self.assertTrue(cross.copper[2].equals(blocker))
                for old, new in zip((a, b), cross.copper):
                    self.assertTrue((old.boundary & blocker.boundary).equals(
                        new.boundary & blocker.boundary))
        # The gap to a second island is smaller than the interlayer offset.
        near = s.box(2.8, a.bounds[3]+.00005, 3.2, 4.)
        case = artwork(s.MultiPolygon([a, near]), b)
        changed, _ = align(case, .2)
        lower, upper = s.get_parts(changed.copper[0])
        self.assertTrue(lower.disjoint(upper))
        self.assertTrue(near.equals(upper))
        self.assertGreaterEqual(lower.distance(upper), .9*a.distance(near))

    def test_reversed_seam_and_empty_layers(self):
        from adaptive.shared_contours import align
        a, b = _cap(96), _cap(97, .0001)
        points = s.get_coordinates(b)[:-1]
        shifted = s.Polygon(np.roll(points[::-1], 31, axis=0))
        case = artwork(a, s.Polygon(), shifted, s.Polygon())
        new, stats = align(case, .2)
        self.assertGreater(stats['shared_fits'], 0)
        self.assertTrue(new.copper[0].equals(new.copper[2]))
        self.assertTrue(new.copper[1].is_empty and new.copper[3].is_empty)
        self.assertEqual(len(new.foil_arcs.reserve), 4)
        np.testing.assert_array_equal(new.foil_arcs.reserve[[1, 3]], [0., 0.])

    def test_line_uses_the_same_nodes_without_moving_the_original(self):
        from adaptive.shared_contours import align
        a, b = _cap(96, straight=True), _cap(65, .0001, straight=True)
        case = artwork(a, b.reverse())
        snapshot = s.to_wkb(case.copper)
        new, stats = align(case, .2)
        self.assertGreater(stats['shared_fits'], 0)
        np.testing.assert_array_equal(s.to_wkb(case.copper), snapshot)
        p, q = new.copper
        self.assertGreater((p.boundary & q.boundary & s.box(2.39, 2.99, 3.61, 3.01)).length, 1.19)
        for old, fitted in zip(case.copper, new.copper):
            self.assertLessEqual((old ^ fitted).area, .001*old.area)
            self.assertLessEqual(s.hausdorff_distance(old.boundary, fitted.boundary, densify=.1),
                                 .001+1.e-10)

    def test_exactly_collinear_foils_need_no_strip(self):
        from dataclasses import replace
        from adaptive.shared_contours import align
        from adaptive.shared_material import integrate
        old = artwork(_cap(96, straight=True), _cap(97, straight=True))
        new, stats = align(old, .2)
        self.assertGreater(stats['shared_lines'], 0)
        patch = new.material_patch
        heat = build_heat(old.domain, .2, new.copper, thickness_um=[35, 70],
                          dielectric_mm=[.3], h=10., ambient_C=25., full_board=True,
                          cut_C=None, material_patch=patch)
        np.testing.assert_array_equal(heat.thermal_fill, heat.fill)
        np.testing.assert_allclose(heat.thermal_fill @ heat.op.areas, s.area(old.copper),
                                   atol=1.e-11, rtol=0.)
        damaged = replace(patch, delta=np.array([1.e-5, -1.e-5]))
        with self.assertRaises(ValueError):
            integrate(heat.mesh, heat.op, heat.fill, damaged)

    def test_opposite_foil_hole_local_caps_and_projection(self):
        from adaptive.shared_contours import align
        from adaptive.shared_material import integrate
        # Opposite material sides and a small real overlap. Summing the
        # foils alone would miss transferring the cap to the wrong cell.
        old = artwork(_cap(96, .0001), s.box(.1, .1, 5.9, 4.9)-_cap(97))
        new, stats = align(old, .2)
        self.assertGreater(stats['shared_fits'], 0)
        self.assertEqual(len(new.copper[1].interiors), 1)
        heat = build_heat(old.domain, .2, new.copper, thickness_um=[35, 70],
                          dielectric_mm=[.3], h=10., ambient_C=25., full_board=True,
                          cut_C=None, foil_arcs=new.foil_arcs, material_patch=new.material_patch)
        mesh = heat.mesh
        c = mesh.curves
        _, (ids, joint), audit = integrate(mesh, heat.op, heat.fill, new.material_patch)
        self.assertGreater(audit['shared_integrated'], 0)
        self.assertEqual(2*audit['shared_integrated'], len(c.cell))
        overlap = old.copper[0] & old.copper[1]
        self.assertGreater(overlap.area, 1.e-5)
        for i, j in enumerate(c.cell):
            # Independent reference by resolving each bent side with 2048
            # chords, then clipping that cell against the original polygons.
            a = c.angle[i]-c.sweep[i]*np.linspace(0., 1., 2049)
            point = mesh.xy[mesh.tri[j, (c.side[i]+2)%3]]
            face = s.Polygon(np.vstack([point, c.center[i]+c.radius[i]*np.c_[np.cos(a), np.sin(a)]]))
            mass = s.area(s.intersection(old.copper, face))
            np.testing.assert_allclose(heat.thermal_fill[:, j]*heat.op.areas[j], mass,
                                       atol=2.e-9, rtol=0.)
            self.assertAlmostEqual(joint[0, np.searchsorted(ids, j)]*heat.op.areas[j],
                                   (overlap & face).area, delta=2.e-9)
        capacity = heat.C.sum(axis=1)
        self.assertGreater(heat.reduce_slivers(.06), 0)
        np.testing.assert_allclose(heat.C.sum(axis=1), capacity, atol=1.e-14, rtol=0.)
        n = heat.C.shape[1]
        self.assertAlmostEqual(-heat.K[:n, n:].sum(),
                               _interlayer_W_K(heat.board, old.domain, old.copper), delta=1.e-10)
        # Check a fresh projected k(T) update against complete integration.
        p = heat.prolong_xy
        dk = np.linspace(2., 12., heat.fill.size).reshape(heat.fill.shape)
        update = CopperIncrement(heat, heat.board, True)
        k = update.apply(heat.K, heat.board.materials.k_copper+dk, None)
        blocks = [p.T @ heat.op.stiffness(t*dk[i]*heat.thermal_fill[i]) @ p
                  for i, t in enumerate(heat.board.copper_thickness)]
        np.testing.assert_allclose((k-heat.K-sp.block_diag(blocks)).data, 0., atol=1.e-13)

    def test_rotated_leads_snap_without_masking_a_missing_strip(self):
        from dataclasses import replace
        from shapely.affinity import rotate
        from adaptive.shared_contours import align
        from adaptive.shared_material import integrate
        old = artwork(*(rotate(g, 15, origin=(3., 2.)) for g in (_cap(96), _cap(97, .0001))))
        old.domain = s.box(0., -1., 6., 5.)
        new, stats = align(old, .2)
        self.assertGreater(stats['shared_fits'], 0)
        heat = build_heat(old.domain, .2, new.copper, thickness_um=[35, 70],
                          dielectric_mm=[.3], h=10., ambient_C=25., full_board=True,
                          cut_C=None, foil_arcs=new.foil_arcs, material_patch=new.material_patch)
        np.testing.assert_allclose(heat.thermal_fill @ heat.op.areas, s.area(old.copper),
                                   atol=5.e-8, rtol=0.)
        # A stripped-out film on one layer is much larger than coordinate
        # snapping and must still trip the layer-wise material audit.
        patch = new.material_patch
        damaged = replace(patch, strips=(patch.strips[0][:0], patch.strips[1]))
        with self.assertRaises(ValueError):
            integrate(heat.mesh, heat.op, heat.fill, damaged)

    def test_snap_sign_on_rotated_planes_and_slots(self):
        from shapely.affinity import rotate, scale
        from adaptive.shared_contours import align
        frame = s.box(.2, .2, 5.8, 3.8)
        a, b = _cap(96), _cap(97, .0001)
        slit = s.box(2.9996, a.bounds[3]-.03, 3.0004, a.bounds[3]-.00005)
        for angle, factor in ((0, .65), (90, 1.35), (15, 1.35), (63, .65)):
            def transform(g):
                reversed_y = -factor if angle in (63, 90) else factor
                return rotate(scale(g, factor, reversed_y, origin=(3., 2.)), angle, origin=(3., 2.))

            for i, (top, bottom) in enumerate(((a, b), (frame-a, b), (a, frame-b), (frame-a, frame-b))):
                with self.subTest(angle=angle, scale=factor, face=i):
                    old = artwork(transform(top), transform(bottom).reverse())
                    old.domain = s.box(-2., -3., 8., 7.)
                    new, stats = align(old, .24)
                    self.assertGreater(stats['shared_fits'], 0)
                    h = build_heat(old.domain, .24, new.copper, thickness_um=[35, 70],
                                   dielectric_mm=[.3], h=10., ambient_C=25., full_board=True,
                                   cut_C=None, foil_arcs=new.foil_arcs, material_patch=new.material_patch)
                    mesh = h.integration_mesh
                    cells = np.r_[s.polygons(mesh.xy[mesh.tri]), s.polygons(mesh.xy[mesh.quad])]
                    # Recompute both directions of the displacement with
                    # explicit set subtraction, independently of strip labels.
                    for k, (g, p) in enumerate(zip(old.copper, new.copper)):
                        add = s.area(s.intersection(cells[h.fill[k]], g-p)).sum()
                        remove = s.area(s.intersection(cells[~h.fill[k]], p-g)).sum()
                        self.assertAlmostEqual(h.material_audit['shared_snap_mm2'][k],
                                               add-remove, delta=1.e-12)
                    np.testing.assert_allclose(h.thermal_fill @ h.op.areas, s.area(old.copper),
                                               rtol=0., atol=6.e-8)
                    n = h.C.shape[1]
                    self.assertAlmostEqual(-h.K[:n, n:].sum(),
                                           _interlayer_W_K(h.board, old.domain, old.copper),
                                           delta=1.e-10)
                    # Turning the first foil inside out converts a narrow
                    # slot into an isolated strip. Both must stay put.
                    cut = a-slit if top is a else frame-(a-slit)
                    guarded = artwork(transform(cut), old.copper[1])
                    guarded.domain = old.domain
                    self.assert_locked(guarded)

    def test_original_area_capacity_and_interlayer_conductance(self):
        from adaptive.shared_contours import align
        source = s.box(2., 1.5, 3., 2.)
        old = artwork(_cap(96), _cap(97, .0001))
        old.sources = [(0, source, .125)]
        snapshot = s.to_wkb(old.copper)
        new, stats = align(old, .2)
        self.assertGreater(stats['shared_fits'], 0)
        np.testing.assert_array_equal(s.to_wkb(old.copper), snapshot)
        self.assertTrue((old.copper[0] & source).equals(new.copper[0] & source))

        def assemble(arcs):
            return build_heat(old.domain, .2, new.copper, thickness_um=[35, 70],
                              dielectric_mm=[.3], h=10., ambient_C=25., full_board=True,
                              cut_C=None, interfaces=[source], foil_arcs=arcs,
                              material_patch=new.material_patch)

        heat = assemble(new.foil_arcs)
        self.assertEqual(heat.fill.dtype, np.dtype(bool))
        self.assertTrue(np.all((heat.thermal_fill >= 0.) & (heat.thermal_fill <= 1.)))
        area = s.area(old.copper)
        np.testing.assert_allclose(heat.thermal_fill @ heat.op.areas, area, rtol=0., atol=5.e-8)
        board = heat.board
        cu_volume = area*1.e-6*board.copper_thickness
        resin_volume = old.domain.area*1.e-6*board.slab_thicknesses()-cu_volume
        expected = (cu_volume*board.materials.rho_copper*board.materials.cp_copper +
                    resin_volume*board.layer_laminate()[1])
        np.testing.assert_allclose(heat.C.sum(axis=1), expected, atol=1.e-11, rtol=0.)
        n = heat.C.shape[1]
        self.assertAlmostEqual(-heat.K[:n, n:].sum(), _interlayer_W_K(board, old.domain, old.copper),
                               delta=1.e-10)
        # If no pair meets the angular guard the chord mesh still needs
        # the original copper mass and the same four vertical columns.
        chord = assemble(None)
        self.assertEqual(chord.material_audit['shared_integrated'], 0)
        np.testing.assert_allclose(chord.C.sum(axis=1), expected, atol=1.e-11, rtol=0.)
        m = chord.C.shape[1]
        self.assertAlmostEqual(-chord.K[:m, m:].sum(), _interlayer_W_K(board, old.domain, old.copper),
                               delta=1.e-10)
        ports = [dict(copperOnly=True)]
        base, unit = _injections(heat, [['Q', 1, 2.5, 1.75, 1., .5, .125]],
                                 [[(source, 1.)]], ports)
        self.assertAlmostEqual(base.sum(), .125)
        self.assertAlmostEqual(unit.sum(), 1.)
        self.assertAlmostEqual(ports[0]['heated_copper_mm2'], source.area)
        temperature = heat.solve(base, dt=.1)
        self.assertTrue(np.isfinite(temperature).all())
        self.assertAlmostEqual(heat.storage_W+heat.convection_W, .125, places=9)


if __name__ == '__main__':
    unittest.main()
