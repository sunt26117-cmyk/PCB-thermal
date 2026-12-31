"""Offline checks for conforming sheet and laminate meshes. Run with python -B."""
from unittest.mock import patch

import numpy as np
import shapely as s

from adaptive.hybrid_mesh import _balanced_steps, build_mesh, element_geometry, triangulated


def _verify(mesh, domain, interfaces=()):
    xy = mesh.xy
    polygons = element_geometry(mesh)
    assert polygons.shape == (len(mesh.tri) + len(mesh.quad),)
    assert np.isfinite(xy).all() and s.is_ccw(s.get_exterior_ring(polygons)).all()
    area = s.area(polygons)
    assert (area > 0).all()
    np.testing.assert_allclose(area.sum(), domain.area, atol=2.e-8, rtol=1.e-8)
    assert s.symmetric_difference(s.union_all(polygons), domain).area < 2.e-8*domain.length
    for region in interfaces:
        overlap = s.area(s.intersection(polygons, region))
        # Every element lies on just one side, even where two interfaces cross.
        assert np.minimum(overlap, abs(area-overlap)).sum() < 2.e-8*region.length

    # An internal edge must be shared by its two endpoint IDs, with opposite
    # orientations. All singly owned edges must lie on the physical perimeter.
    edges = np.vstack([np.c_[c.ravel(), np.roll(c, -1, axis=1).ravel()]
                       for c in (mesh.tri, mesh.quad)])
    np.testing.assert_array_equal(np.unique(edges), np.arange(len(xy)))
    assert len(np.unique(edges, axis=0)) == len(edges)
    pairs, counts = np.unique(np.sort(edges, axis=1), axis=0, return_counts=True)
    assert (counts <= 2).all()
    free = xy[pairs[counts == 1]]
    assert (s.distance(s.points(free.mean(axis=1)), domain.boundary) < 2.e-8).all()
    np.testing.assert_allclose(np.linalg.norm(free[:, 1]-free[:, 0], axis=1).sum(),
                               domain.length, atol=1.e-7, rtol=1.e-7)


def regular():
    domain = s.box(-.8, .125, 3.2, 2.125)
    mesh = build_mesh(domain, .25, origin=(.2, .125))
    assert (len(mesh.xy), len(mesh.tri), len(mesh.quad)) == (17*9, 0, 16*8)
    q = mesh.xy[mesh.quad]
    np.testing.assert_allclose((q-q[:, :1]) * 4,
                               np.tile([[0, 0], [1, 0], [1, 1], [0, 1]], (len(q), 1, 1)))
    _verify(mesh, domain)
    split = triangulated(mesh)
    assert split.xy is mesh.xy and len(split.tri) == 2*len(mesh.quad) and not len(split.quad)
    _verify(split, domain)
    empty = build_mesh(s.Polygon(), 1.)
    assert empty.xy.shape == (0, 2) and element_geometry(empty).shape == (0,)


def graded():
    # The fine patch meets the maximum target in a single jump. Intermediate
    # sizes must appear even though the input only specifies the two extremes.
    origin = (.35, -1.75)
    domain = s.box(*origin, 32.35, 14.25)
    levels = np.full((64, 128), 4, np.uint8)
    levels[:2, :4] = 0
    original = levels.copy()
    steps = _balanced_steps(levels)
    assert (steps <= 2**levels).all()
    for axis in (0, 1):
        assert (abs(np.diff(np.log2(steps), axis=axis)) <= 1).all()
    mesh = build_mesh(domain, .25, origin=origin, levels=levels)
    np.testing.assert_array_equal(levels, original)
    _verify(mesh, domain)
    q = mesh.xy[mesh.quad]
    widths = np.ptp(q, axis=1)
    np.testing.assert_allclose(widths[:, 0], widths[:, 1])
    assert set(np.round(widths[:, 0]*4)) == {1, 2, 4, 8, 16}
    assert len(mesh.tri) > 0 and len(mesh.xy) < 100
    np.testing.assert_allclose(widths[(q.mean(axis=1) < [1.35, -1.25]).all(axis=1)], .25)

    # An odd window clips the final coarse leaf. Its perimeter must not
    # force a band of fine cells, even for a partial last fine step.
    domain = s.box(*origin, 13.49, 6.91)
    levels = np.full((35, 53), 3, int)
    mesh = build_mesh(domain, .25, origin=origin, levels=levels)
    _verify(mesh, domain)
    assert len(mesh.xy) == 8*6 and len(mesh.quad) == 6*4

    # A large target raster can represent a much smaller actual mesh.
    levels = np.full((768, 768), 4, np.uint8)
    mesh = build_mesh(s.box(0, 0, 192, 192), .25, levels=levels)
    assert (len(mesh.xy), len(mesh.tri), len(mesh.quad)) == (49*49, 0, 48*48)


def graded_cuts():
    domain = s.box(0., 0., 16., 16.)
    levels = np.full((64, 64), 2, int)
    # The diagonal misses a long run of grid corners by a small fraction
    # of the local 1 mm spacing. Retain CAD, remove the artificial slivers.
    for delta in (1.e-7, .05, .18):
        foil = s.Polygon([(-1., 1.+delta), (18., 20.+delta), (18., 30.), (-1., 30.)])
        mesh = build_mesh(domain, .25, interfaces=[foil], levels=levels)
        _verify(mesh, domain, [foil])
        assert len(mesh.tri) and s.area(element_geometry(mesh)).min() > .25
        if delta == .05:
            from adaptive.hybrid_quality import triangle_quality
            reference = build_mesh(domain, 1., interfaces=[foil])
            original = triangle_quality(reference, 1.)
            revised = triangle_quality(mesh, 1.)
            assert original['short_triangles'] > 0 and revised['short_triangles'] == 0
            assert revised['min_edge_mm'] > .5
            print('45 degree, 1 mm local, offset .05 mm:', original, revised)

    # Releasing near-coincident cuts must not create one coarse diagonal
    # over the fine zone, nor fine subdivisions throughout the coarse zone.
    levels[:, :16] = 0
    foil = s.Polygon([(-1., 1.0001), (18., 20.0001), (18., 30.), (-1., 30.)])
    mesh = build_mesh(domain, .25, interfaces=[foil], levels=levels)
    _verify(mesh, domain, [foil])
    diag = mesh.xy[abs(mesh.xy[:, 1]-mesh.xy[:, 0]-2.0001) < 1.e-8]
    gaps = np.linalg.norm(np.diff(diag, axis=0), axis=1)
    assert gaps[diag[:-1, 0] < 3.5].max() <= .375
    assert gaps[diag[:-1, 0] > 9.].min() >= .75

    # A 12-sided drill comes within 0.1 um of two grid lines. There must
    # be no extra rim nodes. A genuinely narrow slot must still be open.
    hole = s.Point(6.2, 6.2).buffer(.1999, quad_segs=3)
    levels.fill(2)
    mesh = build_mesh(domain-hole, .25, levels=levels)
    _verify(mesh, domain-hole)
    rim = s.distance(s.points(mesh.xy), hole.boundary) < 1.e-8
    assert rim.sum() == 12 and s.area(element_geometry(mesh)).min() > .02
    slot = s.LineString([(9.5, 1.3), (12.7, 4.5)]).buffer(.005)
    cuts = [s.box(2., 2., 10.6, 11.2)-hole, s.box(5.8, 2.7, 12., 9.)]
    levels[2:20, 3:12] = 0
    mesh = build_mesh(domain-hole-slot, .25, interfaces=cuts, levels=levels)
    _verify(mesh, domain-hole-slot, cuts)


def transitions():
    # A sub-cell drill, narrow slot and oblique edge. Copper shares the rim.
    drill = s.Point(1.4, 1.4).buffer(.11, quad_segs=24)
    slot = s.LineString([(3.18, 1.2), (3.74, 4.8)]).buffer(.02)
    domain = s.Polygon([(0., 0.), (8., 0.), (8., 4.5), (5., 6.), (0., 6.)]) - drill - slot
    foil = s.box(-1., .53, 4.15, 9.) - drill
    pad = s.Point(4.3, 2.7).buffer(.82)
    cuts = [foil, pad, s.box(1., 3., 2.43, 4.5), foil]
    for pitch in (1., .25):
        mesh = build_mesh(domain, pitch, interfaces=cuts)
        assert len(mesh.tri) and len(mesh.quad)
        _verify(mesh, domain, cuts)
        _verify(triangulated(mesh), domain, cuts)

    # A nearly aligned CAD feature must not incur a row of thin slivers.
    domain = s.box(-1., 0., 6., 5.)
    foil = s.box(2.000001, -1., 4.999999, 6.)
    mesh = build_mesh(domain, 1., interfaces=[foil])
    _verify(mesh, domain, [foil])
    assert s.area(element_geometry(mesh)).min() > .1

    # Intersections of nearly coincident foils may contain small, regular
    # elements. Their absolute areas are not a measure of degeneracy.
    film = s.Polygon([(.1, .1), (.10000003, .1), (.1, .10000003)])
    mesh = build_mesh(domain, 1., interfaces=[film])
    np.testing.assert_allclose(s.area(element_geometry(mesh)).min(), film.area,
                               atol=0., rtol=1.e-8)


def islands():
    for gap in (0., .00001):
        domain = s.MultiPolygon([s.box(0., 0., 2., 2.), s.box(2.+gap, 2., 4., 4.)])
        for levels in (None, np.full((8, 8), 2, int)):
            mesh = build_mesh(domain, .5, levels=levels)
            _verify(mesh, domain)
            assert np.count_nonzero((mesh.xy == [2., 2.]).all(axis=1)) == (2 if gap == 0 else 1)
            cells = triangulated(mesh).tri
            lower = mesh.xy[cells, 1].mean(axis=1) < 2.
            assert not np.intersect1d(cells[lower], cells[~lower]).size


def guards():
    box = s.box(0., 0., 1., 1.)
    for domain, pitch in [(box, 0.), (box, np.nan), (box, .00001),
                          (s.Polygon([(0., 0.), (1., 1.), (0., 1.), (1., 0.)]), .5),
                          (box - s.Point(.3, .3).buffer(1.e-10), .2)]:
        with np.testing.assert_raises(ValueError):
            build_mesh(domain, pitch)
    with patch('adaptive.hybrid_mesh.memory.check_desktop_budget', return_value=(False, {})), \
            patch('adaptive.hybrid_mesh._partition', side_effect=AssertionError('over budget')):
        with np.testing.assert_raises(ValueError):
            build_mesh(box, .1)
    with np.testing.assert_raises(ValueError):
        build_mesh(box, .1, interfaces=[s.box(.3, .4, .3000000001, .5)])
    for levels in (np.zeros(4, int), np.zeros((4, 4)), np.full((4, 4), -1),
                   np.full((4, 4), 5), np.zeros((3, 4), int), np.zeros((4, 4), bool),
                   np.broadcast_to(4, (2001, 2000))):
        with np.testing.assert_raises(ValueError):
            build_mesh(box, .25, levels=levels)
    with patch('adaptive.hybrid_mesh._partition', side_effect=AssertionError('over budget')):
        with np.testing.assert_raises(ValueError):
            build_mesh(box, .001, levels=np.zeros((1000, 1000), np.uint8))


if __name__ == '__main__':
    regular()
    graded()
    graded_cuts()
    transitions()
    islands()
    guards()
    print('PASS graded 2:1 mixed mesh, diagonals, drills, interfaces, slots, islands and budget guards')
