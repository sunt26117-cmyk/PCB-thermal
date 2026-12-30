"""Local topology regression for candidate thermal parents. No board solve."""
from types import SimpleNamespace

import numpy as np
from scipy import ndimage
import shapely as s

from adaptive.merge_topology import screen, vector_screen, _vector_layer
from pcbthermal import copper, gerber
from pcbthermal.raster_topology import RasterTopology, label_foil
from verify_si_geometry import HEADER, TOP, payload


def _raster(raw, y_origin=0.):
    raw = np.asarray(raw, np.uint8)
    layers, ny, nx = raw.shape
    foil = raw >= 128
    bx = np.zeros((layers, ny, nx-1), bool)
    by = np.zeros((layers, ny-1, nx), bool)
    labels, _ = label_foil(foil, bx, by)
    return SimpleNamespace(raw=raw, foil=foil, labels=labels, pitch=.1, y_origin=y_origin,
                           layers=layers, nx=nx, ny=ny, blocked_x=bx, blocked_y=by,
                           cut_pixels=np.zeros_like(foil), unresolved_mask=np.zeros_like(foil))


def test_branches():
    # One global label across both arms. Try excluding and including the bend.
    u = np.array([[1, 0, 1], [1, 0, 1], [1, 1, 1]])
    rt = _raster([u*255, u.T*255])
    assert rt.labels[0, 0, 0] == rt.labels[0, 0, 2] > 0
    ok, mixed = screen(rt, np.zeros((4, 2)), [[.3, .2], [.2, .3], [.3, .3], [.2, .2]])
    assert ok.tolist() == [False, False, False, True] and mixed.all()

    rt = _raster(np.full((2, 4, 4), 255))
    rt.labels[1, 1, 1] += 1
    assert not screen(rt, [[0, 0]], [[.4, .4]])[0][0]
    rt.labels[1, 1, 1] -= 1
    for field, y, x in ((rt.cut_pixels, 1, 2), (rt.unresolved_mask, 2, 1),
                        (rt.blocked_x, 1, 1), (rt.blocked_y, 1, 2),
                        (rt.blocked_x, 2, 0), (rt.blocked_y, 2, 1)):
        field[1, y, x] = True
        assert not screen(rt, [[.1, .1]], [[.3, .3]])[0][0]
        field[1, y, x] = False
    assert screen(rt, [[.1, .1]], [[.3, .3]])[0][0]


def test_overlap():
    # The last copper band only touches the exact box. Expanding it by
    # 1e-11 mm must find the second label, even in a top-anchored raster.
    raw = np.tile([255, 0, 255, 255], (4, 1))
    for plane, end in ((raw, [.2, .2]), (raw.T, [.2, .17])):
        rt = _raster([plane], -.03)
        ok, mixed = screen(rt, np.zeros((2, 2)), [end, np.array(end)+1.e-11])
        assert ok.tolist() == [True, False] and mixed.all()
    rt = _raster([[[255, 255, 255]], [[0, 64, 192]]])
    ok, mixed = screen(rt, [[0, 0], [.1, 0], [.2, 0]], [[.1, .1], [.2, .1], [.3, .1]])
    assert ok.all() and mixed.tolist() == [False, True, True]
    assert all(arr.shape == (0,) for arr in screen(rt, np.empty((0, 2)), np.empty((0, 2))))


def test_all_patches():
    # Give every copper pixel the same global label to isolate the local
    # predicate. Compare all 3x3 patterns with independent flood fills.
    patterns = ((np.arange(512)[:, None] >> np.arange(9)) & 1).reshape(-1, 3, 3)
    rt = _raster([np.hstack(patterns)*255])
    rt.labels[rt.foil] = 1
    low = np.column_stack((np.arange(len(patterns))*.3, np.zeros(len(patterns))))
    ok, mixed = screen(rt, low, low+.3)
    expected = [ndimage.label(p)[1] <= 1 and
                all(ndimage.label(line)[1] <= 1 for line in (*p, *p.T)) for p in patterns]
    np.testing.assert_array_equal(ok, expected)
    np.testing.assert_array_equal(mixed, patterns.any((1, 2)) & ~patterns.all((1, 2)))


def _import(data):
    layers = [gerber.parse_layer(f['text'], f['name']) for f in data['files']]
    outline = gerber.read_outline(data['edge']['text'])
    imp = copper.import_copper(layers, outline, pixel_mm=.1)
    return RasterTopology(imp.to_problem()), imp.box_mm


def test_vectors():
    # The Gerber datum is (10,20). Count a box only once if both the top
    # and bottom layer see distinct named islands. Include pure rim contact.
    data = payload()
    rt, box = _import(data)
    low = [[1., 1.], [2.5, 1.5], [2.5, 2.8], [2.5, 2.5], [.2, .2]]
    high = [[3., 3.], [4.5, 3.5], [2.9, 3.2], [4., 4.], [.9, .9]]
    status = {}
    ok = vector_screen(data, rt, low, high, status, board_box_mm=box)
    assert ok.tolist() == [False, False, True, False, True]
    assert status == dict(verified_nets=3, vector_blocked=3, different_nets=2,
                          vector_multi_island=2, vector_complex=1)
    for wrong in (None, (0., 0., 10., 10.), (10., 20., 20., 31.)):
        with np.testing.assert_raises(ValueError):
            vector_screen(data, rt, low, high, {}, board_box_mm=wrong)
    data.pop('parts')
    np.testing.assert_array_equal(vector_screen(data, rt, low, high, status, board_box_mm=box), ok)
    assert status['verified_nets'] == status['different_nets'] == 0
    data['files'].reverse()
    with np.testing.assert_raises(ValueError):
        vector_screen(data, rt, low, high, {}, board_box_mm=box)

    # Bottom layer bridges the pads. The top islands share one verified
    # net through two plated vias, but cannot be contracted into one node.
    data = payload()
    data['files'][1]['text'] = HEADER+TOP+'X135000Y220000D03*M02*'
    data['drill']['text'] = data['drill']['text'].replace('M30', 'X15.00000Y22.00000\nM30')
    for part in data['parts'].values():
        for pin in part['pins']:
            pin[3] = 'A'
    rt, box = _import(data)
    assert not vector_screen(data, rt, [low[1]], [high[1]], status, board_box_mm=box)[0]
    assert status['verified_nets'] == status['vector_multi_island'] == 1
    assert status['different_nets'] == 0

    # A U drawn as three overlapping rectangular strokes. Check a box
    # across the open end, the entire bend and just one straight edge.
    data = payload()
    data.pop('parts')
    data.pop('drill')
    data['files'] = [dict(name='top.GTL', text=HEADER+
                          'X120000Y220000D02*X120000Y260000D01*X150000Y260000D01*'
                          'X150000Y220000D01*M02*')]
    rt, box = _import(data)
    ok = vector_screen(data, rt, [[2., 1.], [1., 1.], [2., 1.]],
                       [[5., 4.], [7., 7.], [3.5, 2.5]], status, board_box_mm=box)
    assert ok.tolist() == [False, False, True]
    assert status['vector_complex'] == 2 and status['vector_multi_island'] == 0


def test_tiled_pour():
    # Compare the large-pour tile path against direct overlays across tile
    # edges, including boxes wholly inside a hole or wholly on the plane.
    points = np.arange(.5, 8., 1.)
    holes = s.buffer(s.points(*np.meshgrid(points, points)), .28)
    pour = s.box(0., 0., 8., 8.).difference(s.union_all(holes))
    rng = np.random.default_rng(145)
    low = rng.uniform(0., 7.65, (128, 2))
    high = low + rng.choice([.15625, .3125], (len(low), 1))
    multiple = np.zeros(len(low), bool)
    split = multiple.copy()
    _vector_layer(s.STRtree([pour]), [None], low, high, multiple, multiple.copy(), split)
    patch = s.intersection(pour, s.box(*low.T, *high.T))
    expected = ~s.is_empty(patch) & ~s.equals(patch, s.convex_hull(patch))
    assert not multiple.any() and expected.any() and not expected.all()
    np.testing.assert_array_equal(split, expected)


if __name__ == '__main__':
    test_branches()
    test_overlap()
    test_all_patches()
    test_vectors()
    test_tiled_pour()
    print('PASS 512 raster patterns, cuts, slivers, Gerber registration and local named/unnamed islands')
