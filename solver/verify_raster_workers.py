"""Offline parity and resource checks for thermal submodel Gerber workers."""
import os
import threading
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from pcbthermal import copper, cpu_policy, gerber, memory
from submodel import _build_submodel_gerber_copper
from verify_submodel import _gerber_rect, _make_outline_gerber, _wrap_gerber


def _board():
    outline = gerber.read_outline(_make_outline_gerber(
        [(0, 0), (4, 0), (4, 3), (3, 4), (0, 4)]))
    layers = [gerber.parse_layer(_wrap_gerber([
        _gerber_rect(x, 0, 4, 4), "X20000Y20000D03*"]).replace("0.2000", "0.0050"), name)
              for x, name in [(0., "Top"), (0.6, "Bottom")]]
    drills = [SimpleNamespace(span=None, holes=[
        SimpleNamespace(plated=False, diameter=0.4, is_slot=False, x=1., y=1.),
        SimpleNamespace(plated=True, diameter=0.2, is_slot=True, centreline=[(2., 1.), (2., 3.)])])]
    topo = SimpleNamespace(pitch=0.1, y_origin=-0.02, cut_pixels=np.zeros((2, 40, 40), bool),
                           cut_blocked_x=np.zeros((2, 40, 39), bool),
                           cut_blocked_y=np.zeros((2, 39, 40), bool))
    topo.cut_pixels[1, 20, 20] = True
    topo.cut_blocked_x[0, 10:30, 14] = True
    topo.cut_blocked_y[1, 10, 10:30] = True
    win = dict(sub_x0=0.2, sub_y1=3.8, sub_w=3.6, sub_h=3.593)

    def coarse():
        board = copper.import_copper(layers, outline, drills, pixel_mm=0.025)
        return board.copper.layers, board.warnings

    def fine():
        record, pixel, shape = _build_submodel_gerber_copper(
            layers, outline, outline.bbox, win, 0.25, [], main_topology=topo)
        return record.layers, pixel, shape

    return coarse, fine


def test_scanlines():
    from pcbthermal.gerber.raster import Canvas
    rng = np.random.default_rng(4401)
    for i in range(110):
        tile = Canvas(-4.25, 15.75, 52, 61, .25, i % 11, i % 9)
        # Include vertices exactly on sample centres and self intersections.
        pts = rng.integers(-31, 92, size=(7 if i < 109 else 5000, 2)) * .25 + .125
        if i % 2:
            pts[1, 1] = pts[0, 1]
        tile.polygon(pts, True)
        ref = np.zeros_like(tile.mask)
        xa, ya = pts.T
        xb, yb = np.roll(pts, -1, axis=0).T
        for row in range(tile.ny):
            y = tile.y0 - (row + tile.row0 + .5)*tile.pix
            hit = (np.minimum(ya, yb) <= y) & (np.maximum(ya, yb) > y)
            x = xa[hit] + (y-ya[hit])*(xb[hit]-xa[hit])/(yb[hit]-ya[hit])
            j = np.ceil((np.sort(x)-tile.x0)/tile.pix - .5).astype(int) - tile.col0
            for l, r in np.clip(j, 0, tile.nx).reshape(-1, 2):
                ref[row, l:r] = True
        np.testing.assert_array_equal(tile.mask, ref)
        tile.polygon(pts, False)
        assert not tile.mask.any()


def test_workers():
    coarse, fine = _board()
    reference = coarse(), fine()
    main = copper.unpack_coverage(reference[0][0][0]['mask'])
    child = copper.unpack_coverage(reference[1][0][0]['mask'])
    assert main[120, 40] == main[80, 80] == main[0, -1] == 0
    assert child[180, 130] == 0 and child[180, 100] == 255
    assert reference[0][1][0].startswith("Top:") and reference[0][1][1].startswith("Bottom:")
    rasterize = gerber.rasterize
    barrier = threading.Barrier(2, timeout=10)

    def synchronized(*args):
        # Both layers must reach the draw call concurrently, on each pass.
        barrier.wait()
        return rasterize(*args)

    with patch.dict(os.environ, PCB_THERMAL_NATIVE_64BIT="1"), \
            patch.object(cpu_policy, "cpu_profile", return_value=dict(raster_threads=2)), \
            patch.object(memory, "process_rss_bytes", return_value=0), \
            patch.object(memory, "desktop_budget_bytes", return_value=2**32), \
            patch.object(memory, "limit_bytes", return_value=2**32):
        with copper.parallel_rasters() as stats, copper.parallel_rasters() as nested, \
                patch.object(gerber, 'rasterize', synchronized):
            assert nested is stats
            assert (coarse(), fine()) == reference
        assert stats == dict(calls=2, parallel_calls=2, max_workers=2, layers=4, memory_limited=0)
        with patch.object(memory, 'desktop_budget_bytes', return_value=1), copper.parallel_rasters() as stats:
            assert (coarse(), fine()) == reference
            assert stats['max_workers'] == 1 and stats['memory_limited'] == 2
        with patch.object(cpu_policy, 'cpu_profile', return_value=dict(raster_threads=1)), \
                copper.parallel_rasters() as stats:
            assert coarse() == reference[0] and stats['max_workers'] == 1
        with patch.dict(os.environ, PCB_THERMAL_NATIVE_64BIT="0"), copper.parallel_rasters() as stats:
            assert fine() == reference[1] and stats['max_workers'] == 1
        with copper.face_workers(2), copper.parallel_rasters() as stats:
            assert fine() == reference[1] and stats['parallel_calls'] == 0

        def nested_draw(layer, window, pixel, supersample):
            # An explicit opt-in inside a worker must still run inline.
            with copper.parallel_rasters() as child_stats:
                ids = copper._raster_layers([layer] * 2, window, pixel, supersample,
                                            lambda k: threading.get_ident())
                assert ids == [threading.get_ident()] * 2
                assert child_stats['parallel_calls'] == 0
            return rasterize(layer, window, pixel, supersample)

        with patch.object(gerber, 'rasterize', nested_draw), copper.parallel_rasters():
            assert coarse() == reference[0]
        with patch.object(gerber, 'rasterize', side_effect=ValueError("bad layer")):
            with np.testing.assert_raises_regex(ValueError, "bad layer"), copper.parallel_rasters():
                coarse()
        with patch.object(cpu_policy, 'cpu_profile', side_effect=AssertionError("scope leaked")):
            assert (coarse(), fine()) == reference


if __name__ == '__main__':
    test_scanlines()
    test_workers()
    print("Thermal raster worker checks passed")
