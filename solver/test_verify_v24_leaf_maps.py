"""Synthetic regressions for native leaf-map diagnostics. Runs no thermal solve."""
import json
import unittest
import xml.etree.ElementTree as ET

import numpy as np

from verify_v24_accuracy import BOARD_SHA, Unverified
from verify_v24_leaf_maps import (
    Capture, _pitch_mm, _plot, balance_summary, compare_windows, fixture_geometry,
    gradient_zones, rectangular_owner, window_stats,
)


def tiles(n, side):
    y, x = np.indices((n//side, n//side))
    return side * np.column_stack((x.ravel(), y.ravel()))


def state(origin, size, pitch):
    x, y = (origin + size[:, None]/2).T * pitch
    theta = np.array([2*x + y + k for k in range(4)])
    joule = np.zeros((7, len(size)))
    joule[2] = (size*pitch)**2 * .01
    return dict(origin=origin, size=size, pitch=np.full(2, pitch/1000), theta=theta,
                joule=joule, copper_W=joule.sum(), peak_C=theta.max()+25.,
                ambient_C=25., current_A=10., source_W=6., board_sha256=BOARD_SHA)


class LeafMapTest(unittest.TestCase):
    def test_exact_owner_and_positive_length_balance(self):
        origin = tiles(8, 4)
        size = np.full(4, 4, dtype=int)
        owner = rectangular_owner(origin, size, (8, 8))
        self.assertEqual(balance_summary(owner, size, .1)['max_face_level_difference'], 0)
        self.assertEqual(balance_summary(owner, size, .1)['shared_edge_length_mm'], 1.6)

        split = np.concatenate((tiles(4, 1), origin[1:]), axis=0)
        sides = np.array([1]*16 + [4]*3)
        result = balance_summary(rectangular_owner(split, sides, (8, 8)), sides, .1)
        self.assertFalse(result['pass_2_to_1'])
        self.assertEqual(result['max_face_level_difference'], 2)
        self.assertEqual(result['violating_edge_length_mm'], .8)

        overlap = origin.copy()
        overlap[0] = overlap[1]
        with self.assertRaisesRegex(Unverified, 'overlap'):
            rectangular_owner(overlap, size, (8, 8))

    def test_physical_crop_flow_layers_and_plot(self):
        lo = [.025, .475]
        box = np.array([*lo, 3.06, 2.61, 4.5, 4.])
        origin = tiles(80, 4)
        size = np.full(len(origin), 4, dtype=int)
        old = Capture(state(origin, size, .1), {'Q1': box}, board_mm=8.)
        fine_state = state(origin*4, size*4, .025)
        fine_state['pitch_mm'] = .025
        fine = Capture(fine_state, {'Q1': box}, board_mm=8.)
        old_owner, ids, areas = old.windows['Q1']
        np.testing.assert_array_equal(old_owner, fine.windows['Q1'][0])
        self.assertAlmostEqual(areas.sum(), 36.)
        self.assertEqual(old_owner[0, 0], 20)
        self.assertEqual(ids[0], 20)
        self.assertAlmostEqual(areas[0], .375*.325)
        self.assertAlmostEqual(old.stats['joule_by_thermal_layer_W'][2], .64)

        raw = np.full((4, 240, 240), 255, dtype=np.uint8)
        raw[0, -60:, 110:114] = 0
        vias = np.array([[.001, .005, .0003, 0., 0.]])
        geom = fixture_geometry(box, raw, vias)
        self.assertFalse(geom['copper'][0, 0, 110])
        self.assertTrue(geom['copper'][0, -1, 110])
        self.assertTrue(geom['narrow_fr4_gap'][0, 35, 110])
        self.assertTrue(geom['hole'][199, 39])
        self.assertAlmostEqual(geom['top_source'].sum() * .025**2, 18.)

        gradient, threshold = gradient_zones(fine, old_owner)
        np.testing.assert_allclose(threshold, [2.]*4, rtol=0, atol=1.e-12)
        self.assertFalse(gradient[0, 1, 1])
        self.assertTrue(gradient[0, 1, 14])
        stats = window_stats(old, 'Q1', geom, gradient)
        self.assertAlmostEqual(stats['joule_by_thermal_layer_W'][2], .36)
        self.assertAlmostEqual(stats['area']['area_by_side_um']['400'], 36.)
        self.assertEqual(stats['native_hotspot']['layer'], 4)
        self.assertAlmostEqual(stats['native_hotspot']['native_peak_x_mm'], 6.2)
        self.assertAlmostEqual(stats['native_hotspot']['native_peak_y_mm'], 6.6)
        result = compare_windows(old, fine, 'Q1', box[:2], stats, stats)
        self.assertEqual(result['max_abs_K'], 0.)
        json.dumps(result, allow_nan=False)
        root = ET.fromstring(_plot('Q1', {'base': old, 'patch': fine}, box, geom, gradient, vias, 'patch'))
        self.assertEqual(len(root.findall('.//{http://www.w3.org/2000/svg}use')), 16)

    def test_accepts_pitch_mm_only_and_rejects_conflicting_units(self):
        self.assertEqual(_pitch_mm({'pitch_mm': .025}), (.025, 1))
        with self.assertRaisesRegex(Unverified, 'Conflicting'):
            _pitch_mm({'pitch_mm': .1, 'pitch': np.full(2, .000025)})

    def test_native_25_and_50_um_coverage(self):
        origin = np.concatenate((tiles(2, 1), tiles(240, 2)[1:]))
        size = np.array([1]*4 + [2]*(len(origin)-4))
        box = np.array([0., 0., 3., 3., 4.5, 4.])
        cap = Capture(state(origin, size, .025), {'Q1': box}, board_mm=6.)
        self.assertEqual(cap.stats['max_face_level_difference'], 1)
        bins = cap.stats['area']['area_by_side_um']
        self.assertAlmostEqual(bins['25'], .0025)
        self.assertAlmostEqual(bins['50'], 35.9975)
        self.assertEqual(bins['100'], 0.)
        self.assertAlmostEqual(sum(bins.values()), 36.)


if __name__ == '__main__':
    unittest.main()
