"""Small steady solves, exact numerical reuse and balanced-mesh no-op coverage."""
from concurrent.futures import ThreadPoolExecutor
import os
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import scipy.sparse as sp

from adaptive import mixed_board, mixed_primary as primary
from adaptive.mixed_backend import Backend
from adaptive.hybrid_grading import current_detail
from verify_mixed_primary import _project


class MixedReuse(unittest.TestCase):
    def setUp(self):
        primary._worker.last = None
        self.addCleanup(setattr, primary._worker, 'last', None)

    @unittest.skipUnless(os.environ.get('PCB_THERMAL_NATIVE_64BIT') == '1', 'desktop cache only')
    def test_steady_repeat_load_change_and_cache_disable(self):
        d, _ = _project(electric=False)
        d.update(fields=False)
        first = primary.run(d)
        stats = first['mixed_mesh']
        self.assertGreater(stats['initial_build_s'], 0.)
        self.assertEqual(stats['predictor_s'], 0.)
        self.assertEqual(stats['rebuild_s'], 0.)
        self.assertGreater(stats['cached_factor_estimated_bytes'], 0)
        with ThreadPoolExecutor(max_workers=1) as pool:
            self.assertEqual(pool.submit(primary._take_mesh, primary._worker.last[0]).result(),
                             (None, None))
        again = primary.run(d)
        warm = again['mixed_mesh']
        self.assertTrue(warm['mesh_reused'])
        self.assertEqual(warm['initial_build_s'], 0.)
        self.assertEqual(warm['backend']['thermal']['cross_run_reuses'], 1)
        self.assertEqual(warm['backend']['thermal']['factors'], 0)
        self.assertEqual(stats['backend']['thermal']['factors'], 1)
        self.assertEqual(first['steady'], again['steady'])

        d['sources'][0][-1] *= 1.5
        changed = primary.run(d)
        self.assertGreater(changed['peak_ref_C'], again['peak_ref_C'])
        self.assertFalse(changed['mixed_mesh']['mesh_reused'])
        self.assertGreater(changed['mixed_mesh']['backend']['thermal']['factors'], 0)
        d['submodel'] = dict(reuse_cache=False)
        self.assertEqual(primary.run(d)['mixed_mesh']['cached_factor_estimated_bytes'], 0)
        self.assertIsNone(primary._worker.last)

    def test_desktop_cache_has_a_live_budget_and_a_hard_cap(self):
        for total, expected in [(0, 0), (2048, 512), (8192, 1280)]:
            with patch.object(primary.memory, 'desktop_budget_bytes', return_value=total << 20):
                self.assertEqual(primary._cache_limit(), expected << 20)

    def test_transfer_requires_exact_operator_and_budget(self):
        a = sp.diags([2., 3., 4.], format='csr')
        rhs = np.ones(3)
        old = Backend('direct')
        old.begin_steady_cache(None, 4 << 20)
        old.factor(a).solve(rhs)
        cached = old.take_steady_cache()
        self.assertIsNotNone(cached)
        old.close()
        new = Backend('direct')
        self.addCleanup(new.close)
        new.begin_steady_cache(cached, 4 << 20)
        new.factor(a, kind='electric').solve(rhs)
        self.assertEqual(new.stats['electric']['factors'], 1)
        a.data[1] += 1.e-10
        answer = new.factor(a).solve(rhs)
        self.assertEqual(new.stats['thermal']['factors'], 1)
        self.assertNotIn('cross_run_reuses', new.stats['thermal'])
        np.testing.assert_allclose(a @ answer, rhs, atol=1.e-15, rtol=0.)
        self.assertIsNotNone(new.take_steady_cache())
        limited = Backend('direct')
        self.addCleanup(limited.close)
        limited.begin_steady_cache(cached, 1)
        limited.factor(a).solve(rhs)
        self.assertIsNone(limited.take_steady_cache())

    def test_equal_feedback_target_keeps_first_assembly(self):
        d, _ = _project(electric=False)
        d.update(hybrid_quality='balanced', fields=False)

        def equal_target(system, *args):
            return dict(pitch=system.pitch, levels=system.levels.copy(), refined_cells=0)

        with patch.object(primary, '_predict_feedback', side_effect=equal_target), \
                patch.object(mixed_board, 'build_heat', wraps=mixed_board.build_heat) as assemble:
            m = primary.run(d)['mixed_mesh']
        self.assertEqual(assemble.call_count, 1)
        self.assertFalse(m['feedback_rebuilt'])
        self.assertGreater(m['rebuild_s'], 0.)

    def test_current_budget_protects_prior_detail_and_charges_overlap_once(self):
        case = SimpleNamespace(bounds=(0., 0., 10., 10.))
        levels = np.zeros((50, 50), np.uint8)
        detail = np.zeros_like(levels)
        detail[4:7, 4:7] = 1
        request = dict(x_mm=4., y_mm=4., radius_mm=.25, target_mm=.01, layer=1)
        def grade(regions, limit):
            return current_detail(case, .2, levels, detail, regions, xy_budget=limit)
        _, first, info = grade([request], 100000)
        cost = info['extra_xy_estimate']
        self.assertGreater(cost, 0)
        self.assertEqual(info['min_mm'], .05)
        self.assertEqual(first[20,20], 2)
        second = dict(request, layer=2)
        _, both, info = grade([request, second], cost)
        np.testing.assert_array_equal(first, both)
        self.assertEqual(info['extra_xy_estimate'], cost)
        _, clipped, info = grade([request, dict(second, x_mm=8.)], cost)
        self.assertEqual(info['accepted'], 1)
        self.assertTrue(info['limited'])
        np.testing.assert_array_equal(first, clipped)
        self.assertTrue((clipped >= detail).all())
        _, blocked, info = grade([request], 0)
        self.assertEqual(info['accepted'], 0)
        self.assertIs(blocked, detail)
        self.assertEqual(np.count_nonzero(detail), 9)

    def test_embedded_current_patch_rebuilds_even_on_unchanged_base(self):
        d, _ = _project()
        d.update(hybrid_quality='balanced', fields=False)
        def embedded(system, *args):
            region = dict(x_mm=10., y_mm=5., radius_mm=.25, target_mm=system.pitch/2)
            return dict(pitch=system.pitch, levels=system.levels.copy(), refined_cells=0,
                        regions=[region], section_budget_xy=10000)
        with patch.object(primary, '_predict_feedback', side_effect=embedded):
            result = primary.run(d)
        m = result['mixed_mesh']
        self.assertTrue(m['feedback_rebuilt'])
        self.assertEqual(m['thermal']['sections']['accepted'], 1)
        self.assertTrue(m['current_final']['checked'])
        self.assertEqual(m['heat_flow']['phase'], 'steady')
        self.assertLess(result['electrical']['mapping_max_error_W'], 1.e-10)
        self.assertNotIn('regions', m['feedback'])


if __name__ == '__main__':
    unittest.main(verbosity=2)
