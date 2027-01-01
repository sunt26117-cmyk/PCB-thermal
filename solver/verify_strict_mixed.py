"""STEP smart thermal may change mesh family but must retain the fine pitch."""
import unittest
from unittest.mock import patch

import engine
from adaptive import coupled, mixed_primary, thermal_board, quadtree
from pcbthermal import memory
from verify_mixed_step import request


class SmartStep(unittest.TestCase):
    def reject_mixed(self):
        return patch.object(mixed_primary, 'run', side_effect=ValueError('mixed geometry rejected'))

    def test_mixed(self):
        result = engine.run(request())
        self.assertTrue(result['mixed_mesh']['active'])
        self.assertEqual(result['refinement_status'], 'mixed')

    def check_refined(self, result, route):
        self.assertFalse(result['mixed_mesh']['active'])
        self.assertIn('mixed geometry rejected', result['mixed_mesh']['reason'])
        self.assertEqual(result['refinement_status'], route)
        mesh = result['adaptive_mesh']
        self.assertEqual(mesh['mode'], route)
        self.assertEqual(mesh['base_fine_cell_mm'], .25)
        self.assertEqual(mesh['display_pitch_mm'], [.25, .25])
        self.assertEqual(result['ecu']['nodes'], 193)
        self.assertLess(abs(result['balance']), 1.e-7)

    def test_quadtree(self):
        with self.reject_mixed():
            self.check_refined(engine.run(request()), 'quadtree')

    def dense_tree(self):
        dense = dict(candidate_nodes=16000, reference_nodes=16000, reason='dense')
        return patch.object(coupled, 'prepare', return_value=(None, dense))

    def test_regular_fine_after_density_guard(self):
        with self.reject_mixed(), self.dense_tree():
            result = engine.run(request())
        self.check_refined(result, 'full_fine')
        self.assertEqual(result['nodes'] - result['ecu']['nodes'], 80 * 40 * 5)

    def test_regular_fine_after_tree_budget(self):
        with self.reject_mixed(), patch.object(coupled, 'prepare', side_effect=MemoryError('tree budget')):
            result = engine.run(request('pulse'))
        self.check_refined(result, 'full_fine')
        self.assertEqual(result['nodes'] - result['ecu']['nodes'], 80 * 40 * 5)

    def test_real_tree_limit(self):
        def small_budget(*args, **kwargs):
            kwargs['max_leaves'] = 1
            return quadtree.build(*args, **kwargs)
        with self.reject_mixed(), patch.object(coupled, 'build', side_effect=small_budget):
            result = engine.run(request())
        self.check_refined(result, 'full_fine')
        self.assertIn('超出内存预算', result['window_decision']['reason'])

    def check_stop(self, data, reason):
        with self.reject_mixed() as mixed, patch.object(engine, 'prepare', wraps=engine.prepare) as prepare:
            with self.assertRaisesRegex((ValueError, MemoryError, RuntimeError), reason):
                engine.run(data)
            mixed.assert_called_once()
            self.assertIsNone(engine.LAST_FIELD_BYTES)
            for call in prepare.call_args_list:
                self.assertEqual(call.args[0]['cell'], .25, 'retried the original board')

    def test_fine_build_failure(self):
        for error, reason in ((ValueError('fine build failed'), 'fine build failed'),
                              (MemoryError(), '内存|预算')):
            with self.subTest(error=error), patch.object(thermal_board, '_prepare_fine', side_effect=error):
                self.check_stop(request(), reason)

    def test_fine_budget(self):
        # Keep the original board affordable so an accidental retry would succeed.
        original = engine.check_budget

        def budget(problem, data, *args, **kwargs):
            if data['cell'] == .25:
                raise MemoryError('fine budget exhausted')
            return original(problem, data, *args, **kwargs)

        with patch.object(engine, 'check_budget', side_effect=budget):
            self.check_stop(request('pulse'), 'fine budget exhausted')

    def test_regular_factor_estimate_does_not_deny_a_smaller_tree(self):
        with self.reject_mixed(), patch.object(engine, 'check_budget',
                                               side_effect=memory.MemoryGuardError('FVM budget')):
            result = engine.run(request())
        self.check_refined(result, 'quadtree')
        with self.dense_tree(), patch.object(engine, 'check_budget',
                                             side_effect=memory.MemoryGuardError('FVM budget')):
            self.check_stop(request(), 'FVM budget')
        with patch.object(engine, 'check_budget', side_effect=memory.MemoryGuardError('FVM budget')):
            with self.assertRaisesRegex(memory.MemoryGuardError, 'FVM budget'):
                engine.run(request(mixed=False))

    def test_regular_fine_assembly_failure(self):
        original = engine.fvm.Network

        def assemble(problem, nx, ny, *args, **kwargs):
            if (nx, ny) == (80, 40):
                raise ValueError('fine assembly failed')
            return original(problem, nx, ny, *args, **kwargs)

        with self.dense_tree(), \
                patch.object(engine.fvm, 'Network', side_effect=assemble):
            self.check_stop(request(), 'fine assembly failed')

    def test_unsupported_condition(self):
        self.check_stop(dict(request(), focus=1), 'Focus|focus|工况|聚焦')

    def test_quick_assessment(self):
        data = dict(request(mixed=False), cell=.5)
        with patch.object(thermal_board, 'run_ecu', side_effect=AssertionError('smart path')):
            result = engine.run(data)
        self.assertNotIn('mixed_mesh', result)
        self.assertNotIn('adaptive_mesh', result)
        self.assertEqual(result['nodes'] - result['ecu']['nodes'], 40 * 20 * 5)
        self.assertLess(abs(result['balance']), 1.e-7)


if __name__ == '__main__':
    unittest.main(verbosity=2)
