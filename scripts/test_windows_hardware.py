"""Portable report and orchestration tests. No real DLLs or workloads."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

if __package__:
    from . import verify_windows_hardware as hw
else:
    import verify_windows_hardware as hw


class HardwareTests(unittest.TestCase):
    def test_mixed_probe_and_fallback(self):
        stats = dict(actual='mixed', gpu_calls=28, cpu_calls=16)
        sample = dict(path='native', status='passed', nodes=109662, acceleration=stats)
        self.assertEqual(hw.gpu_result(json.dumps(sample), 109662), sample)
        with self.assertRaises(ValueError):
            hw.gpu_result(json.dumps(sample), 637882)
        with self.assertRaises(ValueError):
            hw.gpu_result(json.dumps(dict(sample, path='CPU emulation')), 109662)
        stats['fallback'] = 'quadtree_host_budget'
        sample['stopped_before_cpu_retry'] = True
        result = hw.gpu_result(json.dumps(sample), 109662)
        self.assertEqual(result['status'], 'fallback')
        self.assertEqual(result['reason'], 'quadtree_host_budget')
        self.assertTrue(result['stopped_before_cpu_retry'])

    def test_policy(self):
        grid = dict(runtime_environment='windows', profile=dict(threads=8, reason='desktop_limit'),
                    status='passed', tested_threads={'direct': [1, 2, 4, 8]}, summary=[])
        self.assertEqual(hw.cpu_result(grid)['skipped_threads'], {'16': 'desktop_limit'})
        with self.assertRaises(ValueError):
            hw.cpu_result(dict(grid, runtime_environment='wine'))

    def test_failed_gpu_keeps_cpu_case(self):
        def run(folder, name, command, **kwargs):
            self.assertNotEqual(name, 'gpu_board')
            if name == 'gpu':
                self.assertIn('--stop-on-gpu-fallback', command)
            if name == 'pulse':
                self.assertEqual(command[-2:], ['--pulse', '--load-focus'])
            return dict(status='fallback' if name == 'gpu' else 'passed')
        with TemporaryDirectory() as tmp, patch.object(hw, 'run_case', run), patch('builtins.print'):
            folder = Path(tmp) / 'results'
            self.assertEqual(hw.main(['--out', str(folder), '--gpu-board', '--pulse',
                                      '--stop-on-gpu-fallback']), 1)
            cases = json.loads((folder / 'summary.json').read_bytes())['cases']
            self.assertEqual(cases['gpu_board']['status'], 'skipped')
            self.assertEqual(cases['pulse']['status'], 'passed')


if __name__ == '__main__':
    unittest.main()
