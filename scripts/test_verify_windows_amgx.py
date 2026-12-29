"""Exercise the Windows AMGX acceptance gates without native GPU hardware."""
from contextlib import ExitStack
from copy import deepcopy
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

import numpy as np
from scipy.sparse import eye

import verify_windows_amgx as windows


sys.path.insert(0, str(windows.ROOT / 'solver'))

import benchmark_pulse_backends as pairing
from electrical import amgx_backend as amgx, transient_backend as policy
from nonlinear_step import PicardStepper
from verify_amgx_backend import emulate
from verify_benchmark_pulse_backends import archive, measurement, series, write
from verify_gpu_extended import NativeFallback, request, stop_on_gpu_fallback


DEVICE = dict(device_index=0, device_pci_bus_id='0000:01:00.0', device_name='synthetic',
              total_mib=8192)


def native_capture(route, time):
    capture = measurement(route, time, refine=route == 'gpu')
    data = pairing.case(route, True, route == 'gpu', True)
    stats = capture['transient']['acceleration']
    stats.update(DEVICE, device_selection='explicit', max_nodes=700000, cache_gpu_symmetry=True,
                 host_required_bytes=2000000000)
    stats['main']['symmetry_hits'] = 1
    capture['transient']['pattern_reuse'] = dict(active=True, builds=1, updates=218)
    capture['runs'][0]['trials'][0]['acceleration'] = deepcopy(stats)
    host_budgets = {}
    for stage, n in (('quadtree_gpu_host', stats['gpu_calls']), ('gpu_symmetry_index', 1)):
        snapshot = dict(stage=stage, required_bytes=2000000000, budget_bytes=2500000000)
        host_budgets[stage] = dict(checks=n, rejections=0, min_headroom_bytes=500000000,
                                   max_required_bytes=2000000000, tightest=snapshot)
    capture.update(native_windows_x64=True, platform='Windows-11', requested_device=0,
                   case_sha=pairing.bench.digest(data), source_sha256='synthetic-source',
                   physical_case_sha256=pairing.physical_case_sha256(data), tc={'synthetic': True},
                   peak_commit_bytes=1300000000, host_budgets=host_budgets)
    return capture


class WindowsAmgxTests(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)

    def test_strict_report_pair(self):
        fields = series()
        left, right = self.folder / 'base.json', self.folder / 'amgx.json'
        base, candidate = [native_capture(route, fields['time_0']) for route in ('gpu', 'amgx')]
        for path, data in ((left, base), (right, candidate)):
            archive(path, data, fields)
            write(path, data)
        self.assertTrue(pairing.compare(left, right, windows_native=True)['passed'])
        self.assertEqual(base['physical_case_sha256'], candidate['physical_case_sha256'])
        self.assertNotEqual(base['case_sha'], candidate['case_sha'])

        def set_stats(capture, **changes):
            capture['transient']['acceleration'].update(changes)
            capture['runs'][0]['trials'][0]['acceleration'].update(changes)

        cases = (
            ('physical GPU', 'Different GPU device_pci_bus_id',
             lambda row: set_stats(row, device_pci_bus_id='0000:02:00.0')),
            ('ordinal', 'Explicit CUDA ordinal', lambda row: set_stats(row, device_index=1)),
            ('toolchain', 'Different source', lambda row: row.update(source_sha256='other')),
            ('workload', 'Input fingerprint', lambda row: row.update(physical_case_sha256='other')),
            ('threads', 'Different tc', lambda row: row['tc'].update(threads=2)),
            ('host checks', 'Unexpected host checks', lambda row: row['host_budgets']['quadtree_gpu_host'].update(checks=228)),
            ('host budget', 'Invalid host budget', lambda row: row['host_budgets']['quadtree_gpu_host']['tightest'].update(budget_bytes=2)),
            ('VRAM budget', 'observed_delta_mib', lambda row: set_stats(row, observed_delta_mib=2049)),
            ('fallback', 'GPU fallback', lambda row: set_stats(row, fallback='library missing')),
            ('CPU call', 'Unexpected CPU solve', lambda row: set_stats(row, cpu_calls=1)),
            ('false crossing', 'Unexpected crossing', lambda row: row['metrics'].update(exceeded=True)),
            ('wrong mode', 'Wrong cuDSS reuse policy', lambda row: set_stats(row, cudss_refine_reuse=True)),
            ('missing peak', 'Invalid peak_commit_bytes', lambda row: row.update(peak_commit_bytes=None)),
        )
        for label, error, mutate in cases:
            with self.subTest(label=label):
                invalid = deepcopy(candidate)
                mutate(invalid)
                write(right, invalid)
                with self.assertRaisesRegex(AssertionError, error):
                    pairing.compare(left, right, windows_native=True)

    def test_child_keeps_failure_reason(self):
        precise = dict(status='fallback', acceleration={'fallback': 'RuntimeError: AMGX solver status 3'},
                       stopped_before_cpu_retry=True)
        test_command = ['-c', f'import json,sys; json.dump({precise!r}, open(sys.argv[-1], "w")); sys.exit(2)']
        row, data = windows.run_child(self.folder, 'fallback', test_command, os.environ.copy(), 10,
                                      json_report=True)
        self.assertEqual(row['status'], 'fallback')
        self.assertEqual(row['exit_code'], 2)
        self.assertEqual(row['reason'], precise['acceleration']['fallback'])
        self.assertTrue(data['stopped_before_cpu_retry'])
        row, _ = windows.run_child(self.folder, 'missing', ['-c', 'raise RuntimeError("missing runtime")'],
                                   os.environ.copy(), 10, json_report=True)
        self.assertIn('RuntimeError: missing runtime', row['reason'])
        row, _ = windows.run_child(self.folder, 'timeout', ['-c', 'import time; time.sleep(10)'],
                                   os.environ.copy(), .1, json_report=True)
        self.assertIn('timeout', row['reason'])

    def test_serial_rounds_and_medians(self):
        fields = series()
        calls = []

        def child(folder, name, argv, env, timeout, *, json_report):
            calls.append(name)
            row = dict(status='completed', process_wall_s=10., report=name + '.json')
            if '--compare' in argv:
                return row, dict(passed=True)
            if '--route' in argv:
                route = argv[argv.index('--route')+1]
                capture = native_capture(route, fields['time_0'])
                capture['wall_s'] = 10. * int(name.split('-')[1])
                capture['field_data'] = {}
                self.assertEqual('--refine' in argv, route == 'gpu')
                return row, capture
            return row, {}

        result = dict(status='running', preflight={}, rounds=[], routes=['gpu', 'amgx', 'amgx-rebuild'])
        args = NS(repeats=3, timeout_s=10., device=0)
        with (patch.object(windows, 'smoke_evidence', return_value=DEVICE),
              patch.object(windows, 'event_evidence'),
              patch.object(windows, 'run_child', side_effect=child)):
            self.assertEqual(windows.verify(args, self.folder, {}, result), 0)
        self.assertEqual(calls[:3], ['amgx-native', 'cudss-event', 'amgx-event'])
        self.assertEqual([r['order'] for r in result['rounds']], [
            ['gpu', 'amgx', 'amgx-rebuild'],
            ['amgx', 'amgx-rebuild', 'gpu'],
            ['amgx-rebuild', 'gpu', 'amgx'],
        ])
        self.assertEqual(len([call for call in calls if '-pair-' in call]), 12)
        self.assertEqual(result['medians']['amgx']['wall_s'], dict(median=20., min=10., max=30.))

    def test_failure_stops_sweep(self):
        args = NS(repeats=3, timeout_s=10., device=0)
        for failure in ('amgx-native', 'round-01-amgx', 'round-01-pair-1'):
            with self.subTest(failure=failure):
                result = dict(status='running', preflight={}, rounds=[], routes=['gpu', 'amgx'])
                fields = series()
                calls = []

                def child(folder, name, argv, env, timeout, *, json_report):
                    calls.append(name)
                    row = dict(status='completed', process_wall_s=10., report=name + '.json')
                    if name == failure:
                        return dict(row, status='failed', reason='original failure'), {}
                    if '--route' in argv:
                        report = native_capture(argv[argv.index('--route')+1], fields['time_0'])
                        return row, dict(report, field_data={})
                    return row, {}

                with (patch.object(windows, 'smoke_evidence', return_value=DEVICE),
                      patch.object(windows, 'event_evidence'),
                      patch.object(windows, 'run_child', side_effect=child)):
                    self.assertEqual(windows.verify(args, self.folder, {}, result), 1)
                self.assertEqual(calls[-1], failure)
                self.assertNotIn('medians', result)
                self.assertEqual(result['failure']['reason'], 'original failure')

    def test_amgx_retry_and_benchmark_stop(self):
        matrix, rhs = eye(100000, format='csr'), np.ones(100000)
        net = NS(mesh=True, iterative=True, K=matrix, boundary=NS(variable=False, law=NS(local=False)))
        data = request(quadtree_amgx=True)
        for mode, reason in (('missing', 'runtime missing'), ('nonconvergence', 'status 3'),
                             ('host', 'quadtree_host_budget'), ('vram', 'VRAM')):
            for stop in (False, True):
                with self.subTest(mode=mode, stop=stop), ExitStack() as stack:
                    stack.enter_context(patch.object(policy, 'sys', NS(platform='win32')))
                    stack.enter_context(patch.dict(os.environ, PCB_THERMAL_NATIVE_64BIT='1',
                                       PCB_THERMAL_DISABLE_GPU='0', PCB_THERMAL_AMGX_ROOT=str(self.folder)))
                    if mode in ('nonconvergence', 'vram'):
                        driver = stack.enter_context(emulate())
                    elif mode == 'missing':
                        stack.enter_context(patch.object(amgx, '_load', side_effect=amgx.libraries))
                    if mode == 'host':
                        stack.enter_context(patch.object(policy.memory, 'check_desktop_budget',
                            return_value=(False, dict(stage='quadtree_gpu_host', budget_bytes=1))))
                    if stop:
                        stack.enter_context(stop_on_gpu_fallback())
                    backend = policy.TransientBackend(data, True, quadtree=True)
                    with PicardStepper(net, None, data, None, {}, joule=None, tree_backend=backend) as stepper:
                        if mode in ('nonconvergence', 'vram'):
                            np.testing.assert_allclose(stepper._solve(matrix, rhs, 0, (.01, .5), None, None),
                                                       rhs, rtol=0., atol=1e-10)
                            if mode == 'nonconvergence':
                                driver.status = 3
                            else:
                                driver.room = False
                        args = (matrix, 2*rhs, 0, (.01, .5), None, None)
                        if stop:
                            with self.assertRaises(NativeFallback) as caught:
                                stepper._solve(*args)
                            self.assertIn(reason, caught.exception.args[0]['fallback'])
                        else:
                            np.testing.assert_allclose(stepper._solve(*args), 2*rhs, rtol=0., atol=1e-10)
                    self.assertIn(reason, backend.stats['fallback'])
                    self.assertIsNone(backend.session)

    def test_host_budget_observer_records_tightest_actual_check(self):
        report = {}

        def guard(stage, required):
            return required <= 100, dict(stage=stage, required_bytes=required, budget_bytes=100)

        with patch.object(policy.memory, 'check_desktop_budget', side_effect=guard) as original:
            with pairing.observe_host_budgets(report):
                for stage, required in (('quadtree_gpu_host', 60), ('quadtree_gpu_host', 101),
                                        ('quadtree_gpu_host', 65), ('probe_cache', 25)):
                    self.assertEqual(policy.memory.check_desktop_budget(stage, required)[0], required <= 100)
            self.assertEqual(original.call_count, 4)
        rows = report['host_budgets']
        self.assertNotIn('probe_cache', rows)
        self.assertEqual(rows['quadtree_gpu_host'], dict(checks=3, rejections=1, max_required_bytes=101,
                         min_headroom_bytes=-1, tightest=dict(stage='quadtree_gpu_host',
                                                            required_bytes=101, budget_bytes=100)))

    def test_cli_rejects_incomplete_or_reused_run(self):
        argv = ['--out', str(self.folder), '--device', '0', '--cuda-root', str(self.folder),
                '--amgx-root', str(self.folder)]
        with (patch.object(windows, 'native_windows', return_value=True),
              patch.dict(os.environ, PCB_THERMAL_DISABLE_GPU='0')):
            for changes, reason in ((['--repeats', '2'], 'at least three repeats'),
                                    (['--timeout-s', 'NaN'], 'positive finite timeout'),
                                    ([], 'Cannot create a new output directory')):
                with self.subTest(changes=changes), patch('sys.stderr') as stderr:
                    with self.assertRaises(SystemExit) as caught:
                        windows.main([*argv, *changes])
                    self.assertEqual(caught.exception.code, 2)
                    self.assertIn(reason, ''.join(call.args[0] for call in stderr.write.call_args_list))

    @unittest.skipIf(sys.platform == 'win32', 'requires a non-Windows platform')
    def test_cli_rejects_non_windows(self):
        out = self.folder / 'no-native-run'
        child = subprocess.run([sys.executable, '-B', str(windows.ROOT / 'scripts/verify_windows_amgx.py'),
                                '--out', str(out), '--device', '0', '--cuda-root', str(self.folder),
                                '--amgx-root', str(self.folder)], capture_output=True, text=True, check=False)
        self.assertEqual(child.returncode, 2)
        self.assertIn('native Windows x64', child.stderr)
        self.assertFalse(out.exists())


if __name__ == '__main__':
    unittest.main()
