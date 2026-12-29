"""Small synthetic checks for the restored PCB2 CPU route. No Gerbers or solves."""
import contextlib
import io
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import benchmark_bldc_pulse as bench
from electrical import coupling
import verify_pcb2_large as pcb


class RestoredCPU(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.board = Path(tmp.name) / 'synthetic.zip'
        self.board.write_bytes(b'fixture')
        pins = {name: dict(bottom=False, pins=[('9', 10+i, 20., net)])
                for i, (name, net) in enumerate(pcb.MOS_NETS.items())}
        pins['P2'] = dict(bottom=False, pins=[('1', 5., 5., pcb.POWER_NET)])
        data = dict(files=[{}]*4, edge=dict(text=''), drill=True, pth=True, parts=pins)
        outline = SimpleNamespace(bbox=(0., 0., 60., 80.), polygons=[None])
        self.enterContext(patch.object(pcb.intake, 'archive', return_value=data))
        self.enterContext(patch.object(pcb, 'read_outline', return_value=outline))

    def test_request(self):
        auto = pcb.payload(self.board, route='cpu-auto')
        current = pcb.payload(self.board, route='multicore', solver='auto')
        self.assertIs(current['electrical'].pop('fast_pulse_cpu'), True)
        self.assertEqual(current, auto)
        self.assertEqual(pcb.payload(self.board)['electrical']['adaptive_mesh']['solver'], 'cg')
        self.assertTrue(pcb.payload(self.board, route='fast')['electrical']['fast_auto_step'])
        estimate = pcb.payload(self.board, route='cpu-auto', quick_estimate=True)
        self.assertIs(estimate['electrical'].pop('fast_auto_step'), True)
        self.assertIs(estimate['electrical'].pop('quick_estimate'), True)
        self.assertEqual(auto, estimate)
        overlap = pcb.payload(self.board, route='cpu-auto', source_edge_detail=True)
        self.assertIs(pcb.conditions(overlap)['mesh_request']['source_edge_detail'], True)
        self.assertIs(overlap['electrical']['adaptive_mesh'].pop('source_edge_detail'), True)
        self.assertEqual(auto, overlap)
        with self.assertRaisesRegex(ValueError, 'balanced focus'):
            pcb.payload(self.board, route='cpu-auto', source_edge_detail=True, balanced_focus=True)
        for changes in (dict(mode='steady'), dict(solver='cg'), dict(auto_time_step=False), dict(history=True)):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                pcb.payload(self.board, route='cpu-auto', **changes)

    def test_enclosure_event_threads(self):
        data = pcb.payload(self.board, route='cpu-auto', metal_event_check=True, cool_s=0)
        cfg = pcb.conditions(data)
        self.assertEqual((cfg['enclosure']['mode'], cfg['drop_limit_mV'], cfg['event_locator']),
                         ('metal', 100., 'high'))
        self.assertNotIn('enclosure', pcb.conditions(pcb.payload(self.board)))
        with self.assertRaises(ValueError):
            pcb.payload(self.board, metal_event_check=True)
        acc = dict(cpu_probe_native_calls=4, cpu_probe_team_samples=3, cpu_probe_min_threads=2)
        trial = dict(native_amg=dict(schur_border=3, main_min_observed_threads=4),
                     event_probes=2, acceleration=acc)
        self.assertIsNone(pcb.check_fixed_probes([trial]))
        block = dict(fixed_block=True, block_border=3, steady_schur_border=3,
                     calls=11, steady_calls=1, block_calls=10)
        self.assertIsNone(pcb.check_fixed_probes([dict(trial, native_amg=block)]))
        self.assertTrue(pcb.check_fixed_probes([dict(trial, native_amg=block | {'block_calls': 9})]))
        self.assertTrue(pcb.check_fixed_probes([dict(trial, event_probes=0)]))
        for bad in (dict(cpu_probe_team_samples=0), dict(cpu_probe_team_samples=5),
                    dict(cpu_probe_fallback='budget'), dict(cpu_probe_min_threads=1)):
            self.assertTrue(pcb.check_fixed_probes([trial, dict(trial, acceleration=acc | bad)]))

    def test_cli(self):
        dest = self.board.with_suffix('.json')
        args = ['verify', '--route', 'cpu-auto', '--report', str(dest), '--preflight']
        with contextlib.redirect_stderr(io.StringIO()), contextlib.redirect_stdout(io.StringIO()):
            for extra in (['--board', str(self.board), '--route', 'fast'], ['--compare', 'a', 'b']):
                with patch.object(sys, 'argv', args+extra), self.assertRaises(SystemExit):
                    pcb.main()
            with patch.object(sys, 'argv', args+['--board', str(self.board)]), \
                    patch.object(coupling, 'probe_solver', return_value=dict(nodes=8, nnz=16)) as probe:
                self.assertEqual(pcb.main(), 0)
        self.assertNotIn('fast_pulse_cpu', probe.call_args.args[0]['electrical'])
        report = json.loads(dest.read_bytes())
        self.assertEqual(report['status'], 'preflight')
        self.assertEqual(report['cpu_auto_request']['solver'], 'auto')
        self.assertNotIn('main_step_cpu', report)

    def test_main_only(self):
        auto = pcb.payload(self.board, route='cpu-auto')
        stats = dict(large_board=True, calls=4, short_calls=1, steady_calls=3, threads=2,
                     team_source='preconditioner', team_samples=5, min_observed_threads=2,
                     steady_team_samples=3, main_team_samples=2, main_min_observed_threads=2)
        trial = dict(native_amg=stats)
        mesh = dict(solver='cg', auto_reason='large_pulse_amgcl')
        result = dict(electrical=dict(adaptive_mesh=mesh, resolved=True, thermal_mesh='quadtree'),
                      transient_balance_W=0.,
                      nonlinear_log=dict(transient=dict(auto_time_step=dict(steps=2, target_K=.01))))
        with patch.object(bench, 'Profile') as profile:
            p = profile.return_value
            p.run.return_value = result
            p.elapsed, p.cpu, p.fields, p.field_layouts = 1., {}, {}, []
            p.meshes = [dict(nodes=pcb.LARGE_ROWS, solver='cg')]
            p.runs = [dict(thermal_mesh='quadtree', raster_cpu={}, trials=[trial])]
            report = pcb.measure(auto, 'cpu-auto', self.board.with_suffix('.json'))
            # The original K solver accepts no fast/estimate clock keywords.
            p.runs = [dict(thermal_mesh='quadtree', raster_cpu={}, trials=[{}])]
            serial = pcb.payload(self.board, solver='auto')
            with patch('adaptive_time.ThermalClock', SimpleNamespace(target=.01)):
                baseline = pcb.measure(serial, 'serial', self.board.with_suffix('.baseline.json'))
                self.assertEqual(baseline['status'], 'measured')
        self.assertEqual(report['status'], 'measured')
        self.assertEqual(report['main_step_cpu'], dict(calls=2, team_samples=2, min_observed_threads=2))
        selection = report['solver_selection']
        selection.update(auto_reason=None, budget_fallback='cg')
        self.assertIsNone(pcb.check_cpu_auto(report))
        estimate = pcb.cpu_auto_request(pcb.payload(self.board, route='cpu-auto', quick_estimate=True))
        quick = dict(report, cpu_auto_request=estimate)
        self.assertTrue(pcb.check_cpu_auto(quick))
        quick.update(auto_time_step=dict(steps=2, target_K=.075))
        self.assertIsNone(pcb.check_cpu_auto(quick))
        estimate['extra_flags'].pop()
        self.assertTrue(pcb.check_cpu_auto(quick))
        selection.update(selected='direct')
        self.assertTrue(pcb.check_cpu_auto(report))
        selection.update(selected='cg')
        report['cpu_auto_request']['fast_pulse_cpu_present'] = True
        self.assertTrue(pcb.check_cpu_auto(report))
        for bad in (dict(calls=3, short_calls=0), dict(main_team_samples=0), dict(team_samples=4),
                    dict(main_min_observed_threads=1), dict(fallback='refused'), dict(memory_pauses=1)):
            with self.subTest(bad=bad):
                self.assertTrue(pcb.check_backend('cpu-auto', 'pulse', [trial, dict(native_amg=stats | bad)]))
        self.assertTrue(pcb.check_backend('cpu-auto', 'pulse', [dict(trial, acceleration=dict(gpu_calls=1))]))


if __name__ == '__main__':
    unittest.main()
