"""Portable checks of Windows sweep selection, reporting and physical admission."""
from copy import deepcopy
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import benchmark_mkl_threads as sweep


class Sweep(unittest.TestCase):
    def test_physical_gates(self):
        domain = dict(calls=10, calls_by_backend={'pardiso': 10}, fallbacks=[])
        sample = dict(step_sha256='2'*64, transient=dict(steps=153, iterations=306),
                      backend=dict(thermal=domain, electric=deepcopy(domain)),
                      pulse_peak_C=51.47, steady_reference=dict(peak_C=283.2))
        row = dict(pcb2=sample, board_sha256='a'*64)
        ref = sweep.board_evidence(row, 'a'*64)
        sweep.check_physics(ref, dict(ref, pulse_rise_K=ref['pulse_rise_K']*1.009))
        for change in (dict(steps=154), dict(iterations=308), dict(step_sha256='3'*64),
                       dict(pulse_rise_K=26.8), dict(steady_rise_K=300.), dict(pulse_rise_K=float('nan'))):
            with self.subTest(change=change), self.assertRaises(ValueError):
                sweep.check_physics(ref, dict(ref, **change))
        with self.assertRaises(ValueError):
            sweep.board_evidence(row, 'b'*64)
        with patch.dict(sample, step_sha256=hashlib.sha256(b'').hexdigest()), self.assertRaises(ValueError):
            sweep.board_evidence(row, 'a'*64)
        for kind in ('thermal', 'electric'):
            with patch.dict(sample['backend'][kind], calls_by_backend={'pardiso': 9, 'superlu': 1}), self.assertRaises(ValueError):
                sweep.board_evidence(row, 'a'*64)

    def test_interleaving_and_recommendation(self):
        calls = []

        def run_sample(args, team, index, board_sha):
            calls.append((index, team))
            self.assertEqual(board_sha, hashlib.sha256(b'board').hexdigest())
            times = {1: 11., 2: 10.2, 4: 10.}
            # The first round is excluded. Only transient time selects the board team.
            t = 100. if index == 0 else times[team]
            return dict(threads=team, costs=dict(transient_s=t, workload_s=30.-team),
                        worker_report=f'{index}-{team}.json', board_physics=dict(
                            step_sha256='c'*64, steps=153, iterations=306, pulse_rise_K=26., steady_rise_K=258.))

        with TemporaryDirectory() as folder:
            base = Path(folder)
            exe, board, out = base/'PCB.exe', base/'PCB2.zip', base/'reports'
            exe.write_bytes(b'program')
            board.write_bytes(b'board')
            args = SimpleNamespace(exe=exe, board=board, out=out, teams=sweep.TEAMS, repeats=3)
            with patch.object(sweep, 'cpu_profile', return_value={'threads': 4}), patch.object(sweep, 'measure', run_sample):
                sweep.run(args)
            report = json.loads((out/'summary.json').read_bytes())
        self.assertEqual(report['skipped'], [6])
        self.assertEqual(len(report['first_round']), 3)
        self.assertEqual(len(set(calls)), 12)
        self.assertEqual(calls[3:6], [(1, 2), (1, 4), (1, 1)])
        self.assertEqual(report['recommendation']['threads'], 2)
        self.assertEqual(report['summary']['4']['transient_s'], dict(min=10., max=10., median=10.))
        self.assertEqual(report['reference_worker'], '0-1.json')
        _, screening = sweep.summarize(report['samples'], [1, 2, 4], False)
        self.assertEqual((screening['threads'], screening['scope']), (4, 'grid screening'))


if __name__ == '__main__':
    unittest.main()
