"""Regression checks with synthetic 2x2 traces, solely to test the audit gates.

Run from the checkout with desktop/.venv/Scripts/python.exe -B -X utf8
scripts/verify_mesh_history.py.
"""
from copy import deepcopy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from compare_mesh_accuracy import leaf_parents
from mesh_history import compare_traces


ORIGINAL_GRID = (np.array([[0, 0], [1, 0], [0, 1], [1, 1]]), np.ones(4, dtype=int))
MERGED_GRID = (np.array([[0, 0]]), np.array([2]))
PITCH = np.array([1., 1.])
GUARD = dict(active=True, before_leaves=4, after_leaves=1, merged_groups=1,
             samples=2, max_indicator_K=.1)


def write_grid(directory, grid):
    np.savez(directory / 'mesh.npz', origin=grid[0], size=grid[1], pitch_mm=PITCH)


def write_index(directory, header):
    (directory / 'index.json').write_text(json.dumps(header, allow_nan=False), encoding='utf-8')


class MeshHistoryTests(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.base = Path(temporary.name) / 'original'
        self.trial = Path(temporary.name) / 'merged'
        steps = [
            dict(start_s=float(i), dt_s=1., time_s=float(i + 1), scale=1., weight=1.,
                 probes_C={'probe': 22. + i}, drop_mV=1., copper_W=.001,
                 projection_error_W=0., power_error_W=0., kcl_error_A=0.)
            for i in range(2)
        ]
        original = dict(request_sha256='0' * 64, ambient_C=20., layers=1, width_mm=2.,
                        height_mm=2., end_s=2., nodes=2, balance_W=0., merge=None,
                        resolved=True, exceeded=False, first_exceeded=None, steps=steps)
        self.candidate = dict(deepcopy(original), merge=GUARD.copy())
        for directory, grid, header in (
            (self.base, ORIGINAL_GRID, original),
            (self.trial, MERGED_GRID, self.candidate),
        ):
            directory.mkdir()
            write_grid(directory, grid)
            write_index(directory, header)
            for i in range(2):
                np.save(directory / f'{i}.npy', np.full((1, len(grid[1])), 2. + i))

    def test_valid_contraction(self):
        report = compare_traces(self.base, self.trial)
        self.assertTrue(report['passed'])
        self.assertEqual(report['accepted_steps'], 2)
        self.assertEqual(report['leaves'], [4, 1])
        self.assertEqual(report['cell_comparisons'], 8)
        self.assertEqual(report['max_cell_K'], 0.)

    def test_missing_step(self):
        self.candidate['steps'].pop(1)
        write_index(self.trial, self.candidate)
        with self.assertRaises(ValueError):
            compare_traces(self.base, self.trial)

    def test_different_timeline(self):
        self.candidate['steps'][0].update(dt_s=.75, time_s=.75)
        self.candidate['steps'][1].update(start_s=.75, dt_s=1.25)
        write_index(self.trial, self.candidate)
        with self.assertRaises(ValueError):
            compare_traces(self.base, self.trial)

    def test_wrong_merge_count(self):
        self.candidate['merge']['merged_groups'] = 2
        write_index(self.trial, self.candidate)
        with self.assertRaises(ValueError):
            compare_traces(self.base, self.trial)

    def test_nonfinite_second_step(self):
        for token, field in (('NaN', 'probe'), ('1e999', 'drop_mV')):
            with self.subTest(token=token, field=field):
                header = deepcopy(self.candidate)
                step = header['steps'][1]
                readings = step['probes_C'] if field == 'probe' else step
                readings[field] = 'test-nonfinite-value'
                raw = json.dumps(header).replace('"test-nonfinite-value"', token)
                (self.trial / 'index.json').write_text(raw, encoding='utf-8')
                with self.assertRaises(ValueError):
                    compare_traces(self.base, self.trial)

    def test_duplicate_leaf(self):
        origin = ORIGINAL_GRID[0].copy()
        origin[-1] = origin[0]
        size = ORIGINAL_GRID[1]
        write_grid(self.base, (origin, size))
        with self.assertRaises(ValueError):
            compare_traces(self.base, self.trial)
        with self.assertRaises(ValueError):
            leaf_parents(origin, size, PITCH, *MERGED_GRID, PITCH, GUARD)

    def test_two_kelvin_native_difference(self):
        np.save(self.base / '1.npy', np.array([[3., 3., 3., 1.]]))
        report = compare_traces(self.base, self.trial)
        self.assertFalse(report['passed'])
        self.assertIn('max_cell_K', report['failures'])
        self.assertEqual(report['max_cell_K'], 2.)
        self.assertEqual(report['max_peak_K'], 0.)
        self.assertEqual(report['worst_step']['time_s'], 2.)


if __name__ == '__main__':
    unittest.main(verbosity=2)
