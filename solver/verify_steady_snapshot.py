"""A steady solution has spatial fields and no sampled time history."""
import unittest

import numpy as np

import engine
import submodel
from adaptive import mixed_primary
from verify_mixed_primary import _project
from verify_submodel import _base_payload


def board():
    d = _base_payload(width=32, height=24, cu=(35, 35), run_mode='steady')
    d.update(fields=True, sources=[['Q', 1, 16, 12, 4, 4, .1]],
             probes=[['P', 1, 16, 12, 4, 4]], packages=dict(Q=[[2., .05]]))
    return d


class SteadySnapshot(unittest.TestCase):
    def check_static(self, r):
        self.assertEqual(r['runMode'], 'steady')
        self.assertEqual(r['time_kind'], 'steady')
        for key in ('t', 'z', 'aux'):
            self.assertEqual(r[key], [])
        self.assertLess(abs(r['balance']), 1.e-7)
        self.assertEqual(r['moment_times_s'], [None])
        self.assertEqual(r['default_moment_idx'], 0)
        self.assertEqual(r['fields_meta']['moments'], 1)
        self.assertEqual(len(r['boundary_flux']), 1)
        self.assertTrue(engine.LAST_FIELD_BYTES)

    def test_board_and_pulse_reference(self):
        d = board()
        static = engine.run(d)
        self.check_static(static)
        self.assertGreater(static['steady'][0][0], 0.)
        self.assertAlmostEqual(static['aux_steady'][0][0] - static['steady'][0][0], .2)
        self.assertEqual(static['transient_balance_W'], static['balance'])
        frame = engine.LAST_FIELD_BYTES
        pulse = engine.run(dict(d, runMode='pulse', heat=.1, cool=.2, steps=4))
        self.assertEqual(pulse['time_kind'], 'transient')
        self.assertEqual(pulse['t'][0], 0.)
        self.assertAlmostEqual(pulse['t'][-1], .3)
        self.assertTrue(np.all(np.diff(pulse['t']) > 0))
        self.assertTrue(engine.LAST_FIELD_BYTES.startswith(frame))
        for key, reference in [('z', 'steady'), ('aux', 'aux_steady')]:
            np.testing.assert_allclose(pulse[reference], static[reference])
            self.assertEqual(len(pulse[key]), len(pulse['t']))
            self.assertEqual(pulse[key][0][0][0], 0.)
            self.assertGreater(pulse[key][-1][0][0], 0.)

    def test_unit_columns_without_fields(self):
        d = board()
        d['sources'].append(['R', 1, 6, 6, 2, 2, .1])
        r = engine.run(dict(d, fields=False, mode='unit'))
        self.assertEqual(r['t'], r['z'])
        self.assertEqual(r['z'], [])
        self.assertEqual(r['aux'], [])
        self.assertEqual(np.shape(r['steady']), (2, 1))
        self.assertIsNone(engine.LAST_FIELD_BYTES)

    def test_submodel(self):
        d = board()
        d.update(submodel=dict(margin_mm=6, fine_cell_mm=1, bidirectional_power=False))
        r = submodel.run_submodel_ui(d)
        self.check_static(r)
        self.assertGreater(r['aux_steady'][0][0], r['steady'][0][0])
        self.assertIsNone(r['transient_balance_W'])

    def test_mixed(self):
        for electric in (False, True):
            with self.subTest(electric=electric):
                d, _ = _project(electric=electric)
                r = mixed_primary.run(d)
                self.check_static(r)
                self.assertTrue(r['mixed_mesh']['active'])


if __name__ == '__main__':
    unittest.main()
