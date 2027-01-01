"""E3. A single row or column has no in-plane faces on the other axis."""
import base64
import unittest

import numpy as np

import engine
from electrical.dc import Circuit
from electrical.topology import Topology
from verify_submodel import _base_payload


# Forty-nine hundredths of a milliohm per square, 99 pitches between port centres.
R_OHM = 1.724e-8 * .0099 / (.0001 * 35e-6)
J_A_MM2 = 2 / (.1 * .035)


def _strip(vertical):
    d = _base_payload(width=12, height=10, cu=[35, 35], cell=1, run_mode='steady')

    def rect(center, length):
        x, y, w, h = (4.55, center, .1, length) if vertical else (center, 4.55, length, .1)
        return dict(layer=1, x_mm=x, y_mm=y, w_mm=w, h_mm=h)

    c = 5. if vertical else 6.
    d['electrical'] = dict(enabled=True, action='dc', current_A=2, pixel_mm=.1, cell_mm=.1,
                           alpha_per_K=0, rects=[rect(c, 10)],
                           ports=[rect(c-4.95, .1), rect(c+4.95, .1)])
    return d


class SingleAxis(unittest.TestCase):
    def test_production_reports(self):
        for vertical in (False, True):
            for maps in (False, True):
                for diagnostics in (None, True, False):
                    with self.subTest(vertical=vertical, maps=maps, diagnostics=diagnostics):
                        d = _strip(vertical)
                        d['electrical']['maps'] = maps
                        if diagnostics is not None:
                            d['electrical']['diagnostics'] = diagnostics
                        result = engine.run(d)['electrical']
                        self.assertAlmostEqual(result['effective_mOhm'], R_OHM*1000, delta=1e-8)
                        self.assertAlmostEqual(result['copper_W'], 4*R_OHM, delta=1e-10)
                        self.assertEqual('fields' in result, maps)
                        self.assertEqual('diagnostics' in result, diagnostics is not False)
                        if maps:
                            field = np.frombuffer(base64.b64decode(result['fields']['J_A_mm2']), '<f4')
                            self.assertEqual(field.size, 100)
                            np.testing.assert_array_equal(field, np.float32(J_A_MM2))
                        if diagnostics is not False:
                            summary = result['diagnostics']['summary']
                            self.assertEqual(summary['peak_J_A_mm2'], round(J_A_MM2, 2))

    def test_signed_components(self):
        for vertical in (False, True):
            with self.subTest(vertical=vertical):
                d = _strip(vertical)
                cfg = d['electrical']
                board, _ = engine.board(d)
                circuit = Circuit(Topology(board, {}, cfg), cfg)
                jx, jy, mag = circuit._current_density_vectors(circuit.solve(2., 25.))
                axial, transverse = (jy, jx) if vertical else (jx, jy)
                self.assertEqual(transverse.dtype.kind, 'f')
                np.testing.assert_array_equal(transverse, np.zeros(100))
                np.testing.assert_allclose(axial, J_A_MM2, rtol=1e-10)
                np.testing.assert_array_equal(mag, axial)


if __name__ == '__main__':
    unittest.main(verbosity=2)
