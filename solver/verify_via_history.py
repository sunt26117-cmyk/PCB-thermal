"""Black-box via-history checks on two disjoint copper strips with plated transitions."""
import json
import unittest

import numpy as np

import engine
from verify_submodel import _base_payload


def fixture(ids=(1, 0), alpha=.00393, mesh='board'):
    d = _base_payload(width=20, height=18, cu=[35]*4, cell=1., heat=.2, cool=.1, steps=4)
    ys = [7., 3.]

    def terminals(y, reverse=False):
        return [dict(layer=k, x_mm=x, y_mm=y, w_mm=.1, h_mm=2.)
                for k, x in zip((1, 3), (19.95, .05) if reverse else (.05, 19.95))]

    e = d['electrical'] = dict(
        enabled=True, action='coupled', current_A=4., alpha_per_K=alpha,
        pixel_mm=.1, cell_mm=.2, thermal_mode=mesh, maps=False,
        rects=[dict(layer=k, x_mm=10, y_mm=y, w_mm=20, h_mm=2) for k in (1, 3) for y in ys],
        ports=terminals(ys[0]),
        additional_networks=[dict(name='second', current_A=8., ports=terminals(ys[1], True))],
        via_arrays=[dict(nx=1, ny=1, x_mm=10, y_mm=y, w_mm=1, h_mm=1, diameter_mm=.4)
                    for y in ys])
    if ids is not None:
        e['via_history_indices'] = list(ids)
    return d


class ViaHistory(unittest.TestCase):
    def check_history(self, result, ids):
        electrical = result['electrical']
        history = electrical['via_history']
        json.dumps(history, allow_nan=False)
        self.assertEqual(history['via_indices'], ids)
        rows = history['samples']
        self.assertEqual(len(rows), len(result['t']))
        np.testing.assert_allclose([r['time_s'] for r in rows], result['t'], atol=1e-14, rtol=0.)
        self.assertTrue(np.all(np.diff(result['t']) > 0))
        self.assertEqual(rows[0]['time_s'], 0.)
        for row in rows:
            self.assertEqual([v['via_index'] for v in row['vias']], ids)
            for v in row['vias']:
                self.assertEqual(v['sample_s'], row['time_s'])
                self.assertEqual(v['layer_C'], v['board_layer_C'])
                self.assertEqual(len(v['board_layer_C']), 4)
                self.assertEqual(len(v['barrel_layer_C']), 4)
                self.assertEqual(v['rim_contact'], [1, 0, 1, 0])
                self.assertEqual(len(v['segment_W']), 3)
                self.assertAlmostEqual(v['copper_W'], sum(v['segment_W']))
                wall = np.array(v['barrel_layer_C'])
                self.assertTrue(np.all(v['barrel_peak_C'] >= np.maximum(wall[:-1], wall[1:])-1e-10))
                if row['phase'] == 'cool':
                    self.assertEqual(v['segments_A'], [0., 0., 0.])
                    self.assertEqual(v['segment_W'], [0., 0., 0.])
                    self.assertEqual(v['peak_A_mm2'], 0.)
                    np.testing.assert_allclose(v['barrel_mid_C'], .5*(wall[:-1]+wall[1:]))
        hot = [r for r in rows if r['phase'] == 'heat'][-1]
        self.assertAlmostEqual(hot['time_s'], .2)
        self.assertAlmostEqual(rows[-1]['time_s'], .3)
        self.assertEqual(rows[-1]['phase'], 'cool')
        self.assertGreater(max(rows[-1]['vias'][0]['board_layer_C']), 25.)
        self.assertEqual(hot['time_s'], electrical['sample_s'])
        by_index = {v['via_index']: v for v in electrical['vias']}
        for v in hot['vias']:
            final = by_index[v['via_index']]
            for key, values in v.items():
                np.testing.assert_allclose(values, final[key], atol=1e-8, rtol=1e-8, err_msg=key)
        return rows

    def test_selection_physics_and_passivity(self):
        reference = engine.run(fixture(None))
        result = engine.run(fixture())
        for key in ('t', 'z', 'aux', 'steady', 'peak_ref_C', 'verdict',
                    'transient_board_peak_C', 'balance', 'transient_balance_W'):
            self.assertEqual(result[key], reference[key], key)
        for key in ('peak_C', 'copper_W', 'max_drop_mV', 'history', 'vias', 'substeps_accepted'):
            self.assertEqual(result['electrical'][key], reference['electrical'][key], key)
        self.assertNotIn('via_history', reference['electrical'])
        rows = self.check_history(result, [1, 0])
        area = np.pi * (.2**2 - .175**2)
        for row in rows:
            for v in row['vias']:
                if row['time_s'] == 0:
                    self.assertEqual(v['board_layer_C'], [25.]*4)
                    self.assertGreater(max(v['barrel_layer_C']), 25.)
                if row['phase'] == 'heat':
                    amps = 8. if v['via_index'] == 1 else 4.
                    np.testing.assert_allclose(v['segments_A'], [amps, amps, 0.], atol=1e-7)
                    self.assertAlmostEqual(v['peak_A_mm2'], amps/area, places=5)
                    # Independent axial I²R using the reported mean copper temperature.
                    height = (1.6 - 4*.035)/3 + .035
                    r = 1.724e-5*height/area*(1 + .00393*(np.array(v['barrel_mean_C'])-20.))
                    np.testing.assert_allclose(v['segment_W'], np.square(v['segments_A'])*r,
                                               rtol=1e-8, atol=1e-12)

    def test_single_network_zero_alpha(self):
        d = fixture([0], alpha=0.)
        del d['electrical']['additional_networks']
        rows = self.check_history(engine.run(d), [0])
        for row in rows:
            if row['phase'] == 'heat':
                self.assertEqual(row['vias'][0]['segment_W'], rows[0]['vias'][0]['segment_W'])

    def test_second_slot_in_same_network(self):
        d = fixture([1])
        e = d['electrical']
        del e['additional_networks']
        e['via_arrays'][1].update(x_mm=13., y_mm=7., diameter_mm=.6)
        result = engine.run(d)
        self.check_history(result, [1])
        vias = result['electrical']['vias']
        self.assertEqual(len(vias), 2)
        self.assertAlmostEqual(sum(v['segments_A'][0] for v in vias), 4., places=6)

    def test_independent_switching(self):
        d = fixture([1])
        d['electrical']['additional_networks'][0]['current_profile'] = [
            dict(time_s=0., scale=0.), dict(time_s=.05, scale=1.), dict(time_s=.15, scale=0.)]
        rows = self.check_history(engine.run(d), [1])
        for row in rows:
            expected = 8. if .05+1e-12 < row['time_s'] <= .15+1e-12 else 0.
            self.assertAlmostEqual(row['vias'][0]['peak_A'], expected, places=6)

    def test_adaptive(self):
        self.check_history(engine.run(fixture(mesh='smart')), [1, 0])

    def test_invalid_inputs(self):
        for ids in ([0, 0], [True], [1.], ['0'], [-1], [0, 1, 2, 3, 4], [99], None, 0):
            with self.subTest(ids=ids), self.assertRaisesRegex(ValueError, '过孔'):
                d = fixture()
                d['electrical']['via_history_indices'] = ids
                engine.run(d)
        for mode, action in [('steady', 'coupled'), ('pulse', 'dc'), ('pulse', 'ampacity')]:
            with self.subTest(action=action), self.assertRaisesRegex(ValueError, '过孔'):
                d = fixture()
                d['runMode'], d['electrical']['action'] = mode, action
                engine.run(d)


if __name__ == '__main__':
    unittest.main(verbosity=2)
