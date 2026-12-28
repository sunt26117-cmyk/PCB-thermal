"""Small CPU regressions for pure thermal submodel limits and laminate transfer."""
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

import numpy as np

import submodel
from verify_submodel import _base_payload


def payload(mode='steady', targets=('A',)):
    d = _base_payload(width=40, height=16, cu=[35, 35], run_mode=mode, steps=4)
    d.update(sources=[['A', 1, 7, 8, 2, 2, .05], ['B', 1, 33, 8, 2, 2, 1]],
             probes=[['P', 1, 33, 8, 1, 1]], fields=False,
             submodel=dict(multi_window=True, margin_mm=3, fine_cell_mm=1,
                           bidirectional_power=False, target_names=list(targets)))
    return d


def network(layers, cuts):
    plans = [NS(gap=i, n=n) for i, n in enumerate(cuts)]
    nl = layers + sum(n - 1 for n in cuts) + int(layers == 1)
    drop = np.zeros((nl, 2, 2), bool)
    ladder = NS(plans=plans, bottom_layer=nl - 1 if layers == 1 else -1, drop=drop)
    return NS(problem=NS(board=NS(layers=layers)), nl=nl, ladder=ladder, drop=drop)


def sample(fine, values, coarse=None):
    stencil = submodel._build_bilinear_stencil(np.array([1.]), np.array([1.]), 1., 1., 2, 2,
                                               np.ones((2, 2), bool))
    field = np.array(values, float)[:, None, None] * np.ones((2, 2))
    info = (submodel._build_layer_map_info(fine) if coarse is None
            else submodel._build_layer_map_info(fine, coarse))
    return submodel._eval_bilinear_on_3d(field, stencil, info)[:, 0]


class WindowPhysics(unittest.TestCase):
    def test_outside_hotspot(self):
        d = payload()
        d['nonlinear']['tLimitC'] = 100.
        result = submodel.run_submodel_ui(d)
        expected = d['ambient'] + result['steady'][0][0]
        print('outside peak', expected, 'reported', result['peak_ref_C'])
        self.assertLess(result['submodel']['max_steady_board_C'], 100)
        self.assertGreater(expected, 100)
        self.assertEqual(result['verdict'], 'exceeded')
        self.assertEqual(result['peak_ref_C'], round(expected, 3))
        self.assertLess(result['balance'], 1e-8)

    def test_precision_and_windows(self):
        d = payload(targets=('A', 'B'))
        raw = submodel.run_submodel(d, 3., 1., ['A', 'B'], False)
        other = raw['_additional_windows'][0]
        expected = 25. + float(other['_local_res']['steady_full'].max())
        for offset, verdict in [(-1e-7, 'exceeded'), (1e-7, 'pass')]:
            d['nonlinear']['tLimitC'] = expected + offset
            result = submodel.run_submodel_ui(d)
            self.assertEqual(len(result['submodel_windows']), 2)
            self.assertEqual(result['verdict'], verdict)
            self.assertEqual(result['peak_ref_C'], round(expected, 3))

    def test_accepted_pulse(self):
        for nonlinear in (False, True):
            for targets in (['A'], ['A', 'B']):
                with self.subTest(targets=targets, nonlinear=nonlinear):
                    d = payload('pulse', targets)
                    d['nonlinear'] = dict(enabled=nonlinear, tLimitC=28., powerModels={
                        'A': dict(enabled=True, kind='alpha', alpha=.001, tRef=25)})
                    result = submodel.run_submodel_ui(d)
                    peak = result['submodel']['transient_board_peak_C']
                    self.assertEqual(result['verdict'], 'exceeded')
                    self.assertEqual(result['peak_ref_C'], round(peak, 3))
                    self.assertAlmostEqual(result['submodel']['transient_board_peak_s'], d['heat'])
                    self.assertLess(result['transient_balance_W'], 1e-8)
                    if nonlinear:
                        self.assertAlmostEqual(result['nonlinear_log']['peak_C'], peak)
                    if len(targets) == 1:
                        self.assertAlmostEqual(peak, 25. + result['z'][-1][0][0])
                    else:
                        self.assertGreater(peak, 50.)

    def test_obsolete_coarse_log_does_not_override_windows(self):
        d = payload(targets=('A', 'B'))
        d['nonlinear'] = dict(enabled=True, tLimitC=150., copperK=dict(enabled=True))
        original = submodel._JointObserver.steady

        def with_old_peak(observer, state, aux, powers, log):
            state = state.copy()
            state[4 * observer.net.nx + 16] = 150.
            original(observer, state, aux, powers, dict(log, peak_C=175., status='limit_exceeded'))

        with patch.object(submodel._JointObserver, 'steady', with_old_peak):
            result = submodel.run_submodel_ui(d)
        self.assertEqual(result['verdict'], 'pass')
        self.assertEqual(result['nonlinear_log']['status'], 'converged')
        for window in result['submodel_windows']:
            self.assertNotIn('limit_exceeded', window['quality']['reasons'])
            self.assertEqual(window['global_picard']['peak_C'], 175.)

    def test_exclude_all_old_interiors(self):
        net = NS(problem=NS(board=NS(layers=1)), active=np.array([[True, True, False, True]]))
        children = [NS(net=net, indices=[i], steady=lambda *_: None,
                       window=dict(r_bot=0, r_top=1, c_left=c, c_right=c + 1))
                    for i, c in enumerate([0, 3])]
        obs = submodel._JointObserver(children, payload(), None, None, None)
        state = np.array([100., 10., 100., 100., 90., 15.])
        obs.steady(state, {'Tj_A': 4, 'Tj_C': 5}, None, None)
        self.assertEqual(obs.steady_peak, 40.)
        obs.accepted(.5, state)
        obs.accepted(1., state * .5)
        self.assertEqual(obs.transient_peak.peak, 40.)
        self.assertEqual(obs.transient_peak.board, 35.)
        self.assertEqual(obs.transient_peak.time, .5)

    def test_snapshot_budget(self):
        d = payload('pulse')
        d.update(fields=True, snapshotStep=1e-100, snapshotMaxFrames=6, cool=.3)
        ctx = dict(net=NS(problem=NS(board=NS(layers=2)), ny=8, nx=20))
        times, meta, _ = submodel._build_submodel_snap_targets(d, ctx, [])
        self.assertTrue(meta['truncated'])
        self.assertLessEqual(len(times), 6)
        self.assertTrue({0., 2., 2.3}.issubset(times))

    def test_laminate(self):
        np.testing.assert_allclose(sample(network(4, [2, 2, 2]), [40, 30, 10, 0])[4:], [35, 20, 5])

    def test_single_layer_end_to_end(self):
        d = dict(payload('pulse'), cu=[35])
        raw = submodel.run_submodel(d, 3., 1., ['A'], False)
        net = raw['_sub_ctx']['net']
        self.assertEqual(net.ladder.bottom_layer, net.nl - 1)
        self.assertLess(raw['max_transient_balance_W'], 1e-8)
        self.assertLess(raw['steady_energy_balance_W'], 1e-8)
        self.assertTrue(np.isfinite(raw['_local_res']['end_full']).all())

    def test_single_bottom(self):
        fine, coarse = network(1, [4]), network(1, [2])
        coarse.drop[1, 0, 0] = True
        np.testing.assert_allclose(sample(fine, [40, 28, 0], coarse), [40, 33, 26, 13, 0])


if __name__ == '__main__':
    unittest.main(verbosity=2)
