"""Synthetic checks of trial selection without constructing a board."""
import math
import unittest
from copy import deepcopy

from electrical.ampacity_proposal import propose


def _trial(i, margin=None, *, site='Q1', drop_limit=None):
    margin = 25. - i*i if margin is None else margin
    drop = 3.*i
    # A warmer device has a higher limit. The restrictive junction sets
    # the margin, independent of the absolute board temperature limit.
    failed = margin < 0 or (drop_limit is not None and drop > drop_limit)
    return dict(current_A=i, peak_C=80.+.1*i*i, limit_C=150., resolved=True,
                exceeded=failed, margin_K=margin, max_drop_mV=drop,
                thermal_hotspot=dict(kind='junction', name=site),
                first_exceeded=dict(constraint='temperature' if margin < 0 else 'drop') if failed else None)


class AmpacityProposal(unittest.TestCase):
    def test_junction_margin_and_background(self):
        for currents in ([0., 2.], [0., 8.], [0., 8., 2., 6., 4.]):
            trials = [_trial(i) for i in currents]
            saved = deepcopy(trials)
            self.assertEqual(propose(trials, 12., .05, None), (5., 'temperature'))
            self.assertEqual(trials, saved)

    def test_fixed_ratio_drop_and_event_order(self):
        # The largest drop across all rails grows by 3 mV per primary amp.
        # At 8 A the first event is thermal but drop limits current first.
        trials = [_trial(i, drop_limit=12.) for i in [0., 8.]]
        self.assertEqual(trials[-1]['first_exceeded']['constraint'], 'temperature')
        self.assertEqual(propose(trials, 10., .05, 12.), (4., 'drop'))
        trials = [_trial(i, margin=20., drop_limit=12.) for i in [0., 2.]]
        self.assertEqual(propose(trials, 10., .05, 12.), (4., 'drop'))

    def test_feedback_and_nearest_bracket(self):
        trials = [_trial(i, 40.-i*i/(1.-.001*i*i)) for i in [0., 7., 6., 3., 12.]]
        estimate, kind = propose(trials, 15., .01, None)
        self.assertEqual(kind, 'temperature')
        self.assertAlmostEqual(estimate, math.sqrt(40./1.04))
        # The limiting junction changes. Do not extrapolate across sites.
        trials = [_trial(0., 20.), _trial(3., 12.), _trial(4., 6., site='Q2')]
        self.assertIsNone(propose(trials, 10., .01, None))
        trials.extend([_trial(6., -4., site='Q2'), _trial(9., -30., site='Q2')])
        estimate, kind = propose(trials, 10., .01, None)
        self.assertAlmostEqual(estimate, math.sqrt(28.))

    def test_bounds_and_degeneracy(self):
        rows = [_trial(0.), _trial(2.)]
        self.assertEqual(propose(rows, 4., .1, None), (4., 'temperature'))
        self.assertIsNone(propose(rows, 2., .1, None))
        self.assertIsNone(propose(rows, 6., .1, 0.))
        for bad in ([], rows[:1], rows[::-1][:1], rows+rows,
                    [_trial(0.), _trial(.1)], [_trial(0.), _trial(4.), _trial(6., 12.)],
                    [_trial(0.), _trial(2., 25.)], [_trial(0.), _trial(5.), _trial(5.01)],
                    [_trial(0., -1.), _trial(1., -2.)]):
            self.assertIsNone(propose(bad, 10., .1, None))

    def test_invalid_trials(self):
        for override in (dict(resolved=False), dict(margin_K=math.nan), dict(peak_C=math.inf),
                         dict(max_drop_mV=-1.), dict(limit_C=120.), dict(exceeded=True),
                         dict(current_A=-1.), dict(current_A=11.)):
            self.assertIsNone(propose([_trial(0.), dict(_trial(2.), **override)], 10., .1, None))
        rows = [_trial(0.), _trial(2.), dict(_trial(3.), max_drop_mV=5.)]
        self.assertIsNone(propose(rows, 10., .1, 12.))


if __name__ == '__main__':
    unittest.main()
