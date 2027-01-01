"""Small desktop ampacity checks through the production engine.run entry."""
from copy import deepcopy
import json
import os
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import engine
import thermal_rom_cache as cache
from adaptive import mixed_ampacity, mixed_primary
from coupled_basis import OnlineBasis
from coupled_rom import used_prediction
from electrical import coupling
from verify_electrical import fixture
from verify_multinet import rails
from verify_power_table import model


def project(*, mixed=False, pulse=False, multi=False):
    d, cfg = rails() if multi else fixture()
    d.update(fields=False, runMode='pulse' if pulse else 'steady', heat=.06, cool=0., steps=4,
             nonlinear=dict(enabled=True, relax=1., tolT=.002, tolP=.0001))
    cfg.update(action='ampacity', thermal_mode='smart' if mixed else 'board', transient_backend='cpu',
               current_A=2. if multi else 4., alpha_per_K=.00393, auto_time_step=pulse,
               search=dict(max_A=8., tolerance_A=.1, max_trials=14, fixed_ratio=multi))
    if mixed:
        d.update(hybrid_primary=True, hybrid_quality='fast', mixed_backend='direct')
    if multi:
        cfg['additional_networks'][0].update(current_A=4., alpha_per_K=.00393)
    if mixed or multi:
        cfg.update(drop_limit_mV=15.)
    else:
        cfg.update(rise_limit_K=.3 if pulse else 20.)
    return d


def _power_table(d):
    d['sources'] = [['Q', 1, 10., 5., 1., 1., .01]]
    d['nonlinear']['powerModels'] = {'Q': model([[25., .01], [100., .02]], 'Pad')}


def _full_at(d, currents):
    """Replay additional currents on the same ampacity mesh and drive ratios.

    Rebuilding each as a coupled project would change the mixed grid. Replace
    only the trial schedule, leaving the full-order physical evaluator intact.
    """
    def replay(evaluate, *args, **kwargs):
        return {current: evaluate(current) for current in sorted(currents)}

    driver = mixed_ampacity if d.get('hybrid_primary') else coupling
    with patch.object(driver, 'search', replay):
        return engine.run(deepcopy(d))['electrical']['ampacity']


class AmpacityROM(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        env = patch.dict(os.environ, PCB_THERMAL_NATIVE_64BIT='1', PCB_THERMAL_ROM_CACHE_DIR=tmp.name,
                         PCB_THERMAL_ROM_CACHE_MIB='16', PCB_THERMAL_ROM_DISK_MIB='32')
        env.start()
        self.addCleanup(env.stop)
        self.addCleanup(cache.clear)
        self.addCleanup(setattr, mixed_primary._worker, 'last', None)
        cache.clear()
        mixed_primary._worker.last = None

    def search(self, d, *, fail_review=False, fail_scout=False):
        request = deepcopy(d)
        request['electrical']['thermal_rom'] = dict(enabled=True)
        cfg = deepcopy(request['electrical'])
        prepared, predict = engine.solve_prepared, OnlineBasis.solve
        calls, predicted = [], set()

        def observe_prediction(basis, *args, **kwargs):
            calls[-1]['predicted'] = True
            return predict(basis, *args, **kwargs)

        def trace(data, ctx, *args, **kwargs):
            load = ctx['joule']
            current = load.current
            call = dict(current=current, predicted=False)
            calls.append(call)
            result = prepared(data, ctx, *args, **kwargs)
            if call['predicted']:
                predicted.add(current)
                if fail_scout:
                    raise ValueError('降阶试算未收敛')
            elif fail_review and current > 0. and predicted:
                # Every positive full trial after the first prediction fails.
                # The reduced search may still appear to have a tight bracket.
                call['failed_review'] = True
                raise ValueError('全阶复核未收敛')
            call.update(load.summary(result))
            return result

        with patch.object(OnlineBasis, 'solve', observe_prediction), patch.object(engine, 'solve_prepared', trace):
            result = engine.run(request)
        self.assertEqual(cfg, request['electrical'])
        report = result['electrical']
        self.assertEqual(report['thermal_mesh'], 'mixed' if d.get('hybrid_primary') else 'board')
        bounds = report['ampacity']
        json.dumps(bounds, allow_nan=False)
        diag = bounds['thermal_rom']
        self.assertEqual(diag['kind'], 'ampacity')
        self.assertIn(diag['status'], ('built', 'extended', 'hit', 'fallback'))
        self.assertIsInstance(diag['verified_bounds'], bool)
        for k in ('full_trials', 'reduced_trials', 'full_solves', 'reduced_solves', 'rank',
                  'operator_nodes', 'rejected', 'build_s', 'solve_s', 'max_relative_residual'):
            self.assertGreaterEqual(diag[k], 0)
        self.assertLessEqual(diag['max_relative_residual'], 1.e-4)
        self.assertEqual(diag['full_trials'] + diag['reduced_trials'], len(calls))
        self.assertEqual(len(bounds['trials']), len(calls))
        self.assertLessEqual(len(calls), cfg['search']['max_trials'])
        for row, call in zip(bounds['trials'], calls):
            self.assertEqual(row['method'], 'reduced' if call['predicted'] else 'full')
            self.assertEqual(row['current_A'], call['current'])
        self.assertEqual(calls[0]['current'], 0.)
        self.assertFalse(calls[0]['predicted'])
        self.assertEqual(bounds['trials'][0]['method'], 'full')
        if fail_review:
            self.assertTrue(any(c.get('failed_review') for c in calls))
        if bounds['status'] == 'bracketed':
            self.certify(bounds, calls, cfg['search']['tolerance_A'])
        else:
            self.assertIsNone(bounds['allowable_A'])
            self.assertIsNone(bounds['margin_A'])
            self.assertFalse(diag['verified_bounds'])
        return bounds

    def certify(self, bounds, calls, tolerance):
        lo, hi = bounds['lower_A'], bounds['upper_A']
        self.assertTrue(bounds['thermal_rom']['verified_bounds'])
        self.assertEqual(bounds['allowable_A'], lo)
        self.assertTrue(0. < hi-lo <= tolerance)
        # Check actual calls independently of the returned method labels.
        for current, exceeded in ((lo, False), (hi, True)):
            verified = [c for c in calls if c['current'] == current and not c['predicted']
                        and c.get('resolved') and c['exceeded'] == exceeded]
            self.assertTrue(verified, (current, calls))
            rows = [t for t in bounds['trials'] if t['current_A'] == current and t['method'] == 'full'
                    and t['resolved'] and t['exceeded'] == exceeded]
            self.assertTrue(rows, (current, bounds))
            for key in ('peak_C', 'max_drop_mV'):
                self.assertAlmostEqual(rows[-1][key], verified[-1][key], places=8)
            if exceeded:
                self.assertEqual(bounds['first_exceeded'], verified[-1]['first_exceeded'])

    def compare(self, d, constraint, *, active=True):
        ref = engine.run(deepcopy(d))['electrical']['ampacity']
        self.assertNotIn('thermal_rom', ref)
        self.assertEqual(ref['status'], 'bracketed')
        bounds = self.search(d)
        self.assertEqual(bounds['status'], ref['status'])
        self.assertEqual(bounds['first_exceeded']['constraint'], constraint)
        tol = d['electrical']['search']['tolerance_A']
        self.assertLessEqual(abs(ref['allowable_A'] - bounds['allowable_A']), tol)
        diag = bounds['thermal_rom']
        self.assertEqual(diag['active'], active, diag)
        if active:
            self.assertGreater(diag['reduced_trials'], 0)
            self.assertGreater(diag['reduced_solves'], 0)
            self.assertGreaterEqual(diag['full_trials'], 2)
            self.assertTrue(0 < diag['rank'] <= diag['operator_nodes'])
        else:
            self.assertEqual(diag['status'], 'fallback')
            self.assertTrue(diag['reason'])
            self.assertEqual(diag['reduced_solves'], 0)
        # A different proposal sequence can change the trial currents.
        # Compare rises only at identical currents, never at adjacent bounds.
        sampled = {t['current_A']: t for t in ref['trials']}
        extra = {t['current_A'] for t in bounds['trials']} - sampled.keys()
        if extra:
            sampled.update(_full_at(d, extra))
        for t in bounds['trials']:
            self.assertIn(t['method'], ('full', 'reduced'))
            if not t['resolved']:
                continue
            current = t['current_A']
            control = sampled[current]
            self.assertTrue(control['resolved'])
            self.assertLessEqual(abs(t['peak_C']-control['peak_C']),
                                 .01*abs(control['peak_C']-d['ambient']) + 1.e-8)
            self.assertAlmostEqual(t['max_drop_mV'], control['max_drop_mV'],
                                   delta=.01*control['max_drop_mV'] + 1.e-8)
        return bounds

    def test_temperature_feedback_and_cache(self):
        d = project()
        _power_table(d)
        bounds = self.compare(d, 'temperature')
        self.assertEqual(bounds['thermal_rom']['cache'], 'miss')
        first, rated = bounds['trials'][:2]
        self.assertGreater(rated['table_feedback']['Q']['power_W'], first['table_feedback']['Q']['power_W'])
        for tier in ('memory', 'disk'):
            if tier == 'disk':
                cache.clear()
            d['electrical']['rise_limit_K'] += 1.
            hit = self.compare(d, 'temperature')['thermal_rom']
            self.assertEqual(hit['cache'], tier)
            self.assertIn(hit['status'], ('hit', 'extended'))
        d['top'] += 2.
        self.assertEqual(self.compare(d, 'temperature')['thermal_rom']['cache'], 'miss')
        d['cp'] += 20.
        self.assertEqual(self.search(d)['thermal_rom']['cache'], 'miss')

    def test_pulse_temperature(self):
        bounds = self.compare(project(pulse=True), 'temperature')
        self.assertTrue(all(t['substeps_accepted'] > 0 for t in bounds['trials']))
        self.assertIsNotNone(bounds['first_exceeded']['time_s'])

    def test_mixed_drop(self):
        d = project(mixed=True)
        self.compare(d, 'drop')
        pulse = project(mixed=True, pulse=True)
        pulse['electrical']['search']['tolerance_A'] = .25
        bounds = self.compare(pulse, 'drop')
        self.assertTrue(all(t['substeps_accepted'] > 0 for t in bounds['trials']))

    def test_multinet_fixed_ratio(self):
        d = project(multi=True)
        bounds = self.compare(d, 'drop')
        self.assertTrue(bounds['fixed_ratio'])
        for key in ('lower_A', 'upper_A', 'allowable_A'):
            self.assertAlmostEqual(bounds['networks'][1][key], 2*bounds[key])
        d['electrical']['search']['fixed_ratio'] = False
        with self.assertRaisesRegex(ValueError, '固定比例'):
            self.search(d)

    def test_variable_thermal_conductivity(self):
        d = project()
        self.search(d)
        puts = cache.cache_info()['puts']
        d['nonlinear'].update(copperK=dict(enabled=True, level=1))
        self.compare(d, 'temperature', active=False)
        self.assertEqual(cache.cache_info()['puts'], puts)

    def test_no_allowance_without_bracket(self):
        d = project()
        _power_table(d)
        d['electrical']['rise_limit_K'] = 1.
        self.assertEqual(self.search(d)['status'], 'background_exceeded')
        d['nonlinear']['maxIter'] = 1
        unresolved = self.search(d)
        self.assertEqual(unresolved['status'], 'undetermined')
        self.assertFalse(unresolved['trials'][0]['resolved'])
        d = project()
        d['electrical']['search']['max_A'] = .5
        self.assertEqual(self.search(d)['status'], 'ceiling_reached')
        d['electrical']['search'].update(max_A=8., max_trials=3)
        self.assertEqual(self.search(d)['status'], 'undetermined')

    def test_invalid_full_sample_is_not_a_bound(self):
        d = project()
        original = coupling.JouleLoad.summary

        def corrupt(load, result):
            row = original(load, result)
            if not used_prediction() and load.current > 0.:
                row.update(margin_K=float('nan'), exceeded=False)
            return row

        with patch.object(coupling.JouleLoad, 'summary', corrupt):
            bounds = self.search(d)
        self.assertEqual(bounds['status'], 'undetermined')
        self.assertIsNone(bounds['allowable_A'])
        self.assertEqual(cache.cache_info()['puts'], 0)

    def test_oversized_rated_drive(self):
        d = project()
        original = coupling.JouleLoad.summary

        def fuse(load, result):
            if load.current >= 4.:
                return dict(resolved=False, exceeded=None, status='熔断')
            return original(load, result)

        with patch.object(coupling.JouleLoad, 'summary', fuse):
            bounds = self.search(d)
        self.assertEqual(bounds['status'], 'bracketed')
        self.assertLess(bounds['upper_A'], 4.)
        self.assertEqual(cache.cache_info()['puts'], 0)

    def test_failed_full_review(self):
        d = project()
        self.compare(d, 'temperature')
        bounds = self.search(d, fail_review=True)
        self.assertNotEqual(bounds['status'], 'bracketed')

    def test_unresolved_prediction_replayed_in_full(self):
        bounds = self.search(project(), fail_scout=True)
        trials = bounds['trials']
        i, = [i for i, t in enumerate(trials) if not t['resolved']]
        self.assertEqual(trials[i]['method'], 'reduced')
        self.assertIsNone(trials[i]['exceeded'])
        self.assertEqual(trials[i+1]['current_A'], trials[i]['current_A'])
        self.assertTrue(trials[i+1]['resolved'])
        self.assertTrue(all(t['method'] == 'full' for t in trials[i+1:]))
        self.assertEqual(cache.cache_info()['puts'], 0)

    def test_false_pass_cannot_certify_an_unsafe_current(self):
        d = project()
        baseline = engine.run(deepcopy(d))['electrical']['ampacity']
        self.assertTrue(baseline['trials'][1]['exceeded'])
        original = coupling.JouleLoad.summary
        altered = []

        def false_pass(load, result):
            row = original(load, result)
            if used_prediction() and load.current == 4.:
                altered.append(load.current)
                row.update(exceeded=False, margin_K=.001, peak_C=row['limit_C']-.001,
                           board_peak_C=row['limit_C']-.001, first_exceeded=None)
            return row

        with patch.object(coupling.JouleLoad, 'summary', false_pass):
            bounds = self.search(d)
        self.assertTrue(altered)
        self.assertGreater(bounds['thermal_rom']['discarded'], 0)
        self.assertEqual(cache.cache_info()['puts'], 0)
        if bounds['allowable_A'] is not None:
            self.assertLess(bounds['allowable_A'], 4.)
            self.assertLessEqual(abs(bounds['allowable_A'] - baseline['allowable_A']),
                                 d['electrical']['search']['tolerance_A'])


if __name__ == '__main__':
    unittest.main(verbosity=2)
