"""Desktop electrothermal ROM acceptance through engine.run, without private artwork."""
from copy import deepcopy
from hashlib import sha256
import os
from tempfile import TemporaryDirectory
from time import perf_counter
import unittest
from unittest.mock import patch

import numpy as np
from scipy.sparse import csr_matrix

import coupled_rom
import engine
import thermal_rom_cache as cache
from adaptive import mixed_primary
from coupled_basis import OnlineBasis
from electrical.events import ExceedanceTracker
from verify_electrical import fixture
from verify_pcb2_large import require


def timings(perf):
    trial = perf.get('trials', [perf])[-1]
    setup = ('board_topology_s', 'circuit_s', 'thermal_setup_s', 'setup_s')
    return {k: perf[k] for k in setup if k in perf} | {
        k: trial[k] for k in ('load_s', 'pre_transient_s', 'transient_and_pack_s', 'report_s') if k in trial}


def measure(project, reduced):
    """Return a small report and separate arrays that stay in the test process."""
    d = deepcopy(project)
    cfg = d['electrical']
    if reduced:
        cfg['thermal_rom'] = dict(enabled=True)
    # The public output clocks omit the first backward-Euler half-step.
    passes = []
    accept = ExceedanceTracker.on_accept

    def record(self, stepper, before, after, t0, dt, scale, weight, *args, **kwargs):
        accept(self, stepper, before, after, t0, dt, scale, weight, *args, **kwargs)
        if t0 == 0.:
            passes.append([])
        passes[-1].append((t0, dt, scale, weight))

    with patch.object(ExceedanceTracker, 'on_accept', record):
        start = perf_counter()
        result = engine.run(d)
        wall = perf_counter() - start
    # A near-limit review runs the entire pulse again. Only the final
    # trajectory contributes to the public history and field buffer.
    steps = np.asarray(passes[-1], dtype='<f8')
    electric = result['electrical']
    mesh = result.get('mixed_mesh', {})
    log = result['nonlinear_log']
    transient = log['transient']
    history = np.asarray(electric['history'], dtype=float)
    perf = electric['performance']
    trial = perf.get('trials', [perf])[-1]
    mixed = d.get('hybrid_primary') is True
    require(electric['thermal_mesh'] == ('mixed' if mixed else 'board'), 'Unexpected thermal mesh')
    require(not mixed or mesh.get('active'), 'Mixed board fallback')
    require(electric['resolved'] and log['converged'] and log['steady_reference']['converged'],
            'Unresolved Picard solve')
    nl = d.get('nonlinear', {})
    counts = transient['picard_step_counts']
    require(sum(counts.values()) == transient['steps'] == electric['substeps_accepted'] == len(steps)
            and min(map(int, counts)) >= 2, 'Missing accepted Picard steps')
    require(transient['max_dT_K'] <= nl.get('tolT', .02)
            and transient['max_dP_pct'] <= 100*nl.get('tolP', .001), 'Picard acceptance criteria exceeded')
    require(np.isfinite(history).all() and len(history) and abs(history[-1, 0]-d['heat']) < 1.e-9,
            'Incomplete powered history')
    # engine.advance_segment snaps timestamps within 1e-12 of the end.
    # Check both original samples, including their physical values, before
    # coalescing an identical terminal timestamp for interpolation only.
    end_pair = len(history) > 1 and history[-2, 0] == history[-1, 0] == d['heat']
    if end_pair:
        require(0. < steps[-1, 1] <= 1.e-12*d['heat'], 'Duplicate non-tail sample')
        np.testing.assert_allclose(history[-2], history[-1], rtol=1.e-8, atol=1.e-10)
    require(np.all(np.diff(history[:-1 if end_pair else None, 0]) > 0), 'Unordered powered history')
    # Each fixture has a single two-terminal path, powered over the whole pulse.
    np.testing.assert_allclose(history[:, 1], cfg['current_A']*history[:, 2]/1000, rtol=1.e-6, atol=1.e-8)
    require(electric['kcl_error_A'] < 1.e-7 and electric['power_error_W'] < 1.e-8
            and abs(electric['projected_W']-electric['copper_W']) < 1.e-8
            and electric.get('mapping_max_error_W', 0.) < 1.e-8, 'Circuit or Joule projection mismatch')
    require(transient['max_balance_W'] < 1.e-7, 'Transient energy imbalance')
    if mixed:
        require(transient.get('auto_time_step', {}).get('steps', 0) > 0, 'Automatic stepping skipped')
    row = dict(wall_s=wall, solve_s=trial['solve_s'], timing=timings(perf), passes=len(passes),
               nodes=result['nodes'], mesh=electric['thermal_mesh'],
               mesh_reused=mesh.get('mesh_reused'), frames=result['fields_meta'], verdict=result['verdict'],
               peak_C=result['transient_board_peak_C'], steady_balance_W=result['balance'],
               steady_reference=log['steady_reference'], copper_W=electric['copper_W'],
               drop_mV=electric['max_drop_mV'], kcl_error_A=electric['kcl_error_A'],
               power_error_W=electric['power_error_W'], load_calls=trial['load_calls'],
               accepted_times_sha256=sha256(steps.tobytes()).hexdigest(),
               rom=result.get('thermal_rom'), transient={key: transient[key] for key in (
                   'steps', 'iterations', 'max_dT_K', 'max_dP_pct', 'max_balance_W', 'max_residual_W',
                   'picard_step_counts', 'subdivisions', 'auto_time_step', 'auto_time_step_skipped')
                   if key in transient})
    frames = row['frames']['moments']
    data = dict(steps=steps, t=np.asarray(result['t']), z=np.asarray(result['z'])[:, 0, :],
                steady=np.asarray(result['steady'])[0], history=history,
                moments=np.asarray(result['moment_times_s'][1:]),
                fields=np.frombuffer(engine.LAST_FIELD_BYTES, np.float32).reshape(frames, -1))
    engine.LAST_FIELD_BYTES = None
    if mixed:
        view, = result['auto_hybrid']['windows']
        data['mixed_final'] = np.asarray(view['thermal']['temperature_C']) - d['ambient']
    require(data['z'].shape == (len(data['t']), 6) and np.isfinite(data['z']).all(), 'Missing probe trace')
    if end_pair:
        require(data['t'][-2] == data['t'][-1] == d['heat'], 'Probe clock mismatch')
        np.testing.assert_allclose(data['z'][-2], data['z'][-1], rtol=1.e-8, atol=1.e-10)
        for key in ('history', 't', 'z'):
            data[key] = np.delete(data[key], -2, axis=0)
    require(np.all(np.diff(data['t']) > 0), 'Unordered probe trace')
    require(len(data['moments']) == frames-1 and abs(data['moments'][-1]-d['heat']) < 1.e-9,
            'Incomplete snapshot coverage')
    row['probe_end_C'] = (d['ambient'] + data['z'][-1]).tolist()
    return row, data


def _trace_errors(t, reference, u, actual):
    # Test both sets of sample times. The electrical trace starts at the
    # first committed substep. Do not extrapolate a current before that time.
    times = np.union1d(t, u)
    times = times[(times >= max(t[0], u[0])) & (times <= min(t[-1], u[-1]))]
    require(len(times) > 0, 'No common sample interval')
    errors = [np.max(abs(np.interp(times, t, a)-np.interp(times, u, b)))
              for a, b in zip(reference.T, actual.T)]
    return (100*np.asarray(errors)/np.maximum(np.max(abs(reference), axis=0), 1.e-20)).tolist()


def _time_delta(t, u):
    """Largest nearest-sample distance in either direction, even with unequal counts."""
    def directed(a, b):
        i = np.searchsorted(b, a).clip(1, len(b)-1)
        return float(np.max(np.minimum(abs(a-b[i]), abs(a-b[i-1]))))
    return max(directed(t, u), directed(u, t))


def compare(baseline, ref, row, data, ambient):
    for k in ('nodes', 'mesh', 'frames', 'verdict'):
        require(baseline[k] == row[k], f'{k} changed')
    ref_clock = baseline['transient'].get('auto_time_step', {})
    clock = row['transient'].get('auto_time_step', {})
    for k in ('target_K', 'reject_over_target', 'indicator'):
        require(ref_clock.get(k) == clock.get(k), f'Automatic controller changed {k}')
    a, b = ref['history'], data['history']
    if not ref_clock:
        np.testing.assert_array_equal(ref['steps'], data['steps'])
        np.testing.assert_array_equal(a[:, 0], b[:, 0])
        np.testing.assert_array_equal(ref['t'], data['t'])
    np.testing.assert_allclose(ref['moments'], data['moments'], atol=1.e-12, rtol=0.)
    power, drop = _trace_errors(a[:, 0], a[:, 1:], b[:, 0], b[:, 1:])
    probes = _trace_errors(ref['t'], ref['z'], data['t'], data['z'])
    fields, predicted = ref['fields'], data['fields']
    np.testing.assert_array_equal(np.isnan(fields), np.isnan(predicted))
    require(not (np.isinf(fields).any() or np.isinf(predicted).any()), 'Infinite field value')
    # First packed frame is the steady reference. Normalize each following
    # snapshot independently by its own maximum absolute reference rise.
    delta = np.nanmax(abs(predicted-fields), axis=1)
    scale = np.nanmax(abs(fields), axis=1)
    frame_errors = 100*delta/np.maximum(scale, 1.e-20)
    t, u = (x['steps'][:, 0]+x['steps'][:, 1] for x in (ref, data))
    err = dict(same_steps=baseline['accepted_times_sha256'] == row['accepted_times_sha256'],
               step_count_delta=len(u)-len(t), max_nearest_time_delta_s=_time_delta(t, u),
               power_pct=power, drop_pct=drop,
               peak_pct=100*abs(row['peak_C']-baseline['peak_C'])/(baseline['peak_C']-ambient),
               probe_errors_pct=probes, steady_field_pct=float(frame_errors[0]),
               steady_probes_pct=float(100*np.max(abs(data['steady']-ref['steady']) /
                                                   np.maximum(abs(ref['steady']), 1.e-20))),
               worst_field_pct=float(np.max(frame_errors[1:])), field_max_K=float(np.max(delta[1:])))
    if 'mixed_final' in ref:
        err['mixed_final_pct'] = float(100*np.max(abs(ref['mixed_final']-data['mixed_final'])) /
                                       np.max(abs(ref['mixed_final'])))
    return err


def check(row, errors, expected):
    diag = row['rom']
    require(diag and diag['kind'] == 'coupled' and diag['active'] and diag['status'] in expected, str(diag))
    require(diag['rank'] > 0 and 0 <= diag['max_relative_residual'] <= 1.e-4, str(diag))
    if diag['status'] == 'built':
        require(diag['full_solves'] > 0 and diag['reduced_solves'] == 0, str(diag))
    else:
        require(diag['reduced_solves'] > 0, str(diag))
    for k, value in errors.items():
        if k.endswith('_pct'):
            require(np.all(np.asarray(value) <= 1.), f'{k} exceeds 1%: {value}')


def strip(mixed=False):
    d, cfg = fixture()
    cfg.update(action='coupled', thermal_mode='smart' if mixed else 'board',
               current_A=5., alpha_per_K=.00393, auto_time_step=True)
    d.update(runMode='pulse', heat=.1, cool=0., steps=4, fields=True, snapshotStep=.02,
             sources=[[f'Q{i}', 1, 2.+3*i, 5., 1., 1., .02] for i in range(6)],
             probes=[[f'P{i}', 1, 2.+3*i, 5., 1., 1.] for i in range(6)])
    if mixed:
        d.update(hybrid_primary=True, auto_hybrid=True, hybrid_quality='fast', mixed_backend='direct')
    return d


class CoupledROM(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        env = patch.dict(os.environ, PCB_THERMAL_NATIVE_64BIT='1', PCB_THERMAL_ROM_CACHE_DIR=temp.name,
                         PCB_THERMAL_ROM_CACHE_MIB='16', PCB_THERMAL_ROM_DISK_MIB='32')
        env.start()
        self.addCleanup(env.stop)
        self.addCleanup(cache.clear)
        cache.clear()

    def exercise(self, project, *statuses):
        baseline, ref = measure(project, False)
        self.assertIsNone(baseline['rom'])
        for expected in statuses:
            row, data = measure(project, True)
            errors = compare(baseline, ref, row, data, project['ambient'])
            check(row, errors, expected)
        return row

    def test_current_and_operator_changes(self):
        d = strip()
        warm = self.exercise(d, ('built',), ('hit', 'extended'))
        self.assertEqual(warm['rom']['cache'], 'memory')
        cache.clear()
        self.assertEqual(self.exercise(d, ('hit', 'extended'))['rom']['cache'], 'disk')
        d['electrical']['current_A'] = 4.
        changed = self.exercise(d, ('hit', 'extended'))
        self.assertLess(changed['copper_W'], warm['copper_W'])
        self.assertLess(changed['drop_mV'], warm['drop_mV'])
        d['top'] += 3.
        self.exercise(d, ('built',))
        d['cp'] += 20.
        self.exercise(d, ('built',))

    def test_gerber_setup_isolation(self):
        from verify_submodel import _gerber_rect, _make_outline_gerber, _wrap_gerber
        d = strip()
        d.update(runMode='steady', edge=dict(name='edge.gko', text=_make_outline_gerber(
            [(0, 0), (20, 0), (20, 10), (0, 10)])))
        foil = _wrap_gerber([_gerber_rect(.1, .1, 19.9, 9.9)])
        d['files'] = [dict(name=name, text=foil) for name in ('top.gtl', 'bottom.gbl')]
        el = d['electrical']
        del el['rects']
        for port, x in zip(el['ports'], (1., 19.)):
            port.update(x_mm=x, w_mm=.4)
        el['thermal_rom'] = dict(enabled=True)
        with patch.dict(os.environ, PCB_THERMAL_ROM_CACHE_MIB='128'):
            self.assertFalse(engine.run(d)['thermal_rom']['setup_reused'])
            for amps in (4., 5.):
                el['current_A'] = amps
                reference = engine.run(dict(d, electrical=dict(el, thermal_rom={})))
                warm = engine.run(d)
                self.assertTrue(warm['thermal_rom']['setup_reused'])
                np.testing.assert_allclose(warm['steady'], reference['steady'], rtol=.01)
                self.assertAlmostEqual(warm['electrical']['copper_W'],
                                       reference['electrical']['copper_W'], places=6)
            # Recheck masks and attachments on any port or artwork change.
            el['ports'][0]['x_mm'] = 1.5
            self.assertFalse(engine.run(d)['thermal_rom']['setup_reused'])
            d['files'][0]['text'] = _wrap_gerber([_gerber_rect(.1, .1, 4., 9.9)])
            with self.assertRaises(ValueError):
                engine.run(d)

    def test_high_local_thermal_resistance(self):
        # A 50 µW load on the weakly connected third node adds about 250 K.
        # The global residual and net heat balance alone miss that hotspot.
        e = 1.e-7
        K = csr_matrix([[1.01+e, -.01, -e], [-.01, 1.01, 0.], [-e, 0., 2*e]])
        C = np.ones(3)
        cold = coupled_rom._Session()
        cold.start(K, C)
        cold.learn(np.linalg.solve(K.toarray(), [1., 0., 0.]))
        cold.publish()
        warm = coupled_rom._Session()
        warm.start(K, C)
        self.assertTrue(warm.warm)
        rhs = np.array([1., 0., 5.e-5])
        guess = warm.model.solve(rhs)
        residual = K @ guess - rhs
        self.assertAlmostEqual(np.linalg.norm(residual)/np.linalg.norm(rhs), 6.12e-5, delta=1.e-7)
        self.assertLess(abs(residual.sum()), 1.e-12)
        self.assertGreater(np.linalg.solve(K.toarray(), rhs)[2] - guess[2], 249.)
        self.assertIsNone(warm.predict(K, rhs))
        self.assertEqual(warm.diag['rejected'], 1)
        self.assertEqual(warm.diag['reduced_solves'], 0)

    def test_invalid_reduced_solution(self):
        d = strip()
        baseline, reference = measure(d, False)
        measure(d, True)
        solve = OnlineBasis.solve
        calls = []

        def corrupt(model, *args, **kwargs):
            x = solve(model, *args, **kwargs)
            # Adjacent identical interior strip cells. Equal and opposite
            # changes can preserve the global balance while violating local energy conservation.
            x[87] += 1.
            x[88] -= 1.
            calls.append(True)
            return x

        with patch.object(OnlineBasis, 'solve', corrupt):
            row, data = measure(d, True)
        self.assertTrue(calls)
        self.assertGreater(row['rom']['rejected'], 0)
        self.assertEqual(row['rom']['reduced_solves'], 0)
        self.assertGreater(row['rom']['full_solves'], 0)
        compare(baseline, reference, row, data, d['ambient'])
        for key in ('fields', 'steady', 'z', 'history'):
            np.testing.assert_allclose(data[key], reference[key], rtol=1.e-8, atol=1.e-9)

    def test_variable_conductivity_bypasses_basis(self):
        d = strip()
        measure(d, True)
        puts = cache.cache_info()['puts']
        d['nonlinear'].update(enabled=True, copperK=dict(enabled=True, level=1))
        baseline, ref = measure(d, False)
        row, data = measure(d, True)
        self.assertEqual(row['rom']['status'], 'fallback')
        self.assertEqual(row['rom']['reduced_solves'], 0)
        self.assertEqual(cache.cache_info()['puts'], puts)
        compare(baseline, ref, row, data, d['ambient'])
        np.testing.assert_allclose(data['fields'], ref['fields'], atol=1.e-8, rtol=0.)

    def test_near_limit_recomputes_full_trajectory(self):
        original = strip()
        trained, _ = measure(original, True)
        puts = cache.cache_info()['puts']
        for limit in ('temperature', 'voltage'):
            with self.subTest(limit=limit):
                d = deepcopy(original)
                if limit == 'temperature':
                    d['nonlinear']['tLimitC'] = trained['peak_C'] + .1
                else:
                    d['electrical']['drop_limit_mV'] = trained['drop_mV']*1.005
                baseline, ref = measure(d, False)
                row, data = measure(d, True)
                self.assertGreater(row['rom']['reduced_solves'], 0)
                self.assertEqual(row['rom']['status'], 'fallback')
                self.assertFalse(row['rom']['active'])
                self.assertEqual(row['passes'], 2)
                self.assertEqual(cache.cache_info()['puts'], puts)
                compare(baseline, ref, row, data, d['ambient'])
                for key in ('fields', 'steady', 'z', 'history'):
                    np.testing.assert_allclose(data[key], ref[key], rtol=1.e-8, atol=1.e-9)

    def test_steady_and_table_power_feedback(self):
        d = strip()
        table = [[25., .02], [45., .021], [90., .023]]
        d.update(recordPowerHistory=True, runMode='steady', nonlinear=dict(
            enabled=True, powerModels={'Q0': dict(kind='power_table', enabled=True,
                                                  tempNode='Pad', tRef=25., powerTable=table)}))
        full = engine.run(deepcopy(d))
        d['electrical']['thermal_rom'] = dict(enabled=True)
        cold = engine.run(deepcopy(d))
        self.assertEqual(cold['thermal_rom']['status'], 'built')
        repeat = engine.run(deepcopy(d))
        self.assertGreater(repeat['thermal_rom']['reduced_solves'], 0)
        actual = repeat['nonlinear_log']['table_feedback']['Q0']
        self.assertGreater(actual['power_W'], .02)
        self.assertAlmostEqual(actual['power_W'], np.interp(actual['temperature_C'], *zip(*table)), 10)
        np.testing.assert_allclose(repeat['steady'], full['steady'], rtol=.01)
        # Switch to a pulse on the same network. A steady basis has to grow.
        d['runMode'] = 'pulse'
        d['electrical'].pop('thermal_rom')
        row = self.exercise(d, ('extended',))
        self.assertGreater(row['rom']['rejected'], 0)
        self.assertGreater(row['rom']['rank'], repeat['thermal_rom']['rank'])

    def test_unconverged_preliminary_solve_is_not_cached(self):
        d = strip()
        d['nonlinear'].update(enabled=True, maxIter=2)
        d['electrical']['thermal_rom'] = dict(enabled=True)
        puts = cache.cache_info()['puts']
        result = engine.run(d)
        self.assertFalse(result['nonlinear_log']['steady_reference']['converged'])
        self.assertFalse(result['thermal_rom']['active'])
        self.assertEqual(cache.cache_info()['puts'], puts)

    def test_restart_on_numerical_failure(self):
        d = strip()
        baseline, ref = measure(d, False)
        measure(d, True)
        original = coupled_rom._Session.predict

        def fail_after_accepting_one(session, *args, **kwargs):
            if session.diag['reduced_solves']:
                raise ValueError('failed Picard iteration')
            return original(session, *args, **kwargs)

        with patch.object(coupled_rom._Session, 'predict', fail_after_accepting_one):
            row, data = measure(d, True)
        self.assertEqual(row['rom']['status'], 'fallback')
        self.assertEqual(row['rom']['reduced_solves'], 1)
        self.assertGreater(row['rom']['review_overhead_s'], 0)
        compare(baseline, ref, row, data, d['ambient'])
        np.testing.assert_allclose(data['z'], ref['z'], atol=1.e-9)

    def test_roundoff_tail_does_not_pollute_the_next_slope(self):
        from adaptive_time import ThermalClock
        clock = ThermalClock({})
        y = np.array([0.])
        clock.accepted(y, y+.01, .01, False, projected=True)
        clock.accepted(y+.01, y+.01+1.e-11, 1.e-14, False, projected=True)
        self.assertEqual(clock.previous_dt, 1.e-14)
        self.assertEqual(clock.stats['projected_tail_secants'], 1)
        clock.accepted(y+.01+1.e-11, y+.02, .01, False, projected=True)
        self.assertEqual(clock.stats['steps'], 3)
        self.assertEqual(clock.stats['over_target'], 0)
        self.assertLess(clock.stats['max_indicator_K'], 1.e-9)

    def test_mixed_automatic_clock(self):
        mixed_primary._worker.last = None
        self.addCleanup(setattr, mixed_primary._worker, 'last', None)
        self.exercise(strip(True), ('built',), ('hit', 'extended'))


if __name__ == '__main__':
    unittest.main()
