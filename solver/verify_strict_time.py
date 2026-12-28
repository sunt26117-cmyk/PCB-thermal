"""Small CPU quadtree pulse regressions for opt-in curvature rejection."""
from unittest.mock import patch

import numpy as np

import engine
import progress
from adaptive_time import ThermalClock
from nonlinear_step import PicardStepper
from pcbthermal import memory
from verify_adaptive import coupled_payload
from verify_via_history import fixture


def switching_board():
    d = fixture(mesh='smart')
    d.update(width=9., cu=[35, 35], fields=False, heat=.05, cool=.01, recordPowerHistory=True)
    cfg = d['electrical']
    cfg.update(transient_backend='cpu', auto_time_step=True, reject_over_target=True,
               drop_limit_mV=18., adaptive_mesh=dict(max_level=2))
    second = cfg['additional_networks'][0]
    second['current_profile'] = [dict(time_s=0., scale=0.), dict(time_s=.023, scale=1.)]
    for row in cfg['rects'] + cfg['via_arrays']:
        row.update(x_mm=4.5)
        if 'layer' in row:
            row.update(w_mm=9., layer=min(2, row['layer']))
    for row in cfg['ports'] + second['ports']:
        row.update(x_mm=min(8.95, row['x_mm']), layer=min(2, row['layer']))
    return d


def device_board():
    d, cfg = coupled_payload(True, 'pulse')
    d.update(fields=False, heat=.04, cool=.015, recordPowerHistory=True)
    cfg.update(thermal_mode='smart', transient_backend='cpu', auto_time_step=True,
               reject_over_target=True, rise_limit_K=.3, current_A=9.)
    return d


def physical_state(stepper):
    load = stepper.joule
    return (load.last_power, load.last_drop, load.peak, load.board_peak, load.drop, load.margin,
            load.first, load.hotspot, load.tracker.substeps_accepted, load.tracker.first,
            len(load.power_history), len(load.via_recorder.data['samples']) if load.via_recorder else 0,
            *(stepper.log.get(k) for k in ('steps', 'iterations', 'max_iterations', 'peak_C',
              'peak_time_s', 'max_balance_W', 'max_residual_W', 'worst_step', 'stop_reason')))


def dc_cache(stepper):
    c = stepper.joule.circuit
    return tuple(value for rail in getattr(c, 'members', (c,)) for value in
                 (rail._factor, rail._last_voltage, rail._last_resistance, rail._fixed))


def checked(d, segments):
    attempt = ThermalClock._attempt
    rejections = []
    published = []
    update = progress.update

    def watch(clock, stepper, before, start, dt, scale, startup):
        old = physical_state(stepper)
        cache = dc_cache(stepper)
        history = clock.slope, clock.previous_dt, clock.suggested
        result = attempt(clock, stepper, before, start, dt, scale, startup)
        if result[0] is None:
            assert physical_state(stepper) == old
            assert all(x is y for x, y in zip(cache, dc_cache(stepper)))
            assert all(x is y for x, y in zip(history, (clock.slope, clock.previous_dt, clock.suggested)))
            assert stepper._pending_accept is None and stepper._warm is None
            rejections.append((start, dt))
        return result

    def record(**kwargs):
        if 'sim_time_s' in kwargs and 'accepted_steps' in kwargs:
            published.append(kwargs['sim_time_s'])
        update(**kwargs)

    with patch.object(ThermalClock, '_attempt', watch), patch.object(progress, 'update', record), \
            progress.progress_scope(lambda event: None):
        r = engine.run(d)
    e = r['electrical']
    nl = r['nonlinear_log']
    log = nl['transient']
    stats = log['auto_time_step']
    assert e['resolved'] and e['substeps_accepted'] == log['steps']
    assert log['steps'] == stats['steps'] + segments
    assert stats['rejected'] == len(rejections) > 0
    assert stats['attempts'] == stats['steps'] + stats['rejected']
    assert stats['rejected_iterations'] > 0 and stats['startup_checks'] >= segments
    assert stats['max_indicator_K'] <= stats['target_K'] < stats['max_rejected_indicator_K']
    assert stats['over_target'] == 0 and log['max_balance_W'] < 1.e-7
    assert stats['steps'] == len(r['t'])-1 == len(nl['step_powers_W'])
    assert np.all(np.diff(r['t']) > 0)
    np.testing.assert_allclose(published, r['t'][1:], atol=1.e-13, rtol=0)
    assert abs(r['t'][-1] - (d['heat'] + d['cool'])) < 1.e-13
    assert abs(e['copper_W'] - e['projected_W']) < 1.e-10
    print('accepted peak C', e['peak_C'], 'event', e['first_exceeded'], 'clock', stats, flush=True)
    return r


def switching():
    r = checked(switching_board(), 3)
    e = r['electrical']
    assert .023 in r['t'] and .05 in r['t']
    assert e['first_exceeded']['constraint'] == 'drop' and e['first_exceeded']['time_s'] == .023
    samples = e['via_history']['samples']
    assert [s['time_s'] for s in samples] == r['t']
    for sample in samples:
        current = sample['vias'][0]['peak_A']
        assert (current > 0.) == (.023 < sample['time_s'] <= .05)


def injected_failures():
    original = PicardStepper._step
    injected = []

    def interfere(stepper, before, start, dt, scale, boundary, forced, depth, weight):
        args = before, start, dt, scale, boundary, forced, depth, weight
        if not injected and weight == 1. and stepper._pending_accept:
            # The first BE half has already converged. Force the second one
            # to exhaust its two Picard iterations and roll BOTH back.
            injected.append('picard')
            with patch.object(stepper, 'cfg', dict(stepper.cfg, maxIter=2, tolT=-1.)):
                return original(stepper, *args)
        result = original(stepper, *args)
        if len(injected) == 1 and weight == .5 and not stepper._probing:
            injected.append('cn')
            # This fictitious hot state would set both the event and the peak
            # if an uncommitted callback or a log escaped.
            result[0][:] += 80.
            stepper.log.update(peak_C=105., max_balance_W=10., stop_reason='injected')
            stepper.joule.circuit._fixed = object()
        return result

    d = device_board()
    with patch.object(PicardStepper, '_step', interfere):
        r = checked(d, 2)
    assert injected == ['picard', 'cn']
    log = r['nonlinear_log']['transient']
    assert 'stop_reason' not in log and log['auto_time_step']['rejected_picard'] == 1
    d.update(steps=20)
    d['electrical'].update(auto_time_step=False, reject_over_target=False)
    ref = engine.run(d)
    actual, expected = r['electrical'], ref['electrical']
    assert 'auto_time_step' not in ref['nonlinear_log']['transient']
    assert actual['first_exceeded']['constraint'] == 'temperature'
    assert abs(actual['first_exceeded']['time_s'] - expected['first_exceeded']['time_s']) < .005
    assert abs(actual['peak_C']-expected['peak_C']) < .01
    assert abs(actual['max_drop_mV']-expected['max_drop_mV']) < .005
    np.testing.assert_allclose(r['z'][-1], ref['z'][-1], atol=.01, rtol=0)
    print('fixed reference', len(ref['t'])-1, 'steps, peak C', expected['peak_C'],
          'event s', expected['first_exceeded']['time_s'])


def guards():
    def refuses(d, word):
        try:
            engine.run(d)
        except ValueError as exc:
            assert word in str(exc), exc
            return
        raise AssertionError(word)

    for changes in (dict(auto_time_step=False), dict(transient_backend='gpu'), dict(thermal_mode='board')):
        d = device_board()
        d['electrical'].update(changes)
        refuses(d, '曲率超标拒步')
    d = device_board()
    d['nonlinear'] = dict(enabled=True, autoNaturalConv=True)
    refuses(d, '曲率超标拒步')
    # A saved electrical option must not block an unrelated thermal-only run.
    d = device_board()
    d['electrical']['enabled'] = False
    assert engine.run(d)['runMode'] == 'pulse'
    budget = memory.check_desktop_budget

    def no_room(stage, *args, **kwargs):
        return (False, {}) if stage == 'time_rollback' else budget(stage, *args, **kwargs)

    with patch.object(memory, 'check_desktop_budget', no_room):
        refuses(device_board(), '回滚超出内存预算')
    with patch.object(ThermalClock, 'max_attempts', 1):
        refuses(device_board(), '试算次数上限')
    with patch.object(ThermalClock, 'target', 1.e-15), patch.object(ThermalClock, 'max_halvings', 1):
        refuses(device_board(), '连续减半')


if __name__ == '__main__':
    switching()
    injected_failures()
    guards()
    print('curvature rejection OK, peak RSS bytes', memory.peak_rss_bytes())
