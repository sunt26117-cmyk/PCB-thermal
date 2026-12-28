"""Small production regressions for absolute power schedules and relative PWM."""
import numpy as np

import engine
import submodel
from physics_nonlinear import eval_component_powers
from verify_submodel import _base_payload


def payload(rated, nonlinear=True, mode='multistage'):
    d = _base_payload(width=20, height=10, cu=[35, 35], cell=1, run_mode=mode, steps=4)
    d.update(fields=False, sources=[['Q', 1, 10, 5, 4, 4, rated]], probes=[['P', 1, 10, 5, 1, 1]],
             multistage=[dict(t=t, powers={'Q': p}) for t, p in [(0., 0.), (.1, 1.), (.6, 0.)]],
             nonlinear=dict(enabled=nonlinear, powerModels={'Q': dict(enabled=True, kind='alpha', alpha=0.)}),
             recordPowerHistory=True)
    return d


def verify_absolute():
    peaks = []
    local = []
    for rated in (0., 1e-12, 1.):
        for enabled in (False, True):
            d = payload(rated, enabled)
            result = engine.run(d)
            peaks.append(result['transient_board_peak_C'])
            if enabled:
                powers = np.asarray(result['nonlinear_log']['step_powers_W'])[:, 0]
                np.testing.assert_allclose(np.diff(result['t']) @ powers, .5)
                np.testing.assert_equal(powers[-1], 1.)
            sub = submodel.run_submodel(d, margin_mm=2., fine_cell_mm=.5, bidirectional_power=enabled)
            local.append(sub['max_end_board_C'])
            waves = sub['_local_res']['seg_waveforms']
            np.testing.assert_allclose(sum(np.diff(t) @ p[1:, 0] for t, p in waves.values()), .5)
    for temperatures in (peaks, local):
        assert temperatures[0] > 30.
        np.testing.assert_allclose(temperatures, temperatures[0], atol=1e-6)
    print('Absolute schedule, 0.5 J. Global and local peaks (C)', peaks, local)


def verify_models():
    for model, expected in [(dict(kind='alpha', p0=7., alpha=.01), 2.2),
                            (dict(kind='beta', p0=7., beta=.05), 2.5),
                            (dict(kind='mos_split', pCond=3., pSw=1., alpha=.02), 2.3),
                            (dict(kind='mos_split', pCond=0., alpha=.02), 2.4),
                            (dict(enabled=False), 2.)]:
        for watts in (0., 2.):
            power, _, _ = eval_component_powers(payload(0.)['sources'], {'Q': model},
                                                np.array([35.]), np.ones((1, 1)), {}, 25.,
                                                scheduled_W=[watts])
            np.testing.assert_allclose(power, [expected if watts else 0.])


def verify_periodic():
    for period, expected in ((.2, [2., .5]), (.001, [1.25])):
        d = payload(0., mode='periodic')
        d['nonlinear']['powerModels']['Q']['p0'] = 1.
        d['periodic'] = dict(period_s=period, cycles=1, duty_pct=50., duration_s=.2,
                             peak_scale=2., valley_scale=.5)
        result = engine.run(d)
        powers = np.asarray(result['nonlinear_log']['step_powers_W'])[:, 0]
        np.testing.assert_allclose(np.diff(result['t']) @ powers, .25)
        sub = submodel.run_submodel(d, margin_mm=2., fine_cell_mm=.5, bidirectional_power=True)
        waves = sub['_local_res']['seg_waveforms']
        assert len(waves) == len(expected)
        for i, watts in enumerate(expected):
            np.testing.assert_allclose(waves[i][1], watts)


def verify_pulse():
    d = payload(0., mode='pulse')
    d.update(heat=.2, cool=.1)
    d['nonlinear']['powerModels']['Q']['p0'] = 1.5
    result = engine.run(d)
    powers = np.asarray(result['nonlinear_log']['step_powers_W'])[:, 0]
    np.testing.assert_allclose(np.diff(result['t']) @ powers, .3)
    np.testing.assert_equal(powers[-1], 0.)


if __name__ == '__main__':
    verify_models()
    verify_absolute()
    verify_periodic()
    verify_pulse()
    print('Scheduled powers passed')
