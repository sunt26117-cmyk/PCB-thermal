"""Numerical and input-boundary checks for finite-window board stimuli."""
import math

import numpy as np
from scipy.signal import sawtooth

from signal_integrity.stimulus import generate


DC = {'kind': 'dc', 'value': -.4}
PERIODIC = {'frequency_kHz': 1000., 'phase_deg': 90., 'amplitude': 2., 'offset': -.5}
NOISE = {'kind': 'noise', 'seed': 743, 'interval_ns': 7., 'amplitude': .3, 'offset': -.1}


def sample(voltage, current=DC, duration=2013., step=10.):
    out = generate({'stimulus': {'voltage': voltage, 'current': current}}, duration, step)
    for t, y in out.values():
        assert t[0] == 0 and t[-1] == duration and np.all(np.diff(t) > 0)
        assert y.shape == t.shape and np.isfinite(y).all() and np.isfinite(t).all()
    return out


def periodic():
    query = np.linspace(0., 2013., 8021)
    angle = 2 * np.pi * (query / 1000. - .25)
    for kind, shape in [('sine', np.sin(angle)), ('triangle', sawtooth(angle, width=.5)),
                        ('sawtooth', sawtooth(angle, width=.985))]:
        spec = dict(PERIODIC, kind=kind)
        if kind == 'sawtooth':
            spec['reset_pct'] = 1.5
        for step in (.1, 100.):
            waves = sample(spec, step=step)
            signal = np.interp(query, *waves['voltage'])
            np.testing.assert_allclose(signal, -.5 + 2. * shape, atol=.0025 if kind == 'sine' else 2e-12)
            np.testing.assert_array_equal(waves['current'][1], [-.4, -.4])
            np.testing.assert_allclose([min(waves['voltage'][1]), max(waves['voltage'][1])], [-2.5, 1.5])


def independent_pwm():
    spec = dict(kind='pwm', low=-2., high=3., phase_deg=-90., frequency_kHz=1000.,
                duty_pct=30., rise_ns=20., fall_ns=50.)
    v, i = sample(spec, dict(spec, frequency_kHz=2000., phase_deg=0.), duration=1200.).values()
    np.testing.assert_allclose(np.interp([0, 50, 75, 100, 750, 760, 770, 1200], *v),
                               [3, 3, .5, -2, -2, .5, 3, -2])
    np.testing.assert_allclose(np.interp([0, 10, 20, 150, 175, 200, 500, 1200], *i),
                               [-2, .5, 3, 3, .5, -2, -2, -2])
    for bad in [dict(spec, rise_ns=301.), dict(spec, fall_ns=701.), dict(spec, low=math.nan)]:
        try:
            sample(bad)
        except ValueError:
            continue
        raise AssertionError(bad)


def recorded():
    spec = {'kind': 'pwl', 'points': [[-10., -.5], [15., 2.], [101., -1.], [200., .1]]}
    v, i = sample(spec, {'kind': 'pwl', 'points': [[10., 1.], [80., -2.]]}, duration=150.).values()
    np.testing.assert_allclose(v[0], [0., 15., 101., 150.])
    np.testing.assert_allclose(v[1], [.5, 2., -1., -1 + 49 * 1.1 / 99])
    np.testing.assert_allclose(i[0], [0., 10., 80., 150.])
    np.testing.assert_allclose(i[1], [1., 1., -2., -2.])
    for times, expected in [([-20., -10.], 1.), ([200., 210.], 0.)]:
        t, y = sample({'kind': 'pwl', 'points': list(zip(times, [0., 1.]))}, duration=100.)['voltage']
        np.testing.assert_array_equal(y, [expected, expected])


def noise():
    t, y = sample(NOISE, duration=123.)['voltage']
    full_t, full_y = sample(NOISE, duration=162., step=1.)['voltage']
    np.testing.assert_allclose(t[:-1], np.arange(0., 123., 7.))
    np.testing.assert_allclose(y, np.interp(t, full_t, full_y))
    again = sample(NOISE, duration=123.)['voltage'][1]
    np.testing.assert_array_equal(again, y)
    assert not np.array_equal(sample(dict(NOISE, seed=744), duration=123.)['voltage'][1], y)
    assert np.all(y >= -.4) and np.all(y <= .2)


def invalid():
    for spec in [None, {}, {'kind': 'dc', 'value': True}, dict(NOISE, seed=1.5),
                 dict(NOISE, seed=-1), dict(NOISE, interval_ns=0.), dict(NOISE, amplitude=-1),
                 dict(NOISE, interval_ns=1e-6), dict(NOISE, offset=1e5), dict(NOISE, amplitude=math.nan),
                 dict(PERIODIC, kind='sine', frequency_kHz=1e5),
                 dict(PERIODIC, kind='sawtooth', reset_pct=0.),
                 {'kind': 'pwl', 'points': [[0, 1]] * 8193},
                 {'kind': 'pwl', 'points': [[0, 1], [0, 2]]},
                 {'kind': 'pwl', 'points': [[0, 1], [2, math.inf]]},
                 {'kind': 'pwl', 'points': [['0', 1], [2, 9]]}]:
        try:
            sample(spec)
        except ValueError:
            continue
        raise AssertionError(spec)


if __name__ == '__main__':
    periodic()
    independent_pwm()
    recorded()
    noise()
    invalid()
    print('Board stimulus shapes, independent channels, PWL endpoints, reproducibility and limits passed.')
