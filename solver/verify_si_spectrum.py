"""Validate finite-window spectra against known line amplitudes and pulse areas."""
import json
import math

import numpy as np

from signal_integrity.spice_spectrum import spectrum


def analyze(time, signal, step):
    report = spectrum(time, signal, step)
    json.dumps(report, allow_nan=False)
    if report['available']:
        f, a = report['frequency_kHz'], report['amplitude_mV']
        assert len(f) == len(a) <= 4096
        assert 0 < f[0] <= f[-1] <= report['bandwidth_kHz']
        assert np.all(np.diff(f) > 0) and min(a) >= 0
        assert a[f.index(report['dominant_kHz'])] == report['dominant_mV'] == max(a)
    else:
        assert report['reason'] and not report['frequency_kHz'] and report['dominant_kHz'] is None
    return report


def lines():
    # Irregular solver points, nonzero start time and a large DC offset.
    rng = np.random.default_rng(1234)
    time = np.r_[0., np.cumsum(rng.uniform(.3, 1., 13000))]
    time = time[time < 8192.]
    time = np.r_[time, 8192.]
    phase = 2 * np.pi * time / 8192.
    signal = 2e6 + 3.2 * np.cos(56 * phase + .3) + .7 * np.sin(321 * phase)
    r = analyze(time + 4.5, signal, 1.)
    df = 1e6 / 8192
    assert r['resolution_kHz'] == df and r['dominant_kHz'] == 56 * df
    assert math.isclose(r['dominant_mV'], 3.2, rel_tol=.001)
    small = r['amplitude_mV'][r['frequency_kHz'].index(321 * df)]
    assert math.isclose(small, .7, rel_tol=.006), small
    # Window leakage for an off-bin sinusoid is expected. Frequency claims
    # cannot be more precise than the actual frequency grid.
    r = analyze(time, np.sin(56.3 * phase), 1.)
    assert abs(r['dominant_kHz'] / df - 56.3) <= .5
    assert .85 < r['dominant_mV'] < 1.


def narrow_pulse():
    # Both sides of this 0.04 ns triangular pulse fall between uniform FFT
    # samples. Sampling at grid centers would incorrectly report pure DC.
    time = np.union1d(np.arange(1025.), [512.04, 512.06, 512.08])
    y = np.zeros(len(time))
    y[time == 512.06] = 50.
    r = analyze(time, y, 1.)
    expected = 4 * (.04 * 50 / 2) / 1024.
    actual = r['amplitude_mV'][r['frequency_kHz'].index(5 * 1e6 / 1024)]
    assert math.isclose(actual, expected, rel_tol=1e-4), (actual, expected)


def folding():
    # Dense samples cover an oscillation almost exactly at the analysis grid
    # sampling rate. Taking point values there would fold a 4 mV tone onto
    # the valid 0.3 mV line. Time-area binning strongly rejects that alias.
    time = np.linspace(0., 512., 32769)
    phase = 2 * np.pi * time / 512.
    y = .3 * np.sin(32 * phase) + 4 * np.cos((2048 - 16) * phase)
    r = analyze(time, y, 1.)
    assert r['dominant_kHz'] == 32 * 1e6 / 512
    assert math.isclose(r['dominant_mV'], .3, rel_tol=.001)
    folded = r['amplitude_mV'][r['frequency_kHz'].index(16 * 1e6 / 512)]
    assert folded < .04


def paired():
    from signal_integrity.spice_result import summarize
    # Same adaptive output axis, two exact coherent tones through a known RC.
    t = np.linspace(0., 10000., 100001)
    w = 2*np.pi*np.array([.115, .175])
    waves = np.array([1., 1.12])[:, None]*np.exp(1j*w[:, None]*t)
    before = waves.real.sum(axis=0)
    after = (waves/(1+1j*w[:, None]*2.)).real.sum(axis=0)
    def compare(original):
        data, base = summarize([t, after, original], [], [dict(name='B', limit_mV=2., sample_ns=5.)],
                               10000., .1, True)
        return [r['receivers'][0]['spectrum'] for r in (data, base)]
    a, b = compare(before)
    assert a['frequency_kHz'] == b['frequency_kHz'] and len(a['frequency_kHz']) == 8192
    assert a['dominant_kHz'] == 115000 and b['dominant_kHz'] == 175000
    for freq, omega in zip([115000, 175000], w):
        i = a['frequency_kHz'].index(freq)
        ratio = a['amplitude_mV'][i]/b['amplitude_mV'][i]
        np.testing.assert_allclose(ratio, 1/abs(1+2j*omega), rtol=1e-6)
    filtered, zero = compare(np.zeros_like(t))
    assert filtered['available'] and not zero['available'] and '直流' in zero['reason']
    print('PASS full common bins, distinct peaks, RC attenuation and zero baseline')


def limits():
    time = np.arange(100001.)
    y = np.sin(2 * np.pi * 7777 * time / 100000.)
    r = analyze(time, y, .1)
    assert r['sample_count'] == 262144 and r['bin_count'] == 8192
    assert len(r['frequency_kHz']) == 4096 and r['dominant_kHz'] == 77770
    assert r['bandwidth_kHz'] <= 1e6 / (8 * max(np.diff(time)))

    sparse = np.r_[np.arange(101.), 200.]
    for times, values, step in [(sparse, np.sin(sparse), .01), (time, y, 10000.),
                                 (time[:12], y[:12], 1.), (time[:30], np.ones(30), 1.),
                                 (time[:40], np.full(40, 1e-17), 1.), (time[:20], y[:19], 1.),
                                 (time[:20][::-1], y[:20], 1.)]:
        assert not analyze(times, values, step)['available']
    # The effective bandwidth follows the less resolved span, even with a
    # cluster of very fast solver steps at the start.
    jitter = np.r_[np.arange(0, 1, .001), np.arange(1, 10000., 2)]
    r = analyze(jitter, np.sin(2 * np.pi * jitter / 100), .2)
    assert r['available'] and r['bandwidth_kHz'] <= 1e6 / (8 * 2)


if __name__ == '__main__':
    paired()
    lines()
    narrow_pulse()
    folding()
    limits()
    print('Finite-window amplitude, phases, sparse/DC rejection, anti-alias averaging and peak-preserving export passed.')
