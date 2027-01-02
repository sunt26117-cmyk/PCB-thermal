"""Finite-record spectra, then optional live ngspice + pinned GroundTruth."""
import argparse
import time
from unittest.mock import patch

import numpy as np

from signal_integrity import peec_record as record, peec_model
from verify_si_board_transient import api, settings
from verify_si_peec import coupon, verified


def source():
    # Synthetic uniform LTspice-style samples. V and I have independent axes.
    def channel(step, dc, a, b):
        t = np.arange(0, 200+step, step)
        y = dc+a*np.cos(2*np.pi*.115*t+.3)+b*np.cos(2*np.pi*.175*t-.7)
        return dict(kind='pwl', points=np.column_stack((t, y)).tolist())
    return dict(voltage=channel(.25, 3., 1., 2.), current=channel(.5, -.25, -.8, .6))


def config(multi=False):
    cfg = settings(multi)
    cfg.update(engine='ngspice', periodic=False, duration_ns=200., step_ns=.1)
    for row in cfg['sources']:
        row['stimulus'] = source()
    return cfg


def spectral():
    cfg = config(True)
    cfg['sources'][1]['stimulus']['current'] = dict(kind='dc', value=-2.)
    notes = []
    a, b = record.spectra(cfg, notes)
    assert a['resolution_Hz'] == b['resolution_Hz'] == 5e6
    assert len(b['frequencies']) == 1 and b['frequencies'][0]['current_real_A'] == -2
    frames = a['frequencies']
    assert [f['frequency_Hz'] for f in frames] == [0., 115e6, 175e6]
    np.testing.assert_allclose([frames[0]['current_real_A'], frames[0]['voltage_real_V']], [-.25, 3.])
    for frame, amp, voltage, phase in zip(frames[1:], [-.8, .6], [1., 2.], [.3, -.7], strict=True):
        # Known linear interpolation response at an integer Fourier bin.
        for key, unit, gain, step in [('current', 'A', amp, .5), ('voltage', 'V', voltage, .25)]:
            expected = gain*np.exp(1j*phase)*np.sinc(frame['frequency_Hz']*step*1e-9)**2
            actual = complex(frame[key+'_real_'+unit], frame[key+'_imag_'+unit])
            np.testing.assert_allclose(actual, expected, atol=1e-12)
            np.testing.assert_allclose(frame[key+'_phase_deg'], np.angle(expected, deg=True))
            np.testing.assert_allclose(frame[key+'_peak_'+unit], abs(expected))
    assert '|I| #1' in frames[1]['selected_by'] and '|ωI| #1' in frames[2]['selected_by']
    assert '|V| #1' in frames[2]['selected_by']
    # Independent Gauss-Legendre quadrature, including an endpoint discontinuity.
    t = np.array([0., 2**-18, 1.25, 3., 4.5, 7., 8.])
    y = np.array([2., 4., -1., 3., 5., -2., .4])
    n = np.arange(15)
    u, weights = np.polynomial.legendre.leggauss(64)
    expected = np.zeros(len(n), complex)
    for left, right in zip(t, t[1:]):
        x = left + (1+u)*(right-left)/2
        expected += (np.exp(-2j*np.pi*n[:, None]*x/8) @ (weights*np.interp(x, t, y)))*(right-left)/16
    for shift in (0., 1e6):
        np.testing.assert_allclose(record.coefficients((t+shift, y), n), expected, atol=1e-13)
        np.testing.assert_allclose(record.coefficients((t+shift, -y), n), -expected, atol=1e-13)
    print('PASS dual tones, signed DC, independent axes, nonuniform PWL, origin, reversal')


def guards():
    cfg = config()
    stim = cfg['sources'][0]['stimulus']
    stim['current'] = dict(kind='pwl', points=[[0., -1.], [200., 1.]])
    notes = []
    with np.testing.assert_raises_regex(ValueError, '电流频点'):
        record.spectra(cfg, notes)
    assert any('采样不足' in s for s in notes) and any('端点' in s for s in notes)
    stim['current'] = dict(kind='dc', value=0.)
    with np.testing.assert_raises_regex(ValueError, '电流频点'):
        record.spectra(cfg, [])
    stim['current'] = dict(kind='pwl', points=[[1., 1.], [200., 2.]])
    with np.testing.assert_raises_regex(ValueError, '未覆盖'):
        record.spectra(cfg, [])
    stim['current'] = dict(kind='pwl', points=[[-80., 1.], [20., 1.], [100., 2.], [200., 1.]])
    assert record.spectra(cfg, [])[0]['current']['last_bin'] == 0
    stim['current'] = dict(kind='noise', amplitude=1., offset=0., interval_ns=.25, seed=42)
    observed = record.spectra(cfg, [])[0]
    assert len(observed['frequencies']) == 8
    assert observed['current']['last_Hz'] == 5e8
    with patch.object(record, 'MAX_PRODUCTS', 2400):
        assert record.spectra(cfg, [])[0]['current']['last_bin'] == 2
    # A voltage-dominant bin outside the first eight current maxima still wins a slot.
    i = np.arange(14, 0, -1).astype(complex)
    v = np.zeros_like(i)
    v[13] = 1j
    assert 13 in [f['harmonic'] for f in record._select(v, i, 1e6, [])]
    i[13] = 0
    notes = []
    assert 13 not in [f['harmonic'] for f in record._select(v, i, 1e6, notes)]
    assert any('无可用同频电流' in n for n in notes)
    print('PASS sparse, uncovered, zero current, per-source solve, integration and frequency caps')


def live():
    data, cfg = coupon(), config()
    old = api(data, cfg)
    cfg['peec'] = dict(mode='replace', mesh_mm=.2)
    with patch.object(peec_model, 'backend', side_effect=ImportError('missing')) as unavailable:
        rejected = api(data, cfg)
        assert not unavailable.called and '不允许替换' in rejected['warnings'][0]
        cfg['peec']['mode'] = 'preview'
        missing = api(data, cfg)
        assert 'missing' in missing['warnings'][0]
        for result in [missing, rejected]:
            assert result['waveform'] == old['waveform'] and result['peec']['status'] == 'fallback'
            assert not result['peec']['applied']
    start = time.perf_counter()
    preview = api(data, cfg)
    elapsed = time.perf_counter()-start
    assert preview['waveform'] == old['waveform'] and preview['matrix'] == old['matrix']
    frames = verified(preview, False)
    assert len(frames) == 3
    assert preview['peec']['drives'][0]['current']['limit_Hz'] == 250e6
    for frame in frames:
        current = complex(frame['current_real_A'], frame['current_imag_A'])
        total = 0j
        for row in [*frame['layers'], frame['cut']]:
            actual = complex(row['actual_real_A'], row['actual_imag_A'])
            prefix = 'branch' if row is frame['cut'] else 'cut'
            unit = complex(row[prefix+'_real_A'], row[prefix+'_imag_A'])
            np.testing.assert_allclose(actual, unit*current)
            total += actual
        np.testing.assert_allclose(total, current, rtol=1e-4)
    mixed = config(True)
    mixed['peec'] = cfg['peec']
    mixed['sources'][1]['stimulus']['current'] = dict(kind='dc', value=-.2)
    multi = api(data, mixed)
    verified(multi, False)
    first, second = multi['peec']['drives']
    assert first['resolution_Hz'] == second['resolution_Hz'] == 5e6
    assert len(first['frequencies']) == 3 and len(second['frequencies']) == 1
    assert second['frequencies'][0]['current_real_A'] == -.2
    print(f'PASS preview, signed cut KCL, unchanged transient, fallback; {elapsed:.3f} s with extraction reuse')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--live', action='store_true')
    args = parser.parse_args()
    spectral()
    guards()
    if args.live:
        live()
