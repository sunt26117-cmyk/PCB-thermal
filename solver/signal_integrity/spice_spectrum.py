"""Finite-record amplitude spectrum of an adaptively sampled ngspice trace."""
import math

import numpy as np
from scipy.fft import rfft


_MAX_RAW = 1_000_000  # same limit as spice_result.read_raw
_MAX_INTERVALS = 65536
_MAX_DISPLAY = 4096


def _bin_means(time, signal, grid, gaps):
    """Exact area of the piecewise-linear trace in each uniform time bin.

    A narrow pulse entirely between grid samples still contributes its area.
    Integrating before sampling also suppresses folding of high frequencies.
    """
    area = np.empty_like(signal)
    area[0] = 0.
    np.cumsum((signal[:-1] + signal[1:]) * .5 * gaps, out=area[1:])
    left = np.searchsorted(time, grid, side='right') - 1
    np.clip(left, 0, len(time) - 2, out=left)
    at_grid = np.interp(grid, time, signal)
    integral = area[left] + .5 * (signal[left] + at_grid) * (grid - time[left])
    return np.diff(integral) / np.diff(grid)


def _display(magnitudes):
    if len(magnitudes) <= _MAX_DISPLAY:
        return np.arange(len(magnitudes))
    # Report actual bins. Never average away a narrow spectral line or move a
    # peak to its bucket midpoint. The dominant bin is always among these.
    bounds = np.linspace(0, len(magnitudes), _MAX_DISPLAY + 1, dtype=int)
    return np.array([a + np.argmax(magnitudes[a:b]) for a, b in zip(bounds[:-1], bounds[1:])])


def spectrum(time_ns, total_mV, max_step_ns, *, full=False):
    """Return positive kHz bins and coherent single-sided peak amplitudes, mV."""
    out = dict(available=False, reason='', window='Hann', frequency_kHz=[], amplitude_mV=[],
               dominant_kHz=None, dominant_mV=None, resolution_kHz=None, bandwidth_kHz=None,
               sample_count=0, resample_ns=None, bin_count=0)
    time, volts = np.asarray(time_ns, dtype=float), np.asarray(total_mV, dtype=float)
    if (time.ndim != 1 or time.size != volts.size or volts.ndim != 1 or time.size > _MAX_RAW or
            not np.isfinite(time).all() or not np.isfinite(volts).all() or
            not isinstance(max_step_ns, (int, float, np.number)) or
            not math.isfinite(max_step_ns) or max_step_ns <= 0):
        return dict(out, reason='采样时间、波形或最大步长无效')
    if len(time) < 17:
        return dict(out, reason='频谱至少需要 17 个原始时间点')
    gaps = np.diff(time)
    duration = float(time[-1] - time[0])
    if (gaps <= 0).any() or not math.isfinite(duration):
        return dict(out, reason='频谱时间轴须严格递增且时窗有限')

    # The largest raw gap, not the smallest adaptive startup step, bounds
    # coverage across the whole window. Also respect the user-set solver step.
    intervals = min(_MAX_INTERVALS, int(duration / max(float(gaps.max()), max_step_ns)))
    out['resolution_kHz'] = 1e6 / duration
    if intervals < 16:
        return dict(out, reason='最大采样间隔或求解步长过大，请缩小最大步长或延长仿真时窗')
    size = 4 * intervals
    bins = intervals // 8
    out.update(resample_ns=duration / size, sample_count=size, bin_count=bins,
               bandwidth_kHz=bins * out['resolution_kHz'])

    lo, hi = float(volts.min()), float(volts.max())
    center = .5 * lo + .5 * hi
    scale = max(abs(hi - center), abs(lo - center))
    if scale <= 8 * np.finfo(float).eps * max(abs(lo), abs(hi)):
        return dict(out, reason='波形为直流或交流变化低于数值分辨率')
    # Center first so a large DC level cannot degrade the integrals. Scaling
    # also bounds intermediate FFT values independently of the trace's units.
    normalized = (volts - center) / scale
    grid = np.linspace(time[0], time[-1], size + 1)
    if np.any(np.diff(grid) <= 0):
        return dict(out, reason='当前时窗的等距采样间隔超出时间轴分辨率')
    y = _bin_means(time, normalized, grid, gaps)
    window = np.hanning(size + 1)[:-1]  # periodic Hann
    transform = rfft((y - y.mean()) * window)
    bin_id = np.arange(1, bins + 1)
    # DC and Nyquist are both excluded. Correct the Hann coherent gain, the
    # negative-frequency mirror, and the uniform bin's small aperture loss.
    amplitude = np.abs(transform[1:bins + 1]) * (2 / window.sum()) / np.sinc(bin_id / size)
    peak = int(np.argmax(amplitude))
    if amplitude[peak] <= 1e-12:
        return dict(out, reason='有效频带内未分辨出交流分量')
    amplitude *= scale
    if not np.isfinite(amplitude).all():
        return dict(out, reason='频谱幅值超出数值范围')
    # Paired traces share the full raw time axis. Keep all <=8192 actual
    # bins for both, never align independently decimated display peaks.
    selected = slice(None) if full else _display(amplitude)
    freq = bin_id * out['resolution_kHz']
    return dict(out, available=True, frequency_kHz=freq[selected].tolist(), amplitude_mV=amplitude[selected].tolist(),
                dominant_kHz=float(freq[peak]), dominant_mV=float(amplitude[peak]))
