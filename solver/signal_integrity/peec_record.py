"""Finite-window series for the PWL sources actually sent to ngspice."""
import math

import numpy as np

from . import spice
from .ground import _check

MAX_BIN = 4096
MAX_PRODUCTS = 8_000_000  # per channel, before chunking
MAX_FRAMES = 8
SAMPLES_PER_PERIOD = 8


def coefficients(wave, bins):
    """Integral x(t) exp(-2πj n(t-t0)/T) dt/T, for integer bins.

    On [-1,1] each segment is mean + half_delta*u. Its two kernels
    are sinc(x) and j*sinc'(x), x = π n dt/T (unnormalized sinc).
    Remove the constant offset before integrating AC to reduce cancellation.
    """
    t, y = wave
    span = t[-1]-t[0]
    dt = np.diff(t)/span
    mid = (t[:-1]-t[0])/span + dt/2
    avg = (y[:-1]+y[1:])/2
    dc = float(np.sum(dt*avg))
    half = np.diff(y)/2
    bins = np.asarray(bins)
    out = np.empty(len(bins), dtype=complex)
    chunk = max(1, 65536//len(dt))
    for start in range(0, len(bins), chunk):
        n = bins[start:start+chunk, None]
        x = np.pi*n*dt
        small = x < .01
        denom = np.where(small, 1., x)
        derivative = (np.cos(x)-np.sin(x)/denom)/denom
        u = x[small]
        derivative[small] = u*(-1/3 + u*u*(1/30-u*u/840))
        kernel = (avg-dc)*np.sinc(n*dt) + 1j*half*derivative
        out[start:start+len(n)] = np.sum(dt*kernel*np.exp(-2j*np.pi*n*mid), axis=1)
    out[bins == 0] = dc
    return out


def _channel(spec, wave, duration, label, notes):
    t, y = wave
    kind = spec['kind']
    gap = float(np.max(np.diff(t)))
    if kind == 'pwl':
        raw = np.array(spec['points'])[:, 0]
        _check(raw[0] <= 0 and raw[-1] >= duration - 4*math.ulp(duration),
               f'{label} TXT 未覆盖 0 至 {duration:g} ns，不能用端点保持补足 PEEC 记录')
        # A segment clipped at a window edge retains its original sampling gap.
        gap = float(np.max(np.diff(raw)[(raw[:-1] < duration) & (raw[1:] > 0)]))
    if kind == 'noise':
        gap = max(gap, spec['interval_ns'])
    # Defined piecewise-linear corners are not digitizer samples.
    sampled = kind in ('pwl', 'sine', 'noise')
    df = 1e9/duration
    limit = min(5e8, 1e9/(SAMPLES_PER_PERIOD*gap)) if sampled else 5e8
    last = math.floor(limit/df)
    cap = min(MAX_BIN, max(0, MAX_PRODUCTS//(len(t)-1)-1))
    if last > cap:
        notes.append(f'{label} 达到积分预算，仅扫描前 {cap} 个正频格')
    last = min(last, cap)
    if last < 1:
        notes.append(f'{label} 时窗或采样不足，无可用交流频格')
    if abs(y[-1]-y[0]) > 1e-8*max(1e-15, float(np.max(abs(y)))):
        notes.append(f'{label} 端点不闭合，周期延拓的跳变会产生泄漏和虚假高频')
    if np.all(y == y[0]):
        c = np.zeros(last+1, dtype=complex)
        c[0] = y[0]
    else:
        c = coefficients(wave, np.arange(last+1))
    # Single-sided complex peak phasors, with signed mean at bin zero.
    c[1:] *= 2
    # Suppress roundoff-only paths, retaining a tighter tolerance for DC.
    scale = np.max(abs(y))
    if abs(c[0]) <= 8*np.finfo(float).eps*scale:
        c[0] = 0
    c[1:] = np.where(abs(c[1:]) <= 1e-11*scale, 0, c[1:])
    return c, dict(kind=kind, max_gap_ns=gap if sampled else None, limit_Hz=limit,
                   last_bin=last, last_Hz=last*df, dc=float(c[0].real))


def _phasor(c, prefix, unit):
    return {prefix+'_real_'+unit: float(c.real), prefix+'_imag_'+unit: float(c.imag),
            prefix+'_peak_'+unit: float(abs(c)),
            prefix+'_phase_deg': float(np.angle(c, deg=True)) if c else None}


def _select(v, i, df, notes):
    # Interleave maxima so both channels and both edge metrics get a turn.
    # At a fixed T, multiplying by n ranks identically to multiplying by ω.
    ranks = []
    for name, values in [('I', i), ('V', v)]:
        mag = abs(values)
        mag[0] = 0
        for title, score in [(name, mag), ('ω'+name, mag*np.arange(len(mag)))]:
            order = np.argsort(-score, kind='stable')
            if not score[order[0]]:
                continue
            best = int(order[0])
            if name == 'V' and (best >= len(i) or not i[best]):
                notes.append(f'|{title}| 峰 {best*df:g} Hz，V {mag[best]:.6g} V ∠ '
                             f'{np.angle(v[best], deg=True):.6g}°，无可用同频电流，不生成回流')
            ranks.append((title, [int(h) for h in order if score[h] and h < len(i) and i[h]][:MAX_FRAMES]))
    selected = {0: ['DC']} if i[0] else {}
    for j in range(MAX_FRAMES):
        for title, order in ranks:
            if j < len(order) and (len(selected) < MAX_FRAMES or order[j] in selected):
                selected.setdefault(order[j], []).append(f'|{title}| #{j+1}')
    frames = []
    for h, reasons in sorted(selected.items()):
        frame = dict(harmonic=h, frequency_Hz=h*df, selected_by=reasons, **_phasor(i[h], 'current', 'A'))
        if h < len(v):
            frame.update(_phasor(v[h], 'voltage', 'V'))
        frames.append(frame)
    return frames


def spectra(cfg, warnings):
    duration, _, inputs = spice._prepare(cfg)
    df = 1e9/duration
    records = []
    for src, (voltage, current, _) in zip(cfg['sources'], inputs, strict=True):
        specs = src.get('stimulus') or dict.fromkeys(('voltage', 'current'), {'kind': 'pwm'})
        notes = []
        v, vm = _channel(specs['voltage'], voltage, duration, 'V', notes)
        i, im = _channel(specs['current'], current, duration, 'I', notes)
        frames = _select(v, i, df, notes)
        if not frames:
            notes.append('无有效电流，不显示回流路径')
        elif not any(f['harmonic'] for f in frames):
            notes.append('无可用交流电流，仅预览带符号直流')
        if any('voltage_peak_V' not in f for f in frames):
            notes.append('部分电流频点超出电压扫描范围，不推算对应电压')
        warnings.extend(f"{src['name']} · {note}" for note in notes)
        records.append(dict(duration_ns=duration, resolution_Hz=df, voltage=vm, current=im,
                            frequencies=frames))
    _check(any(r['frequencies'] for r in records), '没有可用的电流频点')
    return records
