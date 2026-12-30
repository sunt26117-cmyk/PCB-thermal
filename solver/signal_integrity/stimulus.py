"""Finite-window PWL voltage and current for the board transient circuit.

All times are nanoseconds. Positive phase delays a periodic signal. Voltage
and current retain separate axes so a measured edge is never rounded to the
other channel's samples or the circuit integrator's output grid.
"""
import math

import numpy as np

from .waveform import _number, _Pulse


MAX_POINTS = 8192
MAX_LEVEL = 1e5
MAX_TIME = 1e12


def _count(count):
    if count > MAX_POINTS:
        raise ValueError(f'每个激励通道最多 {MAX_POINTS} 个折点，请缩短时窗、增大噪声间隔或截取所需记录')


def _clip(times, values, duration):
    # Include both ends exactly even for records that begin before the trigger
    # or stop partway through the circuit simulation.
    interior = (times > 0) & (times < duration)
    _count(int(np.count_nonzero(interior)) + 2)
    endpoints = np.interp([0., duration], times, values)
    return np.r_[0., times[interior], duration], np.r_[endpoints[0], values[interior], endpoints[1]]


def _record(spec, duration):
    points = spec.get('points')
    if not isinstance(points, list) or len(points) < 2:
        raise ValueError('PWL 至少需要两个时间和幅值点')
    _count(len(points))
    for pair in points:
        if (not isinstance(pair, (list, tuple)) or len(pair) != 2 or
                any(type(x) not in (int, float) for x in pair) or
                not -MAX_TIME <= pair[0] <= MAX_TIME or not -MAX_LEVEL <= pair[1] <= MAX_LEVEL):
            raise ValueError('PWL 须含有限的时间（ns）与对应的 V 或 A 数值，且在允许范围内')
    times, values = np.asarray(points, dtype=float).T
    if np.any(np.diff(times) <= 0):
        raise ValueError('PWL 时间须严格递增，请检查记录顺序和重复点')
    return _clip(times, values, duration)


def pwm_points(pulse, duration):
    # Include the previous cycle for phase-wrapped high levels and ramps.
    cycles = math.ceil(duration/pulse.period)
    if cycles*4 > MAX_POINTS-2:
        raise ValueError('PWM 周期数过多，请缩短仿真时长')
    corners = [(0., 0.), (pulse.rise, pulse.amplitude),
               (pulse.width, pulse.amplitude), (pulse.width+pulse.fall, 0.)]
    points = [(0., pulse.at(0.)[0])]
    eps = 8*math.ulp(duration)
    for k in range(-1, cycles):
        for dt, level in corners:
            t = pulse.delay + k*pulse.period + dt
            if t-points[-1][0] > eps and t < duration-eps:
                points.append((t, level))
    points.append((duration, pulse.at(duration)[0]))
    return np.asarray(points).T


def _periodic(spec, kind, amplitude, offset, duration, step):
    period = 1e6 / _number(spec, 'frequency_kHz', .001, 1e5)
    delay = (_number(spec, 'phase_deg', -360, 360) % 360) * period / 360
    if kind == 'sine':
        # Align the mesh to the extrema. Refining the circuit step can also
        # refine the sine approximation, within a bounded number of knots/cycle.
        divisions = 128 if step < period / 64 else 64
        spacing = period / divisions
        corners = [0.]
    else:
        width = .5 if kind == 'triangle' else 1. - _number(spec, 'reset_pct', .01, 99.99) / 100.
        spacing = period
        corners = [0., width * period]

    pieces = [np.array([0., duration])]
    for corner in corners:
        origin = delay + corner
        first = math.floor(-origin / spacing)
        last = math.ceil((duration - origin) / spacing)
        # One extra candidate at each end is discarded below.
        _count(max(0, last - first - 1))
        grid = origin + np.arange(first, last + 1) * spacing
        # Avoid floating point artifacts when an endpoint is also a knot.
        tolerance = 4 * math.ulp(max(period, duration))
        pieces.append(grid[(grid > tolerance) & (grid < duration - tolerance)])
    times = np.unique(np.concatenate(pieces))
    _count(len(times))
    cycle = np.remainder((times - delay) / period, 1.)
    if kind == 'sine':
        shape = np.sin(2 * np.pi * cycle)
    else:
        shape = np.where(cycle < width, -1 + 2 * cycle / width, 1 - 2 * (cycle - width) / (1 - width))
    return times, offset + amplitude * shape


def _channel(spec, duration, step):
    if not isinstance(spec, dict):
        raise ValueError('缺少通道配置')
    kind = spec.get('kind')
    if kind == 'dc':
        value = _number(spec, 'value', -MAX_LEVEL, MAX_LEVEL)
        return np.array([0., duration]), np.array([value, value])
    if kind == 'pwm':
        low = _number(spec, 'low', -MAX_LEVEL, MAX_LEVEL)
        high = _number(spec, 'high', -MAX_LEVEL, MAX_LEVEL)
        period = 1e6 / _number(spec, 'frequency_kHz', .001, 1e5)
        delay = (_number(spec, 'phase_deg', -360., 360.) % 360.) * period / 360.
        width = period * (_number(spec, 'duty_pct', .001, 99.999) / 100.)
        rise = _number(spec, 'rise_ns', .001, period)
        fall = _number(spec, 'fall_ns', .001, period)
        if rise > width or fall > period - width:
            raise ValueError('PWM 边沿超出对应的高、低电平时段')
        pulse = _Pulse(high - low, rise, fall, delay, width, period)
        t, y = pwm_points(pulse, duration)
        return t, y + low
    if kind == 'pwl':
        return _record(spec, duration)
    if kind not in ('noise', 'sine', 'triangle', 'sawtooth'):
        raise ValueError('激励类型无效')
    amplitude = _number(spec, 'amplitude', 0., MAX_LEVEL)
    offset = _number(spec, 'offset', -MAX_LEVEL, MAX_LEVEL)
    if amplitude + abs(offset) > MAX_LEVEL:
        raise ValueError('峰值幅度与偏置绝对值之和须在 100000 以内')
    if kind == 'noise':
        interval = _number(spec, 'interval_ns', 1e-6, MAX_TIME)
        seed = _number(spec, 'seed', 0, 2**32 - 1)
        if not seed.is_integer():
            raise ValueError('噪声种子须为整数')
        count = math.ceil(duration / interval) + 1
        _count(count)
        times = np.arange(count) * interval
        rng = np.random.Generator(np.random.PCG64(int(seed)))
        values = offset + amplitude * rng.uniform(-1., 1., count)
        return _clip(times, values, duration)
    return _periodic(spec, kind, amplitude, offset, duration, step)


def generate(source, duration_ns, step_ns):
    """Return {voltage: (ns, V), current: (ns, A)} in native numeric units."""
    window = {'duration_ns': duration_ns, 'step_ns': step_ns}
    duration = _number(window, 'duration_ns', 1e-6, MAX_TIME)
    step = _number(window, 'step_ns', 1e-6, duration)
    stimulus = source.get('stimulus') if isinstance(source, dict) else None
    if not isinstance(stimulus, dict):
        raise ValueError('请指定电压和电流激励')
    channels = {}
    for key, title in [('voltage', '电压'), ('current', '电流')]:
        try:
            channels[key] = _channel(stimulus.get(key), duration, step)
        except ValueError as error:
            raise ValueError(f'{title}激励：{error}') from error
    return channels
