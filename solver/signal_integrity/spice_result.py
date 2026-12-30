"""Read a real ngspice batch rawfile and measure before reducing plot samples."""
import math

import numpy as np

from .spice_spectrum import spectrum


_MAX_ROWS = 1_000_000
_MAX_BYTES = 64 * 1024**2
_PLOT_BUCKETS = 1536


def read_raw(path, nodes, duration):
    """Accept exactly one complete transient plot, regardless of vector order."""
    invalid = 'ngspice 瞬态输出不完整或无效，请检查收敛、步长及电路连接'
    if not path.is_file() or not 0 < path.stat().st_size <= _MAX_BYTES:
        raise ValueError('ngspice 未生成瞬态结果或输出超过 64 MiB')
    with path.open('rb') as stream:
        fields, vectors = {}, []
        for _ in range(64):
            line = stream.readline(1024).strip().lower()
            if line == b'binary:':
                break
            if b'variables' in fields:
                tokens = line.split()
                if len(tokens) != 3 or tokens[0] != str(len(vectors)).encode():
                    raise ValueError(invalid)
                vectors.append(tokens[1])
            else:
                key, _, value = line.partition(b':')
                fields[key] = value.strip()
        else:
            raise ValueError(invalid)
        expected = [b'time', *(f'v({node})'.encode() for node in nodes)]
        width = len(expected)
        count = fields.get(b'no. points', b'')
        if (fields.get(b'plotname') != b'transient analysis' or fields.get(b'flags') != b'real'
                or fields.get(b'no. variables') != str(width).encode()
                or sorted(vectors) != sorted(expected) or not count.isdigit()
                or not 2 <= int(count) <= _MAX_ROWS):
            raise ValueError(invalid)
        n = int(count)
        if path.stat().st_size-stream.tell() != 8*width*n:
            raise ValueError(invalid)
        values = np.fromfile(stream, dtype='=f8', count=n*width)
    if values.size != n*width or not np.all(np.isfinite(values)):
        raise ValueError(invalid)
    data = values.reshape(n, width)
    traces = [data[:, vectors.index(name)] for name in expected]
    time = traces[0]
    time *= 1e9
    if (time[0] != 0 or not np.all(np.diff(time) > 0)
            or not math.isclose(time[-1], duration, rel_tol=1e-10) or time[-2] >= duration):
        raise ValueError(invalid)
    time[-1] = duration
    for signal in traces[1:]:
        signal *= 1e3
        if not np.all(np.isfinite(signal)):
            raise ValueError(invalid)
    return traces


def _above(time, y, limit):
    """Positive excursion duration and first crossing, linearly interpolated."""
    above = y > limit
    if not above.any():
        return 0., None
    edges = np.flatnonzero(above[1:] != above[:-1])
    crossings = time[edges] + ((limit-y[edges])/(y[edges+1]-y[edges]))*(time[edges+1]-time[edges])
    cuts = np.r_[time[0], crossings, time[-1]]
    widths = np.diff(cuts)
    start = 0 if above[0] else 1
    return float(np.sum(widths[start::2])), float(cuts[start])


def _axis(time, signals, sample):
    # Keep extrema of each signal in each index bucket. Dense solver samples
    # clustered around fast events retain additional local detail.
    size = len(time)
    if size <= 2*_PLOT_BUCKETS*len(signals):
        axis = time
    else:
        width = math.ceil(size/_PLOT_BUCKETS)
        offsets = np.arange(0, size, width)
        indices = [[0, size-1]]
        for y in signals:
            buckets = np.pad(y, (0, len(offsets)*width-size), mode='edge').reshape(-1, width)
            indices.extend([offsets+buckets.argmin(axis=1), offsets+buckets.argmax(axis=1)])
        axis = time[np.unique(np.concatenate(indices))]
    return np.union1d(axis, sample)


def _metrics(time, y, axis, receiver):
    limit, sample = receiver['limit_mV'], receiver['sample_ns']
    high, low = [_above(time, values, limit) for values in (y, -y)]
    first = min((x for _, x in (high, low) if x is not None), default=None)
    peak = np.argmax(np.abs(y))
    return dict(action='waveform', engine='ngspice', name=receiver['name'], periodic=False,
                period_ns=float(time[-1]), time_ns=axis.tolist(), total_mV=np.interp(axis, time, y).tolist(),
                sample_ns=sample, sample_mV=float(np.interp(sample, time, y)),
                min_mV=float(y.min()), max_mV=float(y.max()), peak_abs_mV=abs(float(y[peak])),
                peak_ns=float(time[peak]), peak_mV=float(y[peak]), first_exceeded_ns=first,
                over_limit_ns=min(float(time[-1]), high[0]+low[0]), contributions=[],
                tau_ns=None, settling_1pct_ns=None, warnings=[])


def summarize(traces, sources, receivers, duration, step, compare):
    time = traces[0]
    warnings = [
        'ngspice 从零时刻给定激励的直流工作点开始，统计整个有限时窗，未预热到周期稳态。'
        '激励由电压和电流波形给定，未从器件负载反求。',
        '所有源同时激励，结果为接收端相对参考地的总扰动，不分解单源和单项贡献。'
        '峰值取原始求解点，采样与越限时长按点间线性插值，请减小最大步长并复核收敛。'
    ]
    result = dict(action='waveform', engine='ngspice', multi=True, sources=sources,
                  periodic=False, period_ns=duration, duration_ns=duration, step_ns=step,
                  raw_points=len(time), mixed_frequency=len({s['frequency_kHz'] for s in sources}) > 1,
                  warnings=warnings, receivers=[])
    baseline = dict(result, receivers=[]) if compare else None
    count = 2 if compare else 1
    for i, receiver in enumerate(receivers):
        signals = traces[1+i*count:1+(i+1)*count]
        axis = _axis(time, signals, receiver['sample_ns'])
        for response, y in zip((result, baseline), signals):
            channel = _metrics(time, y, axis, receiver)
            if response is result:
                channel['spectrum'] = spectrum(time, y, step)
            response['receivers'].append(channel)
    if any(len(row['time_ns']) < len(time) for row in result['receivers']):
        warnings.append('显示及导出的时间轴已压缩，保留局部峰谷与采样点，统计使用全部求解点。')
    return result, baseline
