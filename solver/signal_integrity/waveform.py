"""Signed PWM crosstalk at a lumped receiver, solved analytically between edges.

Time in ns, disturbance in mV, aggressor in V/A. The receiving input sees R
to a displaced reference and Cin to the measurement reference. Optional Rf
splits the line into two nodes, with Cf on either side and distributed Cm. The reference shift includes a
signed current return term and an oriented mutual EMF. All terms load the
same receiver. Normal signal response is subtracted by linearity.
"""
import math
from dataclasses import dataclass


def _number(cfg, field, lo, hi):
    value = cfg.get(field)
    if (type(value) not in (float, int) or not lo <= value <= hi
            or not math.isfinite(value)):
        raise ValueError(f'{field} 请输入 {lo:g} 至 {hi:g} 的有限数值')
    return float(value)


def _ramp(x):
    """Fraction of the final change of a ramp seen at t=x*tau."""
    if x < .001:
        return x*(.5 + x*(-1/6 + x*(1/24 + x*(-1/120 + x/720))))
    return 1. + math.expm1(-x)/x


@dataclass(frozen=True)
class _Pulse:
    amplitude: float
    rise: float
    fall: float
    delay: float
    width: float
    period: float

    def corners(self):
        return [(self.delay + u) % self.period
                for u in (0., self.rise, self.width, self.width+self.fall)]

    def at(self, t):
        u = (t-self.delay) % self.period
        if u < self.rise:
            return self.amplitude*(u/self.rise), self.amplitude/self.rise
        if u < self.width:
            return self.amplitude, 0.
        if u < self.width+self.fall:
            return self.amplitude*((self.width+self.fall-u)/self.fall), -self.amplitude/self.fall
        return 0., 0.


@dataclass(frozen=True)
class _Span:
    start: float
    stop: float
    tau: float
    drive: tuple
    slope: float

    def response(self, state, elapsed):
        x = elapsed/self.tau
        a = -math.expm1(-x)
        # Avoid subtracting two large, nearly equal terms on long quiet spans.
        rem = math.exp(-x)
        c, m, r = self.drive
        return (rem*state[0] + a*c, rem*state[1] + a*m,
                math.fsum((rem*state[2], a*r, self.slope*elapsed*_ramp(x))))

def _crossing(function, left, right, level):
    rising = function(left) < level
    for _ in range(84):
        mid = (left+right)*.5
        if mid == left or mid == right:
            break
        if (function(mid) < level) == rising:
            left = mid
        else:
            right = mid
    return (left+right)*.5


def _poles(resistance, cin, caps, rf, cf, loading, side):
    """Return (tau_ns, mV per V/ns, gain from reference EMF) for each pole.

    The receiving line has two nodes: source -- R -- A -- Rf -- B. CmA
    couples to A, CmB to B. Input Cin is always at B. With Ca,Cb the total
    shunt loads (including the respective mutual capacitors), the denominator
    is 1 + s*(R Ca + (R+Rf) Cb) + s² R Rf Ca Cb. The numerator is
    E + Va'*(R CmA + (R+Rf) CmB + s R Rf Ca CmB), in consistent SI units.
    """
    ma, mb = caps
    if not rf:
        return [(resistance*(cin+sum(loading)+cf)*.001, resistance*(ma+mb), 1.)]
    ca = loading[0] + (cf if side == 'source' else 0.)
    cb = loading[1] + cin + (cf if side == 'input' else 0.)
    a, b = resistance*ca*.001, (resistance+rf)*cb*.001
    gain = resistance*ma + (resistance+rf)*mb
    if not ca:
        return [(b, gain, 1.)]
    # Positive poles. Avoid subtracting nearly equal numbers to find the fast pole.
    difference = math.hypot(a-b, 2*resistance*math.sqrt(ca*cb)*.001)
    slow = (a+b+difference)*.5
    fast = a*rf*cb*.001/slow
    # If this time scale cannot be resolved even at the minimum edge duration,
    # combine the coincident response points. Do not divide by a subnormal tau.
    if fast < 1e-24:
        return [(slow, gain, 1.)]
    front = a*rf*mb
    return [(slow, (slow*gain-front)/difference, slow/difference),
            (fast, (front-fast*gain)/difference, -fast/difference)]


def _settling(poles):
    # Normal signal step, ideal aggressor held fixed, at the receiver node.
    def remaining(t):
        return math.fsum(g*math.exp(-t/tau) for tau, _, g in poles)
    return _crossing(remaining, 0., poles[0][0]*16, .01)


def _extrema(modes, length):
    # Output derivative equals a constant plus one or two decaying exponentials.
    # Its derivative can change sign at most once, so one split brackets every
    # possible interior extremum. Explicit roots also catch very narrow peaks.
    data = []
    for span, state in modes:
        initial = (math.fsum(span.drive)-math.fsum(state))/span.tau
        data.append((span.tau, initial, span.slope))
    if all(slope == 0 for _, _, slope in data):
        if len(data) != 2 or data[0][1]*data[1][1] >= 0:
            return []
        (slow, a, _), (fast, b, _) = data
        dt = (math.log(abs(b))-math.log(abs(a)))/(1/fast-1/slow)
        return [dt] if 0 < dt < length else []

    def derivative(t):
        return math.fsum(initial*math.exp(-t/tau)-slope*math.expm1(-t/tau)
                         for tau, initial, slope in data)
    cuts = [0., length]
    if len(data) == 2:
        (slow, a, c), (fast, b, d) = data
        if (c-a)*(d-b) < 0:
            dt = (math.log(abs((d-b)/fast))-math.log(abs((c-a)/slow)))/(1/fast-1/slow)
            if 0 < dt < length:
                cuts.insert(1, dt)
    return [_crossing(derivative, a, b, 0.) for a, b in zip(cuts, cuts[1:])
            if derivative(a)*derivative(b) < 0]


def _cycle(poles, breaks, voltage, current, mutual, transfer, periodic):
    spans = []
    for left, right in zip(breaks, breaks[1:]):
        mid = .5*(left+right)
        _, dv = voltage.at(mid)
        i0, di = current.at(mid)
        common = transfer*(i0-di*(mid-left))
        spans.append([_Span(left, right, tau, (c*dv, k*1000*mutual*di, k*common),
                            k*transfer*di) for tau, c, k in poles])
    states = [(0., 0., 0.) for _ in poles]
    if periodic:
        for spans_at_t in spans:
            states = [s.response(y, s.stop-s.start) for s, y in zip(spans_at_t, states)]
        for j, (tau, _, _) in enumerate(poles):
            ratio = voltage.period/tau
            gain = -math.expm1(-ratio)
            c, m, r = states[j]
            if ratio < 1.:
                # Integrals of dV/dt and dI/dt over a full period are zero.
                # Subtract that DC term analytically before dividing by the
                # small cycle decay. Common impedance has real DC, so retain it.
                terms = []
                for row in spans:
                    span = row[j]
                    u = (span.stop-span.start)/tau
                    v = (voltage.period-span.stop)/tau
                    weight = u*(math.expm1(-v)-math.exp(-v)*_ramp(u))
                    terms.append((weight*span.drive[0], weight*span.drive[1]))
                c, m = map(math.fsum, zip(*terms))
            states[j] = (c/gain, m/gain, r/gain)
    for spans_at_t in spans:
        modes = list(zip(spans_at_t, states))
        yield modes
        states = [s.response(y, s.stop-s.start) for s, y in modes]


def _channels(modes, elapsed):
    rows = [span.response(state, elapsed) for span, state in modes]
    if len(rows) == 1:
        return rows[0]
    return tuple(math.fsum(row[k] for row in rows) for k in range(3))


def _trace(modes, length, limit, metrics, left):
    def value(t):
        return math.fsum(_channels(modes, t))
    turning = [0., *_extrema(modes, length), length]
    bounds = set(turning)
    for a, b in zip(turning, turning[1:]):
        x, y = value(a), value(b)
        for level in (-limit, limit):
            if min(x, y) < level < max(x, y):
                bounds.add(_crossing(value, a, b, level))
    bounds = sorted(bounds)
    for a, b in zip(bounds, bounds[1:]):
        if abs(value((a+b)*.5)) > limit:
            if metrics['first'] is None:
                metrics['first'] = left+a
            metrics['over'].append(b-a)
    return bounds


def _sum_modes(groups):
    """Superpose coefficients at common poles, before locating time extrema."""
    if len(groups) == 1:
        return groups[0]
    merged = []
    for column in zip(*groups):
        spans, states = zip(*column)
        first = spans[0]
        drive = tuple(map(math.fsum, zip(*(s.drive for s in spans))))
        span = _Span(first.start, first.stop, first.tau, drive, math.fsum(s.slope for s in spans))
        merged.append((span, tuple(map(math.fsum, zip(*states)))))
    return merged


def _named(cfg, field):
    rows = cfg.get(field)
    if not isinstance(rows, list) or not 1 <= len(rows) <= 6:
        raise ValueError('施扰源和接收端分别允许 1 到 6 路')
    names = set()
    for item in rows:
        name = item.get('name') if isinstance(item, dict) else None
        if (not isinstance(name, str) or not name.strip() or len(name) > 128
                or name.strip() in names):
            raise ValueError('各施扰源和接收端须有不重复的名称，最多 128 个字符')
        names.add(name.strip())
    return rows


def _excitation(src, period, periodic, multi):
    v = _number(src, 'swing_V', -1e5, 1e5)
    i = _number(src, 'current_A', -1e5, 1e5)
    width = period*(_number(src, 'duty_pct', .001, 99.999)/100)
    tr, tf, ir, jf = [_number(src, k, .001, period)
                      for k in ('rise_ns', 'fall_ns', 'current_rise_ns', 'current_fall_ns')]
    delay = _number(src, 'delay_ns', -period, period)
    if max(tr, ir) > width or max(tf, jf) > period-width:
        raise ValueError('边沿超出高电平或低电平时段，请核对频率、占空比和上升下降时间')
    if not periodic and not 0 <= delay <= period-width-jf:
        raise ValueError('单周期从静止开始，电流脉冲须完全落在本周期内。如需跨周期延迟请选择周期稳态')
    phase = (_number(src, 'phase_deg', -360, 360) % 360)*period/360 if multi else 0.
    return (_Pulse(v, tr, tf, phase, width, period),
            _Pulse(i, ir, jf, (phase+delay) % period, width, period))


def solve_waveform(cfg):
    """Solve one or several independent receiver networks with common-period PWM."""
    period = 1e6/_number(cfg, 'frequency_kHz', .001, 1e5)
    periodic = cfg.get('periodic', True)
    if type(periodic) is not bool:
        raise ValueError('periodic 必须为布尔值')
    multi = 'sources' in cfg or 'receivers' in cfg
    if multi and not periodic:
        raise ValueError('多路分析要求同频 PWM 周期稳态')
    sources = _named(cfg, 'sources') if multi else [cfg]
    receivers = _named(cfg, 'receivers') if multi else [cfg]
    if multi and any('frequency_kHz' in src for src in sources):
        raise ValueError('多路分析仅接受一个公共 PWM 频率')
    pulses = [_excitation(src, period, periodic, multi) for src in sources]
    times = set(t for pair in pulses for wave in pair for t in wave.corners())
    # Physically coincident edges can differ by a few ulps after phase shifts.
    breaks = [0.]
    eps = 4*math.ulp(period)
    for t in sorted(times):
        if t-breaks[-1] > eps and t < period-eps:
            breaks.append(t)
    breaks.append(period)
    if not multi:
        return _receiver(cfg, pulses, [], breaks, periodic)
    names = [s['name'] for s in sources]
    rows = []
    for receiver in receivers:
        row = _receiver(receiver, pulses, names, breaks, periodic)
        rows.append(dict(row, name=receiver['name']))
    return dict(action='waveform', multi=True, receivers=rows, period_ns=period,
                warnings=['各接收端独立计算，施扰源同频，正相位表示推迟。各路贡献保留所有支路的互容负载。',
                          '地电位差与互感按支路带符号叠加。若多路共用同一电流，须避免重复录入。'])


def _receiver(cfg, pulses, names, breaks, periodic):
    period = breaks[-1]
    links = cfg.get('couplings') if names else [cfg]
    if (not isinstance(links, list) or len(links) != len(pulses) or
            any(not isinstance(item, dict) for item in links)):
        raise ValueError('每个接收端须按源顺序提供一组完整的耦合参数')
    caps = []
    for link in links:
        cm = _number(link, 'cm_pF', 0, 1e6)
        ratio = _number(link, 'coupling_before_pct', 0., 100.)/100 if 'coupling_before_pct' in link else 1.
        caps.append((cm*ratio, cm*(1-ratio)))
    # Each source excites only its own capacitances but always sees the full
    # nodal loads. Summing single-source peaks or independently loaded traces
    # would lose both the relative timing and the charge sharing.
    loading = tuple(map(math.fsum, zip(*caps)))
    cin = _number(cfg, 'input_pF', 1e-5, 1e7)
    resistance = _number(cfg, 'receiver_ohm', 1e-4, 1e9)
    sample = _number(cfg, 'sample_ns', 0, period)
    limit = _number(cfg, 'limit_mV', 1e-9, 1e9)
    rf = _number(cfg, 'filter_ohm', 0., 1e7) if 'filter_ohm' in cfg else 0.
    cf = _number(cfg, 'filter_pF', 0., 1e7) if 'filter_pF' in cfg else 0.
    side = cfg.get('filter_cap_side', 'input')
    if side not in ('source', 'input'):
        raise ValueError('电容位置应为串阻的源侧或接收侧')
    filtered = bool(rf or cf)
    compare = 'filter_ohm' in cfg or 'filter_pF' in cfg
    def cycles(series_r, extra_c):
        items = []
        for link, (v, i), cap in zip(links, pulses, caps):
            poles = _poles(resistance, cin, cap, series_r, extra_c, loading, side)
            mutual = _number(link, 'mutual_nH', -1e6, 1e6)
            transfer = _number(link, 'transfer_mOhm', -1e6, 1e6)
            items.append(_cycle(poles, breaks, v, i, mutual, transfer, periodic))
        return zip(*items)

    poles = _poles(resistance, cin, caps[0], rf, cf, loading, side)
    base = _poles(resistance, cin, caps[0], 0., 0., loading, 'input')
    points, unfiltered, by_source = {}, {}, {}
    metrics = dict(over=[], first=None)
    before = dict(over=[], first=None)
    baseline = cycles(0., 0.)
    for groups in cycles(rf, cf):
        modes = _sum_modes(groups)
        start = modes[0][0].start
        end = modes[0][0].stop
        length = end-start
        refs = _sum_modes(next(baseline)) if filtered else modes
        bounds = _trace(modes, length, limit, metrics, start)
        if names:
            for group in groups:
                bounds.extend(_extrema(group, length))
        if filtered:
            bounds.extend(_trace(refs, length, limit, before, start))
        times = {start, end}
        times.update(start+x for x in bounds if 0 < x < length)
        times.update(start+length*(j/48) for j in range(1, 48))
        # One common axis, including both baseline and filtered peaks, crossing
        # times and the chosen sample instant. Dense near every fast transient.
        for tau in {s.tau for s, _ in modes+refs}:
            times.update(start+tau*(j/8) for j in range(1,129) if tau*(j/8) < length)
        if start <= sample <= end:
            times.add(sample)
        for t in times:
            points[t] = _channels(modes, t-start)
            if names:
                by_source[t] = [math.fsum(_channels(group, t-start)) for group in groups]
            if compare:
                unfiltered[t] = math.fsum(_channels(refs, t-start))
    if not filtered:
        before = metrics
    time = sorted(points)
    total = [math.fsum(points[t]) for t in time]
    peak = max(range(len(total)), key=lambda j: abs(total[j]))
    extra = {}
    if names:
        extra['contributions'] = []
        for j, name in enumerate(names):
            y = [by_source[t][j] for t in time]
            k = max(range(len(y)), key=lambda idx: abs(y[idx]))
            extra['contributions'].append(dict(name=name, signal_mV=y, peak_abs_mV=abs(y[k]),
                                                peak_ns=time[k], sample_mV=by_source[sample][j]))
    else:
        voltage, current = pulses[0]
        extra.update(drive_V=[voltage.at(t)[0] for t in time],
                     drive_A=[current.at(t)[0] for t in time])
    if compare:
        raw_peak = max(map(abs, unfiltered.values()))
        reduction = 100*(1-abs(total[peak])/raw_peak) if raw_peak > 0 else None
        extra.update(baseline_mV=[unfiltered[t] for t in time], baseline_peak_abs_mV=raw_peak,
                     baseline_sample_mV=unfiltered[sample],
                     baseline_first_exceeded_ns=before['first'],
                     baseline_over_limit_ns=min(period, math.fsum(before['over'])),
                     peak_reduction_pct=reduction,
                     baseline_settling_1pct_ns=_settling(base),
                     pole_ns=[p[0] for p in poles])
    warnings = [
        '集中参数线性估算，假定开关电压与换流电流为梯形波。未包含钳位、反射、频变损耗及板外回路。',
        '请核对输入或从局部截面带入的互容与回路互感。共阻项和互感项使用同一换流电流，注意参考端方向和重复计入。'
    ]
    if compare:
        warnings.append('两段互容按输入比例分配，电容对接收地。位置是电路节点，不依据板图距离自动推断寄生参数。')
        if not rf:
            warnings.append('串联阻值为零，A 与 B 为同一节点，分配互容或移动电容不会改变结果。')
        if _settling(poles) > min(min(p.width, period-p.width) for p, _ in pulses):
            warnings.append('正常信号阶跃的 1% 建立时间超过较短的高低电平时段，须另核对采样时序。')
    if abs(total[peak]) > 1000:
        warnings.append('扰动超过 1 V，请核对驱动能力和输入钳位，线性估算可能超出有效范围。')
    return dict(action='waveform', time_ns=time, total_mV=total,
                capacitive_mV=[points[t][0] for t in time],
                inductive_mV=[points[t][1] for t in time],
                common_mV=[points[t][2] for t in time],
                peak_abs_mV=abs(total[peak]), peak_mV=total[peak], peak_ns=time[peak],
                min_mV=min(total), max_mV=max(total), sample_mV=math.fsum(points[sample]),
                sample_ns=sample, period_ns=period, tau_ns=poles[0][0], periodic=periodic,
                settling_1pct_ns=_settling(poles), **extra,
                over_limit_ns=min(period, math.fsum(metrics['over'])), first_exceeded_ns=metrics['first'],
                warnings=warnings)
