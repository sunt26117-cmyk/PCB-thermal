"""Signed PWM crosstalk at a lumped receiver, solved analytically between edges.

Time in ns, disturbance in mV, aggressor in V/A. The receiving input sees R
to a displaced reference and Cin to the measurement reference. Optional Rf
splits the line into two nodes with separate shunt capacitors and distributed
Cm. The reference shift includes a signed current return term and an oriented
mutual EMF. All terms load the same receiver. Normal signal response is
subtracted by linearity.
"""
import math
from dataclasses import dataclass
from fractions import Fraction


_MAX_CYCLES = 1024
_MAX_RECEIVER_SPANS = 8192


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
                for u in (0, self.rise, self.width, self.width+self.fall)]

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


def _poles(resistance, cin, caps, rf, shunts, loading):
    """Return (tau_ns, mV per V/ns, gain from reference EMF) for each pole.

    The receiving line has two nodes: source -- R -- A -- Rf -- B. CmA
    couples to A, CmB to B. Input Cin is always at B. With Ca,Cb the total
    shunt loads (including the respective mutual capacitors), the denominator
    is 1 + s*(R Ca + (R+Rf) Cb) + s² R Rf Ca Cb. The numerator is
    E + Va'*(R CmA + (R+Rf) CmB + s R Rf Ca CmB), in consistent SI units.
    """
    ma, mb = caps
    if not rf:
        return [(resistance*(cin+sum(loading)+sum(shunts))*.001, resistance*(ma+mb), 1.)]
    ca = loading[0] + shunts[0]
    cb = loading[1] + cin + shunts[1]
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
        mid = (left+right)/2
        _, dv = voltage.at(mid)
        i0, di = current.at(mid)
        common = transfer*(i0-di*(mid-left))
        spans.append([_Span(left, right, tau, (c*dv, k*1000*mutual*di, k*common),
                            k*transfer*di) for tau, c, k in poles])
    states = [(0., 0., 0.) for _ in poles]
    if periodic:
        for spans_at_t in spans:
            states = [s.response(y, s.stop-s.start) for s, y in zip(spans_at_t, states)]
        # The span sequence covers the joint period even for a fast source.
        # Use that same duration in the periodic fixed point and DC correction.
        window = breaks[-1]
        for j, (tau, _, _) in enumerate(poles):
            ratio = window/tau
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
                    v = (window-span.stop)/tau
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
    # Mixed-frequency traces can span seconds while the shortest edges last
    # picoseconds. Keep their event times exact until local differences are
    # formed. The RC solve and the returned chart both use double precision.
    def timing(key, lo, hi):
        x = _number(src, key, float(lo), float(hi))
        return Fraction(str(x)) if isinstance(period, Fraction) else x

    v = _number(src, 'swing_V', -1e5, 1e5)
    i = _number(src, 'current_A', -1e5, 1e5)
    width = period*(timing('duty_pct', .001, 99.999)/100)
    tr, tf, ir, jf = [timing(k, .001, period)
                      for k in ('rise_ns', 'fall_ns', 'current_rise_ns', 'current_fall_ns')]
    delay = timing('delay_ns', -period, period)
    if max(tr, ir) > width or max(tf, jf) > period-width:
        raise ValueError('边沿超出高电平或低电平时段，请核对频率、占空比和上升下降时间')
    if not periodic and not 0 <= delay <= period-width-jf:
        raise ValueError('单周期从静止开始，电流脉冲须完全落在本周期内。如需跨周期延迟请选择周期稳态')
    phase = (timing('phase_deg', -360, 360) % 360)*period/360 if multi else 0.
    return (_Pulse(v, tr, tf, phase, width, period),
            _Pulse(i, ir, jf, (phase+delay) % period, width, period))


def _schedule(cfg, sources, receivers, periodic, multi):
    """Find the least joint repeat period of the specified decimal frequencies."""
    default = _number(cfg, 'frequency_kHz', .001, 1e5)
    rates = [_number(s, 'frequency_kHz', .001, 1e5) if 'frequency_kHz' in s else default
             for s in sources]
    # Reduced fractions have gcd(numerators)/lcm(denominators) as their
    # greatest common divisor. Never round frequencies to force a short beat.
    frequencies = [Fraction(str(f)) for f in rates]
    base = Fraction(math.gcd(*(f.numerator for f in frequencies)),
                    math.lcm(*(f.denominator for f in frequencies)))
    counts = [int(f/base) for f in frequencies]
    if sum(counts) > _MAX_CYCLES:
        raise ValueError(f'联合周期内各源的周期数总和超过 {_MAX_CYCLES}。请核对频率精度或减少施扰源。')
    mixed = max(counts) > 1
    period = 1_000_000/base if mixed else 1e6/rates[0]
    pulses = [_excitation(s, period/count, periodic, multi) for s, count in zip(sources, counts)]
    source_info = [dict(name=s['name'], frequency_kHz=rate, period_ns=1e6/rate, cycles=count)
                   for s, rate, count in zip(sources, rates, counts)] if multi else []
    times = set()
    for pair, count in zip(pulses, counts):
        for wave in pair:
            for corner in wave.corners():
                times.update(k*wave.period+corner for k in range(count))
    # Physically coincident edges can differ by a few ulps after phase shifts.
    breaks = [0]
    eps = 0 if mixed else 4*math.ulp(period)
    for t in sorted(times):
        if t-breaks[-1] > eps and t < period-eps:
            breaks.append(t)
    work = len(breaks)*len(receivers)
    if work > _MAX_RECEIVER_SPANS:
        raise ValueError(f'联合周期的分段数与接收端数乘积超过 {_MAX_RECEIVER_SPANS}，请分批计算接收端或核对频率。')
    breaks.append(period)
    if mixed and any(float(a) >= float(b) for a,b in zip(breaks,breaks[1:])):
        raise ValueError('两个边沿的间距超出联合时间轴分辨率，请核对相位、占空比或延迟的小数位数。')
    # Only reduce supplemental drawing samples on long mixed-frequency traces.
    # Every event, turning point, threshold crossing and probe is still retained.
    detail = min(1., 240/work) if mixed else 1.
    return pulses, source_info, breaks, mixed, detail


def solve_waveform(cfg, *, board=False):
    """Solve one or several independent receiver networks with periodic PWM."""
    periodic = cfg.get('periodic', True)
    if type(periodic) is not bool:
        raise ValueError('periodic 必须为布尔值')
    multi = 'sources' in cfg or 'receivers' in cfg
    if multi and not periodic:
        raise ValueError('多路分析要求 PWM 周期稳态')
    sources = _named(cfg, 'sources') if multi else [cfg]
    receivers = _named(cfg, 'receivers') if multi else [cfg]
    pulses, info, breaks, mixed, detail = _schedule(cfg, sources, receivers, periodic, multi)
    if not multi:
        return _receiver(cfg, pulses, [], breaks, periodic)
    rows = []
    for receiver in receivers:
        row = _receiver(receiver, pulses, info, breaks, periodic, detail, board=board)
        rows.append(dict(row, name=receiver['name']))
    return dict(action='waveform', multi=True, receivers=rows, period_ns=float(breaks[-1]),
                sources=info, mixed_frequency=mixed,
                warnings=['各接收端独立计算，正相位按本源周期推迟。采样和超限统计覆盖一个联合周期。各路贡献保留所有支路的互容负载。',
                          '地电位差与互感按支路带符号叠加。若多路共用同一电流，须避免重复录入。'])


def _receiver(cfg, pulses, sources, breaks, periodic, detail=1., *, board=False):
    period = float(breaks[-1])
    links = cfg.get('couplings') if sources else [cfg]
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
    other = _number(cfg, 'filter_extra_pF', 0., 1e7) if 'filter_extra_pF' in cfg else 0.
    side = cfg.get('filter_cap_side', 'input')
    if side not in ('source', 'input'):
        raise ValueError('电容位置应为串阻的源侧或接收侧')
    shunts = (cf, other) if side == 'source' else (other, cf)
    filtered = bool(rf or cf or other)
    compare = any(key in cfg for key in ('filter_ohm', 'filter_pF', 'filter_extra_pF'))
    def cycles(series_r, filters):
        items = []
        for link, (v, i), cap in zip(links, pulses, caps):
            poles = _poles(resistance, cin, cap, series_r, filters, loading)
            mutual = _number(link, 'mutual_nH', -1e6, 1e6)
            transfer = _number(link, 'transfer_mOhm', -1e6, 1e6)
            items.append(_cycle(poles, breaks, v, i, mutual, transfer, periodic))
        return zip(*items)

    poles = _poles(resistance, cin, caps[0], rf, shunts, loading)
    base = _poles(resistance, cin, caps[0], 0., (0., 0.), loading)
    points, unfiltered, by_source = {}, {}, {}
    metrics = dict(over=[], first=None)
    before = dict(over=[], first=None)
    baseline = cycles(0., (0., 0.))
    subdivisions = max(2, int(48*detail))
    tail = max(6, int(128*detail))
    for groups in cycles(rf, shunts):
        modes = _sum_modes(groups)
        segment = modes[0][0]
        start, end = float(segment.start), float(segment.stop)
        length = float(segment.stop-segment.start)
        refs = _sum_modes(next(baseline)) if filtered else modes
        bounds = _trace(modes, length, limit, metrics, start)
        if sources:
            for group in groups:
                bounds.extend(_extrema(group, length))
        if filtered:
            bounds.extend(_trace(refs, length, limit, before, start))
        times = {start+length*(j/subdivisions) for j in range(1, subdivisions)}
        # One common axis, including both baseline and filtered peaks, crossing
        # times and the chosen sample instant. Dense near every fast transient.
        for tau in {s.tau for s, _ in modes+refs}:
            times.update(start+tau*(16*j/tail) for j in range(1,tail+1) if tau*(16*j/tail) < length)
        # Retain local times for the exact extrema and endpoints, even when
        # subtracting two absolute chart times would lose edge precision.
        critical = {start+x:x for x in bounds if 0 < x < length and start < start+x < end}
        critical.update({start:0., end:length})
        times.update(critical)
        if start <= sample <= end:
            times.add(sample)
        for t in times:
            if not start <= t <= end:
                continue
            dt = critical.get(t, t-start)
            points[t] = _channels(modes, dt)
            if sources:
                by_source[t] = [math.fsum(_channels(group, dt)) for group in groups]
            if compare:
                unfiltered[t] = math.fsum(_channels(refs, dt))
    if not filtered:
        before = metrics
    time = sorted(points)
    total = [math.fsum(points[t]) for t in time]
    peak = max(range(len(total)), key=lambda j: abs(total[j]))
    extra = {}
    if sources:
        extra['contributions'] = []
        for j, source in enumerate(sources):
            y = [by_source[t][j] for t in time]
            k = max(range(len(y)), key=lambda idx: abs(y[idx]))
            extra['contributions'].append(dict(source, signal_mV=y, peak_abs_mV=abs(y[k]),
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
        '集中参数线性估算，电压和换流电流由给定的梯形波决定，不根据负载反求。未计入钳位、反射和频变损耗。',
        '互感包含假设板外连接的贡献。共阻项使用同一换流电流，请核实参考方向和实际回流。'
    ] if board else [
        '集中参数线性估算，假定开关电压与换流电流为梯形波。未包含钳位、反射、频变损耗及板外回路。',
        '请核对输入或从局部截面带入的互容与回路互感。共阻项和互感项使用同一换流电流，注意参考端方向和重复计入。'
    ]
    if compare:
        warnings.append('两段互容按输入比例分配，电容对接收地。位置是电路节点，不依据板图距离自动推断寄生参数。')
        if not rf:
            warnings.append('串联阻值为零，A 与 B 为同一节点，分配互容或移动电容不会改变结果。')
        if _settling(poles) > min(min(p.width, p.period-p.width) for p, _ in pulses):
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
