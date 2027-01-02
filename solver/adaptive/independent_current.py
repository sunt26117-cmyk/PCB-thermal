"""Finite current records. Integrate the joint second moment at fixed BE temperature."""
from bisect import bisect_right
from dataclasses import dataclass
import math

import numpy as np

from electrical.topology import require
from pcbthermal import memory


def validate(row):
    w = row.get('waveform')
    require(isinstance(w,dict) and set(w)=={'mode','interpolation','points'}
            and w['mode'] in ('total','ports') and w['interpolation'] in ('linear','left_hold'),
            'P3 I(t) 须明确总电流或全端口及线性或左保持插值')
    vector = w['mode']=='ports'
    require(not vector or (row.get('return_mode')=='split' and len(row['ports'])<=8),
            'P3 逐端口时序需要独立分流电极，最多 8 个端口')
    cols = len(row['ports']) if vector else 1
    pts = w['points']
    require(isinstance(pts,list) and 2<=len(pts)<=601,'P3 电流记录需 2–601 行')
    for i,p in enumerate(pts):
        require(isinstance(p,list) and len(p)==cols+1 and
                all(type(x) in (float,int) and -1.e6<=x<=1.e6 for x in p),
                'P3 需要时间 s 及每个指定电流 A 列的有限数值')
        require(p[0]<=1.e5 and (p[0]==0. if not i else p[0]>pts[i-1][0]),
                'P3 时间须从 0 s 开始，严格递增且不超过 100000 s')
        require(all(x==0 or abs(x)>=1.e-9 for x in p[1:]),'P3 非零电流幅值须至少 1 nA')
        if vector:
            scale = max(map(abs,p[1:]))
            require(abs(math.fsum(p[1:]))<=max(1.e-12,1.e-10*scale),
                    f'P3 第 {i+1} 行端口电流和不为零，请按流入铜为正检查 KCL')


@dataclass(frozen=True)
class Moment:
    # Row 0 = mean, remaining rows factor the centered covariance.
    modes: np.ndarray
    start: np.ndarray | None = None
    end: np.ndarray | None = None


def _moments(w, times):
    pts = np.array(w['points'],float)
    pts[-1,0] = times[-1]
    t, values = pts[:,0],pts[:,1:]
    if w['mode']=='ports':
        # Eliminate only the pre-validated roundoff at the reference OUT.
        for row in values:
            row[1] = -math.fsum([row[0],*row[2:]])
    parts = []
    for left,right in zip(times,times[1:]):
        i = bisect_right(t,left)-1
        a = b = values[i]
        if w['interpolation']=='linear':
            def at(x):
                if x==t[i+1]:
                    return values[i+1]
                return values[i]+((x-t[i])/(t[i+1]-t[i]))*(values[i+1]-values[i])
            a,b = at(left),at(right)
        parts.append(Moment(np.array([.5*(a+b),(b-a)/math.sqrt(12.)]),a,b))
    weights = np.diff(times)/times[-1]
    modes = np.stack([m.modes for m in parts])
    mean = weights @ modes[:,0]
    modes[:,0] -= mean
    modes *= np.sqrt(weights[:,None,None])
    # R.T R is the centered second moment. QR avoids subtracting two large
    # Gram matrices and preserves cross terms even for opposite currents.
    factor = np.linalg.qr(modes.reshape(-1,len(mean)),mode='r')
    return [Moment(np.vstack((mean,factor))),*parts]


def compile_record(d, schedule):
    """Insert all physical knots. Only artificial subdivision marks can move."""
    dc = d['independent_thermal'].get('dc')
    if not dc:
        return None
    rows = [dc,*dc.get('additional_networks',())]
    waves = [row.get('waveform') for row in rows]
    if not any(waves):
        return None
    if schedule:
        duration = schedule.intervals[-1][0]
        physical = {float(r['t']) for r in d['multistage']}
        grid = [p[0] for p in schedule.intervals]
    else:
        duration = float(d['heat'])
        physical = {0.,duration}
        grid = [duration*(i/d['steps']) for i in range(1,d['steps'])]
    for row,w in zip(rows,waves):
        if not w:
            continue
        points = w['points']
        require(abs(points[-1][0]-duration)<=8*math.ulp(duration) and points[-2][0]<duration,
                f"{row.get('name','主网络')} · I(t) 记录须覆盖 0 至 {duration:g} s，禁止截断或外推")
        physical.update(float(p[0]) for p in points[:-1])
    require(len(physical)<=601,'P3 电流与功率断点合计超过 600 步')
    knots = sorted(physical)
    for t in grid:
        j = bisect_right(knots,t)
        if not any(abs(t-v)<=8*math.ulp(max(t,v)) for v in knots[j-1:j+1]):
            physical.add(t)
    times = sorted(physical)
    require(len(times)<=601,'P3 电流、功率断点和热步合计超过 600 步')
    steps = []
    if schedule:
        power_times = [r['t'] for r in d['multistage']]
    for left,right in zip(times,times[1:]):
        dt = right-left
        require(dt>=max(1.e-12,1.e4*math.ulp(right)), 'P3 断点过密或时间步过短，无法精确表示')
        if schedule:
            powers = d['multistage'][bisect_right(power_times,left)-1]['powers']
            watts = tuple(powers[name] for name in schedule.names)
        else:
            watts = tuple(r[6] for r in d.get('sources',()))
        steps.append((right,dt,watts))
    # Moment arrays, per-frame port diagnostics and JSON encoding during
    # desktop handoff. Never reduce the event list to satisfy a RAM budget.
    forecast = len(times)*sum(6000+520*len(r['ports']) for r in rows)
    if not memory.check_desktop_growth('p3_current_record',forecast)[0]:
        raise MemoryError('P3 电流记录与端口输出超过可用内存')
    table = [_moments(w,times) if w else None for w in waves]
    return steps, table


def port_solve(c, T, moment, gap, guard):
    """One grounded resistive matrix, prescribed independent terminal RHSs.

    The PTH axial temperature correction uses mean segment dissipation, not
    a different effective resistance for each artificial covariance mode.
    """
    if not np.any(moment.modes):
        return dict(port_i=moment.modes[0],port_v=np.zeros_like(moment.modes[0]),
                    heat=np.zeros(c.size),loss=np.zeros(len(c.u)),power_W=0.,
                    kcl_error_A=0.,power_error_W=0.,branch_W=0.,terminal_W=0.)
    old = np.zeros(len(c.u)-c.first_barrel)
    mean = .5*(T[c.u]+T[c.v])
    owners = c.owners>=0
    for _ in range(20):
        if guard:
            guard()
        temp = mean.copy()
        temp[c.first_barrel:] += old
        r = c.r0*(1.+c.alpha*(temp-c.reference))
        require(np.isfinite(r).all() and (r>0.).all(),'P3 支路电阻非正或非有限')
        # Reuse the same exact branch-value invalidation as the DC route.
        # The nominal unit response is only a factorization seed.
        c.unit_voltage(r)
        loss = np.zeros_like(r)
        branch = terminal = err = kcl = 0.
        for i, target in enumerate(moment.modes):
            if guard:
                guard()
            rhs = np.zeros(c.dofs)
            rhs[c.terminals] = target
            V = np.zeros_like(rhs)
            if np.any(target):
                V[c.free] = c._factor.solve(rhs[c.free])
            dv = V[c.a]-V[c.b]
            amps = dv/r
            net = np.bincount(c.u,amps,minlength=c.size)-np.bincount(c.v,amps,minlength=c.size)
            actual = np.bincount(c.owners[owners],net[owners])
            mismatch = max(float(np.max(abs(np.bincount(c.groups, net)-rhs))),
                           float(np.max(abs(actual-target))),abs(float(actual.sum())))
            require(mismatch<=max(1.e-12,1.e-7*float(np.max(abs(target)))),'P3 逐端口电路 KCL 未闭合')
            kcl = max(kcl,mismatch)
            voltage = V[c.terminals]
            if not i:
                port_v = voltage
            p = float(target@voltage)
            q = dv*amps
            b = float(np.square(amps)@r)
            discrepancy = max(abs(p-b),abs(float(q.sum())-p))
            require(discrepancy<=max(1.e-12,1.e-7*b),'P3 端口功率和支路损耗不一致')
            loss += q
            terminal += p
            branch += b
            err += discrepancy
        if not old.size or not c.alpha:
            break
        new = loss[c.first_barrel:]/(12.*gap.ravel())
        if np.max(abs(new-old))<=1.e-8:
            break
        old = new
    else:
        raise ValueError('P3 电流时序孔壁自热未收敛')
    require(np.all(np.isfinite(loss)) and branch>0.,'P3 端口短路或支路功率无效')
    heat = np.bincount(c.u,loss*.5,minlength=c.size)+np.bincount(c.v,loss*.5,minlength=c.size)
    return dict(port_i=moment.modes[0],port_v=port_v,heat=heat,loss=loss,power_W=float(loss.sum()),
                kcl_error_A=kcl,power_error_W=err,branch_W=branch,terminal_W=terminal)
