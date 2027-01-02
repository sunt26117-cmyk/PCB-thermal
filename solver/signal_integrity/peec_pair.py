"""Two closed current loops on a single PEEC stack. Positive directed Vdrop/I."""
import math

import numpy as np
from shapely.geometry import LineString

import progress
from . import peec_model as model
from .ground import _check, _number

A = np.array([[1., -1.], [.5, .5]])
RESISTORS = ('rs_p', 'rs_n', 'rl_p', 'rl_n', 'rd')


def _check_links(lines):
    for j, line in enumerate(lines):
        for k in range(j):
            cross = line.intersection(lines[k])
            _check(cross.is_empty or (j-k == 2 and cross.geom_type == 'Point'),
                   '闭合线重叠或交叉，不能推定公共导体，请调整端口')


def validate(cfg, settings, pair):
    _check(isinstance(pair, dict) and set(pair) == {'p', 'n', 'confirmed', 'hz', *RESISTORS}
           and pair['confirmed'] is True, '请确认 P/N、公共参考、闭合方向及独立端接')
    rows = settings['sources'] + settings['receivers']
    _check(len(rows) == 2 and all(isinstance(pair[k], str) for k in ('p', 'n'))
           and {pair['p'], pair['n']} == {r['net'] for r in rows}, '仅支持一条施扰和一条受扰路径，请重新指定 P/N')
    rows = sorted(rows, key=lambda r: r['net'] != pair['p'])
    _check(not settings['reference_link'] and len(settings['references']) == 1 and
           all(rows[0]['port'][key] == rows[1]['port'][key] for key in ('ref_start', 'ref_end')),
           'P/N 必须共用同一参考网及同向的入口、出口参考脚')
    _check(not any(r['loop'].get('harness') or r['loop'].get('bridge') for r in rows)
           and not any(cfg['receivers'][0].get(k) for k in ('ladder', 'series', 'component', 'extra_component')),
           '双回路只支持直接闭合的裸路径，请移除线束、已绑定器件与外接电路')
    lines = []
    for row in rows:
        a, b, c, d = row['contacts'][:4]
        _check(a['layer'] == b['layer'] == c['layer'] == d['layer'] == rows[0]['contacts'][0]['layer'],
               '双回路的六个端子须在同一外层')
        _check(sum((b[k]-a[k])*(c[k]-d[k]) for k in ('x', 'y')) > 0,
               '请核对去程和参考脚的入口、出口方向')
        for u, v in ((b, c), (d, a)):
            lines.append(LineString([(u['x'], u['y']), (v['x'], v['y'])]))
    _check_links(lines)
    hz = pair['hz']
    _check(isinstance(hz, list) and 1 <= len(hz) <= 8 and
           all(type(f) in (int, float) and 0 <= f <= 5e8 for f in hz) and
           all(a < b for a, b in zip(hz, hz[1:])), '须指定 1 至 8 个严格递增的频率，范围 0 至 500 MHz')
    for k in RESISTORS:
        if k.startswith('rs'):
            _number(pair[k], 0., 1e6, '每线源串阻 Ω')
        elif pair[k] != 'open':
            _number(pair[k], 1e-4, 1e9, '负载 Ω 或 open')
    return rows


def _closure(p, loops):
    # Straight end and start closures have two horizontal links per loop.
    # Only the two explicit vertical common reference leads may coincide.
    lines = []
    for loop in loops:
        _check(len(loop.trace) == 6 and len({n for n, _ in loop.injections}) == 4,
               '端口或闭合段重合，请细化网格或重新选脚')
        for j in (1, 4):
            s = loop.trace[j]
            lines.append(LineString([s.a[:2], s.b[:2]]))
    _check_links(lines)
    terms = []
    left, right = loops
    for j, a in enumerate(left.trace):
        for k, b in enumerate(right.trace):
            if j == k and j in (2, 3):
                _check(np.array_equal(a.a, b.a) and np.array_equal(a.b, b.b), '公共参考脚不一致')
                # Same strip as in GroundTruth _trace_self. Vertical leads
                # contribute no resistance in its _trace_resistance convention.
                terms.append(p.strip_self(np.linalg.norm(a.b-a.a), a.width, left.trace_t))
            else:
                # Same GMD as the pinned trace model, higher quadrature order.
                u, v = sorted((a, b), key=lambda s: (tuple(s.a), tuple(s.b)))
                terms.append(p.segment_mutual(u.a, u.b, v.a, v.b, p.GMD_FLAT*(u.width+left.trace_t), n=96))
    return math.fsum(terms)


def _matrix(x):
    return [[[float(v.real), float(v.imag)] for v in row] for row in x]


def loaded(z, pair):
    """Columns are unit Thevenin voltages. Rows are load voltages."""
    _check(np.isfinite(z).all(), '回路阻抗出现非有限值')
    delta = float(abs(z[0, 1]-z[1, 0]))
    scale = float(np.max(abs(z)))
    _check(delta <= 1e-9 + 1e-7*scale, f'双向互阻抗互易差 {delta:g} Ω 超限，请复核网格')
    loss = (z+z.conj().T)/2
    minimum = float(np.linalg.eigvalsh(loss)[0])
    _check(minimum >= -(1e-10 + 1e-6*np.max(abs(loss))), f'无源性检查失败，最小损耗特征值 {minimum:g} Ω')
    gp, gn, gd = [0. if pair[k] == 'open' else 1./pair[k] for k in RESISTORS[2:]]
    y = np.array([[gp+gd, -gd], [-gd, gn+gd]])
    series = z + np.diag([pair['rs_p'], pair['rs_n']])
    identity = np.eye(2)
    system = identity + series @ y
    _check(np.linalg.cond(system) < 1e10, '加载方程病态，请检查端接')
    h = np.linalg.solve(system, identity)
    currents = y @ h
    cross = gd*(h[0]-h[1])
    kcl = float(np.max(abs(currents - np.array([gp*h[0]+cross, gn*h[1]-cross]))))
    kvl = float(np.max(abs(h + series @ currents - identity)))
    _check(kcl <= 1e-10*(1+np.max(abs(currents))) and kvl <= 1e-8, '加载电路 KCL 或 KVL 残差超限')
    return dict(z_ohm=_matrix(z), zm_ohm=_matrix(A @ z @ A.T), h_se=_matrix(h),
                h_mixed=_matrix(A @ h @ np.linalg.inv(A)), loop_A_per_V=_matrix(currents),
                reciprocity_ohm=delta, min_loss_ohm=minimum, load_kcl_A=kcl, load_kvl_V=kvl)


def solve(p, d, board, settings, opts, rows):
    pair = opts['pair']
    dc, ac, contact, _, _, info = model.build(p, d, board, settings, opts, 2*len(pair['hz']))
    distributed = opts.get('distributed')
    if distributed:
        from .peec_distributed import extend, checks
        ac = extend(p,d,dc,board,settings,info)
    loops = [model.excitation(p, dc, contact, row, settings['closure_mm']) for row in rows]
    _check(len({n for loop in loops for n, _ in loop.injections}) == 6, '端口节点冲突')
    mutual = _closure(p, loops)
    ac_loops = [loop.on(ac) for loop in loops] if ac is not dc else loops
    frames = []
    for f in pair['hz']:
        progress.emit_now(message=f'PEEC 双回路 · {f:g} Hz')
        active = ac_loops if f else loops
        z = np.empty((2, 2), complex)
        residuals, audits = [], []
        for j, drive in enumerate(active):
            # Same equations as pinned RouteExcitation.solve / Z_loop, but
            # tighten the linear solve for cancellation-sensitive conversion.
            stack = drive.stack
            injection = np.zeros(stack.n_nodes)
            for node, amps in drive.injections:
                injection[node] += amps
            jw = 2j*math.pi*f
            currents, potentials, _, _ = stack.solve(f, -jw*drive.psi, injection, tol=1e-9)
            error = float(np.max(abs(stack.A.T @ currents - injection)))
            _check(error < 1e-7, '双回路单位激励节点 KCL 残差超限')
            residuals.append(error)
            for k, probe in enumerate(active):
                # Passive drop, no conjugation. Only the driven path includes
                # horizontal closure R. There is no shared horizontal length.
                drop = sum(amps*potentials[node] for node, amps in probe.injections)
                flux = np.dot(probe.psi, currents) + (drive.L_trace if k == j else mutual)
                z[k, j] = drop + jw*flux
            z[j, j] += p._trace_resistance(drive.trace, f, stack.sigma, drive.trace_t)
            if distributed:
                audits.append(checks(p,drive,f,currents,potentials,z[j,j]))
        frames.append(dict(frequency_Hz=f, kcl_A=residuals, **loaded(z, pair),
                           **(dict(audits=audits) if distributed else {})))
    ports = [dict(net=r['net'], reference=r['reference'], **r['port']) for r in rows]
    return dict(info, revision=model.REVISION, ports=ports, closure_mm=settings['closure_mm'],
                termination_ohm={k: pair[k] for k in RESISTORS}, matrices=frames)
