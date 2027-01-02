"""Opt-in frequency sweep and periodic transfer. Legacy results survive failures."""
import json
import math

import numpy as np

import progress
from . import peec_model as model, waveform
from .ground import _check


def coefficients(pulse, harmonics):
    """Complex Fourier coefficients of the specified trapezoid, including phase."""
    n = np.asarray(harmonics, dtype=float)
    tr, tf, delay, width = (float(x/pulse.period) for x in
                            (pulse.rise, pulse.fall, pulse.delay, pulse.width))
    w = 2j*math.pi*n
    edges = np.exp(-w*(delay+tr/2))*np.sinc(n*tr) - np.exp(-w*(delay+width+tf/2))*np.sinc(n*tf)
    return pulse.amplitude*np.where(n == 0, width+(tf-tr)/2, edges/np.where(n == 0, 1., w))


def _spectrum(pulse):
    _check(pulse.amplitude != 0., '换流电流为零，无法按 PWM 电流频谱选择 PEEC 频点')
    base = 1e9/float(pulse.period)
    edge = 1e9/min(float(pulse.rise), float(pulse.fall))
    # The upper anchor extends past the first edge knee. Never extrapolate
    # beyond the solved band. Include at least one higher harmonic.
    last = max(3, math.ceil(1.5*edge/base))
    _check(last <= 200000 and last*base <= 5e8, '边沿所需频带超出 PEEC 预算（20 万次或 500 MHz）')
    n = np.arange(last+1)
    harmonics = coefficients(pulse, n)
    peak = np.abs(harmonics)*2
    peak[0] *= .5
    indices = {0, 1, last}
    # Each logarithmic band contributes its strongest non-DC current line.
    # Include an edge-band line weighted for induced voltage (dI/dt).
    cuts = np.rint(np.geomspace(2, last, 5)).astype(int)
    for lo,hi in zip(cuts,cuts[1:]):
        if hi > lo:
            indices.add(int(lo+np.argmax(peak[lo:hi])))
    knee = max(1., .35*edge/base)
    lo,hi = max(1, int(.8*knee)), min(last+1, math.ceil(1.2*knee)+1)
    indices.add(int(lo+np.argmax((peak*n)[lo:hi])))
    return [dict(harmonic=h, frequency_Hz=h*base, current_peak_A=float(peak[h]),
                 current_phase_deg=float(np.angle(harmonics[h], deg=True))) for h in sorted(indices)]


def _cut(drive, sol, masks, strip_masks, layers):
    """Net flux across the plane halfway between the two return contacts."""
    (start,_), (end,_) = drive.extra[:2]
    axis = max((1,2), key=lambda i:abs(end[i]-start[i]))
    if end[axis] == start[axis]:
        return None
    direction = 1 if end[axis] > start[axis] else -1
    index = (end[axis]+start[axis])//2
    total = branches = 0j
    for k,row in enumerate(layers):
        currents = sol.I_x[k] if axis == 1 else sol.I_y[k]
        signed = direction*np.take(currents*strip_masks[k][axis-1], index, axis=axis-1).sum()
        row.update(cut_real_A=float(signed.real), cut_imag_A=float(signed.imag))
        total += signed
    for b,value in zip(drive.stack.branches, sol.I_branch):
        if masks[b.a[0]][b.a[1:]]:
            branches += direction*value*(int(b.b[axis] > index)-int(b.a[axis] > index))
    # Outward flux from the half of the reference copper containing the
    # return injection. Vertical C does not cross the geometric x/y cut.
    displacement = 0j
    if drive.stack.ncap:
        k,l,i,j = drive.stack.cap[:,:4].astype(int).T
        area = np.stack(masks).astype(int)
        side = (i if axis == 1 else j) <= index
        before = side if direction > 0 else ~side
        displacement = (before*(area[k,i,j]-area[l,i,j])) @ sol.I_cap
    error = float(abs(total+branches+displacement-1))
    _check(error < 1.e-4, f'PEEC 截面回流守恒残差 {error:g} A 超限')
    return dict(axis='x' if axis == 1 else 'y', direction=direction,
                at_mm=float((index+.5)*drive.stack.d*1000), error_A=error,
                branch_real_A=float(branches.real), branch_imag_A=float(branches.imag),
                **(dict(displacement_real_A=float(displacement.real),
                        displacement_imag_A=float(displacement.imag)) if drive.stack.ncap else {}))


def _frame(drive, probes, masks, strip_masks, frame, mutual, distributed=None):
    stack = drive.stack
    sol = drive.solve(frame['frequency_Hz'])
    currents = sol.state_for(stack)[:stack.nb]
    residual = stack.A.T @ currents
    for index, amps in drive.injections:
        residual[index] -= amps
    error = float(np.max(np.abs(residual)))
    _check(math.isfinite(error) and error < 1e-4, f'PEEC 节点电流残差 {error:g} A 超过限制')
    fractions = sol.layer_share(strip_masks)
    layers = []
    for k, layer in enumerate(stack.layers):
        density = sol.sheet_current(k, layer.grid.d, copper=True)
        sheet = np.where(masks[k], density, 0.)
        layers.append(dict(name=layer.name, index=k, share_pct=float(100*fractions[k]),
                           sheet_A_m=sheet.T.ravel().round(7).tolist()))
    branches = model.peec_via.reports(stack.branches, sol.I_branch)
    transfers = []
    for (name, probe), m in zip(probes, mutual, strict=True):
        z = model.transfer(probe, sol, currents, m)
        transfers.append(dict(receiver=name, real_mOhm=z.real, imag_mOhm=z.imag))
    cut = _cut(drive, sol, masks, strip_masks, layers)
    if distributed is not None:
        from .peec_distributed import checks
        _check(cut is not None, '分布电容回流截面需要不同位置的两个参考接点')
        cut.setdefault('displacement_real_A',0.)
        cut.setdefault('displacement_imag_A',0.)
        frame = dict(frame, **checks(distributed,drive,sol.f,currents,sol.V[stack.node],sol.Z_loop))
    return dict(frame, iterations=int(sol.iterations), kcl_error_A=error,
                cut=cut,
                layers=layers, branches=branches, transfers=transfers)


def _scale_cut(frame):
    """Preserve unit response fields. Scale signed flux by the complex input."""
    cut = frame['cut']
    if cut is None:
        return
    current = complex(frame['current_real_A'], frame['current_imag_A'])
    for row in [*frame['layers'], cut]:
        prefix = 'branch' if row is cut else 'cut'
        flux = current * complex(row[prefix+'_real_A'], row[prefix+'_imag_A'])
        row.update(actual_real_A=float(flux.real), actual_imag_A=float(flux.imag))


def _sweep(p, d, board, settings, opts, records):
    count = sum(len(r['frequencies']) for r in records)
    progress.emit_now(message='GroundTruth 正在核对 PEEC 铜网、逐层钻孔与跨接')
    dc, ac, contact, masks, strips, info = model.build(p, d, board, settings, opts, count)
    distributed = opts['mode']=='distributed'
    if distributed:
        from .peec_distributed import extend
        ac = extend(p,d,dc,board,settings,info)
    def loops(stack, rows):
        return [(r['net'], model.excitation(p, stack, contact, r, settings['closure_mm'],
                                               cad_anchor=opts['mode']=='distributed')) for r in rows]
    drives = loops(dc, settings['sources'])
    probes = loops(dc, settings['receivers'])
    info['closure_geometry'] = [dict(net=name, model=drive.closure_geometry)
                                for name,drive in drives+probes]
    ac_probes = [(name, probe.on(ac)) for name,probe in probes] if ac is not dc else probes
    results, index = [], 0
    for (name, drive), record in zip(drives, records, strict=True):
        ac_drive = drive.on(ac) if ac is not dc else drive
        mutual = [model.closure_mutual(drive, probe) for _, probe in probes]
        frames = []
        for frame in record['frequencies']:
            index += 1
            hz = frame['frequency_Hz']
            progress.emit_now(message=f'PEEC {name} · {hz:g} Hz （{index}/{count}）')
            frames.append(_frame(ac_drive if hz else drive, ac_probes if hz else probes,
                                 masks, strips, frame, mutual, p if distributed else None))
            if 'current_real_A' in frame:
                _scale_cut(frames[-1])
        results.append(dict(record, source=name, frequencies=frames))
    return dict(info, drives=results, revision=model.REVISION)


def _transfer(drive, receiver, pulse, poles):
    # A passive receiver sees the full complex loop transfer. No second
    # reference resistance or M*dI/dt enters here or in the capacitive solve.
    frames = drive['frequencies']
    h = np.array([f['harmonic'] for f in frames])
    z = [frame['transfers'][receiver] for frame in frames]
    n = np.arange(h[-1]+1)
    x = np.log(n[1:])
    real = np.interp(x, np.log(h[1:]), [v['real_mOhm'] for v in z[1:]])
    imag = n[1:]*np.interp(x, np.log(h[1:]), np.array([v['imag_mOhm'] for v in z[1:]])/h[1:])
    impedance = np.r_[z[0]['real_mOhm'], real+1j*imag]
    s = 2j*math.pi*n/float(pulse.period)
    gain = sum(k/(1+s*tau) for tau,_,k in poles)
    return coefficients(pulse,n)*impedance*gain


def _metrics(t, y, limit):
    # Integrate |v| > limit over each linear chart interval, including the
    # two crossings when successive samples lie beyond opposite thresholds.
    peak = int(np.argmax(np.abs(y)))
    over, first = 0., None
    for sign in (-1.,1.):
        a, b = sign*y[:-1]-limit, sign*y[1:]-limit
        edge = (a>0) != (b>0)
        cross = np.divide(a, a-b, out=np.zeros_like(a), where=edge)
        span = np.where(a>0, np.where(b>0, 1., cross), np.where(b>0, 1.-cross, 0.))
        over += float(np.sum(span*np.diff(t)))
        hits = np.flatnonzero(span>0)
        if len(hits):
            i = hits[0]
            start = float(t[i] if a[i]>0 else t[i]+cross[i]*(t[i+1]-t[i]))
            first = min(first, start) if first is not None else start
    return dict(peak_abs_mV=float(abs(y[peak])), peak_mV=float(y[peak]), peak_ns=float(t[peak]),
                min_mV=float(y.min()), max_mV=float(y.max()), over_limit_ns=min(over, float(t[-1])),
                first_exceeded_ns=first)


def _receiver(row, data, pulses, info, breaks, drives, receiver, size):
    period = float(breaks[-1])
    uniform = np.linspace(0., period, size+1)
    times = np.union1d(row['time_ns'], uniform)
    sample = int(np.searchsorted(times, row['sample_ns']))
    caps = []
    for link in data['couplings']:
        ratio = link.get('coupling_before_pct', 100.)/100.
        caps.append((link['cm_pF']*ratio,link['cm_pF']*(1-ratio)))
    loading = tuple(map(math.fsum, zip(*caps)))
    shunts = (data.get('filter_pF', 0.), data.get('filter_extra_pF', 0.))
    if data.get('filter_cap_side') != 'source':
        shunts = shunts[::-1]
    total_c, total_z = np.zeros(len(times)), np.zeros(len(times))
    contributions = []
    for (v, current), source, drive, cap in zip(pulses, info, drives, caps):
        poles = waveform._poles(data['receiver_ohm'], data['input_pF'], cap,
                                data.get('filter_ohm', 0.), shunts, loading)
        # Re-evaluate the original closed-form Cm response at every new
        # sample, retaining the adaptive time points near RC transitions.
        cm = np.zeros(len(times))
        for modes in waveform._cycle(poles, breaks, v, current, 0., 0., True):
            span = modes[0][0]
            lo = np.searchsorted(times, float(span.start))
            hi = np.searchsorted(times, float(span.stop), side='right')
            elapsed = times[lo:hi]-float(span.start)
            cm[lo:hi] = sum(np.exp(-elapsed/s.tau)*y[0] - np.expm1(-elapsed/s.tau)*s.drive[0]
                            for s,y in modes)
        response = _transfer(drive, receiver, current, poles)
        spectrum = np.zeros(size//2+1, complex)
        spectrum[np.arange(len(response))*source['cycles']] = response
        values = np.fft.irfft(spectrum, n=size)*size
        shifted = np.interp(times, uniform, np.r_[values, values[0]])
        total_c += cm
        total_z += shifted
        signal = cm+shifted
        peak = int(np.argmax(abs(signal)))
        contributions.append(dict(source, signal_mV=signal.tolist(), peak_abs_mV=float(abs(signal[peak])),
                                  peak_ns=float(times[peak]), sample_mV=float(signal[sample])))
    total = total_c+total_z
    _check(np.isfinite(total).all(), '频域重建存在非有限值')
    # The board endpoint already returns the actual unloaded baseline
    # separately. Do not leave Cm-only baseline fields on the new trace.
    result = {k:v for k,v in row.items() if not k.startswith('baseline_') and k != 'peak_reduction_pct'}
    result.update(_metrics(times, total, data['limit_mV']))
    result.update(time_ns=times.tolist(), capacitive_mV=total_c.tolist(), peec_mV=total_z.tolist(),
                  inductive_mV=[0.]*len(times), common_mV=[0.]*len(times),
                  total_mV=total.tolist(), contributions=contributions, sample_mV=float(total[sample]),
                  warnings=['PEEC 频域带限重建，峰值按采样点估算，超限区间按相邻点线性插值。'])
    return result


def _replace(cfg, loads, report, schedule):
    pulses, info, breaks, _, _ = schedule
    last = max(s['cycles']*d['frequencies'][-1]['harmonic'] for s,d in zip(info,report['drives']))
    size = max(1024, last*16)
    _check(size <= 131072 and size*len(loads)*(len(pulses)+3) <= 600000,
           '联合周期超出 PEEC 波形采样预算，请缩短联合周期或放缓边沿')
    inputs = [dict(r, couplings=[dict(c, mutual_nH=0., transfer_mOhm=0.) for c in r['couplings']])
              for r in loads]
    base = waveform.solve_waveform(dict(frequency_kHz=cfg['frequency_kHz'], periodic=True,
                                        sources=cfg['sources'], receivers=inputs), board=True)
    base['receivers'] = [_receiver(row, r, pulses, info, breaks, report['drives'], i, size)
                         for i,(row,r) in enumerate(zip(base['receivers'], inputs))]
    base.update(warnings=['互容保持原解析模型，PEEC 复数转移阻抗替换共地电阻与互感。'],
                peec_applied=True, fft_samples=size)
    return base


def apply(d, board, cfg, settings, loaded, receivers, output):
    opts = cfg.get('peec')
    mode = opts.get('mode') if isinstance(opts, dict) else None
    notes = []
    report = dict(backend='GroundTruth fb4bde8', status='fallback', mode=mode, applied=False, warnings=notes)
    try:
        allowed = {'mode', 'mesh_mm', 'branches'}
        if mode == 'pair':
            allowed.update(('pair','distributed'))
        elif mode == 'distributed':
            allowed.update(('confirmed','hz'))
        _check(isinstance(opts, dict) and mode in ('preview', 'replace', 'pair', 'distributed')
               and not set(opts)-allowed, 'PEEC 配置无效')
        if mode == 'pair':
            from . import peec_pair
            rows = peec_pair.validate(cfg, settings, opts.get('pair'))
            notes.append('双闭合回路近似，H 为独立电阻端接的电压比 V/V。未计传播和瞬态接收负载。'
                         '不提供四物理端口、功率 S 参数或完整 CAN 传输线模型。')
        distributed = mode=='distributed' or 'distributed' in opts
        if distributed:
            from .peec_distributed import validate
            hz = validate(cfg,settings,opts)
            records = [dict(frequencies=[dict(frequency_Hz=f) for f in hz])]
            notes.append('相邻层正投影平行板估算，统一 Dk、无介质损耗，不含边缘场、非相邻层、孔壁电容或未选网络。'
                         '闭合回路强制等幅去返，未加入原集中 Cm 或接收 RC，不能推断实际开关波形或精度。')
        elif mode == 'pair':
            notes.append('本次未计分布电容。')
        elif cfg.get('engine') == 'ngspice':
            _check(mode == 'preview', 'ngspice 有限记录仅支持 PEEC 预览，不允许替换瞬态')
            from .peec_record import spectra
            notes.append('有限记录按 0 至仿真结束的矩形窗周期延拓，Δf = 1/T，余弦峰值相量以 0 ns 为基准。'
                         '非整周期截断可能泄漏。请核对各源 V/I 触发原点，电压只参与选频，不代替电流。')
            records = spectra(cfg, notes)
        else:
            schedule = waveform._schedule(cfg, cfg['sources'], cfg['receivers'], True, True)
            records = [dict(frequencies=_spectrum(i)) for _, i in schedule[0]]
        p = model.backend()
        from threadpoolctl import threadpool_limits
        with threadpool_limits(limits=1, user_api='blas'), p.thread_budget(1):
            if mode == 'pair':
                solved = peec_pair.solve(p, d, board, settings, opts, rows)
            else:
                solved = _sweep(p, d, board, settings, opts, records)
        json.dumps(solved, allow_nan=False)
        report.update(solved, status='estimated')
        if any(x['model']=='cad_anchor_approx' for x in solved.get('closure_geometry', [])):
            notes.append('同一外层直接焊盘闭合线固定于 CAD 端点；网格节点至端点为局部倾斜接触引线近似，不是实测接触阻抗。过孔端口、跨层、跳线、线束及原预览/替换/双回路保留旧闭合假设。')
        if solved.get('mesh_retries'):
            notes.append(f'铜连通几何复核：请求网格 {solved["requested_mesh_mm"]:g} mm，实际网格 {solved["mesh_mm"]:g} mm，'
                         f'每格拓扑子采样 {solved["geometry_subsamples"]}×{solved["geometry_subsamples"]}，'
                         f'前 {len(solved["mesh_retries"])} 次未通过接触或连通检查；未放宽预算或连通门槛。'
                         '这是均匀 PEEC 网格的受限细化，仍须更细网格收敛复核。')
        vias = solved.get('via_contacts', {})
        if vias.get('poorly_mapped_contacts'):
            notes.append(f"PEEC 孔壁接触中有 {vias['poorly_mapped_contacts']} 个层接触的实体圆弧映射率低于 90%，"
                         f"最低 {100*vias['min_mapped_contact_fraction']:.1f}%。局部电流扩散尚未充分解析，请细化网格复核。")
        if distributed:
            meta = solved['distributed']
            missed = meta['overlap_mm2']-meta['mapped_mm2']
            if missed>1.e-9:
                notes.append(f'选定铜面有 {missed:.5g} mm² 交叠未映射到唯一节点，未计入电容，请细化网格。')
            if not any(q['count'] and q['top_net']!=q['bottom_net']
                       for layer in meta['interfaces'] for q in layer['pairs']):
                notes.append('仅映射到同一网络的层间电容，没有不同网络间的交叠支路。')
            notes.append('端口按单点注入，孔沿按有效接触圆弧分支近似，离散接点不对称可能引入伪模态转换，请复核端口与网格敏感性。')
            if mode=='distributed':
                notes.append('截面平衡为回流起点半板的导电截面与流出参考铜的净位移电流之和。转移为开路感应电压，回路为正压降。')
        for issue in solved['mesh_fragments']:
            notes.append(f"{issue['net']} 栅格产生 {issue['islands']} 个无端口或过孔的孤立铜区，"
                         f"共 {issue['nodes']} 个节点，" + ('浮置参与交流求解。' if distributed else '仅保留感应电流。')
                         + '请细化 PEEC 网格复核。')
        if mode != 'pair':
            notes.append('云图和支路按每源 1 A 求解。分层占比为参考铜条带电流幅值之和的相对值，含环流。截面净电流按回程方向取正，另计跨截面支路。')
        notes.append('只计所列铜网，端口按单点接触，孔沿按有效接触圆弧分支估计，跨接为集中支路。未计' +
                     ('' if distributed else '平面间位移电流、') + '孔壁间互感、跨接几何互感和未选铜屏蔽。请用更细网格复核。')
        if mode == 'replace':
            result = _replace(cfg, loaded, report, schedule)
            baseline = _replace(cfg, receivers, report, schedule) if output['baseline'] else None
            # Atomic replacement after all sources, receivers and baselines succeed.
            output.update(waveform=result, baseline=baseline)
            report.update(applied=True)
            notes.append('波形已用 PEEC Z(f) 整体替换旧互感和共地电阻。原矩阵、直流及闭合敏感度仅作对照。')
            notes.append('按对数频率插值 Re Z 与 Im Z/f，带外截断。窄带谐振和快速尖峰可能漏检，不能据此判定达标。')
        else:
            notes.append('仅预览 PEEC，瞬态仍用原算法，附加跨接未进入波形。')
    except Exception as exc:
        # Third-party solver or model failures must not replace a valid legacy waveform.
        report.update(status='fallback', applied=False)
        reason = str(exc).strip()[:300] or type(exc).__name__
        notes.insert(0, f'PEEC 降级，保留原瞬态算法，附加跨接未进入波形。{reason}')
    if report['applied']:
        # Omitted legacy magnetic terms no longer enter the waveform. Missing
        # capacitances still make the result partial and keep its warning.
        report['legacy_omitted'] = output['omitted']
        output['omitted'] = [v for v in output['omitted'] if v['term'] == 'cm_pF']
        output['known_terms_only'] = bool(output['omitted'])
        if len(report['legacy_omitted']) > len(output['omitted']):
            notes.append('原矩阵有未解析的互感，波形已改用 PEEC 复数转移阻抗。')
            if not output['omitted']:
                output['warnings'] = [w for w in output['warnings'] if not w.startswith('仅计算已知项，')]
        output['warnings'] = [('旧矩阵对照 · ' + w if w.startswith(('全板静电场', '参考网分别', '跨网回程',
                               '按两回路', '串阻两侧', '线束按板图')) else w) for w in output['warnings']]
    output['peec'] = report
    output['warnings'] = notes+output['warnings']
