"""Explicit experimental P3 desktop route. No fallback or inter-job temperature state."""
import math
from copy import deepcopy
from time import monotonic

import numpy as np
import shapely as s

import progress
from pcbthermal import memory, fvm
from . import mixed_board as mb, mixed_primary as mp
from .hybrid_fem import display_sampling, sampling
from .hybrid_quality import compact_rims
from .nonmatching_direct import compact_layer_arcs
from . import job_cache
from .independent_package import ladders
from .independent_enclosure import plan
from .independent_power import compile_schedule


# Only accept the desktop's fixed thermal contract. Inactive editors (e.g.
# periodic) travel with all requests and are gated by runMode.
_ALLOWED = frozenset("""
width height thick layers cu gaps kcu kxy kz rho cp rhoCu cpCu vias plate top bottom side ambient
cell heat cool steps mode runMode focus copperOnly files edge drill pth parts silkscreen sources probes
pads heatsinkBlocks packages environment multistage periodic nonlinear submodel snapshotStep
snapshotMaxFrames independent_thermal auto_hybrid hybrid_primary rasterMM fields report electrical
thermal_rom
""".split())


def validate(d):
    return _validated_inputs(d)[0]


def _validated_inputs(d):
    if set(d) - _ALLOWED:
        raise ValueError('P3 未支持的输入项：' + ', '.join(sorted(set(d)-_ALLOWED)[:5]))
    cfg = d.get('independent_thermal')
    if not isinstance(cfg, dict) or set(cfg) not in ({'pitch_mm'}, {'pitch_mm','dc'}) or cfg['pitch_mm'] not in (.3, .4, .6, .8, 1.2):
        raise ValueError('P3 需要明确的独立层网格间距')
    if not d.get('files') or len(d['files']) < 2 or d.get('vias'):
        raise ValueError('P3 仅支持至少两层的 Gerber，过孔须来自钻孔文件')
    if (d.get('mode') != 'load' or d.get('runMode') not in ('steady', 'pulse', 'multistage')
            or d.get('focus') or d.get('ecu') or (d.get('environment') or {}).get('mode','bare') not in ('bare','metal','plastic')
            or d.get('auto_hybrid')
            or any((d.get(k) or {}).get('enabled') for k in ('electrical', 'thermal_rom', 'submodel'))):
        raise ValueError('P3 需同时发热直算，板铜损请在 P3 中单独勾选，暂不支持 STEP 或其它求解模式')
    if any(not isinstance(p,(list,tuple)) or len(p)!=6 for p in d.get('pads',[])):
        raise ValueError('P3 散热接触区格式无效')
    env = d.get('environment') or {}
    if env.get('mode','bare')!='bare' and not all(k in env for k in ('length','width','height','wall')):
        raise ValueError('P3 壳体尺寸不完整')
    from .independent_feedback import validate as validate_feedback
    validate_feedback(d)
    if 'dc' in cfg and not cfg['dc']:
        raise ValueError('P3 需要明确的直流网络')
    # P3 validates its own static and dynamic contacts in plan().
    schedule = compile_schedule(d) if d['runMode'] == 'multistage' else None
    # The mixed preflight checks the static board, not P3's time integration.
    dc = cfg.get('dc')
    # The generic preflight requires a positive excitation magnitude. Only
    # this check uses the peak. No nominal scaling enters the P3 equations.
    rows = [dc,*dc.get('additional_networks',())] if dc else []
    timed = any('waveform' in row for row in rows)
    if dc:
        peak = max(max(abs(a) for point in row['waveform']['points'] for a in point[1:])
                   if 'waveform' in row else abs(row['current_A']) for row in rows)
        dc = dict(dc, current_A=peak)
    mp._check(dict(d, heatsinkBlocks=[], runMode='steady' if schedule else d['runMode']), dc,
              zero_drive=timed)
    ladders(d)
    if d['runMode'] == 'pulse':
        low = 1.e-9 if timed else .01
        if (d.get('cool') != 0 or type(d.get('steps')) is not int or not 4 <= d['steps'] <= 60
                or type(d.get('heat')) not in (float, int) or not low <= d['heat'] <= 100000):
            raise ValueError(f'P3 瞬态要求冷却时间 0，加热 {low:g}–100000 s，4–60 个基础步')
    from .independent_current import compile_record
    return cfg['pitch_mm'], schedule, compile_record(d,schedule)


def _geometry(d, pitch):
    import engine
    problem, notes = engine.board(d)
    case, outline, indices, _ = mb._outline(d, problem)
    mb._validate(d, case, outline)
    boundary = plan(d, case.board_template, case.domain)
    _, interfaces = mb._footprints(dict(d,pads=[],heatsinkBlocks=[]), case)
    if boundary:
        interfaces.extend(item[2] for item in boundary['items'])
    if (not d['nonlinear'].get('enabled') and d['runMode'] != 'multistage'
            and not d.get('packages') and not any(row[-1] > 0 for row in d['sources'])):
        raise ValueError('P3 至少需要一个正功率热源')
    if len(case.copper) * math.ceil(case.bounds[2]/pitch) * math.ceil(case.bounds[3]/pitch) > 1500000:
        raise ValueError('P3 基础单元超过预算，请增大间距')
    # Preserve all injection footprints, including the inactive ones, during
    # geometry preprocessing. Use the accepted strict physical CAD path.
    original = case
    case.sources = [(0, area, 0.) for area in interfaces]
    case, walls, rim = compact_rims(case, pitch, adaptive=True, protected=(), reservations=None)
    case, arcs = compact_layer_arcs(case, pitch, protected=interfaces)
    case.sources = []
    case.via_indices = indices
    case.driven, case.driven_vias = original.driven, original.driven_vias
    case.original_copper, case.curved_rims, case.relaxed_vias = original.copper, {}, set()
    ports, _ = mb._loads(d, case)
    if any(port['warnings'] for port in ports):
        raise ValueError('P3 铜面覆盖需超过 1%，请调整热源范围。已绑封装时须保持仅铜面注热。')
    options = dict(board=case.board_template, domain=case.domain, copper=case.copper,
                   pitch=pitch, sources=case.sources, vias=case.vias, passive_vias=case.passive_vias,
                   slot_rims=case.slot_rims, walls=walls, origin=case.bounds[:2], controls=True,
                   fast_matching=True, spatial_workers=4, mesh_workers=2)
    for port in ports:
        if port['role'] == 'source' and port['name'] in (d.get('packages') or {}):
            port.update(injection='junction', contact_area_mm2=port['area_mm2']*port['fill'],
                        contact_mode='copper_area')
    if boundary:
        options['boundary'] = boundary
    return problem, case, outline, options, ports, notes


def _samplers(model, domain, outline, probes, w, h, nx, ny, images):
    # Fixed 13 x 13 physical quadrature, identical to the convergence audit.
    probe_rows = []
    u = (np.arange(13)+.5)/13-.5
    for name, layer, x, y, dx, dy in probes:
        k = int(layer)-1
        xx, yy = np.meshgrid(x+u*dx, y+u*dy)
        pts = np.column_stack([xx.ravel(), yy.ravel()])
        valid = s.contains_xy(domain, *pts.T) & (s.distance(domain.boundary, s.points(pts)) > 1.e-6)
        if not valid.any():
            raise ValueError(f'P3 测点 {name} 没有有效板材采样点')
        matrix = sampling(model.meshes[k], pts[valid])
        if not np.allclose(matrix.sum(axis=1), 1., rtol=0., atol=1.e-12):
            raise ValueError('P3 测点插值未通过归一化检查')
        probe_rows.append((k, matrix))

    offsets = np.cumsum([0]+[len(m.xy) for m in model.meshes])
    if images:
        xx, yy = np.meshgrid((np.arange(nx)+.5)*w/nx, (np.arange(ny)+.5)*h/ny)
        xy = np.column_stack([xx.ravel(), yy.ravel()])
        active = s.intersects_xy(outline, *xy.T)
        holes = active & ~s.intersects_xy(domain, *xy.T)
        if holes.any():
            xy[holes] = s.get_coordinates(s.get_point(s.shortest_line(s.points(xy[holes]), domain), -1))
        # Pixel interpolation is never used in the energy or probe calculation.
        maps = [display_sampling(m, xy, active, nx, ny, w, h) for m in model.meshes]

    def sample(field, frame):
        layers = [field[a:b] for a, b in zip(offsets[:-1], offsets[1:])]
        if frame is not None:
            for k, op in enumerate(maps):
                frame[k].ravel()[active] = op @ layers[k]
        return [[float((op @ layers[k]).mean()) for k, op in probe_rows]]
    return sample, [op.shape[0] for _, op in probe_rows]


def run(request):
    started = monotonic()
    pitch, schedule, record = _validated_inputs(request)
    d = mp._inputs(request, None)
    dc = d['independent_thermal'].get('dc')
    if dc:
        d['rasterMM'] = min(dc['pixel_mm'], d['cell']/10, d.get('rasterMM') or .2)
    if schedule:
        # Mean powers define the separate steady reference only. Nominal device
        # ratings never multiply a supplied sequence of absolute watts.
        d['sources'] = [[*row[:6], p] for row,p in zip(d['sources'], schedule.mean)]
        intervals = schedule.intervals
    elif d['runMode'] == 'pulse':
        dt = d['heat']/d['steps']
        rated = tuple(row[6] for row in d['sources'])
        intervals = [(i*dt, dt, rated) for i in range(1,d['steps']+1)]
    else:
        intervals = ()
    if record:
        intervals, moments = record
    progress.enter_phase('mesh', 'thermal_mesh', message='P3 · 解析实际铜、孔槽和热源')
    def prepare():
        from types import SimpleNamespace
        # Do not retain the imported raster, case scratch or caller's mutable
        # boundary tables. Only the exact spatial inputs are needed next time.
        problem, case, outline, options, ports, notes = _geometry(deepcopy(d), pitch)
        board = SimpleNamespace(board=problem.board, vias=tuple(problem.vias))
        geometry = SimpleNamespace(**{k:getattr(case,k) for k in
                                      ('bounds','copper','domain','vias','passive_vias','slot_rims','via_indices')})
        return board, geometry, outline, options, ports, notes
    with job_cache.board(d, prepare) as work:
        feedback = None
        if d['nonlinear'].get('enabled'):
            from .independent_feedback import Feedback
            feedback = Feedback(d, work[1][1], work[1][-1])
            if record:
                feedback.current_record = moments
            work[2]['reason'] = '非线性仅在本次迭代内复用几何，逐步核对系数和分解'
        try:
            return _solve(d, pitch, schedule, intervals, started, *work, feedback)
        finally:
            if feedback is not None:
                feedback.close()


def _solve(d, pitch, schedule, intervals, started, session, prepared, diag, enabled, feedback):
    import engine
    n = len(intervals)
    problem, case, outline, options, ports, notes = prepared
    if schedule:
        if len(options['sources']) != len(schedule.names):
            raise ValueError('P3 多段功率每个热源需对应一个实际注热区')
        options['reserve_sources'] = True
    if feedback is not None:
        options.update(feedback=feedback,reserve_sources=True)
    packages = ladders(d)
    options['packages'] = packages
    names = ['Tj_'+name for _,name,_ in packages]
    w, h = case.bounds[2:]
    layers = len(case.copper)
    step = max(pitch, max(w,h)/512)
    nx, ny = max(2, math.ceil(w/step)), max(2, math.ceil(h/step))
    frames = n+1 if d.get('fields') is not False else 0
    pixels = nx*ny*layers
    if frames and (frames*pixels > 32000000 or not memory.check_desktop_growth(
            'p3_display', pixels*(120+frames*12))[0]):
        raise MemoryError('P3 显示帧超过预算，请减少步数或增大网格间距')
    images = np.full((frames, 1, layers, ny, nx), np.nan, dtype='<f4') if frames else None
    def guard(*_):
        if monotonic()-started > 900:
            raise TimeoutError('P3 求解超过 900 秒，请增大间距或减少步数')

    guard()
    times, z, records = [], [], []
    power = sum(row[-1] for row in d['sources'])
    energy = rejected = supplied = 0.
    profile = schedule.metadata() if schedule else None
    initial_fallbacks = fvm.pardiso_stats()['fallbacks']
    if diag['mesh_reused']:
        progress.enter_phase('steady', message='P3 · 已复用独立层几何，核对固定热路及稳态分解')
    else:
        progress.enter_phase('steady', message='P3 · 各层独立建网、重叠积分与稳态求解')
    ref = session.solve(**options, progress=guard)
    guard()
    model = session.model
    steady_residual = float(np.max(abs(model.K@ref.rise-model.power)))
    if feedback is not None:
        steady_residual = feedback.frames[0]['residual_W']
        power = feedback.frames[0]['total_W']
        for port,value in zip(ports,feedback.frames[0]['source_W']):
            port['power_W'] = value
    if not math.isclose(ref.stats['watts'], power, rel_tol=1e-10, abs_tol=1e-12):
        raise ValueError('P3 注热功率与输入不符')
    if frames and not memory.check_desktop_growth('p3_sampling', pixels*120)[0]:
        raise MemoryError('P3 独立层显示插值超出内存预算')
    sample, counts = _samplers(model, case.domain, outline, d['probes'], w, h, nx, ny, frames)
    sizes = [len(stages) for _,_,stages in packages]
    junctions = model.offsets[layers] + np.cumsum([0]+sizes)[:-1]
    aux_ids = np.concatenate([junctions,np.asarray(model.boundary_ids,dtype=int)])
    aux_names = names + list(model.boundary_names)
    def flux(rise):
        flows = []
        if model.boundary_info:
            for (_,k,row,_),target in zip(model.contact_maps,model.boundary_info['targets']):
                sink = 0. if target is None else rise[target]
                flows.append(float(row.data @ (rise[model.offsets[k]+row.indices]-sink)))
        return dict(contact_W=flows,ambient_W=float(model.g @ rise))
    transfers = [flux(ref.rise)]
    aux_steady = [ref.rise[aux_ids].tolist()]
    aux = []
    steady = sample(ref.field, images[0,0] if frames else None)
    records.append(ref.stats)
    peak = float(ref.field.max())
    frame_peaks = [d['ambient']+peak]
    peak_t = None
    if n:
        if enabled and not session.separate_transient():
            diag['reason'] += '。受内存预算限制，稳态和瞬态共用一个分解槽'
        progress.enter_phase('transient', message='P3 · 从环境温度开始后向欧拉积分')
        peak = 0.
        previous = None
        aux.append([[0.]*len(aux_names)])
        times = [0.] + [t for t,_,_ in intervals]
        z.append([[0.]*len(d['probes'])])
        footprints = options['sources']
        for i,(end,dt,watts) in enumerate(intervals, 1):
            guard()
            if schedule:
                options['sources'] = [(k,region,p) for (k,region,_),p in zip(footprints,watts)]
            res = session.solve(**options, previous=previous, dt=dt, progress=guard)
            if feedback is not None:
                watts = feedback.frames[-1]['source_W']
            total = math.fsum(watts) if feedback is None else feedback.frames[-1]['total_W']
            if not res.stats['assembly_reused'] or not math.isclose(
                    res.stats['watts'], total, rel_tol=1.e-10, abs_tol=1.e-12):
                raise ValueError('P3 时序注热映射或板模型发生变化')
            records.append(res.stats)
            aux.append([res.rise[aux_ids].tolist()])
            z.append(sample(res.field, images[i,0] if frames else None))
            frame_peaks.append(d['ambient']+float(res.field.max()))
            if res.field.max() > peak:
                peak, peak_t = float(res.field.max()), times[i]
            transfers.append(flux(res.rise))
            rejected += dt*transfers[-1]['ambient_W']
            supplied += dt*total
            stored = float(model.C @ res.rise)
            error = abs(stored+rejected-supplied)
            if schedule:
                profile['steps'].append(dict(t_s=end, dt_s=dt, source_W=list(watts),
                                             input_J=supplied, stored_J=stored, rejected_J=rejected))
                if feedback and feedback.current_record:
                    profile['steps'][-1].update(copper_W=feedback.frames[-1]['joule_W'], total_W=total)
            scale = supplied if schedule else max(1., supplied)
            if not np.isfinite(error) or error > 1.e-7*scale:
                raise ValueError('P3 瞬态能量不闭合')
            energy = max(energy, error)
            if feedback is not None:
                feedback.frames[-1].update(t_s=end, dt_s=dt, input_J=supplied, stored_J=stored,
                                           rejected_J=rejected, energy_error_J=error)
            previous = res
            progress.update(steps_done=i, steps_total=n)
    routes = sorted({backend for row in records for backend in row['actual']})
    if fvm.pardiso_stats()['fallbacks'] != initial_fallbacks:
        raise ValueError('P3 Pardiso 发生回退，拒绝本次求解')
    if session.fallbacks:
        raise ValueError('P3 后端回退，停止计算：' + '; '.join(session.fallbacks))
    if (not routes and power != 0) or set(routes)-{'pardiso','superlu'}:
        raise ValueError('P3 未取得可验证的直接分解后端')
    stats = dict(active=True, method='block_cg', frame_peak_C=frame_peaks, pitch_mm=pitch, backend=routes or ['零功率 · 无迭代'], fallback=False,
                 layer_controls=np.diff(model.offsets[:layers+1]).tolist(),
                 package_nodes=sum(sizes), boundary_nodes=len(model.boundary_ids),
                 package_capacity_J_K=float(model.C[model.offsets[layers]:model.offsets[layers]+sum(sizes)].sum()), probe_samples=counts,
                 layer_vertices=[len(m.xy) for m in model.meshes],
                 via_count=len(case.vias), passive_vias=len(case.passive_vias), slots=len(case.slot_rims),
                 capacity_J_K=float(model.C.sum()), peak_energy_error_J=energy,
                 max_residual=max(r['residual'] for r in records), solves=records,
                 elapsed_s=monotonic()-started)
    if schedule:
        if feedback is not None:
            profile.update(reference_energy_J=profile['energy_J'], reference_total_J=profile['total_J'])
            profile['energy_J'] = [math.fsum(r['dt_s']*r['source_W'][j] for r in profile['steps'])
                                   for j in range(len(schedule.names))]
            profile['total_J'] = math.fsum(profile['energy_J'])
        if feedback is not None and feedback.current_record:
            profile['copper_J'] = math.fsum(r['dt_s']*r['joule_W'] for r in feedback.frames[1:])
            profile['device_J'] = profile['total_J']
            profile['total_J'] += profile['copper_J']
        if not math.isclose(supplied, profile['total_J'], rel_tol=1.e-12):
            raise ValueError('P3 时序输入能量与分段积分不符')
        stats['schedule'] = profile
    if frames:
        from .independent_display import export_mesh
        stats['display_mesh'] = export_mesh(model)
    guard()
    if feedback is not None:
        stats['feedback'] = dict(frames=feedback.frames,names=[r[0] for r in d['sources']],
                                 method='Picard + safeguarded Anderson(2)' if any(r['acceleration_trials'] for r in feedback.frames) else 'Picard',
                                 limit_C=feedback.limit)
        notes.append('P3 非线性 · 环境冷启动，检查步末温度、功率、热方程与热平衡。'
                     '瞬态首帧是独立稳态参考。PCB 铜箔可温变，孔壁、介质、封装与壳体材料固定。'
                     '云图逐层插值，孔内显示最近孔壁。未解析步内峰值。')
        if feedback.rad:
            notes.append('辐射仅计上下表面控制温度到环境或内壁，视角系数取 1，侧壁保留固定换热。')
    else:
        notes.append('P3 实验 · 独立层固定参数，云图为逐层有限元插值，孔内显示最近孔壁。测点按 13×13 有效板材采样。')
    timed = feedback is not None and feedback.current_record is not None
    if timed:
        device = math.fsum(r['dt_s']*math.fsum(r['source_W']) for r in feedback.frames[1:])
        copper = math.fsum(r['dt_s']*r['joule_W'] for r in feedback.frames[1:])
        if not math.isclose(supplied,device+copper,rel_tol=1.e-12):
            raise ValueError('P3 电流时序铜损与器件输入能量不闭合')
        stats['current_schedule'] = dict(steps=n, duration_s=times[-1], initial='ambient',
            device_J=device, copper_J=copper, total_J=supplied,
            reference='mean_loss', networks=[
                dict(name=m.name,energy_J=math.fsum(r['dt_s']*r['networks'][j]['joule_W'] for r in feedback.frames[1:]))
                for j,m in enumerate(feedback.dc.members)])
        notes.append('P3 I(t) · 逐断点积分电流二阶矩，步末温度更新电阻。电压电流为区间有符号均值，'
                     '功率为区间平均损耗。稳态参考采用全记录平均损耗。未计算开关过程或频变阻抗。')
    if schedule and feedback is not None:
        notes.append('P3 多段表为参考温度绝对功率，替代原基准。稳态先取各源均值再温度反馈，瞬态按步末温度反馈。')
    elif schedule:
        notes.append('P3 多段 · 各段采用起点绝对功率，末行只标记结束。初始温度为环境温度，未自动平均开关周期。'
                     '稳态对照使用各源全记录平均功率，瞬态按原断点积分，每步显示该步施加的功率。')
    elif n and not timed:
        notes.append('P3 采用固定等步长，每步输出一帧，首帧为独立的持续加热稳态对照。')
    lim = float(d['nonlinear'].get('tLimitC',175))
    peak_tj = max((max(row[0][:len(names)]) for row in (aux if n else [aux_steady])), default=0.) if names else 0.
    if names:
        notes.append('P3 固定 Cauer：已绑定热源仅注入结节点，末级按框内同层全部铜面面积并联，未绑定热源直接注入铜面。热路须终止于焊盘，不含额外壳体或环境支路。')
    result = engine.evaluate_verdict(d['ambient']+max(peak,peak_tj), lim, converged=True, stop_reason='completed',
                                     has_cauer_tj=bool(names), fuse=False)
    result.update(power_W=[power], w=w, h=h, layers=layers, nx=nx, ny=ny, nodes=ref.stats['thermal_dofs'],
                  actual_grid=[w/nx,h/ny], stackup_gaps=list(problem.board.gap_thicknesses()*1000),
                  vias=[[v.x*1000,v.y*1000,v.diameter*1000] for v in problem.vias],
                  notes=notes, ports=ports, independent_thermal=stats, refinement_status='independent',
                  steady=steady, balance=ref.stats['balance_W'], residual_W=steady_residual,
                  runMode=d['runMode'], time_kind='transient' if n else 'steady', nonlinearMode=feedback is not None,
                  t=times, z=z, aux_names=aux_names, aux_steady=aux_steady, aux=aux,
                  transient_balance_W=max(r['balance_W'] for r in records),
                  moment_labels=[], moment_times_s=[], default_moment_idx=0, snapshot_meta=None,
                  boundary_flux=[], maps=[])
    if model.boundary_info:
        notes.extend(model.boundary_info['notes'])
        stats['boundary_frames'] = transfers
        notes.append('P3 接触按实际板材面积积分。热流以离开 PCB 为正，散热块出口接内壁或裸板环境。集中壳体未检查三维干涉。')
        for key in ('shell','heatsink_paths'):
            if key in model.boundary_info:
                result[key] = deepcopy(model.boundary_info[key])
        stats['contacts'] = [dict(layer=k+1,area_mm2=r.area,coefficient_W_m2K=h,
                                  conductance_W_K=h*r.area*1.e-6,block=owner)
                             for owner,k,r,h in options['boundary']['items']]
        stats['deduct_tim_occlusion'] = options['boundary']['deduct']
    if n:
        result.update(transient_board_peak_C=d['ambient']+peak, transient_board_peak_s=peak_t)
    if frames:
        result.update(fields_meta=dict(moments=frames, cases=1, layers=layers, ny=ny, nx=nx, dtype='float32'),
                      moment_labels=['记录平均损耗稳态' if timed else '记录平均功率稳态' if schedule else '持续发热稳态']+
                      [f'{i} · {t:.9g} s' if schedule or timed else f'{t:.6g} s' for i,t in enumerate(times[1:],1)],
                      moment_times_s=[None]+times[1:], default_moment_idx=n)
        if not memory.check_desktop_growth('p3_pack', images.nbytes*2)[0]:
            raise MemoryError('P3 帧打包超出内存预算')
    steady_hit = records[0]['cross_job_factor_reused']
    transient_hit = any(rec['cross_job_factor_reused'] for rec in records[1:])
    built = sum(rec['numeric_builds'] for rec in records)
    used = sum(rec['numeric_reuses'] for rec in records if rec['cross_job_factor_reused'])
    if diag['mesh_reused'] and n and not transient_hit and built:
        diag['reason'] += '。未命中可用的相同步长分解'
    diag.update(assembly_reused=records[0]['assembly_reused'],
                steady_factor_reused=steady_hit, transient_factor_reused=transient_hit,
                factor_reused=steady_hit or transient_hit, numeric_builds=built,
                factor_detail=f'跨次使用 {used} 个分块分解，新建 {built} 个' if built or used else '零右端，无分块分解调用',
                geometry_s=diag['geometry_s']+records[0]['mesh_s'],
                assembly_s=records[0]['assembly_s']-records[0]['mesh_s'] if not diag['mesh_reused'] else 0.,
                factor_s=sum(rec['factor_s'] for rec in records),
                solve_s=sum(rec['cg_s']-rec['local_factor_s'] for rec in records),
                prepare_s=sum(rec['prepare_s']-rec['coarse_factor_s'] for rec in records))
    stats['job_cache'] = diag
    output = images.tobytes() if frames else None
    diag['total_s'] = monotonic()-started
    return result, output
