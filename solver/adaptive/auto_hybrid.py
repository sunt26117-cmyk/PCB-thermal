"""Load-selected mixed-element windows driven by the completed board solution.

These are local solves with prescribed cut temperatures. Their heat input,
temperatures and voltage never replace the board budget or pass/fail decision.
"""
from copy import copy
from time import perf_counter

import numpy as np
from scipy.ndimage import map_coordinates

import progress


class Cut:
    """Interpolate packed temperature rises in space and time, without copying the board."""
    def __init__(self, result, data, bounds, ambient, horizon):
        self.ambient = ambient
        self.time = horizon
        self.times = result['moment_times_s']
        x, y, right, top = bounds
        meta = result['fields_meta']
        self.source = 'board'
        for m in result.get('window_fields_meta') or [result.get('submodel_fields_meta')]:
            if (m and m['x0_mm'] <= x and m['y0_mm'] <= y
                    and right <= m['x0_mm']+m['w_mm'] and top <= m['y0_mm']+m['h_mm']):
                meta = m
                self.source = 'submodel'
                break
        self.origin = [meta.get('x0_mm', 0.), meta.get('y0_mm', 0.)]
        self.scale = np.array([meta['nx']/meta.get('w_mm', result['w']),
                               meta['ny']/meta.get('h_mm', result['h'])])
        shape = tuple(meta[k] for k in ('moments', 'cases', 'layers', 'ny', 'nx'))
        if shape[1] != 1 or len(self.times) != shape[0]:
            raise ValueError('局部混合网格需要单一负载工况的温度场')
        self.frames = np.frombuffer(data, '<f4', count=int(np.prod(shape)),
                                    offset=4*meta.get('offset_floats', 0)).reshape(shape)[:, 0]
        if horizon is None:
            self.steady = self.times.index(None)
        else:
            # The steady frame is never a transient initial condition.
            timed = {t:i for i,t in enumerate(self.times) if t is not None}
            timed.setdefault(0., None)
            self.knots = np.array(sorted(timed))
            self.indices = [timed[t] for t in self.knots]
            if len(timed) < 2 or self.knots[-1] < horizon-1.e-6:
                raise ValueError('缺少加热末端温度场，无法映射瞬态切边')

    def __call__(self, k, xy):
        ij = ((xy-self.origin)*self.scale-.5).T[::-1]

        def at(frame):
            if frame is None:
                return 0.
            return map_coordinates(self.frames[frame, k], ij, order=1, mode='nearest', output=float)

        if self.time is None:
            rise = at(self.steady)
        else:
            i = min(max(1, np.searchsorted(self.knots, self.time)), len(self.knots)-1)
            t0, t1 = self.knots[i-1:i+1]
            f = min(1., (self.time-t0)/(t1-t0))
            rise = (1-f)*at(self.indices[i-1])+f*at(self.indices[i])
        if not np.isfinite(rise).all():
            raise ValueError('窗口切边超出有效温度场')
        return self.ambient+rise


def _geometry(d, problem):
    """Spatial indexes in artwork coordinates, windows in board-local mm."""
    import shapely as s
    from shapely.affinity import translate
    from signal_integrity import patch_geometry
    if d.get('files'):
        # Exclude power, currents, snapshots and other mutable load settings.
        data = {key:d[key] for key in ('files','edge','drill','pth','parts','thick') if key in d}
        board, reused = patch_geometry(data)
        n = len(d.get('vias') or ())
        # engine.board appends manual holes after imported PTH records.
        vias = problem.vias[-n:] if n else ()
    else:
        b = problem.board
        domain = s.box(0., 0., b.width*1000, b.height*1000)
        indexes = []
        for k in range(b.layers):
            regions = [s.Polygon(z.polygon*1000) for z in problem.zones if z.layer == k and z.fill]
            indexes.append((s.STRtree(s.get_parts(s.union_all(regions))), None))
        board = dict(_domain=domain, _drill_cut=s.Polygon(), _slot_rims=[], _indexes=indexes,
                     _drill_index=s.STRtree([]), _drill_layers={}, _drill_owners=[],
                     origin_mm=(0., 0.), layers=list(range(b.layers)), warnings=[])
        reused, vias = False, problem.vias
    if not vias:
        return board, reused

    # Add manual drills to a private copy. Never edit the SI geometry cache.
    if any(v.filled or v.fill_k for v in vias):
        raise ValueError('补孔包含填充材料，保留原网格的填孔热路')
    origin = board['origin_mm']
    xy = np.array([(v.x*1000, v.y*1000) for v in vias])+origin
    discs = s.buffer(s.points(xy), [v.diameter*500 for v in vias], quad_segs=24)
    merged = s.union_all(discs)
    cut = translate(merged, -origin[0], -origin[1])
    if (not board['_domain'].covers(cut) or board['_drill_cut'].intersects(cut)
            or len(s.get_parts(merged)) != len(vias)):
        raise ValueError('补孔重叠或超出板框，无法独立解析孔壁')
    old = board['_drill_index'].geometries
    indexes = []
    contacts = dict(board['_drill_layers'])
    for k, (tree, _) in enumerate(board['_indexes']):
        i, j = tree.query(discs, predicate='intersects')
        if not len(i):
            indexes.append((tree, None))
            continue
        rims = s.intersection(s.boundary(discs[i]), tree.geometries[j])
        for idx in np.unique(i[s.length(rims) > 1.e-8]):
            contacts.setdefault(len(old)+int(idx),set()).add(k)
        shapes = tree.geometries.copy()
        ids = np.unique(j)
        shapes[ids] = s.difference(shapes[ids], merged)
        indexes.append((s.STRtree(s.get_parts(shapes)), None))
    return dict(board, _drill_cut=board['_drill_cut'].union(cut), _indexes=indexes,
                _drill_index=s.STRtree(np.r_[old, discs]), _drill_layers=contacts,
                _drill_owners=[*board['_drill_owners'], *(['manual']*len(discs))]), reused


def _plans(d, board, load):
    from .auto_window import select_windows
    if load is None:
        return select_windows(d, board)
    low, high = np.reshape(board['_domain'].bounds, (2, 2))
    choices = [load.required_bounds] if load.required_bounds is not None else []
    for xy in load.candidates[:8]:
        choices.append(np.r_[np.maximum(low, np.subtract(xy, .5)), np.minimum(high, np.add(xy, .5))])
    error = '没有可用的局部电流路径'
    for bounds in choices:
        try:
            return select_windows(d, board, dict(bounds_mm=bounds, current_A=load.peak_A))
        except ValueError as exc:
            error = str(exc)
    if d.get('sources'):
        return select_windows(d, board)
    raise ValueError(error)


def _pad_sources(case, board, d, result, info):
    """Reuse the solved pad shares. Clip copper-only contacts by actual Cu area."""
    import shapely as s
    from shapely.affinity import translate
    ports = {p['name']:p for p in result.get('ports', []) if p.get('role') == 'source'}
    sources, packages = [], []
    window = s.box(*case.bounds)

    def inject(k, box, watts):
        if not watts or not window.intersects(box):
            return
        piece = box.intersection(case.copper[k])
        if not piece.area:
            if window.covers(box):
                raise ValueError('全板焊盘在窗口内没有连续铜接触')
            return
        if not window.covers(box):
            tree = board['_indexes'][k][0]
            contact = translate(box, *board['origin_mm'])
            total = s.area(s.intersection(tree.geometries[tree.query(contact)], contact)).sum()
            if total < piece.area-1.e-8 or not total:
                raise ValueError('铜面接触面积裁剪失败')
            watts *= min(1., piece.area/total)
        sources.append((k, piece, watts))

    for idx, (k, region, watts) in zip(info['source_indices'], case.sources):
        name, _, cx, cy, a, b, total = d['sources'][idx]
        first = len(sources)
        pads = (d.get('sourcePads') or {}).get(name)
        port = ports.get(name, {})
        if pads:
            entries = port.get('pad_shares')
            if not entries or port.get('pad_mode') == 'paths':
                raise ValueError(f'{name} 缺少可直接使用的焊盘功率分流')
            for entry in entries:
                pad = pads[entry['index']-1]
                x, y = entry['x_mm'], entry['y_mm']
                w, h = pad['w'], pad['h']
                inject(k, s.box(x-w/2, y-h/2, x+w/2, y+h/2), total*entry['share'])
        elif port.get('copperOnly', d.get('copperOnly')):
            inject(k, s.box(cx-a/2, cy-b/2, cx+a/2, cy+b/2), total)
        else:
            sources.append((k, region, watts))
        stages = (d.get('packages') or {}).get(name)
        if stages:
            if idx in info['partial_sources']:
                raise ValueError(f'{name} 封装跨越切边，不能截断热容')
            packages.append((name, stages, sources[first:]))
    case.sources = sources
    case.device_count = len(sources)
    return packages


def _frozen_materials(case, d, result, raw, info, horizon):
    """Take the global effective films and in-plane k at the evaluation time."""
    from physics_nonlinear import active_config, copper_k_at_temp, film_coefficients
    nl = active_config(d)
    copper = nl.get('copperK') or {}
    films = (nl.get('autoNaturalConv') or
             (nl.get('convectionInputMode') == 'conv_only' and (nl.get('radiation') or {}).get('enabled')))
    if not (copper.get('enabled') or films):
        return
    # Match the full-board geometry and its thermal state, never the dimensions
    # of a local cut, for film correlations.
    field = Cut(dict(result, window_fields_meta=[], submodel_fields_meta=None), raw, case.bounds,
                d['ambient'], horizon)
    if horizon is None:
        frame = field.steady
    else:
        i = np.argmin(abs(field.knots-horizon))
        if abs(field.knots[i]-horizon) > 1.e-6:
            raise ValueError('冻结温变物性需要加热末端快照')
        frame = field.indices[i]
    means = np.nanmean(field.frames[frame], axis=(1,2), dtype=float)+d['ambient']
    if not np.isfinite(means).all():
        raise ValueError('无法确定全板平均温度')
    if copper.get('enabled'):
        case.layer_k = copper_k_at_temp(means, copper.get('kRef',398.), copper.get('aK',-.13),
                                        copper.get('tRef',25.))
        info['warnings'].append('局部面内铜热导按全板各层末态平均温度冻结')
    if films:
        b = case.board_template = copy(case.board_template)
        eff = (result.get('nonlinear_log') or {}).get('eff_h') or {}
        ht, hb, hs, rt, rb, rs = film_coefficients(b, nl, means[0], means[-1], b.ambient, b.ambient)
        if horizon is not None:
            eff = {}
        b.h_top, b.h_bottom = eff.get('h_top_eff', ht+rt), eff.get('h_bot_eff', hb+rb)
        b.h_side = eff.get('h_side_eff', hs+rs)
        info['warnings'].append('局部换热系数按全板末态冻结')
        if rt or rb or rs:
            info['warnings'].append('自动局部复核采用每面的等效辐射系数，未在窗内逐格迭代热点辐射。请以整板非线性求解为准。')


def _timeline(d, horizon, load):
    if horizon is None:
        return [(None, None, None)]
    points = set(np.linspace(0., horizon, min(60, max(4, int(d['steps'])))+1))
    if load:
        points.update(t for t in load.switches if 0. < t < horizon)
    times = sorted(points)
    return [(float(t), float(f'{t-a:.13g}'), float(.5*(a+t))) for a,t in zip(times, times[1:])
            if t-a > 1.e-13*horizon]


def _solve(case, cfg, d, cut, load, electric, horizon, packages):
    from .hybrid_patch import CoupledPatch, add_view, heater_power
    from contextlib import closing
    from .mixed_backend import Backend
    with closing(Backend.from_project(d)) as backend:
        design = electric['current_A'] if load else 0.
        cut.time = horizon
        system = CoupledPatch(case, cfg['pitch_mm'], electric_pitch=cfg['electric_pitch_mm'],
                              ambient_C=d['ambient'], cut_C=cut, load_current_A=design, horizon_s=horizon,
                              backend=backend)
        start = perf_counter()
        if packages:
            system.heat.add_packages([(name, stages, heater_power(system.heat, sources))
                                      for name, stages, sources in packages])
        history = []
        T = None
        groups = []
        if load and electric['mode'] == 'projected' and horizon is not None:
            fixed = heater_power(system.heat, case.sources[:electric['first_source']])
            for g in electric['groups']:
                lo = g['first_source']
                q = heater_power(system.heat, case.sources[lo:lo+g['source_count']])
                groups.append((g['network'], q))
        for t, dt, midpoint in _timeline(d, horizon, load):
            if dt is not None:
                cut.time = t
                system.heat.update_cut(cut)
            amps = design*load.scale(midpoint) if load else 0.
            if groups:
                system.base = fixed.copy()
                for network, q in groups:
                    system.base += load.scale(midpoint, network)**2*q
            T, row = system.solve(amps, previous_C=T, dt=dt, within_design=True)
            if packages:
                row['junction_C'] = system.heat.accept_packages()
                row['package_capacity_J_K'] = system.heat.package_capacity_J_K
            if load and electric['mode'] == 'projected':
                row['joule_W'] = sum(g['projected_W']*load.scale(midpoint, g['network'])**2
                                     for g in electric['groups'])
                row['heater_W'] = sum(w for _,_,w in case.sources[:electric['first_source']])
                row['projection_error_W'] = abs(float(system.base.sum())-row['heater_W']-row['joule_W'])
            driven = load.scale(midpoint)*load.current_A if load else 0.
            if dt is not None:
                history.append(dict(time_s=t, current_A=driven, junction_C=row.get('junction_C', {}), **{key:row[key] for key in
                                    ('peak_C','joule_W','drop_V','balance_W','iterations','storage_W','heater_W')}))
        row.update(solve_s=perf_counter()-start, history=history, current_A=driven, time_s=horizon,
                   layer=case.layer, vias=len(case.vias), mapped_cut=True, cut_C=None,
                   bounds_mm=list(case.bounds), pitch_mm=cfg['pitch_mm'], cut_source=cut.source)
        if load:
            row['electrical_load'] = electric
        add_view(row, system, T)
        return row


def _window(d, board, problem, cfg, info, result, raw, load, horizon):
    from .hybrid_patch import geometry_patch
    case = geometry_patch(d, board, cfg)
    case.board_template = problem.board
    if d.get('pads') or d.get('heatsinkBlocks'):
        import shapely as s
        from .boundaries import contacts
        nl = d.get('nonlinear') or {}
        deduct = nl.get('deductTimOcclusion', bool(load or nl.get('enabled')))
        pads = []
        for owner, k, x, y, w, h, extra in contacts(d, problem.board):
            rect = s.box(x-w/2, y-h/2, x+w/2, y+h/2)
            if rect.intersection(case.domain).area:
                if owner is not None:
                    raise ValueError('窗口涉及动态散热块，保留原网格热路')
                pads.append((k, rect, extra, deduct))
        case.contacts = tuple(pads)
    packages = _pad_sources(case, board, d, result, info)
    _frozen_materials(case, d, result, raw, info, horizon)
    if case.sources:
        case.layer = max(case.sources, key=lambda x:x[2])[0]
    cut = Cut(result, raw, case.bounds, d['ambient'], horizon)
    electric = load.apply(case) if load else None
    if not case.sources and case.foil is None:
        raise ValueError('局部窗口没有有效负载')
    try:
        row = _solve(case, cfg, d, cut, load, electric, horizon, packages)
    except ValueError as exc:
        if not load or electric['mode'] != 'sheet':
            raise
        electric = load.apply(case, force_project=True)
        electric['reason'] += '（'+str(exc)+'）'
        row = _solve(case, cfg, d, cut, load, electric, horizon, packages)
    # Signal naming is irrelevant to a geometry-only window. Circuit retains
    # responsibility for resolving the electrical islands and terminals.
    warnings = [w for w in board['warnings'] if not w.startswith(('网络按铜面', '未找到有效网名', 'X2 仅采用'))
                and '已排除相关网' not in w] + info['warnings']
    if row['load_adaptive']['thermal'].get('resin_limited'):
        warnings.append('直接受热的基材过宽或窄于可用步长，额外加密受预算限制')
    if load and electric['reason']:
        warnings.append(electric['reason'])
    if horizon and len(result['moment_times_s']) < 4:
        warnings.append('全板瞬态快照稀疏，切边在已保存的时刻间线性插值')
    row.update(label='、'.join(info['source_names']) or info['reason'], selection=info,
               quality=cfg['quality'], warnings=warnings)
    return row


def _attach(d, result, problem, circuit, thermal_ctx):
    import engine
    from pcbthermal.fvm import record_direct_factors
    from shapely.errors import ShapelyError
    if not result.get('fields_meta') or not engine.LAST_FIELD_BYTES:
        raise ValueError('缺少用于映射切边的温度场')
    if d.get('mode') != 'load' or d.get('runMode') not in ('pulse', 'steady'):
        raise ValueError('自动混合网格支持负载稳态和单次脉冲')
    if (d.get('ecu') or (d.get('environment') or {}).get('mode', 'bare') != 'bare'
            or d.get('packagePaths')):
        raise ValueError('存在外壳或多热路封装，保留全板热路求解')
    horizon = float(d['heat']) if d['runMode'] == 'pulse' else None
    from physics_nonlinear import active_config
    models = active_config(d).get('powerModels') or {}
    inherit = any(m.get('enabled', True) for m in models.values())
    if inherit:
        powers = (result.get('nonlinear_log') or {}).get('final_powers_W') or []
        if horizon or len(powers) != len(d['sources']):
            raise ValueError('动态器件功率需要原热网格逐步反馈，未将稳态功率套用到瞬态')
        d = dict(d, sources=[[*src[:6], watts] for src, watts in zip(d['sources'], powers)])
    if horizon is None and (result.get('nonlinear_log') or {}).get('converged') is False:
        raise ValueError('全板稳态尚未收敛，无法确定切边温度')
    started = perf_counter()
    board, reused = _geometry(d, problem)
    import_s = perf_counter()-started
    load = None
    if circuit is not None:
        from .auto_electric import ElectricLoad
        load = ElectricLoad(d, circuit, thermal_ctx, result['electrical'])
    plans = _plans(d, board, load)
    windows, errors = [], []
    for cfg, info in plans:
        if inherit:
            info['warnings'].append('器件功率取全板已收敛稳态反馈值')
        progress.emit_now(message='自动混合网格 · 局部求解 %d/%d' % (len(windows)+len(errors)+1, len(plans)))
        try:
            # The local pilot and solve own their diagnostics. Keep their mixed
            # backend out of the board's progress stream and final desktop snapshot.
            # Mesh review uses a separate callback, independent of progress_scope.
            factors = {}
            with progress.progress_scope(None), record_direct_factors(factors):
                row = _window(d, board, problem, cfg, info, result, engine.LAST_FIELD_BYTES, load, horizon)
            row.update(direct_factors=factors, geometry_reused=reused or bool(windows),
                       import_s=0. if windows else import_s)
            windows.append(row)
        except (ValueError, RuntimeError, ArithmeticError, ShapelyError) as exc:
            errors.append(str(exc))
    return dict(active=bool(windows), windows=windows, reason='；'.join(errors), geometry_s=import_s,
                scope='local', mapped_cut=True)


def attach(d, result, problem, circuit=None, thermal_ctx=None):
    """Optional refinement must never invalidate the accepted global result."""
    import sys
    if d.get('auto_hybrid') is False or d.get('checkOnly') or sys.platform == 'emscripten':
        return
    started = perf_counter()
    try:
        from shapely.errors import ShapelyError
        try:
            details = _attach(d, result, problem, circuit, thermal_ctx)
        except ShapelyError as exc:
            raise ValueError(f'局部板图几何处理失败，保留原求解结果。{exc}') from exc
    except (ValueError, RuntimeError, ArithmeticError, ImportError, MemoryError) as exc:
        details = dict(active=False, windows=[], reason=str(exc) or '局部混合网格内存不足')
    details['preset'] = d.get('hybrid_quality', 'balanced')
    details['total_s'] = perf_counter()-started
    result['auto_hybrid'] = details
