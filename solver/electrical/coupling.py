"""Public DC, network-pick, electrothermal and ampacity entry points."""
import os
from time import perf_counter

import numpy as np

import progress
from .ampacity import search
from .multinet import build_circuit
from .events import ExceedanceTracker
from .via_history import Recorder, requested_indices
from .topology import Topology, number, require


class _RecheckMesh(Exception):
    """Exit a non-convergent experimental solve before starting the reference."""


class JouleLoad:
    """One excitation trial. Only accepted time steps enter thermal limits."""

    def __init__(self, circuit, ctx, data, current, event_refine=True):
        self.circuit = circuit
        self.net = ctx['net']
        self.ambient = float(data['ambient'])
        self.current = current
        self.cfg = circuit.cfg
        self.event_refine = bool(event_refine)
        self.tracker = None
        self.limit = float(data['nonlinear'].get('tLimitC', 175.))
        if 'rise_limit_K' in self.cfg:
            self.limit = min(self.limit, self.ambient + number(self.cfg['rise_limit_K'], 0, 2000, '温升限值'))
        self.drop_limit = number(self.cfg.get('drop_limit_mV', 1e12), 0, 1e12, '压降上限')
        self.tj_limits = {str(k): number(v, -100, 2000, '结温上限')
                          for k, v in self.cfg.get('tj_limits_C', {}).items()}
        require(not (self.tj_limits.keys() - data.get('packages', {}).keys()
                     - data.get('packagePaths', {}).keys()), '结温限值需要对应的 Cauer 或多热路封装')
        self.peak = -np.inf
        self.board_peak = -np.inf
        self.drop = 0.
        self.margin = np.inf
        self.first = None
        self.hotspot = None
        self.powered_state = None
        self.powered_time = None
        self.last_drop = 0.
        self.power_history = []
        self.load_seconds = 0.
        self.load_calls = 0
        self.probe_calls = 0
        self.transient_start = None
        self.record = self.cfg.get('record_history', True) and data.get('fields') is not False
        self.via_recorder = (Recorder(circuit,self.cfg['via_history_indices'])
                             if self.cfg.get('via_history_indices') else None)

    def __call__(self, theta, scale):
        current = self.current * float(scale)
        start = perf_counter()
        q, watts = self.circuit.load(current, theta, self.ambient)
        self.load_seconds += perf_counter() - start
        self.load_calls += 1
        self.last_drop = self.circuit.drop_mv(current)
        self.last_power = watts
        return q, watts

    def attach_tracker(self, aux_map):
        self.transient_start = perf_counter()
        if hasattr(self.circuit, 'begin_transient'):
            self.circuit.begin_transient()
        self.tracker = ExceedanceTracker(self, aux_map, config=self.cfg)
        if not self.event_refine:
            # Search can skip root polishing, never the midpoint safety check.
            self.tracker.cfg['max_evals'] = 0
        if hasattr(getattr(self.net, 'mesh', None), 'merge_watch'):
            return self._watch_accepted
        return self.tracker.on_accept

    def _watch_accepted(self, stepper, before, after, *args, **kwargs):
        # The tracker can also evaluate rejected midpoints for event location.
        # Only committed substeps should affect the mesh indicator.
        from adaptive.net_coarsen import observe
        observe(self.net, after)
        return self.tracker.on_accept(stepper, before, after, *args, **kwargs)

    def _record_substep_thermal(self, state, time, margin, info):
        n = self.net
        size = getattr(n, 'board_size', n.problem.board.layers * n.ny * n.nx)
        board_peak = float(np.max(state[:size]) + self.ambient)
        self.board_peak = max(self.board_peak, board_peak)
        self.peak = max(self.peak, board_peak, float(info['temperature_C']))
        if margin < self.margin:
            self.margin = float(margin)
            if info['kind'] == 'board':
                loc = self.tracker._board_location(info['node_idx'])
            else:
                loc = dict(kind='junction', name=info['name'])
            self.hotspot = dict(**loc, time_s=float(time),
                                temperature_C=float(info['temperature_C']), margin_K=float(margin))

    def capture(self, state, time, aux, powered):
        n = self.net
        if time is None and hasattr(getattr(n, 'mesh', None), 'merge_watch'):
            from adaptive.net_coarsen import observe
            observe(n, state)
        size = getattr(n, 'board_size', n.problem.board.layers*n.ny*n.nx)
        idx = int(np.argmax(state[:size]))

        temperature = float(state[idx]+self.ambient)
        self.board_peak = max(self.board_peak, temperature)
        if hasattr(n, 'mesh'):
            location = n.location(idx, self.circuit.barrels)
        else:
            layer, row, col = np.unravel_index(idx, (n.problem.board.layers, n.ny, n.nx))
            location = dict(kind='board', layer=int(layer)+1, x_mm=float((col+.5)*n.dx*1000),
                            y_mm=float((row+.5)*n.dy*1000))
        margin = self.limit-temperature
        limit_used = self.limit
        self.peak = max(self.peak, temperature)
        for name, k in aux.items():
            if not name.startswith('Tj_'):
                continue
            tj = float(state[k]+self.ambient)
            self.peak = max(self.peak, tj)
            tj_lim = self.tj_limits.get(name[3:], self.limit)
            tj_margin = tj_lim - tj
            if tj_margin < margin:
                margin = tj_margin
                limit_used = tj_lim
                temperature = tj
                location = dict(kind='junction', name=name[3:])
        if not hasattr(n, 'mesh') and location['kind'] == 'board' and (margin < self.margin or (margin < 0 and self.first is None)):
            location['via_indices_in_cell'] = [
                i for i, via, _ in self.circuit.barrels
                if min(n.nx-1, int(via.x/n.dx)) == col and min(n.ny-1, int(via.y/n.dy)) == row
            ]
        if margin < self.margin:
            self.margin = margin
            self.hotspot = dict(**location, time_s=time, temperature_C=temperature, margin_K=margin)
        if powered:
            # Picard integrates midpoint power. Check voltage at the accepted endpoint.
            self(state, 1.)
            self.powered_state = state.copy()
            self.powered_time = time
            self.drop = max(self.drop, self.last_drop)
        if self.first is None and margin < 0:
            self.first = dict(**location, time_s=time, temperature_C=temperature, limit_C=limit_used,
                              constraint='temperature', method='steady' if time is None else 'substep_sample')
        elif self.first is None and powered and self.last_drop > self.drop_limit:
            self.first = dict(time_s=time, drop_mV=self.last_drop, drop_limit_mV=self.drop_limit,
                              constraint='drop', method='steady' if time is None else 'substep_sample')
        if self.via_recorder is not None:
            self.via_recorder.sample(state,time,self.ambient,self.current,powered)
        if self.record:
            self.power_history.append([time, self.last_power if powered else 0., self.last_drop if powered else 0.])

    def summary(self, result):
        log = result['nonlinear_log']
        resolved = bool(log['converged'] and log['status'] in ('converged', 'limit_exceeded'))
        return dict(resolved=resolved, exceeded=(self.first is not None or self.margin < 0 or self.drop > self.drop_limit)
                    if resolved else None, peak_C=self.peak, limit_C=self.limit, board_peak_C=self.board_peak,
                    margin_K=self.margin, max_drop_mV=self.drop, thermal_hotspot=self.hotspot,
                    first_exceeded=self.first, status=log['status'],
                    substeps_accepted=self.tracker.substeps_accepted if self.tracker is not None else 0)


def _mesh_overlay(net):
    """Return actual XY counts or exact leaves, independent of live progress delivery."""
    mesh = getattr(net, 'mesh', None)
    if mesh is None:
        if hasattr(net, 'nx') and hasattr(net, 'ny'):
            return dict(grid_shape=[int(net.nx), int(net.ny)])
        return {}
    # The desktop renderer merges contiguous edges. Budget for its sort buffers,
    # decoded coordinates, IPC and saved/live copies before sending large trees.
    limit = 1_000_000 if os.environ.get('PCB_THERMAL_NATIVE_64BIT') == '1' and np.dtype(np.intp).itemsize == 8 else 350_000
    count = len(mesh.size)
    if not 0 < count <= limit or max(mesh.shape) > 65535:
        return {}
    from pcbthermal import memory
    import base64
    reserve = count * (192 if count > 350_000 else 40)
    if not memory.check_desktop_budget('mesh_overlay', memory.process_rss_bytes()+reserve)[0]:
        return {}
    try:
        raw = np.empty((len(mesh.size), 3), dtype='<u2')
        raw[:, :2] = mesh.origin
        raw[:, 2] = mesh.size
        return dict(overlay=dict(encoding='u16le_xy_size', count=len(raw),
                    pitch_mm=(mesh.pitch*1000.).tolist(), data=base64.b64encode(raw).decode('ascii')))
    except MemoryError:
        return {}


def _publish_prepared_mesh(ctx, mode, spacing, pause):
    """Hand off the live XY mesh after Joule mapping, before any thermal step."""
    net = ctx['net']
    meta = ctx['info'].get('adaptive_mesh') or {}
    count = int(net.C.size)
    payload = dict(mesh=mode, board_nodes=count, nodes=count, fine_cell_mm=float(spacing),
                   prepare_seconds=meta.get('prepare_seconds', {}),
                   raster_cpu=meta.get('raster_cpu', {}), load_focus=meta.get('load_focus'),
                   source_edge_detail=meta.get('source_edge_detail'),
                   protect_high_loss=meta.get('protect_high_loss'))
    payload.update(_mesh_overlay(net))
    if 'net_coarsen' in meta:
        payload['net_coarsen'] = meta['net_coarsen'].copy()
    if 'grid_shape' in payload and meta.get('reason'):
        payload['reason'] = '网格守卫已选用整板细网格'
    elif 'grid_shape' not in payload and 'overlay' not in payload:
        payload['reason'] = '受网格规模或内存预算限制，无法显示网格线'
    start = perf_counter()
    if progress.is_active():
        progress.emit_now(message='网格已生成，等待继续热仿真' if pause else '网格已生成，正在准备热求解')
    progress.publish_mesh(payload, pause)
    if pause and progress.is_active():
        progress.emit_now(message='已继续，正在准备热求解')
    return perf_counter() - start if pause else 0.


def _recheck_limits(e, cfg, ambient):
    """Avoid making a marginal design decision on the experimental mesh."""
    mesh = e.get('adaptive_mesh') or {}
    merged = mesh.get('net_coarsen') or {}
    if merged.get('active') and (merged.get('needs_review') or not merged.get('samples')):
        return True
    if not (merged.get('active') or mesh.get('load_focus', {}).get('active')):
        return False
    margin = e.get('margin_K')
    drop = float(cfg.get('drop_limit_mV', 1.e12))
    minimum = 1. if merged.get('active') else .25
    return (not e['resolved'] or e['exceeded'] or margin is None
            or margin <= max(minimum, .01*abs(e['peak_C']-float(ambient)))
            or e['max_drop_mV'] >= .99*drop)


def run_electrical(project, fine=False):
    cfg = project['electrical']
    option = cfg.get('thermal_rom')
    if (cfg.get('action', 'coupled') == 'coupled' and isinstance(option, dict)
            and option.get('enabled') is True):
        from coupled_rom import run
        return run(project, fine, _dispatch_electrical)
    return _dispatch_electrical(project, fine)


def _dispatch_electrical(project, fine):
    cfg = dict(project['electrical'])
    action = cfg.get('action', 'coupled')
    run_mode = project.get('runMode', 'pulse')
    if action == 'pick':
        task_type = 'pick'
    elif action == 'dc':
        task_type = 'dc'
    elif action == 'ampacity':
        task_type = 'ampacity'
    else:
        task_type = 'et_steady' if run_mode == 'steady' else 'et_transient'
    with progress.task_scope(task_type):
        # DC has no thermal discretization. Direct API callers can opt into
        # the CAD electric mesh with hybrid_primary alone, unless a different
        # mesh mode was explicitly selected. Never divert pick or fine reruns.
        smart = cfg.get('thermal_mode', 'smart' if action == 'dc' else None) == 'smart'
        if (not fine and smart and action in ('dc', 'coupled', 'ampacity')
                and project.get('hybrid_primary') is True):
            from adaptive.mixed_primary import dispatch
            return dispatch(project, lambda: _run_with_review(project, cfg, action, fine))
        return _run_with_review(project, cfg, action, fine)


def _run_with_review(project, cfg, action, fine):
    try:
        result = _run_electrical_impl(project, fine=fine)
    except _RecheckMesh as exc:
        elapsed, prior_wait = exc.args
        key, indicator = 'net_coarsen', None
        reason = '铜边合并求解未收敛，已按原网格重新计算'
    else:
        if action != 'coupled' or not _recheck_limits(result['electrical'], cfg, project.get('ambient', 25.)):
            return result
        elapsed = result['electrical']['performance']['total_s']
        prior_wait = result['electrical']['performance'].get('mesh_wait_s', 0.)
        previous = result['electrical']['adaptive_mesh']
        key = 'net_coarsen' if previous.get('net_coarsen', {}).get('active') else 'load_focus'
        indicator = previous[key].get('max_indicator_K')
        thermal_review = previous[key].get('needs_review')
        del result, previous
        reason = ('合并区域温度变化较大，已按原网格重新计算' if thermal_review
                  else '工况网格接近或超过限值，或未收敛，已按原网格重新计算')
    request = dict(cfg.get('adaptive_mesh', project.get('adaptive_mesh')) or {})
    request.update(load_focus=False, balanced_focus=False, net_coarsen=False)
    cfg['adaptive_mesh'] = request
    # LAST_FIELD_BYTES and the tracker <-> load cycle otherwise keep
    # the previous fields and thermal matrix alive during mesh rebuild.
    import gc
    import engine
    engine.LAST_FIELD_BYTES = None
    gc.collect()
    if progress.is_active():
        progress.emit_now(message=reason)
    retry = dict(project, electrical=cfg)
    if cfg.get('save_stage_data') is True:
        from stage_archive import current as active_archive
        archive = active_archive()
        if archive is not None:
            archive.recheck(retry)
    result = _run_electrical_impl(retry, fine=fine)
    final = result['electrical']
    final['performance']['total_s'] += elapsed
    final['performance']['mesh_wait_s'] += prior_wait
    review = dict(active=False, reason=reason, review_s=elapsed)
    if indicator is not None:
        review['max_indicator_K'] = indicator
    final.setdefault('adaptive_mesh', {})[key] = review
    result.setdefault('notes', []).append(reason)
    return result


def probe_solver(project):
    """Use the production circuit and mesh, without running a thermal time step."""
    require(isinstance(project, dict) and isinstance(project.get('electrical'), dict),
            '请先配置电热工况')
    cfg = project['electrical']
    require(cfg.get('action', 'coupled') in ('coupled', 'ampacity'), '初算仅用于电热耦合或载流反推')
    fine = (cfg.get('action', 'coupled') == 'coupled' and cfg.get('thermal_mode', 'legacy') == 'legacy'
            and bool((project.get('submodel') or {}).get('enabled')))
    return _run_electrical_impl(project, fine=fine, probe=True)


def _run_electrical_impl(project, fine=False, probe=False, *, _verification=None):
    import engine
    start = perf_counter()
    cfg = dict(project['electrical'])
    action = cfg.get('action', 'coupled')
    if progress.is_active() and action in ('coupled', 'ampacity'):
        progress.emit_now(requested_backend=cfg.get('transient_backend', 'cpu'))
    require(action in ('pick', 'dc', 'coupled', 'ampacity'), '未知电气任务')
    requested_indices(cfg, project.get('runMode','pulse'), action)
    require(cfg.get('transient_backend', 'cpu') in ('auto', 'cpu', 'gpu'), '未知瞬态求解后端')
    ports = cfg.get('ports') or []
    require(1 <= len(ports) <= 64, '请选择电端口')
    d = dict(project, electrical=cfg, sources=project.get('sources') or [],
             probes=project.get('probes') or [], focus=0)
    require(not (d.get('files') and (cfg.get('rects') or cfg.get('via_arrays'))),
            '手动画铜与阵列仅适用于无 Gerber 模式')
    # Missing mode preserves the historical /run vs /submodel distinction.
    mode = cfg.get('thermal_mode', 'legacy') if action in ('coupled', 'ampacity') else 'legacy'
    require(mode in ('legacy', 'board', 'smart', 'region', 'full_fine'), '未知电热网格模式')
    requested = dict(cfg.get('adaptive_mesh', d.get('adaptive_mesh')) or {})
    if probe:
        # Probe the guarded default, independent of a saved solver override.
        # Spacing, refinement regions, port definitions and time settings stay intact.
        requested['solver'] = 'auto'
    requested.pop('region_mm', None)
    if mode != 'legacy':
        fine = mode == 'full_fine'
        requested['enabled'] = mode in ('smart', 'region')
        if mode == 'region':
            requested['region_mm'] = cfg.get('region_mm')
            require(isinstance(requested['region_mm'], (list, tuple)) and len(requested['region_mm']) == 4,
                    '请指定电热加密矩形的中心 X、Y 和宽、高')
        d['adaptive_mesh'] = requested
    if fine:
        value = cfg.get('fine_cell_mm', .5) if mode == 'full_fine' else (d.get('submodel') or {}).get('fine_cell_mm', .5)
        fine_cell = number(value, .1, 10, '细热网格')
        d['cell'] = min(float(d['cell']), fine_cell)
    cfg['pixel_mm'] = number(cfg.get('pixel_mm', min(.05, d['cell']/10)), .005, .2, '铜图像素')
    if d.get('files'):
        d['rasterMM'] = min(cfg['pixel_mm'], d['cell']/10, d.get('rasterMM') or .2)
    artwork = {}
    # A private, in-process verification harness can lock the DC raster
    # independently. Never read hooks or override objects from project data.
    dc_data = d if _verification is None else _verification.dc_input(d)
    problem, notes = engine.board(dc_data, artwork=artwork)
    setup_key = cached_setup = None
    if (action in ('coupled', 'ampacity') and not probe and _verification is None
            and mode in ('board', 'full_fine') and isinstance(cfg.get('thermal_rom'), dict)
            and cfg['thermal_rom'].get('enabled') is True):
        import thermal_rom_cache
        setup_key, cached_setup = thermal_rom_cache.coupled_setup(d)
    topo = cached_setup[0] if cached_setup else Topology(problem, artwork, cfg)
    topology_done = perf_counter()
    if action == 'pick':
        mask, contacts, selected = topo.select(ports, point=True)
        _, _, pick_warnings = topo.check_net_conflicts(mask, contacts, cfg, action='pick')
        notes.extend(pick_warnings)
        elec_out = dict(network=topo.describe(mask, selected))
        if pick_warnings:
            elec_out['topology_warnings'] = pick_warnings
        return dict(electrical=elec_out, notes=notes)

    require(len(ports) >= 2, '需要一个入口和至少一个出口')
    rated = number(cfg.get('current_A', 0), 1e-9, 1e6, '入口电流')
    progress.enter_phase('circuit')
    circuit_cfg = dict(cfg, _sources=d['sources']) if d['sources'] else cfg
    circuit = build_circuit(topo, circuit_cfg)
    if hasattr(circuit, 'configure_pulse'):
        circuit.configure_pulse(d)
    circuit_done = perf_counter()
    notes.extend(circuit.topology_warnings)
    maps = bool(cfg.get('maps', True)) and d.get('fields') is not False
    if action == 'dc':
        progress.enter_phase('report')
        temperature = number(cfg.get('temperature_C', d['ambient']), -100, 2000, '铜温')
        report = circuit.report(rated, temperature, maps)
        if cfg.get('name') and not cfg.get('additional_networks'):
            report['name'] = cfg['name']
        return dict(electrical=report, notes=notes)
    require(d['mode'] == 'load' and d['runMode'] in ('steady', 'pulse'),
            '电热耦合支持同时发热下的持续稳态或单脉冲')
    require(not d.get('auditOnly'), '电热模式请执行完整求解')
    # Disable inactive thermal options even when the project keeps their saved values.
    if not (d.get('nonlinear') or {}).get('enabled'):
        d['nonlinear'] = {k: v for k, v in (d.get('nonlinear') or {}).items()
                          if k in ('tLimitC', 'runawayTempC', 'tolT', 'tolP', 'maxIter', 'relax', 'deductTimOcclusion')}
    d['nonlinear'] = dict(d['nonlinear'], enabled=True)
    adaptive = requested.get('enabled') and not fine
    if adaptive:
        d['adaptive_mesh'] = requested
    if _verification is not None:
        _verification.before_mesh(d, circuit)
    progress.enter_phase('thermal_mesh')
    reference = getattr(_verification, 'steady_reference', None)
    if cached_setup:
        ctx = cached_setup[1]
        ctx['_coupled_setup_reused'] = True
    else:
        ctx = engine.prepare(d, distributed=True, circuit=circuit if adaptive else None,
                             _steady_reference=reference,
                             extra_bytes=circuit.budget_bytes if reference is not None else 0)
        if setup_key is not None:
            thermal_rom_cache.remember_coupled_setup(setup_key, topo, ctx)
    meta = ctx['info'].get('adaptive_mesh')
    if not hasattr(ctx['net'], 'mesh'):
        engine.check_budget(ctx['prob'], d, ctx['net'].nl, ctx['nx'], ctx['ny'],
                            extra=circuit.budget_bytes, steady_cg=reference is not None)
    mesh_mode = meta['mode'] if meta else ('full_fine' if fine else 'board')
    spacing = meta['fine_cell_mm'] if meta else d['cell']
    mapping_start = perf_counter()
    circuit.map_to_heat(ctx['net'])
    if _verification is not None:
        _verification.prepared(ctx, circuit)
    if meta and 'prepare_seconds' in meta:
        meta['prepare_seconds']['joule_mapping'] = perf_counter() - mapping_start
    if not probe and d['runMode'] == 'steady' and hasattr(ctx['net'], 'mesh'):
        # All electrical networks have already projected their barrel records.
        # Ampacity repeats solve_prepared on this map without remapping it.
        meta['compact_steady'] = ctx['net'].finalize_fixed_steady()
        if getattr(ctx['net'], 'aggregate_steady', False):
            if not meta['compact_steady']:
                from pcbthermal import memory
                raise memory.MemoryGuardError('未能释放稳态四叉树装配缓存')
            # Mapping and the independent geometry audit have consumed the
            # thermal labels. Never release the DC topology or its masks.
            mesh = ctx['net'].mesh
            private = getattr(circuit, '_verification_thermal_topology', None)
            if (private is not None and getattr(mesh, 'raster_topology', None) is private
                    and private is not circuit.topology.raster_topology):
                del circuit._verification_thermal_topology
                mesh.raster_topology = None
            del private
    if progress.is_active():
        progress.emit_now(
            thermal_mesh=mesh_mode,
            requested_backend=cfg.get('transient_backend', 'cpu'),
        )
    prepared = perf_counter()
    if probe:
        from pcbthermal import memory
        from thermal_ports import extend
        from physics_nonlinear import apply_nonlinear_state
        net = ctx['net']
        if not hasattr(net, 'mesh'):
            t0 = np.full((net.problem.board.layers, net.ny, net.nx), float(d['ambient']))
            apply_nonlinear_state(net, ctx['base_state'], t0, d)
        matrix, cap, _, _, _, border = extend(net, d, ctx['Q_unit_board'].copy(), ctx['info'])
        if border and getattr(net, 'auto_cpu_skip', None) == 'macro_nodes':
            from adaptive.coupled import select_enclosure_cpu
            select_enclosure_cpu(d, ctx, matrix, border)
        if hasattr(circuit, 'set_profile_time'):
            circuit.set_profile_time(0.)
        cold, watts = circuit.load(rated, np.zeros(len(cap)), float(d['ambient']))
        require(np.isfinite(watts) and np.isclose(cold.sum(), watts, rtol=1.e-8, atol=1.e-10),
                '初算电热投影未通过守恒检查')
        nl = d['nonlinear']
        variable = bool(nl.get('autoNaturalConv') or
                        ((not hasattr(net, 'mesh') or nl.get('convectionInputMode') == 'conv_only')
                         and (nl.get('radiation') or {}).get('enabled')))
        # Same admission estimate as FixedAMG. This is a snapshot, so the
        # actual solver must still recheck it before creating a hierarchy.
        amg_bytes = int(memory.process_rss_bytes() + 200*matrix.nnz + 256*len(cap))
        schur_border = schur_bytes = block_border = block_bytes = 0
        if (mode == 'smart' and getattr(net, 'iterative', False) and border
                and d.get('runMode') == 'pulse' and action == 'coupled'
                and hasattr(net, 'mesh')):
            from adaptive.bordered_amg import enclosure_border, required_bytes, supported_size, variable_border
            if border == enclosure_border(d) and supported_size(
                    matrix, border, large=cfg.get('large_board_cpu') is True):
                if not net.boundary.variable and net.boundary.law is None:
                    schur_border = int(border)
                    schur_bytes = required_bytes(matrix, border)
                elif variable_border(d, net.K) == border:
                    from adaptive.native_amg import block_required_bytes
                    block_border, block_bytes = int(border), block_required_bytes(matrix)
        budget = int(memory.desktop_budget_bytes())
        return dict(nodes=int(len(cap)), board_nodes=int(net.C.size), mesh=mesh_mode,
                    solver='cg' if getattr(net, 'iterative', False) else 'direct',
                    estimated_bytes=int(ctx['estimate'] + (0 if hasattr(net, 'mesh') else circuit.budget_bytes)),
                    free_bytes=memory.desktop_available_bytes(), budget_bytes=budget,
                    amgcl_required_bytes=amg_bytes, amgcl_budget_ok=amg_bytes <= budget,
                    schur_border=schur_border, schur_required_bytes=schur_bytes,
                    schur_budget_ok=bool(schur_border and schur_bytes <= budget),
                    block_border=block_border, block_required_bytes=block_bytes,
                    block_budget_ok=bool(block_border and block_bytes <= budget),
                    estimated_cg_bytes=(meta or {}).get('estimated_cg_bytes'),
                    **({'auto_plan': meta['auto_plan']} if meta and 'auto_plan' in meta else {}),
                    auto_reason=(meta or {}).get('auto_reason'),
                    retained_auto_time_step=bool((meta or {}).get('retained_auto_time_step')),
                    auto_cpu_skip=(meta or {}).get('auto_cpu_skip'),
                    auto_cpu_limit=(meta or {}).get('auto_cpu_limit'),
                    fixed_boundary=not variable, bordered=bool(border), nnz=int(matrix.nnz),
                    copper_variable=bool((nl.get('copperK') or {}).get('enabled')),
                    cold_loss_W=float(watts), current_A=float(rated), reason=(meta or {}).get('reason') or '',
                    budget_fallback=(meta or {}).get('budget_fallback'),
                    load_focus=(meta or {}).get('load_focus'),
                    source_edge_detail=(meta or {}).get('source_edge_detail'),
                    protect_high_loss=(meta or {}).get('protect_high_loss'),
                    **({'net_coarsen': meta['net_coarsen']} if meta and 'net_coarsen' in meta else {}),
                    **_mesh_overlay(net),
                    probe_s=perf_counter()-start)
    mesh_wait_s = 0.
    if action == 'coupled' and mode in ('smart', 'region'):
        pause = cfg.get('pause_after_mesh') is True
        if pause or progress.mesh_active():
            mesh_wait_s = _publish_prepared_mesh(ctx, mesh_mode, spacing, pause)
    trials = []

    def attach_mesh(report):
        if meta:
            report['adaptive_mesh'] = dict(meta)
        target = report['adaptive_mesh'] if mesh_mode == 'quadtree' else report
        target.update(_mesh_overlay(ctx['net']))

    def diagnostics():
        return dict(total_s=perf_counter()-start-mesh_wait_s, mesh_wait_s=mesh_wait_s,
                    board_topology_s=topology_done-start,
                    circuit_s=circuit_done-topology_done, thermal_setup_s=prepared-circuit_done,
                    prepare_seconds=(meta or {}).get('prepare_seconds', {}),
                    raster_cpu=(meta or {}).get('raster_cpu', {}),
                    trial_count=len(trials), trials=trials, requested_cell_mm=project['cell'],
                    requested_mode=mode, thermal_mesh=mesh_mode, thermal_cell_mm=spacing,
                    thermal_nodes=int(ctx['net'].C.size))

    if fine:
        ctx['notes'].append('电热耦合使用整板细网格，保留完整电流路径和窗口外铜耗。')

    def evaluate(current, report=False):
        if getattr(circuit, 'profile_times', ()):
            circuit.set_profile_time(0.)
        data = d if report else dict(d, fields=False)
        load = JouleLoad(circuit, ctx, data, current, event_refine=report)
        # Only the standalone pulse owns this one-use transient network.
        if (report and action == 'coupled' and mode == 'smart' and d['runMode'] == 'pulse'
                and cfg.get('transient_backend', 'cpu') == 'cpu' and not cfg.get('quadtree_gpu')
                and getattr(ctx['net'], 'iterative', False) and hasattr(ctx['net'], 'mesh')):
            from adaptive.bordered_amg import enclosure_border
            from adaptive.native_amg import large_requested
            # All barrel and source mappings are complete. A fixed board
            # needs only the hanging-face terms during subsequent solves.
            net = ctx['net']
            # Reusing the fixed board and pad weights does not require
            # reusing a preconditioner across different time steps.
            compact = (large_requested(d, net.K)
                       and not net.boundary.variable and net.boundary.law is None
                       and net.K.format == 'csr' and net.K.has_canonical_format
                       and d.get('mode') == 'load' and not cfg.get('save_stage_data')
                       and (d.get('environment') or {}).get('mode', 'bare') == 'bare'
                       and not any(d.get(k) for k in ('packages', 'packagePaths', 'heatsinkBlocks', 'ecu')))
            if compact or (cfg.get('bordered_amg_cpu') is True and cfg.get('fast_pulse_cpu') is True
                           and enclosure_border(d)):
                net.finalize_fixed_pulse()
                ctx['compact_pulse'] = compact and net._fixed_faces is not None
        ctx['joule'] = load
        engine.LAST_FIELD_BYTES = None
        trial = dict(current_A=float(current), report=report)
        trials.append(trial)
        solve_start = perf_counter()
        try:
            result = engine.solve_prepared(data, ctx)
        except ValueError as exc:
            if (report and action == 'coupled' and (meta or {}).get('net_coarsen', {}).get('active')
                    and '未收敛' in str(exc) and '熔断' not in str(exc)):
                raise _RecheckMesh(perf_counter()-start-mesh_wait_s, mesh_wait_s) from exc
            if report or not any(word in str(exc) for word in ('熔断', '未收敛')):
                raise
            return dict(resolved=False, exceeded=None, status=str(exc))
        finally:
            # Load time is included in solve_s, including any event probes.
            end = perf_counter()
            trial.update(solve_s=end-solve_start, load_s=load.load_seconds,
                         load_calls=load.load_calls, event_probes=load.probe_calls)
            if load.transient_start is not None:
                trial.update(pre_transient_s=load.transient_start-solve_start,
                             transient_and_pack_s=end-load.transient_start)
        log = result['nonlinear_log']
        transient = log.get('transient') or {}
        if 'acceleration' in transient:
            trial['acceleration'] = transient['acceleration']
        if 'native_amg' in transient:
            trial['native_amg'] = transient['native_amg']
        elif 'native_amg' in result:
            trial['native_amg'] = result['native_amg']
        trial.update(steady_iterations=log.get('iterations'), accepted_steps=transient.get('steps', 0),
                     transient_iterations=transient.get('iterations', 0),
                     matrix_builds=transient.get('matrix_builds', 0),
                     matrix_reuses=transient.get('matrix_reuses', 0),
                     fixed_flux_reuses=transient.get('fixed_flux_reuses', 0))
        summary = load.summary(result)
        if _verification is not None:
            _verification.trial(ctx, load, result, summary)
        if not report:
            if log.get('table_feedback'):
                summary['table_feedback'] = log['table_feedback']
                if transient.get('table_peaks'):
                    summary['table_peaks'] = transient['table_peaks']
                if transient.get('power_warnings'):
                    summary['power_warnings'] = transient['power_warnings']
            return summary
        thermal_ctx = dict(
            net=ctx['net'],
            state=load.powered_state,
            sample_s=load.powered_time,
            ambient=load.ambient,
            limit_C=load.limit,
            sources=d.get('sources') or [],
        )
        progress.enter_phase('report')
        report_start = perf_counter()
        electrical = circuit.report(current, None, maps, thermal_ctx=thermal_ctx)
        trial['report_s'] = perf_counter()-report_start
        if cfg.get('name') and not cfg.get('additional_networks'):
            electrical['name'] = cfg['name']
        electrical['performance'] = diagnostics()
        if load.via_recorder is not None:
            electrical['via_history'] = load.via_recorder.data
        electrical.update(summary, sample_s=load.powered_time, history=load.power_history,
                          thermal_mesh=mesh_mode, thermal_cell_mm=spacing)
        attach_mesh(electrical)
        if meta:
            for key in ('cg_preconditioner', 'cg_iterations', 'cg_max_residual_W',
                        'boundary_factorizations', 'boundary_refactors', 'native_amg'):
                if key in result:
                    electrical[key] = result[key]
        result['electrical'] = electrical
        if not summary['resolved']:
            result.update(verdict='undetermined', verdict_label='无法判定')
        elif summary['exceeded']:
            result.update(verdict='exceeded', verdict_label='超限')
        else:
            result.update(verdict='pass', verdict_label='通过')
        if summary['resolved']:
            result['stop_reason'] = 'completed'
        result.update(design_margin_K=load.margin, peak_ref_C=load.peak, t_limit_C=load.limit)
        if (action == 'coupled' and mode == 'smart' and _verification is None and not probe
                and not _recheck_limits(electrical, cfg, d.get('ambient', 25.))):
            from adaptive.auto_hybrid import attach
            attach(project, result, ctx['prob'], circuit, thermal_ctx)
            if 'auto_hybrid' in result:
                electrical['performance'] = dict(diagnostics(), auto_hybrid_s=result['auto_hybrid']['total_s'])
        return result

    if action == 'ampacity':
        # A single board limit is well-defined without junction limits or
        # background device power. All proposed endpoints are solved in full.
        allow_response = not (d.get('sources') or d.get('packages') or
                              d.get('packagePaths') or cfg.get('tj_limits_C'))
        bounds = search(evaluate, cfg.get('search') or {}, rated, circuit=circuit,
                        allow_response=allow_response, project=d, net=ctx['net'])
        result = dict(ampacity=bounds, thermal_cell_mm=spacing, thermal_mesh=mesh_mode,
                      performance=diagnostics())
        attach_mesh(result)
        return dict(electrical=result, notes=ctx['notes'])
    return evaluate(rated, report=True)
