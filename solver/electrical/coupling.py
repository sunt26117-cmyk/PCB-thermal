"""Public DC, network-pick, electrothermal and ampacity entry points."""
from time import perf_counter

import numpy as np

from pcbthermal import memory
import progress
from .ampacity import search
from .dc import Circuit
from .events import ExceedanceTracker
from .topology import Topology, number, require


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
        require(not (self.tj_limits.keys() - data.get('packages', {}).keys()), '结温限值需要对应的 Cauer 封装')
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

    def __call__(self, theta, scale):
        current = self.current * float(scale)
        start = perf_counter()
        q, watts = self.circuit.load(current, theta, self.ambient)
        self.load_seconds += perf_counter() - start
        self.load_calls += 1
        if current:
            voltage = self.circuit._last_voltage[self.circuit.terminals]
            self.last_drop = float(np.max(abs(voltage[0]-voltage[1:]))*current*1000)
        else:
            self.last_drop = 0.
        self.last_power = watts
        return q, watts

    def attach_tracker(self, aux_map):
        self.transient_start = perf_counter()
        cfg = self.cfg if self.event_refine else dict(self.cfg, event_locator='off')
        self.tracker = ExceedanceTracker(self, aux_map, config=cfg)
        return self.tracker.on_accept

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
        if self.record:
            self.power_history.append([time, self.last_power, self.last_drop])

    def summary(self, result):
        log = result['nonlinear_log']
        resolved = bool(log['converged'] and log['status'] in ('converged', 'limit_exceeded'))
        return dict(resolved=resolved, exceeded=(self.margin < 0 or self.drop > self.drop_limit)
                    if resolved else None, peak_C=self.peak, limit_C=self.limit, board_peak_C=self.board_peak,
                    margin_K=self.margin, max_drop_mV=self.drop, thermal_hotspot=self.hotspot,
                    first_exceeded=self.first, status=log['status'],
                    substeps_accepted=self.tracker.substeps_accepted if self.tracker is not None else 0)


def run_electrical(project, fine=False):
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
        return _run_electrical_impl(project, fine=fine)


def _run_electrical_impl(project, fine=False):
    import engine
    start = perf_counter()
    cfg = dict(project['electrical'])
    action = cfg.get('action', 'coupled')
    if progress.is_active() and action in ('coupled', 'ampacity'):
        progress.emit_now(requested_backend=cfg.get('transient_backend', 'cpu'))
    require(action in ('pick', 'dc', 'coupled', 'ampacity'), '未知电气任务')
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
    problem, notes = engine.board(d, artwork=artwork)
    topo = Topology(problem, artwork, cfg)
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
    select_mask, _, _ = topo.select(ports)
    required = int(select_mask.sum()) * 2400 + int(select_mask.size) * 24
    ok_circuit, _ = memory.check_desktop_budget('pre_circuit', required)
    require(ok_circuit, '电路网络组装超出桌面内存预算')
    progress.enter_phase('circuit')
    circuit_cfg = dict(cfg, _sources=d['sources']) if d['sources'] else cfg
    circuit = Circuit(topo, circuit_cfg)
    circuit_done = perf_counter()
    notes.extend(circuit.topology_warnings)
    maps = bool(cfg.get('maps', True)) and d.get('fields') is not False
    if action == 'dc':
        progress.enter_phase('report')
        temperature = number(cfg.get('temperature_C', d['ambient']), -100, 2000, '铜温')
        return dict(electrical=circuit.report(rated, temperature, maps), notes=notes)
    require(d['mode'] == 'load' and d['runMode'] in ('steady', 'pulse'),
            '电热耦合支持同时发热下的持续稳态或单脉冲')
    require(not d.get('auditOnly'), '电热模式请执行完整求解')
    # Disable inactive thermal options even when the project keeps their saved values.
    if not (d.get('nonlinear') or {}).get('enabled'):
        d['nonlinear'] = {k: v for k, v in (d.get('nonlinear') or {}).items()
                          if k in ('tLimitC', 'runawayTempC', 'tolT', 'tolP', 'maxIter', 'relax')}
    d['nonlinear'] = dict(d['nonlinear'], enabled=True)
    adaptive = requested.get('enabled') and not fine
    if adaptive:
        d['adaptive_mesh'] = requested
    progress.enter_phase('thermal_mesh')
    ctx = engine.prepare(d, distributed=True, circuit=circuit if adaptive else None)
    meta = ctx['info'].get('adaptive_mesh')
    if not hasattr(ctx['net'], 'mesh'):
        engine.check_budget(ctx['prob'], d, ctx['net'].nl, ctx['nx'], ctx['ny'],
                            extra=circuit.size*2400 + circuit.mask.size*24)
    mesh_mode = meta['mode'] if meta else ('full_fine' if fine else 'board')
    spacing = meta['fine_cell_mm'] if meta else d['cell']
    circuit.map_to_heat(ctx['net'])
    if progress.is_active():
        progress.emit_now(
            thermal_mesh=mesh_mode,
            requested_backend=cfg.get('transient_backend', 'cpu'),
        )
    prepared = perf_counter()
    trials = []

    def diagnostics():
        return dict(total_s=perf_counter()-start, board_topology_s=topology_done-start,
                    circuit_s=circuit_done-topology_done, thermal_setup_s=prepared-circuit_done,
                    trial_count=len(trials), trials=trials, requested_cell_mm=project['cell'],
                    requested_mode=mode, thermal_mesh=mesh_mode, thermal_cell_mm=spacing,
                    thermal_nodes=int(ctx['net'].C.size))

    if fine:
        ctx['notes'].append('电热耦合使用整板细网格，保留完整电流路径和窗口外铜耗。')

    def evaluate(current, report=False):
        data = d if report else dict(d, fields=False)
        load = JouleLoad(circuit, ctx, data, current, event_refine=report)
        ctx['joule'] = load
        engine.LAST_FIELD_BYTES = None
        trial = dict(current_A=float(current), report=report)
        trials.append(trial)
        solve_start = perf_counter()
        try:
            result = engine.solve_prepared(data, ctx)
        except ValueError as exc:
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
        trial.update(steady_iterations=log.get('iterations'), accepted_steps=transient.get('steps', 0),
                     transient_iterations=transient.get('iterations', 0),
                     matrix_builds=transient.get('matrix_builds', 0),
                     matrix_reuses=transient.get('matrix_reuses', 0))
        summary = load.summary(result)
        if not report:
            return summary
        temperatures = circuit.mapping.T @ load.powered_state[:circuit.mapping.shape[0]] + load.ambient
        thermal_ctx = dict(
            net=ctx['net'],
            state=load.powered_state,
            ambient=load.ambient,
            limit_C=load.limit,
            sources=d.get('sources') or [],
        )
        progress.enter_phase('report')
        report_start = perf_counter()
        electrical = circuit.report(current, temperatures, maps, thermal_ctx=thermal_ctx)
        trial['report_s'] = perf_counter()-report_start
        electrical['performance'] = diagnostics()
        electrical.update(summary, sample_s=load.powered_time, history=load.power_history,
                          thermal_mesh=mesh_mode, thermal_cell_mm=spacing)
        if meta:
            electrical['adaptive_mesh'] = meta
            for key in ('cg_preconditioner', 'cg_iterations', 'cg_max_residual_W',
                        'boundary_factorizations', 'boundary_refactors'):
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
        return result

    if action == 'ampacity':
        bounds = search(evaluate, cfg.get('search') or {}, rated)
        result = dict(ampacity=bounds, thermal_cell_mm=spacing, thermal_mesh=mesh_mode,
                      performance=diagnostics())
        if meta:
            result.update(thermal_mesh=mesh_mode, adaptive_mesh=meta)
        return dict(electrical=result, notes=ctx['notes'])
    return evaluate(rated, report=True)
