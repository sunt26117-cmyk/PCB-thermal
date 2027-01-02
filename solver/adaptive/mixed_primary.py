"""Whole-board P1/Q1 networks on the existing thermal and electrothermal drivers.

Temperatures at the engine interface are rises. Only the CAD, material and
mixed DC interfaces take absolute temperatures. The regular image is output
only: neither the circuit nor the thermal equations ever read it back.
"""
from copy import copy, deepcopy
from hashlib import blake2b
import json
import os
import threading
from time import perf_counter

import numpy as np
import scipy.sparse as sp

import progress
from pcbthermal import memory
from .hybrid_bores import curve_payload
from physics_nonlinear import active_config, copper_k_at_temp, film_coefficients, local_radiation_h


_worker = threading.local()


def _cache_limit():
    # Bound the single most recent model and its factor together. Retain
    # at most a quarter of the live desktop budget on a memory-limited host.
    return min(1280 << 20, int(memory.desktop_budget_bytes() // 4))


def _mesh_key(d, *, check_load=False):
    # Load, stack, electrical ports, material and even control settings enter
    # the predictor. Do not reuse a grid merely because the CAD is unchanged.
    if (os.getenv('PCB_THERMAL_NATIVE_64BIT') != '1'
            or (d.get('submodel') or {}).get('reuse_cache') is False):
        return None
    digest = blake2b(digest_size=24)
    if check_load:
        # A candidate only. refresh_fast_load must verify all power-dependent
        # meshing decisions before either the mesh or its factor may be used.
        if any(not isinstance(row, (tuple, list)) or len(row) != 7 for row in d['sources']):
            return None
        digest.update(b'fast-thermal-load')
        d = dict(d, sources=[row[:6] for row in d['sources']])
    try:
        for chunk in json.JSONEncoder(separators=(',', ':'), allow_nan=False).iterencode(d):
            digest.update(chunk.encode())
    except (ValueError, TypeError):
        return None
    return os.getpid(), digest.digest()


def _take_mesh(key):
    item = getattr(_worker, 'last', None)
    _worker.last = None
    if key is not None and item and key == item[0]:
        system, cached = item[1:]
        if cached is not None and not memory.check_desktop_budget(
                'mixed_cache', memory.process_rss_bytes() + _mesh_bytes(system) + cached[2])[0]:
            cached = None
        return system, cached
    return None, None


def _mesh_bytes(system):
    h = system.heat
    def csr(a):
        return a.data.nbytes + a.indices.nbytes + a.indptr.nbytes
    traces = sum(ids.nbytes + root.nbytes + csr(trace)
                 for _,_,ids,root,trace in h.barrel_strips)
    traces += sum(a.nbytes for wall in getattr(h, 'slot_edges', ())
                  for a in (wall.a, wall.b, wall.cell, wall.side, wall.length_m, wall.area_m2))
    if h.prolong is not None:
        traces += csr(h.prolong)
    if h.prolong_xy is not None:
        traces += csr(h.prolong_xy)
    if h.open_area is not None:
        traces += h.open_area.nbytes
    material = getattr(h, 'thermal_fill', None)
    if material is not None and material is not h.fill:
        traces += material.nbytes
    return 1280*h.C.size + system.unit.nbytes + (32 << 20) + traces


def _retain_mesh(key, system, cached_factor):
    if key is None:
        return 0
    # One completed, read-only FEM model per worker, with a conservative
    # allowance for CAD, sampling buffers, CSR and material quadrature.
    estimate = _mesh_bytes(system)
    rss = memory.process_rss_bytes()
    limit = _cache_limit()
    if (estimate > limit
            or not memory.check_desktop_budget('mixed_cache', rss + estimate)[0]):
        return 0
    if cached_factor is not None and (estimate + cached_factor[2] > limit or
            not memory.check_desktop_budget('mixed_cache', rss + estimate + cached_factor[2])[0]):
        cached_factor = None
    saved = copy(system)
    saved.heat = copy(system.heat)
    saved.heat.backend = None
    saved.ports, saved.stats = deepcopy(system.ports), deepcopy(system.stats)
    _worker.last = key, saved, cached_factor
    return cached_factor[2] if cached_factor is not None else 0


class Boundary:
    """Whole board geometry. No prescribed cut temperatures or hanging flux."""
    def __init__(self, system, problem, d):
        self.board = b = problem.board
        self.heat = h = system.heat
        self.cfg = cfg = active_config(d)
        self.area = h.op.areas*1.e-6
        self.lump = h.mean.T @ self.area
        self.lump /= self.lump.sum()
        self.local_radiation = bool((cfg.get('radiation') or {}).get('enabled') and
                                    cfg.get('convectionInputMode') == 'conv_only')
        self.variable = bool(cfg.get('autoNaturalConv') or self.local_radiation)
        self.law = (cfg.get('copperK') or {}) if (cfg.get('copperK') or {}).get('enabled') else None
        self.enclosed = (d.get('environment') or {}).get('mode', 'bare') in ('metal', 'plastic')
        self.distributed = bool(d.get('ecu'))
        if self.enclosed or self.distributed:
            # The board diagonal already contains the complete reference film.
            # extend connects the reference film to the actual air node.
            self.air = h.side_g.copy()
            self.air[0] += h.face_g[0]
            self.air[-1] += h.face_g[-1]
            self.radiation = np.broadcast_to(0., h.C.shape)
        if self.law:
            from .mixed_conductivity import CopperIncrement
            self.local_copper = int(self.law.get('level', 1)) == 2
            self.copper = CopperIncrement(h, b, self.local_copper)
        if self.variable:
            from .hybrid_heat import _full_board_edges
            self.thermal_fill = getattr(h, 'thermal_fill', h.fill)
            _, length = _full_board_edges(h.integration_mesh,
                                          [*system.case.vias, *getattr(system.case, 'passive_vias', ())])
            if self.local_radiation:
                # Lump exposed area and its copper fraction on the physical mesh
                # before applying any sliver constraints. Keep TIM cutouts local.
                self.exposed, self.face_fill = {}, {}
                for k in (0, -1):
                    area = self.area if h.open_area is None else h.open_area[k]
                    exposed = self.exposed[k] = h.op.mean.T @ area
                    copper = h.op.mean.T @ (area*self.thermal_fill[k])
                    if self.distributed and h.prolong_xy is not None:
                        # Each retained vertex faces a specific STEP wall tile.
                        exposed = self.exposed[k] = h.prolong_xy.T @ exposed
                        copper = h.prolong_xy.T @ copper
                    self.face_fill[k] = np.divide(copper, exposed, out=np.zeros_like(copper), where=exposed>0)
            if h.prolong_xy is not None and (self.distributed or not self.local_radiation):
                length = h.prolong_xy.T @ length
            self.side = b.slab_thicknesses()[:, None]*length
        self.fixed = np.array((b.h_top, b.h_bottom, b.h_side, 0., 0., 0.))

    def _films(self, t, air, wall):
        b, h = self.board, self.heat
        if not self.variable:
            return self.fixed, h.face_g, h.side_g, None, None
        top, bottom = t[[0,-1]] @ self.lump + b.ambient
        # Only convection survives from the scalar result for a distributed
        # wall. Local radiation below uses the mapped tile temperatures.
        mean_wall = 0. if self.distributed else wall
        coeff = np.asarray(film_coefficients(b, self.cfg, top, bottom, b.ambient+air, b.ambient+mean_wall))
        if self.local_radiation:
            return self._local_films(t, wall, coeff)
        up, down, side = coeff[:3]
        surface = np.empty_like(h.face_g)
        for k, value in ((0,up),(-1,down)):
            film = b.face_film_h(value, k, self.thermal_fill[k])
            if b.layers == 1 and k == -1:
                film = film/(1 + film*(b.thickness-b.copper_thickness[0])/b.materials.k_fr4_through)
            exposed = self.area if h.open_area is None else h.open_area[k]
            surface[k] = h.mean.T @ (exposed*film)
        return coeff, surface, self.side*side, None, None

    def _local_films(self, t, wall, coeff):
        b, h = self.board, self.heat
        p = None if self.distributed else h.prolong_xy
        physical = t if p is None else (p @ t.T).T
        hr = local_radiation_h(physical+b.ambient, wall+b.ambient, self.cfg)

        def project(values):
            return values if p is None else (p.T @ values.T).T

        # Split the local effective film after the half-foil / substrate
        # resistance, then project both branches to the retained nodes.
        face = np.empty_like(h.face_g)
        radiant = np.empty_like(face)
        for j, k in enumerate((0, -1)):
            area = self.exposed[k]
            total = coeff[j]+hr[k]
            film = b.face_film_h(total, k, self.face_fill[k])
            if b.layers == 1 and k == -1:
                film /= 1 + film*(b.thickness-b.copper_thickness[0])/b.materials.k_fr4_through
            g = area*film
            face[k] = project(g)
            radiant[k] = project(np.divide(g*hr[k], total, out=np.zeros_like(g), where=total>0))
            exposed = area.sum()
            coeff[j+3] = area @ hr[k]/exposed if exposed else 0.
        side_area = self.side.sum()
        side_rad = self.side*hr
        coeff[5] = side_rad.sum()/side_area if side_area else 0.
        return coeff, face, project(self.side*coeff[2]+side_rad), radiant, project(side_rad)

    def _shell_delta(self, matrix, radiant, side_rad, change):
        # The board diagonal is already updated, including variable k(T).
        rad = np.zeros_like(change) if side_rad is None else side_rad
        if radiant is not None:
            rad[0] += radiant[0]
            rad[-1] += radiant[-1]
        n = matrix.shape[0]
        if self.distributed:
            from ecu_thermal import film_delta
            return matrix + film_delta(n, (change-rad).ravel(), rad.ravel(),
                                       self.ecu.radiation, existing_diagonal=True)
        for target, delta in ((n-3, (change-rad).ravel()), (n-2, rad.ravel())):
            ids = np.flatnonzero(delta)
            if not len(ids):
                continue
            rows = np.append(ids, target)
            col = sp.csc_matrix((np.r_[-delta[ids], .5*delta.sum()],
                                 (rows, np.full_like(rows, target))), shape=matrix.shape)
            matrix = matrix + (col + col.T)
        return matrix

    def _targets(self, state):
        if self.distributed:
            tiles = self.ecu.radiation
            wall = state[tiles].reshape(self.heat.C.shape) if self.local_radiation else 0.
            return state[self.ecu.air], wall
        return state[-3:-1] if self.enclosed else (0., 0.)

    def system(self, matrix, ground, state):
        h, b = self.heat, self.board
        t = state[:h.C.size].reshape(h.C.shape)
        air, wall = self._targets(state)
        sig, face, side, radiant, side_rad = self._films(t, air, wall)
        top, bottom, edge = sig[:3]+sig[3:]
        eff = dict(h_top_eff=float(top), h_bot_eff=float(bottom), h_side_eff=float(edge))
        if self.local_radiation:
            eff.update(h_rad_top=float(sig[3]), h_rad_bot=float(sig[4]))
        change = None
        if self.variable:
            change = side-h.side_g
            change[0] += face[0]-h.face_g[0]
            change[-1] += face[-1]-h.face_g[-1]
            g = np.zeros_like(ground)
            g[:h.C.size] = change.ravel()
            if not self.law:
                matrix = matrix+sp.diags(g)
            if not (self.enclosed or self.distributed):
                ground = ground+g
        if self.law:
            law = self.law
            # mean = original element mean @ P on a constrained mesh.
            temps = (h.mean @ t.T).T if self.local_copper else (t @ self.lump)[:, None]
            kv = copper_k_at_temp(temps+b.ambient, law.get('kRef',398.), law.get('aK',-.13), law.get('tRef',25.))
            matrix = self.copper.apply(matrix, kv, change)
            sig = np.r_[sig, kv.ravel()]
        if (self.enclosed or self.distributed) and self.variable:
            matrix = self._shell_delta(matrix, radiant, side_rad, change)
        return matrix, ground, eff, None, sig

    def flux(self, state):
        h = self.heat
        t = state[:h.C.size].reshape(h.C.shape)
        air, wall = self._targets(state)
        sig, face, side, radiant, side_rad = self._films(t, air, wall)
        totals = np.array([face[0]@(t[0]-air), face[-1]@(t[-1]-air), np.sum(side*(t-air))])
        radiation = 0.
        if radiant is not None:
            delta = t-wall
            radiation = float(radiant[0]@delta[0] + radiant[-1]@delta[-1] + np.sum(side_rad*delta))
            if self.enclosed or self.distributed:
                offset = np.broadcast_to(air-wall, t.shape)
                totals += [radiant[0]@offset[0], radiant[-1]@offset[-1], np.sum(side_rad*offset)]
        sink = (self.ecu.sink(state) if self.distributed else
                float(h.pad_g[0]@t[0]+h.pad_g[-1]@t[-1]-wall*h.pad_g.sum()))
        top, bottom = t[[0,-1]] @ self.lump + self.board.ambient
        return dict(top_W=float(totals[0]), bottom_W=float(totals[1]), side_W=float(totals[2]),
                    convection_W=float(totals.sum()-radiation), radiation_W=radiation,
                    heatsink_W=sink,
                    T_top_mean_C=float(top), T_bot_mean_C=float(bottom))


class Network:
    iterative = False  # Factor admission is delegated to the mixed backend.
    auto_native = False

    def __init__(self, system, problem, d, backend):
        self.system, self.problem, self.mixed_backend = system, problem, backend
        h = system.heat
        self.K, self.C, self.g_amb, self.mesh = h.K, h.C, h.g, h.mesh
        self.nl, self.board_size = len(h.C), h.C.size
        if (d.get('environment') or {}).get('mode') in ('metal', 'plastic', 'ecu'):
            # Film arrays, shell triplets and CSR conversions are live together
            # before the separate Schur factor admission check.
            from .mixed_backend import _budget
            extra = 0
            if d.get('ecu'):
                from ecu_mesh import estimated_nodes, layout
                extra = 1536*estimated_nodes(layout(d, problem.board)) + 64*h.C.size
            _budget('shell_assembly', 256*h.C.size + 36*h.K.nnz + extra)
        self.boundary = Boundary(system, problem, d)
        if self.boundary.enclosed or self.boundary.distributed:
            self.g_heatsink = np.zeros_like(h.C)
            self.g_heatsink[0] += h.pad_g[0]
            self.g_heatsink[-1] += h.pad_g[-1]
        b = problem.board
        self.w, self.h = b.width*1000, b.height*1000
        # Output resolution is independent of the solver matrix.
        step = max(system.pitch, max(self.w,self.h)/512)
        self.nx, self.ny = [max(2, int(np.ceil(v/step))) for v in (self.w, self.h)]
        self.zero = np.broadcast_to(0., (self.board_size,))
        self.view = None
        self.heat_flow = None

    def factor(self, matrix):
        # The linear and Picard drivers both eliminate just Air for STEP.
        if self.boundary.enclosed or self.boundary.distributed:
            from .mixed_backend import MixedShellFactor
            factor = MixedShellFactor(self.mixed_backend, 1 if self.boundary.distributed else 3)
            try:
                factor.prepare(matrix)
            except BaseException:
                factor.close()
                raise
            return factor
        return self.mixed_backend.factor(matrix)

    def audit_heat_flow(self, state, sample_s):
        """Take a snapshot at steady convergence or the end of heating.

        Never use the steady reference inside a pulse, a rejected time step
        or an interpolated display frame to report physical barrel transfers.
        """
        from .flow_audit import measure
        theta = state[:self.board_size].reshape(self.C.shape)
        wall_rise = state[-2] if self.boundary.enclosed else 0.
        self.heat_flow = dict(measure(self.system, theta, sink_rise=wall_rise), sample_s=sample_s,
                              phase='steady' if sample_s is None else 'heat_end')
        if self.boundary.distributed:
            self.heat_flow['pad_W'] = self.ecu.sink(state)

    def correction_rhs(self, state, hanging=None):
        return self.zero  # conforming mesh with no non-orthogonal FVM defect

    def location(self, idx, barrels=()):
        k, i = divmod(int(idx), len(self.mesh.xy))
        x, y = self.mesh.xy[i]
        ids = [j for j, v in enumerate(self.problem.vias)
               if np.hypot(v.x*1000-x,v.y*1000-y) <= v.diameter*500+.006]
        return dict(kind='board', layer=k+1, x_mm=float(x), y_mm=float(y), via_indices_in_cell=ids)

    def display_field(self, state):
        t = state.T.reshape(-1, *self.C.shape)
        self.view = t[0].copy()
        img = self.system.project(t, self.nx, self.ny)
        return np.asarray(img, dtype='<f4')


class Circuit:
    """Convert element watts to nodal watts by the exact adjoint of the mean."""
    def __init__(self, dc, net, cfg):
        self.dc, self.net, self.cfg = dc, net, cfg
        self.profile_times = tuple(sorted(set(t for t in dc.switches if t > 0.)))
        self.time = 0. if self.profile_times else None
        self.barrels = ()
        self.budget_bytes = 256*net.board_size
        self.calls = 0
        self.error_W = self.drop = 0.

    def set_profile_time(self, start):
        self.time = start

    def begin_transient(self):
        if self.cfg.get('action', 'coupled') == 'coupled':
            self.dc.begin_transient()

    def snapshot_step(self, load):
        if any(m.reuse_active for m in self.dc.members):
            return self.snapshot_trial(load)

    def snapshot_probe(self, load):
        return self.snapshot_trial(load, probe=True)

    def snapshot_trial(self, load, *, probe=False):
        values = self.drop, getattr(load, 'last_power', 0.), load.last_drop
        restore_dc = self.dc.snapshot(probe=probe)
        def restore():
            restore_dc()
            self.drop, load.last_power, load.last_drop = values
        return restore

    def compute(self, theta, ambient):
        t = theta[:self.net.board_size].reshape(self.net.C.shape)+ambient
        self.calls += 1
        return self.dc.solve(t, self.time)

    def load(self, current, theta, ambient):
        if not current:
            self.drop = 0.
            return self.net.zero, 0.
        if not np.isclose(current, self.cfg['current_A'], rtol=1.e-12):
            raise ValueError('混合电网电流倍率需通过各路时间曲线定义')
        q, report = self.compute(theta, ambient)
        transfer = self.net.system.heat.mean
        watts = (transfer.T @ q.T).T.ravel()
        total = float(report['copper_W'])
        error = abs(float(watts.sum())-total)
        self.error_W = max(self.error_W,error)
        if error > 1.e-10*max(total,1.e-6)+1.e-13:
            raise ValueError('全板电热节点功率投影未守恒')
        self.drop = float(report['max_drop_mV'])
        return watts, total

    def drop_mv(self, current):
        return self.drop if current else 0.

    def probe_drop(self, current, state, ambient):
        if not current:
            return 0.
        restore = self.dc.snapshot(probe=True)
        try:
            return float(self.compute(state,ambient)[1]['max_drop_mV'])
        finally:
            restore()


def _check(d, el, *, zero_drive=False):
    if d.get('ecu') or (d.get('environment') or {}).get('mode') == 'ecu':
        if (not isinstance(d.get('ecu'), dict) or d['ecu'].get('enabled') is not True
                or (d.get('environment') or {}).get('mode') != 'ecu' or d.get('focus')):
            raise ValueError('STEP 分布式外壳需要完整装配、匹配的外壳边界，并关闭 Focus')
    if d.get('packagePaths'):
        raise ValueError('多热路封装需使用原热网络以保留各焊盘热路')
    if any(b.get('dynamic') for b in d.get('heatsinkBlocks',())):
        raise ValueError('动态散热块需使用原热网络以保留独立热容和接触热路')
    if (d.get('mode') != 'load' or d.get('runMode') not in ('steady','pulse')
            or (d.get('environment') or {}).get('mode','bare') not in ('bare','metal','plastic','ecu')):
        raise ValueError('当前工况需要原热网络的边界或时序处理')
    if el and (el.get('save_stage_data') or el.get('via_history_indices') or el.get('reject_over_target')):
        raise ValueError('阶段归档、指定孔历史或拒步保护需要原电热流程')
    if not ((0 if el else 1) <= len(d.get('sources',())) <= 24 and len(d.get('probes',())) <= 24):
        raise ValueError('热源或测点数量无效')
    if el:
        from electrical.topology import number
        number(el.get('current_A',0), 0. if zero_drive else 1.e-9, 1.e6, '入口电流')
        if el.get('transient_backend', 'cpu') not in ('auto', 'cpu', 'gpu'):
            raise ValueError('未知瞬态求解后端')
        if d.get('files') and (el.get('rects') or el.get('via_arrays')):
            raise ValueError('手动画铜与阵列仅适用于无 Gerber 模式')
    from engine import vals
    cfg = d.get('nonlinear') or {}
    vals([cfg.get('tLimitC',175)],-100,2000)
    if el or cfg.get('enabled'):
        vals([cfg.get('tolT',.02),cfg.get('tolP',.001)],1.e-14,100)
        vals([cfg.get('relax',.5)],1.e-6,1)
        n = cfg.get('maxIter',50)
        if n != int(n) or not 1 <= n <= 1000:
            raise ValueError('迭代上限必须为正整数且不超过 1000')


def _inputs(d, el):
    cfg = dict(d.get('nonlinear') or {})
    if el and not cfg.get('enabled'):
        cfg = {k:v for k,v in cfg.items() if k in ('tolT','tolP','relax','maxIter',
                                                   'tLimitC','runawayTempC','deductTimOcclusion')}
        cfg['enabled'] = True
    d = dict(d, focus=0, nonlinear=cfg, sources=d.get('sources') or [], probes=d.get('probes') or [])
    if el:
        d['rasterMM'] = min(float(el.get('pixel_mm', .05)), d['cell']/10, d.get('rasterMM') or .2)
    return d


def _circuit(system, d, el, backend):
    if el is None:
        return None
    from electrical import mixed_dc
    return mixed_dc.build(system.case, system.heat, el, system.pitch, levels=system.levels,
                          backend=backend, project=d)


def _predict_feedback(system, dc, d, backend):
    cold = dc.solve(d['ambient'])[0] if dc is not None else None
    q = system.base if cold is None else system.base+cold
    predictor = None
    if np.any(q):
        h = system.heat
        # A short implicit predictor needs no artificial boundary anchors,
        # and is much better conditioned than a cold DC steady thermal solve.
        mass = h.C.ravel()/min(.25, d['heat'] if d['runMode'] == 'pulse' else .25)
        f = backend.factor(h.K+sp.diags(mass))
        try:
            predictor = f.solve((h.mean.T @ q.T).T.ravel()).reshape(h.C.shape)
        finally:
            f.close()
    result = system.feedback(predictor, cold, vias=dc.vias if dc is not None else ())
    if dc is not None and d.get('mixed_current_refine', True):
        from .current_sections import analyze
        preset = system.stats['preset']
        regions, diagnostics = analyze(dc, system.case, system.pitch, preset)
        system.stats['current_sections'] = diagnostics
        if regions:
            if result is None:
                result = dict(pitch=system.pitch, levels=system.levels, refined_cells=0)
            # A shared XY refinement is paid for on *every* thermal layer.
            limit = .10 if preset == 'fine' else .05
            result.update(regions=regions, section_budget_xy=int(limit * system.heat.C.shape[1]))
    return result


def _build(d, problem, el, backend, stages):
    """Predict once on the first physical mesh, never regrid during Picard."""
    from .mixed_board import build
    start = perf_counter()
    system = build(d, problem, backend=backend)
    dc = _circuit(system, d, el, backend)
    ready = perf_counter()
    stages['initial_build_s'] = ready-start
    if d.get('hybrid_quality') == 'fast':
        return system, dc
    update = _predict_feedback(system, dc, d, backend)
    predicted = perf_counter()
    stages['predictor_s'] = predicted-ready
    if update:
        # DC also owns the predictor's heat mesh. Let build discard that mesh
        # before assembling the next one if its balanced targets changed.
        del dc
        progress.emit_now(message='按温度梯度和电流拥挤细化整板混合网格')
        final = build(d, problem, backend=backend, feedback=update, previous=system)
        if 'current_sections' in system.stats:
            final.stats['current_sections'] = system.stats['current_sections']
        stages['feedback_rebuilt'] = final is not system
        system = final
        dc = _circuit(system, d, el, backend)
        stages['rebuild_s'] = perf_counter()-predicted
    return system, dc


def _report(result, load, net, el, d, started, prepared):
    summary = load.summary(result)
    circuit = load.circuit
    if load.powered_state is None:
        raise ValueError('整板混合网格没有有效通电状态')
    for member in circuit.dc.members:
        member.reuse = None
    _, rep = circuit.compute(load.powered_state, load.ambient)
    if el.get('maps',True) and d.get('fields') is not False:
        circuit.dc.add_fields(rep)
    rep.update(summary, sample_s=load.powered_time, history=load.power_history,
               thermal_mesh='mixed', thermal_cell_mm=net.system.pitch,
               mapping_max_error_W=circuit.error_W, thermal_nodes=net.board_size,
               performance=dict(total_s=perf_counter()-started, setup_s=prepared-started,
                                solve_s=perf_counter()-prepared, thermal_mesh='mixed',
                                requested_mode='smart', thermal_nodes=net.board_size,
                                load_calls=circuit.calls))
    result.update(electrical=rep, design_margin_K=load.margin, peak_ref_C=load.peak, t_limit_C=load.limit)
    if not summary['resolved']:
        result.update(verdict='undetermined', verdict_label='无法判定')
    elif summary['exceeded']:
        result.update(verdict='exceeded', verdict_label='超限')
    else:
        result.update(verdict='pass', verdict_label='通过')


def _view(result, net, load, d, timings):
    if net.view is None:
        return
    system = net.system
    info = system.stats
    mesh = net.mesh
    state = net.view
    report = result.get('electrical', {})
    view_time = report['sample_s'] if 'ampacity' in report else result['moment_times_s'][-1]
    if load is not None:
        state = load.powered_state[:net.board_size].reshape(net.C.shape)
        view_time = load.powered_time
    T = state+float(d['ambient'])
    k,i = np.unravel_index(np.argmax(T), T.shape)
    cfg = dict(preset=info['preset'], pitch_mm=system.pitch, triangle_mm=.16*system.pitch,
               electric_pitch_mm=system.pitch)
    row = dict(scope='board', label='整板', bounds_mm=list(system.case.bounds), quality=cfg,
               mesh_reused=result['mixed_mesh']['mesh_reused'],
               peak_layer=int(k), peak_xy_mm=mesh.xy[i].tolist(), peak_C=float(T[k,i]),
               backend=net.mixed_backend.stats, feedback=info['feedback'], geometry=info['geometry'],
               time_s=view_time, thermal_nodes=T.size, thermal_xy_tri=len(mesh.tri),
               thermal_xy_quad=len(mesh.quad), vias=info['vias'], warnings=info['warnings'],
               thermal=dict(xy=mesh.xy.tolist(), tri=mesh.tri.tolist(), quad=mesh.quad.tolist(),
                            temperature_C=T.tolist(), **curve_payload(mesh)), **timings)
    audit = net.heat_flow
    if audit is not None:
        peaks = []
        for item in audit['top_vias'][:3]:
            idx = item['via_index']
            v = net.problem.vias[idx]
            peaks.append(dict(item, x_mm=1000*v.x, y_mm=1000*v.y))
        row['heat_flow'] = dict(phase=audit['phase'], sample_s=audit['sample_s'],
                                pad_W=audit['pad_W'], top_vias=peaks)
    row['heated_sources'] = [dict(name=p['name'], copper_W=p['source_copper_W'],
                                  resin_W=p['source_resin_W'])
                             for p in system.ports if 'source_resin_W' in p]
    if 'ampacity' in report:
        row['sample_current_A'] = report['sample_current_A']
    if load is not None:
        row['electric'] = load.circuit.dc.view()
        row['mapping_max_error_W'] = load.circuit.error_W
        row['networks'] = len(load.circuit.dc.members)
        row['section_grade'] = info['thermal'].get('sections')
        row['current_sections'] = result['electrical'].get('current_sections')
    result['auto_hybrid'] = dict(scope='board', active=True, preset=info['preset'],
                                 windows=[row], total_s=timings['total_s'])


def _run(d, el, backend):
    import engine
    from electrical.coupling import JouleLoad
    from . import job_cache

    started = perf_counter()
    state = job_cache.current()
    if state is not None:
        job_cache.drop_board()
        import submodel_cache
        submodel_cache.clear()
    backend.job_timings = dict(mesh_s=0.,heat_s=0.)
    _check(d, el)
    d = _inputs(d, el)
    progress.enter_phase('mesh','thermal_mesh',message='识别板框、钻孔和铜面，生成整板混合网格')
    rom = d.get('thermal_rom')
    fixed = (el is None and not d['nonlinear'].get('enabled') and not d.get('ecu')
             and not d['nonlinear'].get('autoNaturalConv')
             and not any((d['nonlinear'].get(k) or {}).get('enabled') for k in ('radiation','copperK')))
    scoped = state is not None and state['enabled']
    candidate = d
    if scoped and fixed:
        # Time integration and output frames are rebuilt by solve_prepared.
        # Preserve the exact implicit predictor duration for balanced/fine.
        candidate = {k:v for k,v in d.items() if k not in
                     ('steps','cool','snapshotStep','snapshotMaxFrames','fields','pause_after_mesh')}
        if d.get('hybrid_quality') == 'fast':
            candidate.pop('heat',None)
        elif d['runMode'] == 'pulse':
            candidate['heat'] = min(.25,d['heat'])
    check_load = (el is None and not d['nonlinear'].get('enabled') and d.get('hybrid_quality') == 'fast'
                  and ((scoped and fixed) or (isinstance(rom, dict) and rom.get('enabled') is True)))
    key = None if state is not None and not scoped else _mesh_key(candidate, check_load=check_load)
    reason = '首次计算或已切换工程' if key else '未启用跨次复用'
    if key and getattr(_worker,'last',None) is not None:
        reason = '输入或自适应预测条件已变，重新建网'
    system, cached_factor = _take_mesh(key)
    if system is not None and (_mesh_bytes(system) > _cache_limit() or not memory.check_desktop_budget(
            'mixed_cache', memory.process_rss_bytes()+_mesh_bytes(system))[0]):
        reason = '网格保留预算不足，已释放上次模型'
        system = cached_factor = None
    searching = el and el.get('action') == 'ampacity'
    artwork = {} if searching else None
    problem, notes = engine.board(d, artwork=artwork)
    if system is not None and check_load:
        from .mixed_board import refresh_fast_load
        if not refresh_fast_load(d, problem, system, backend):
            reason = '活动热源或自适应加密计划改变，重新建网'
            system = cached_factor = None
    if searching:
        # Once per request, before trials and also on a geometry cache hit.
        # A confirmed conflict must never be retried on a coarser grid.
        from electrical import mixed_cold, mixed_dc
        from electrical.topology import number
        pixel = number(el.get('pixel_mm', min(.05, d['cell']/10)), .005, .2, '铜图像素')
        mixed_cold._conflicts(problem, artwork, dict(el, pixel_mm=pixel), mixed_dc._configs(el))
        del artwork
    hit = system is not None
    if hit:
        reason = '已核对热源与快速加密计划' if check_load else '同工程且网格预测条件一致'
        progress.emit_now(message='复用整板混合网格，重新组装本次热网络')
    stages = dict(initial_build_s=0., predictor_s=0., rebuild_s=0.,
                  feedback_rebuilt=False, cached_circuit_s=0.)
    if hit:
        system.heat.backend = backend
        before = perf_counter()
        dc = _circuit(system, d, el, backend)
        stages['cached_circuit_s'] = perf_counter()-before
    else:
        system, dc = _build(d, problem, el, backend, stages)
    network_start = perf_counter()
    net = Network(system, problem, d, backend)
    network_s = perf_counter()-network_start
    factor_budget = _cache_limit() - _mesh_bytes(system) if key is not None else 0
    if (factor_budget > 0 and d['runMode'] == 'steady'
            and not net.boundary.variable and net.boundary.law is None):
        backend.begin_steady_cache(cached_factor, factor_budget)
    del cached_factor
    notes.extend(system.stats['warnings'])
    if not np.allclose(system.unit.sum(axis=0), 1., rtol=0., atol=1.e-10):
        raise ValueError('整板混合网格热源投影未归一化')
    estimate = memory.process_rss_bytes()
    info = dict(w=net.w,h=net.h,nx=net.nx,ny=net.ny,layers=net.nl,nodes=net.board_size,
                ports=system.ports,estimated_bytes=estimate,actual_grid=[net.w/net.nx,net.h/net.ny],
                stackup_gaps=list(problem.board.gap_thicknesses()*1000),
                vias=[[v.x*1000,v.y*1000,v.diameter*1000] for v in problem.vias])
    context = dict(info=info, prob=problem, net=net, Q_unit_board=system.unit,
                   W_board=system.probes, w=net.w,h=net.h,nx=net.nx,ny=net.ny,
                   notes=notes, estimate=estimate, base_state=None)
    load = None
    if el and not searching:
        c = Circuit(dc,net,el)
        load = context['joule'] = JouleLoad(c, context, d, el['current_A'])
    wait = 0.
    # Publish the accepted mesh once, after grading and before any trials.
    # A stored coupled pause preference does not apply to ampacity searches.
    pause = ((load is not None and el.get('pause_after_mesh') is True)
             or (not el and d.get('pause_after_mesh') is True))
    if pause or progress.mesh_active():
        shape = dict(xy=net.mesh.xy.tolist(), tri=net.mesh.tri.tolist(), quad=net.mesh.quad.tolist(),
                     **curve_payload(net.mesh))
        overlay = dict(encoding='mixed_xy', pitch=system.pitch, geometry=shape,
                       count=len(shape['tri'])+len(shape['quad']))
        before = perf_counter()
        progress.publish_mesh(dict(mesh='mixed', overlay=overlay, nodes=net.board_size,
                                   board_nodes=net.board_size, fine_cell_mm=system.pitch), pause)
        wait = perf_counter()-before if pause else 0.
        del shape, overlay
    prepared = perf_counter()
    pre_factor = backend.stats['thermal'].get('numeric_factor_s',0.)
    try:
        if searching:
            from .mixed_ampacity import solve
            result = solve(d, context, dc)
        else:
            result = engine.solve_prepared(d, context)
        cached_factor = backend.take_steady_cache()
    finally:
        if context.get('thermal_factor') is not None:
            context.pop('thermal_factor').close()
    if load is not None:
        _report(result, load, net, el, d, started, prepared)
        result['electrical']['performance']['mesh_wait_s'] = wait
    elif searching:
        result['electrical']['performance'].update(total_s=perf_counter()-started-wait, mesh_wait_s=wait,
                                                    setup_s=prepared-started-wait, solve_s=perf_counter()-prepared)
    final_sections = None
    if load is not None and result['electrical']['resolved']:
        from .current_sections import analyze
        _, final_sections = analyze(dc, system.case, system.pitch, system.stats['preset'])
        result['electrical']['current_sections'] = final_sections
    elapsed = perf_counter()-started-wait
    timings = dict(total_s=elapsed, build_s=prepared-started-wait, solve_s=perf_counter()-prepared, **stages)
    details = dict(system.stats, active=True, mesh_reused=hit, mode='mixed', backend=backend.stats,
                   capacity_J_K=float(net.C.sum()), **timings)
    if net.boundary.enclosed:
        details['enclosure'] = dict(mode=d['environment']['mode'], model='lumped', nodes=3)
    elif net.boundary.distributed:
        details['enclosure'] = dict(mode='ecu', model='distributed', nodes=len(net.ecu.cap),
                                    pitch_mm=float(d['ecu']['pitch_mm']))
    # Diagnostics belong to this solution, never to the cached geometry.
    if net.heat_flow is not None:
        details['heat_flow'] = net.heat_flow
    if final_sections is not None:
        details['current_final'] = final_sections
    result.update(mixed_mesh=details, refinement_status='mixed')
    if el:
        result['electrical']['mixed_mesh'] = details
    if hit:
        details.update(import_s=0., geometry_reused=True)
    _view(result,net,load,d,timings)
    details['cached_factor_estimated_bytes'] = _retain_mesh(key, system, cached_factor)
    if state is not None:
        state['route'] = 'mixed'
    retained = getattr(_worker,'last',None) is not None
    heat = backend.stats['thermal']
    cpu = heat.get('actual') in ('superlu','pardiso')
    prior = bool(heat.get('cross_run_reuses'))
    durations = backend.job_timings
    factor_s = heat.get('numeric_factor_s',0.)
    if key and not retained:
        reason += '。保留预算不足，本次不保存'
    details['job_cache'] = dict(
        mesh_reused=hit, assembly_reused=False, factor_reused=prior, retained=retained,
        reason=reason, worker_pid=os.getpid(), rss_end_bytes=int(memory.process_rss_bytes()),
        factor_detail=('稳态 SuperLU 数值矩阵逐项相同' if prior else
                       '本次重新求解，瞬态分解仅限本次任务' if d['runMode'] == 'pulse' else
                       '本次未使用上次稳态分解'),
        geometry_s=durations['mesh_s'], assembly_s=network_s + durations['heat_s']-durations['mesh_s'],
        board_operator_reused=hit, network_s=network_s,
        factor_s=factor_s if cpu else None,
        solve_s=max(0.,timings['solve_s']-(factor_s-pre_factor)) if cpu else None,
        total_s=elapsed)
    return result


def run(d):
    """Strict desktop entry, also used for acceptance without silent fallback."""
    from .mixed_backend import Backend
    from pcbthermal import fvm
    import engine
    engine.LAST_FIELD_BYTES = None
    el = d.get('electrical') or {}
    if not el.get('enabled'):
        el = None
    backend = Backend.from_project(d)
    try:
        with fvm.record_pardiso_phases(backend.stats.setdefault('pardiso_phases', {})):
            return _run(d, el, backend)
    finally:
        backend.close()


def dispatch(d, previous):
    """The old solver stays available for unsupported geometry and board models."""
    import engine
    import sys
    if (d.get('hybrid_primary') is not True or sys.platform=='emscripten'
            or d.get('auditOnly') or d.get('checkOnly')):
        return previous()
    try:
        from shapely.errors import ShapelyError
        from electrical.mixed_dc import ConnectivityError
        try:
            el = d.get('electrical') or {}
            if el.get('enabled') and el.get('action') == 'dc':
                from electrical.mixed_cold import run as cold
                return cold(d)
            return run(d)
        except ShapelyError as exc:
            raise ValueError('整板 CAD 几何处理失败。'+str(exc)) from exc
    except ImportError as exc:
        reason = str(exc)
    except (ValueError, MemoryError, ArithmeticError, RuntimeError) as exc:
        # CAD has already proved a disconnection or a short. Rasterizing the
        # same input more coarsely must never turn it into a valid circuit.
        if isinstance(exc, ConnectivityError):
            raise
        # Retry the full model on this same mesh before considering a mesh
        # fallback. The parent electrical dispatcher owns the clean restart.
        if isinstance((d.get('electrical') or {}).get('thermal_rom'), dict):
            from coupled_rom import used_prediction
            if used_prediction() and isinstance(exc, (ValueError, ArithmeticError)):
                raise
        reason = str(exc) or '内存不足'
    engine.LAST_FIELD_BYTES = None
    message = '整板混合网格回退 · '+reason
    # Invalidate a previously published preview before starting the legacy
    # solve. A later publication can replace it with the actual fallback mesh.
    if progress.mesh_active():
        progress.publish_mesh(dict(mesh='fallback', reason=message))
    progress.emit_now(message=message)
    import gc
    gc.collect()  # discard the JouleLoad/ExceedanceTracker cycle before rebuilding
    try:
        result = previous()
    except (ValueError, MemoryError) as exc:
        engine.LAST_FIELD_BYTES = None
        if not d.get('thermal_smart_board') and not (d.get('electrical') or {}).get('enabled'):
            raise
        detail = str(exc) or '内存分配失败'
        # NumPy allocation exceptions need shape and dtype in their constructor.
        # Do not wrap solver-specific ValueErrors used by ROM controls.
        if isinstance(exc, ValueError) and type(exc) is not ValueError:
            raise
        error = MemoryError if isinstance(exc, MemoryError) else ValueError
        raise error(f'{detail}（此前混合网格未启用，{reason}）') from exc
    result['mixed_mesh'] = dict(active=False, mode='fallback', reason=reason)
    request = d.get('thermal_rom')
    if isinstance(request, dict) and request.get('enabled') is True and 'electrical' not in result:
        result['thermal_rom'] = dict(active=False, status='fallback',
                                     reason='已退出整板混合网格，不能复用该热模型。'+reason)
    if 'electrical' in result:
        result['electrical']['mixed_mesh'] = result['mixed_mesh']
    result.setdefault('notes',[]).append('整板混合网格未启用。'+reason)
    return result
