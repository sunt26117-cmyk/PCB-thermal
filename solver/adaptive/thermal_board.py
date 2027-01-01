"""Whole-board smart thermal fallback, with no electrical circuit or artificial cut."""
from time import perf_counter

import numpy as np

import engine
import progress
from pcbthermal import copper, memory
from physics_nonlinear import active_config, has_nonlinear
from . import coupled


def _select(d, strategy, window, info, slots, choice):
    """Compare XY work on the same face-aligned fine lattice before meshing."""
    cfg = d['submodel']
    nx = info['nx']*window['mx']
    ny = info['ny']*window['my']
    board = nx*ny
    local = window['nx_f']*window['ny_f']
    coarse = info['nx']*info['ny']
    choice.update(window_area_ratio=window['window_area_ratio'], window_cells=local,
                  board_cells=board, coarse_cells=coarse, plated_slots=slots,
                  window_mm=[window['x_I_max']-window['x_I_min'], window['y_I_max']-window['y_I_min']])
    if window['cut_edges_count'] and strategy != 'adaptive':
        return '保留用户指定的固定截窗'
    if not slots and strategy != 'adaptive':
        return '无镀槽，保留原细窗策略'
    if window['window_area_ratio'] < .90 or board > coarse + local:
        return '细窗覆盖不足 90% 或整板细格多于粗板与细窗合计'
    if len(window['in_source_indices']) != len(d['sources']):
        return '保留窗外热源及原有反馈策略'
    if cfg.get('cpu_solver', 'auto') not in ('auto', 'direct'):
        return '保留指定的细窗求解器'
    return None


def _prepare(d, plan, choice, max_cells):
    original, _ = engine.board(d)
    b = original.board
    w, h = b.width*1.e3, b.height*1.e3
    coarse = dict(prob=original, w=w, h=h, nx=max(2, round(w/d['cell'])), ny=max(2, round(h/d['cell'])))
    window = plan(coarse)
    reason = _select(d, choice['strategy'], window, coarse, len(b.plated_slots), choice)
    if reason:
        choice.update(reason=reason)
        return None
    pitch = min(window['dx_f'], window['dy_f'])
    if (pitch < .1 or choice['board_cells']*b.layers > max_cells
            or not np.isclose(window['dx_f'], window['dy_f'], rtol=1.e-9, atol=1.e-12)):
        choice.update(reason='整板无法在网格规模限制内保持细窗步长')
        return None
    ctx = _prepare_fine(d, pitch, choice)
    ctx['window_clock'] = True
    return ctx


def _prepare_fine(d, pitch, choice):
    level = min(8, int(np.log2(max(1., d['cell']/pitch))))
    solver = (d.get('submodel') or {}).get('cpu_solver', 'auto')
    # A saved local-window AMGCL selection has no effect on STEP boards.
    cfg = dict(max_level=level, max_extra_level=2, solver='auto' if d.get('ecu') else solver)
    pixel = d.get('rasterMM') or 0.
    request = dict(d, cell=pitch, rasterMM=pixel if pixel <= pitch/10 else 0., adaptive_mesh=cfg)

    def candidate(problem, info, artwork):
        b = problem.board
        choice.update(plated_slots=len(b.plated_slots), board_cells=info['nx']*info['ny'])
        # R3/R4 split cells crossing copper boundaries into at least four
        # leaves. Estimate this work before paying for a dense candidate.
        source = copper.resolve(None, problem)
        if info.get('regular_budget_refusal'):
            # Skip the rectangular copper-density heuristic. The tree has its
            # own pre-mesh, matrix and solver checks, including STEP overhead.
            choice.update(reason='规则细格内存不足，独立检查四叉树。'+info['regular_budget_refusal'])
        elif source is not None:
            ny, nx = info['ny'], info['nx']
            mixed = np.zeros((ny, nx), dtype=bool)
            for k in source.layers:
                fill = source.fill(k, ny, nx, b.width, b.height)
                mixed |= (fill > .01) & (fill < .99)
            count = int(mixed.sum())
            choice.update(mixed_cells=count, estimated_split_leaves=4*count)
            if 4*count >= .85*nx*ny:
                choice.update(guard='estimated_dense', reason='铜边细化预计节省不足 15%，采用同步长整板规则细格')
                return None
        try:
            ctx, meta = coupled.prepare(problem, request, None, info, artwork)
        except (MemoryError, memory.MemoryGuardError) as exc:
            if not d.get('ecu'):
                raise
            # Returning None continues engine.prepare on the already validated
            # fine lattice. Never retry with the project's original cell size.
            choice.update(guard='tree_memory', reason='四叉树建网内存不足（'+
                          (str(exc) or '内存分配失败')+'），尝试同步长整板规则细格')
            return None
        choice.update(candidate_nodes=meta['candidate_nodes'], reference_nodes=meta['reference_nodes'])
        if ctx is None:
            choice.update(reason='整板四叉树加密过密，采用同步长整板规则细格', guard=meta['reason'])
            return None
        net = ctx['net']
        if not np.allclose(ctx['Q_unit_board'].sum(axis=0), 1., rtol=0., atol=1.e-10):
            raise ValueError('整板四叉树热源投影未归一化')
        meta.update(xy_leaves=len(net.mesh.size), plated_slots=choice['plated_slots'],
                    capacity_J_K=float(net.C.sum()), area_mm2=float(net.mesh.area.sum()*1.e6))
        return ctx

    ctx = engine.prepare(request, _thermal_candidate=candidate)
    if 'adaptive_mesh' not in ctx['info']:
        ctx['info']['adaptive_mesh'] = dict(mode='full_fine', grid_shape=[ctx['nx'], ctx['ny']],
            base_fine_cell_mm=pitch, plated_slots=choice['plated_slots'], prepare_seconds={},
            capacity_J_K=float(ctx['net'].C.sum()), reason=choice['reason'])
    return ctx


def _active_data(data):
    # Disabled saved nonlinear models must not be reactivated by deferred
    # correction. Keep the user's limit and require a tight linear solution.
    nl = dict(active_config(data))
    if not has_nonlinear(data):
        nl.update(tolT=1.e-7, tolP=1.e-10, relax=1., maxIter=80)
        for key in ('tLimitC', 'runawayTempC'):
            if key in (data.get('nonlinear') or {}):
                nl[key] = data['nonlinear'][key]
    return dict(data, nonlinear=nl, electrical={}, probes=data.get('probes') or [])


def attempt(data, plan, choice, max_cells):
    """Prepare with existing guards. Only mesh admission failures retry a window."""
    cfg = data['submodel']
    if cfg.get('multi_window') or cfg.get('target_names') or cfg.get('mesh_backend') == 'l4':
        choice.update(reason='保留手选热源、多窗或指定的细窗网格')
        return None
    if (data.get('mode') != 'load' or data.get('runMode') not in ('steady', 'pulse')
            or data.get('auditOnly') or data.get('checkOnly') or data.get('focus')):
        choice.update(reason='当前时序或复核设置需要原细窗流程')
        return None
    d = _active_data(data)
    started = perf_counter()
    try:
        ctx = _prepare(d, plan, choice, max_cells)
    except (ValueError, MemoryError, ArithmeticError, ImportError) as exc:
        choice.update(reason='整板四叉树未通过建网检查，保留细窗。'+(str(exc) or '内存不足'))
        return None
    if ctx is None:
        return None
    result = _solve(d, ctx, choice, started)
    from .auto_hybrid import attach
    attach(data, result, ctx['prob'])
    return result


def run_ecu(data):
    """Keep the STEP wall pitch and all its thermal ports on every PCB route."""
    started = perf_counter()
    sub = data.get('submodel') or {}
    choice = dict(strategy='full_board')
    d = _active_data(data)
    # Every route goes through engine.prepare and its ECU layout/budget checks.
    engine.check((data.get('environment') or {}).get('mode') == 'ecu' and
                 isinstance(data.get('ecu'), dict) and data['ecu'].get('enabled') is True,
                 'ECU 装配必须匹配独立外壳边界')
    cell, fine = engine.vals([data['cell'], sub.get('fine_cell_mm', .5)], .1, 10.)
    pitch = float(min(cell, fine))
    if data.get('files') and data.get('rasterMM'):
        pixel, = engine.vals([data['rasterMM']], .005, .2)
        engine.check(pixel <= cell / 10 + 1.e-9, '锁定的铜图像素太粗，请设为最细网格的 1/10 或更小')
    choice['requested_cell_mm'] = pitch
    if data.get('mode') != 'load' or data.get('runMode') not in ('steady', 'pulse') or data.get('focus'):
        raise ValueError('当前工况不支持 STEP 整板智能加密，已停止仿真。需要普通整板时请手动选择快速评估。')
    try:
        ctx = _prepare_fine(d, pitch, choice)
    except (ValueError, MemoryError, ArithmeticError, ImportError, RuntimeError) as exc:
        prior = choice['reason']+'。' if choice.get('reason') else ''
        detail = str(exc) or ('内存分配失败' if isinstance(exc, MemoryError) else type(exc).__name__)
        raise ValueError(f'智能加密已停止，未改用原始整板网格。{prior}'
                         f'整板细网格（{pitch:g} mm）建网失败，{detail}。'
                         '请检查工况和内存，或手动选择快速评估。') from exc
    choice.setdefault('reason', '只加密 PCB，STEP 外壳保留指定的分区步长')
    result = _solve(d, ctx, choice, started)
    result['adaptive_mesh'].update(ecu_pitch_mm=float(d['ecu']['pitch_mm']), ecu_nodes=result['ecu']['nodes'])
    return result


def _solve(d, ctx, choice, started):
    from electrical.coupling import _mesh_overlay
    meta = ctx['info']['adaptive_mesh']
    meta['display_pitch_mm'] = [ctx['w']/ctx['nx'], ctx['h']/ctx['ny']]
    meta.update(_mesh_overlay(ctx['net']))
    if 'overlay' not in meta and 'grid_shape' not in meta:
        meta['overlay_reason'] = '受网格规模或内存预算限制，无法显示网格线'
    pause = d.get('pause_after_mesh') is True
    prepared = perf_counter()
    if pause or progress.mesh_active():
        payload = dict(mesh=meta['mode'], nodes=ctx['net'].C.size, board_nodes=ctx['net'].C.size,
                       fine_cell_mm=meta['base_fine_cell_mm'], prepare_seconds=meta['prepare_seconds'])
        if 'overlay' in meta:
            payload['overlay'] = meta['overlay']
        elif 'grid_shape' in meta:
            payload.update(grid_shape=meta['grid_shape'], reason=meta['reason'])
        else:
            payload['reason'] = meta['overlay_reason']
        progress.publish_mesh(payload, pause)
    solving = perf_counter()
    try:
        result = engine.solve_prepared(d, ctx)
    finally:
        if 'thermal_factor' in ctx:
            ctx.pop('thermal_factor').close()
    choice.update(selected=meta['mode'])
    choice.setdefault('reason', '整板细格不多于粗板与细窗合计，整板四叉树通过规模与内存检查')
    meta.update(build_s=prepared-started, solve_s=perf_counter()-solving, mesh_wait_s=solving-prepared if pause else 0.)
    result.update(window_decision=choice, refinement_status=meta['mode'])
    result['notes'].append(choice['reason']+'，无人工截断边界。')
    return result
