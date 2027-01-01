"""Opt-in, residual-checked thermal subspace for fixed-K electrical Picard.

The first run is a full-order trajectory. Only the thermal linear solves in
subsequent trajectories can be replaced. No powers, DC solutions, time grid,
Picard state or event/probe state are cached.
"""
from contextvars import ContextVar
import sys
from time import perf_counter

import numpy as np
from scipy.linalg.blas import dnrm2

import thermal_rom_cache as cache
from coupled_basis import OnlineBasis
from pcbthermal import memory


_current = ContextVar('coupled_rom', default=None)
_ERRORS = (MemoryError, ValueError, FloatingPointError, np.linalg.LinAlgError)
_RESIDUAL = 1.e-4


def _eligible(d, net, observer):
    cfg = d['electrical']
    nl = d.get('nonlinear') or {}
    if sys.platform == 'emscripten' or cfg.get('transient_backend', 'cpu') != 'cpu' or cfg.get('auto_cudss'):
        return '电热降阶限 CPU 求解'
    if (observer is not None or d.get('mode') != 'load' or d.get('checkOnly')
            or d.get('runMode', 'pulse') not in ('steady', 'pulse')):
        return '仅支持整板稳态或脉冲负载'
    if ((d.get('ecu') or {}).get('enabled') or (nl.get('enabled') and (
            (nl.get('copperK') or {}).get('enabled') or nl.get('autoNaturalConv')
            or (nl.get('convectionInputMode') == 'conv_only' and (nl.get('radiation') or {}).get('enabled'))))):
        return '需要恒定的热导、热容与换热系数'
    mode = cfg.get('thermal_mode', 'legacy')
    if hasattr(net, 'mixed_backend'):
        if (net.mixed_backend.requested in ('amgx', 'cudss') or cfg.get('save_stage_data')
                or cfg.get('via_history_indices') or (d.get('runMode') == 'pulse'
                and cfg.get('auto_time_step') and cfg.get('reject_over_target'))):
            return '混合网格当前后端或步进记录方式不支持降阶'
    elif (hasattr(net, 'mesh') or mode not in ('board', 'full_fine', 'legacy')
          or (mode == 'legacy' and (d.get('submodel') or {}).get('enabled'))):
        return '需要整板规则网格或整板混合网格'
    return None


class _Session:
    def __init__(self):
        self.reset()

    def reset(self):
        self.model = None
        self.diag = dict(kind='coupled', active=False, status='fallback', operator_nodes=0,
                         rank=0, max_diagonal_correction_K=0., cache='miss', reduced_solves=0, full_solves=0, rejected=0,
                         max_relative_residual=0., build_s=0., solve_s=0.,
                         reason='未进入支持降阶的整板电热求解')

    def start(self, K, C):
        n = len(C)
        self.diag.update(operator_nodes=n, reason='')
        limit = min(n, 96, (384 << 20) // (8*n))
        if limit < 2 or not memory.check_desktop_budget(
                'coupled_rom', memory.process_rss_bytes() + 3*n*limit*8 + (32 << 20))[0]:
            self.diag['reason'] = '降阶基底超过桌面内存预算'
            return
        self.op = cache.operator_key(K, C)
        self.key = 'et-online-v1/' + self.op
        old = cache.get(self.key)
        self.warm = old is not None
        self.model = OnlineBasis(K, C, previous=old.basis if old else None,
                                 max_rank=limit, rtol=1.e-7)
        self.diag['rank'] = self.model.rank
        self.diag['cache'] = cache.cache_info()['last_hit'] if old else 'miss'

    def predict(self, matrix, rhs, dt=None, weight=1.):
        if not self.warm or self.model is None:
            return None
        t = perf_counter()
        try:
            x = self.model.solve(rhs, mass=0. if dt is None else 1./dt, weight=weight)
            # Use the actual operator including any stage-specific mass term.
            r = matrix @ x - rhs
            rel = dnrm2(r) / max(1.e-30, dnrm2(rhs))
            # A weakly grounded island can have a significant local temperature
            # error at negligible watts. Also check the one-step Jacobi correction.
            if rel <= _RESIDUAL and abs(r.sum()) <= 1.e-8 * max(1., np.abs(rhs).sum()):
                local = float(np.max(np.abs(r) / matrix.diagonal()))
                if local > min(.002, .001*float(np.max(np.abs(x)))):
                    self.diag['rejected'] += 1
                    return None
                diag = self.diag
                diag['max_diagonal_correction_K'] = max(local, diag['max_diagonal_correction_K'])
                diag['max_relative_residual'] = max(diag['max_relative_residual'], rel)
                diag['reduced_solves'] += 1
                return x
        except _ERRORS:
            pass
        finally:
            self.diag['solve_s'] += perf_counter()-t
        self.diag['rejected'] += 1
        return None

    def learn(self, x):
        self.diag['full_solves'] += 1
        if self.model is None:
            return
        t = perf_counter()
        try:
            self.model.observe(x)
            self.diag['rank'] = self.model.rank
        except _ERRORS:
            self.model = None
            self.diag['reason'] = '热基底扩展失败，后续采用全阶求解'
        finally:
            self.diag['build_s'] += perf_counter()-t

    def publish(self):
        diag = self.diag
        model = self.model
        if model is None or not model.rank:
            diag['reason'] = diag['reason'] or '未取得可复用的热响应'
            return
        diag['rank'] = model.rank
        status = 'built' if not self.warm else ('extended' if model.added_rank else 'hit')
        if model.added_rank:
            t = perf_counter()
            saved = cache.put(self.key, cache.Entry(model.snapshot(), (self.op,), (0.,)))
            diag['build_s'] += perf_counter()-t
            if not saved:
                diag['reason'] = '缓存空间不足，本轮新基底未保存'
                if not diag['reduced_solves']:
                    return
        if self.warm and not diag['reduced_solves']:
            diag['reason'] = '降阶预测均未通过残差检查，采用全阶结果'
            return
        diag.update(status=status, active=True)


def bind(d, net, K, C, observer):
    """Bind after mesh dispatch. A retry must never publish the abandoned mesh."""
    session = _current.get()
    if session is None:
        return None
    session.reset()
    reason = _eligible(d, net, observer)
    if reason:
        session.diag['reason'] = reason
        return None
    t = perf_counter()
    try:
        session.start(K, C)
    except _ERRORS:
        session.diag['reason'] = '热系统无法安全降阶'
    session.diag['build_s'] = perf_counter()-t
    return session if session.model is not None else None


def _review(e, project):
    margin = e.get('margin_K')
    rise = abs(e['peak_C'] - float(project.get('ambient', 25.)))
    limit = float(project['electrical'].get('drop_limit_mV', 1.e12))
    return (not e['resolved'] or e['exceeded'] or margin is None
            or margin <= max(.25, .01*rise) or e['max_drop_mV'] >= .99*limit)


def used_prediction():
    session = _current.get()
    return session is not None and session.diag['reduced_solves'] > 0


def run(project, fine, dispatch):
    session = _Session()
    start = perf_counter()
    token = _current.set(session)
    retry = None
    try:
        result = dispatch(project, fine)
    except (ValueError, ArithmeticError, np.linalg.LinAlgError):
        if not used_prediction():
            raise
        retry = '降阶轨迹发生数值异常，已全阶复核'
        result = None
    finally:
        _current.reset(token)
    steady_ok = result is not None and (result.get('nonlinear_log', {}).get(
        'steady_reference') or {}).get('converged', True)
    if (result is not None and session.diag['reduced_solves']
            and (not steady_ok or _review(result['electrical'], project))):
        retry = '接近或超过限值，或迭代未收敛，已全阶复核'
    if retry:
        # Release abandoned fields and the load/tracker cycle before restarting.
        import gc
        import engine
        import progress
        wait = result['electrical']['performance'].get('mesh_wait_s', 0.) if result else 0.
        engine.LAST_FIELD_BYTES = result = session.model = None
        gc.collect()
        elapsed = perf_counter() - start - wait
        cfg = dict(project['electrical'], pause_after_mesh=False)
        cfg.pop('thermal_rom', None)
        request = dict(project, electrical=cfg)
        if cfg.get('save_stage_data'):
            from stage_archive import current
            archive = current()
            if archive is not None:
                archive.recheck(request)
        progress.emit_now(message=retry)
        result = dispatch(request, fine)
        perf = result['electrical']['performance']
        perf['total_s'] += elapsed
        perf['mesh_wait_s'] = perf.get('mesh_wait_s', 0.) + wait
        session.diag.update(reason=retry, review_overhead_s=elapsed)
    elif steady_ok and result['electrical']['resolved']:
        session.publish()
    else:
        session.diag['reason'] = '迭代未收敛，未更新降阶缓存'
    result['thermal_rom'] = session.diag
    return result
