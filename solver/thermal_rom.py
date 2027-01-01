"""Opt-in desktop reduced model for linear, fixed-topology board heat solves.

The load/probe order, powers and time state belong to the current request.
Only the Galerkin basis and projected K,C are reusable across requests.
"""
import math
import sys
from time import perf_counter

import numpy as np
import scipy.sparse as sp
from scipy.linalg import cho_factor, cho_solve

from pcbthermal import fvm, memory
import progress
from thermal_krylov import build_basis, shifted_factor
import thermal_rom_cache as cache


_MAX_RANK = 384
_MAX_SAMPLE_PCT = .15


def _shifts(d):
    if d.get('runMode') == 'steady':
        return (0.,)
    # Cover decay through the longest segment and the first startup half-step.
    # Round outwards so changing the pulse within a band can reuse the basis.
    durations = [float(d[k]) for k in ('heat', 'cool') if float(d[k]) > 0.]
    count = [max(2, math.ceil(math.log2(t/.01 + 1))) for t in durations]
    dt = min(t/(2**m-1) for t, m in zip(durations, count))/float(d['steps'])
    if d.get('snapshotStep') and float(d['snapshotStep']) > 0:
        dt = min(dt, float(d['snapshotStep'])/2)
    lo = min(-3, math.floor(.75*math.log2(.125/max(durations))))
    hi = max(9, math.ceil(.75*math.log2(2/dt)))
    if hi-lo > 30:
        raise ValueError('时间范围超过降阶训练范围')
    return (0., *(2.**(4*i/3) for i in range(lo, hi+1)))


def _samples(K, C, B, basis, shifts, border):
    """Independent transfer-field checks, per new unit port, in percent.

    A pair of interleaved real shifts is a screening test, not a time-domain
    error bound. DC is checked separately by the original system residual.
    """
    if len(shifts) == 1:
        return None
    V = basis.V
    reduced = V.T @ B
    worst = 0.
    for j0 in (4, len(shifts)-4):
        s = math.sqrt(shifts[j0]*shifts[j0+1])
        factor = shifted_factor(K, C, s, border)
        try:
            small = cho_solve(cho_factor(basis.Kr+s*basis.Cr), reduced)
            for j in range(B.shape[1]):
                rhs = B[:, j].toarray().ravel() if sp.issparse(B) else B[:, j]
                field = fvm.solve_tagged(factor, rhs, 'thermal_rom_check')
                pct = 100*np.max(abs(V @ small[:, j]-field))/max(1.e-30, np.max(abs(field)))
                if not np.isfinite(pct) or pct > _MAX_SAMPLE_PCT:
                    raise ValueError(f'降阶独立样本温升误差 {pct:.4g}% 超出限值')
                worst = max(worst, float(pct))
        finally:
            fvm._close_factor(factor)
    return worst


class ReducedRun:
    """A fresh initial condition and stage factor for every new pulse."""
    def __init__(self, basis, Q, diag):
        start = perf_counter()
        self.basis, self.diag = basis, diag
        self.rhs = basis.V.T @ Q
        self.state = np.zeros_like(self.rhs)
        self.dt = None
        self.steady = basis.V @ cho_solve(cho_factor(basis.Kr), self.rhs)
        diag['solve_s'] = perf_counter()-start

    def advance(self, dt, startup, power):
        start = perf_counter()
        b = self.basis
        if dt != self.dt:
            self.mass = b.Cr/dt
            self.factor = cho_factor(self.mass+.5*b.Kr)
            self.right = self.mass-.5*b.Kr
            self.dt = dt
        load = self.rhs*power
        # Match advance_linear_cn_step. Projection makes mass dense. Expose
        # the intermediate accepted state for the original power audit.
        mid = None
        if startup:
            half = cho_solve(self.factor, self.mass @ self.state+.5*load)
            self.state = cho_solve(self.factor, self.mass @ half+.5*load)
            mid = b.V @ half
        else:
            self.state = cho_solve(self.factor, self.right @ self.state+load)
        field = b.V @ self.state
        self.diag['solve_s'] += perf_counter()-start
        return field, mid


def _train(K, C, B, shifts, entry, diag, border):
    from adaptive.mixed_backend import direct_bytes
    old = entry.basis if entry is not None else None
    cols = B.shape[1]
    rank = min(len(C), (old.rank if old else 1)+cols*len(shifts))
    if rank > _MAX_RANK:
        raise ValueError('降阶基向量超过上限')
    # The Schur path keeps large shared shell and heatsink rows out of LU.
    direct = direct_bytes(K[:-border, :-border] if border else K)
    extra = 8*len(C)*(2*rank + cols + 12 + 3*border) + direct
    if not memory.check_desktop_budget('thermal_rom', memory.process_rss_bytes()+extra)[0]:
        raise MemoryError('降阶建模超出内存预算')
    progress.emit_now(message=f'建立线性热降阶模型，新增 {cols} 个热源端口')
    basis = build_basis(K, C, B, shifts, previous=old, max_rank=rank, border=border)
    diag.update(training=basis.stats.copy(), rank=basis.rank)
    error = _samples(K, C, B, basis, shifts, border)
    if error is not None:
        basis.stats['validation_error_pct'] = max(error, old.stats['validation_error_pct'] if old else 0.)
    return basis


def _prepare(d, K, C, B, Q, diag, border):
    started = perf_counter()
    shifts = _shifts(d)
    op = cache.operator_key(K, C)
    # Scope disk and RAM snapshots by the algorithm and frequency band.
    key = f'linear-heat-1/{op}/{shifts}'
    entry = cache.get(key)
    diag['cache'] = cache.cache_info()['last_hit']
    if entry and (entry.shifts != shifts or entry.basis.V.shape[0] != len(C)
                  or (len(shifts) > 1 and entry.basis.stats.get('validation_error_pct', np.inf) > _MAX_SAMPLE_PCT)):
        raise ValueError('缓存的热模型与当前求解不匹配')
    ports = entry.ports if entry else ()
    known = set(ports)
    add = {}
    for j, fingerprint in enumerate(cache.column_keys(B)):
        if fingerprint not in known:
            add.setdefault(fingerprint, j)
    if add:
        # Port identity includes its full injection map, not name or watts.
        # Keep old columns unchanged, including currently dormant components.
        new = B[:, list(add.values())]
        basis = _train(K, C, new, shifts, entry, diag, border)
        status = 'extended' if entry else 'built'
    else:
        basis = entry.basis
        status = 'hit'
    diag.update(rank=basis.rank, new_ports=len(add), model_bytes=basis.nbytes,
                validation_error_pct=basis.stats.get('validation_error_pct'))
    run = ReducedRun(basis, Q, diag)
    error = np.max(abs(K @ run.steady-Q))
    if not np.isfinite(error) or error > 1.e-8*max(1., np.max(abs(Q))):
        raise ValueError('降阶稳态全系统残差超限')
    if add:
        diag['stored'] = cache.put(key, cache.Entry(basis, ports+tuple(add), shifts))
        if not diag['stored']:
            diag['reason'] = '当前缓存预算不足，本次模型仅供本次求解'
        diag['build_s'] = perf_counter()-started-diag['solve_s']
    diag.update(active=True, status=status, setup_s=perf_counter()-started-diag['solve_s'])
    return run


def prepare(d, net, K, C, B, Q, *, linear_board, border=0):
    """Decline unsupported physics or failed reductions before advancing time."""
    diag = dict(active=False, status='fallback', reason='', operator_nodes=len(C),
                build_s=0., solve_s=0., rank=0, new_ports=0, cache='miss', validation_error_pct=None)
    mixed = hasattr(net, 'mixed_backend')
    if (not linear_board or sys.platform == 'emscripten' or d.get('ecu')
            or (d.get('environment') or {}).get('mode') == 'ecu'
            or (d.get('electrical') or {}).get('enabled') or (d.get('nonlinear') or {}).get('enabled')
            or d.get('runMode', 'pulse') not in ('steady', 'pulse')
            or d.get('mode') not in ('unit', 'load') or not 1 <= B.shape[1] <= 24
            or (hasattr(net, 'mesh') and not mixed)
            or ((d.get('submodel') or {}).get('enabled') and not mixed)):
        diag['reason'] = '仅支持固定网格的线性纯热整板稳态或脉冲分析'
    elif mixed and net.mixed_backend.requested not in ('auto', 'mkl', 'direct'):
        diag['reason'] = '降阶建模需要 CPU 直接求解器'
    else:
        started = perf_counter()
        try:
            return _prepare(d, K, C, B, Q, diag, border), diag
        except (MemoryError, ValueError, ArithmeticError, RuntimeError, OSError, np.linalg.LinAlgError) as exc:
            diag.update(reason=str(exc) or '降阶建模失败', build_s=perf_counter()-started)
    return None, diag
