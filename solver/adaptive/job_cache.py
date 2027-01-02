"""Desktop only. One accepted linear board per serial worker, never a temperature seed."""
from contextlib import contextmanager
from copy import deepcopy
import json
import os
import threading
from time import perf_counter

from pcbthermal import fvm, memory

_local = threading.local()


def limit_bytes():
    return min(1536 << 20, int(memory.desktop_budget_bytes() // 4))


def _fits(size):
    return (0 < size <= limit_bytes() and
            memory.check_desktop_budget('p3_job_cache', memory.process_rss_bytes()+size)[0])


def drop_board():
    old = getattr(_local, 'board', None)
    _local.board = None
    if old is not None:
        old.session.close()


def release_idle():
    # In-use entries have already been taken out of their slots.
    from . import mixed_primary
    drop_board()
    mixed_primary._worker.last = None


def clear():
    release_idle()
    if getattr(_local, 'owner', None) is not None:
        import submodel_cache
        submodel_cache.clear()
    _local.owner = None


def current():
    return getattr(_local, 'job', None)


def select_project(scope):
    owner = ((os.getpid(), scope) if isinstance(scope, str) and 0 < len(scope) <= 128
             and os.getenv('PCB_THERMAL_NATIVE_64BIT') == '1' else None)
    if not owner or owner != getattr(_local, 'owner', None):
        entering = getattr(_local, 'owner', None) is None
        clear()
        if entering and owner:
            import submodel_cache
            submodel_cache.clear()
        _local.owner = owner
    return owner


@contextmanager
def guard():
    # Include validation, IPC preparation and JSON serialization failures.
    try:
        yield
    except BaseException:
        clear()
        raise


@contextmanager
def job(scope, route=None):
    """Only a confirmed desktop solve opens this lease. Never serialize ownership."""
    if current() is not None:
        raise RuntimeError('Nested thermal jobs are not supported')
    owner = select_project(scope)
    if route and route != 'p3':
        drop_board()
    if route and route != 'mixed':
        from . import mixed_primary
        mixed_primary._worker.last = None
    state = dict(enabled=bool(owner), route=None)
    _local.job = state
    try:
        yield
        if not state['route']:
            # A successful legacy fine-window job may have installed its own
            # submodel_cache. Preserve its owner across the next preview.
            release_idle()
    except BaseException:
        clear()
        raise
    finally:
        _local.job = None


def _key(d):
    """Exact, fail-closed input partitions. No acceptance based on CAD alone."""
    from hashlib import blake2b
    def digest(obj):
        h = blake2b(digest_size=32)
        for part in json.JSONEncoder(separators=(',', ':'), allow_nan=False).iterencode(obj):
            h.update(part.encode())
        return h.digest()
    cfg = dict(d)
    # Only the validated fixed linear route solves exclusively for rises.
    for key in ('fields','report','snapshotStep','snapshotMaxFrames','steps','heat','cool',
                'runMode','multistage','periodic','ambient'):
        cfg.pop(key, None)
    artwork = {k:cfg.pop(k) for k in ('files','edge','drill','pth','vias','width','height','layers',
                                       'cell','rasterMM','independent_thermal') if k in cfg}
    schedule = d['runMode'] == 'multistage'
    all_active = schedule or bool(d.get('packages'))
    sources = [(*row[:6], all_active or row[6] > 0) for row in cfg.pop('sources')]
    policy = (fvm.USE_PARDISO, fvm.SYMMETRIC_LU, fvm.PARDISO_MIN_DOF, 'direct-fp64')
    return digest(artwork), digest((sources,schedule)), digest((cfg,policy))


def _power(d):
    rows = d['sources']
    if any(not isinstance(row,(tuple,list)) or len(row)!=7 or
           type(row[6]) not in (int,float) or not 0 <= row[6] <= 1000 for row in rows):
        raise ValueError('P3 热源功率或格式无效')
    if type(d.get('ambient')) not in (float,int) or not -100 <= d['ambient'] <= 300:
        raise ValueError('P3 环境温度须在 -100 至 300 °C 范围内')
    return [row[6] for row in rows]


class Board:
    def __init__(self, key, prepared):
        from .nonmatching_session import IndependentSession
        self.key = key
        self.prepared = prepared
        self.session = IndependentSession(coarse_mm=10.)
        self.size = 0

    def request(self, watts):
        # The cached geometry has no mutable output views. Every request owns
        # its notes, port reports, source vector, frames and BE initial state.
        problem, case, outline, template, original, notes = self.prepared
        ports = deepcopy(original)
        sources = template['sources']
        if len(sources) != len(watts):
            raise ValueError('P3 热源与几何映射数量不符')
        for port, value in zip(ports, watts):
            port['power_W'] = value
        loads = [(k,r,v) for (k,r,_),v in zip(sources,watts)]
        return problem,case,outline,dict(template,sources=loads),ports,list(notes)


@contextmanager
def board(d, build):
    """Take before use, return only on success. No other job can see a partial entry."""
    from . import mixed_primary
    state = current()
    if state is not None:
        state['route'] = 'p3'
        mixed_primary._worker.last = None
        import submodel_cache
        submodel_cache.clear()
    started = perf_counter()
    watts = _power(d)
    enabled = bool(state and state['enabled'] and not d['nonlinear'].get('enabled')
                   and (d.get('submodel') or {}).get('reuse_cache') is not False)
    key = _key(d) if enabled else None
    old = getattr(_local, 'board', None)
    _local.board = None
    reason = '首次计算或已切换工程' if enabled else '未启用跨次复用'
    if old is not None:
        accept = False
        if key and old.key != key:
            reason = next(msg for a,b,msg in zip(old.key,key,(
                '板图、钻孔或网格设置已变', '热源位置、活动区或时序类型已变',
                '材料、层叠、边界、封装或求解设置已变')) if a != b)
        elif key and not _fits(old.size):
            reason = '内存预算不足，已释放上次模型'
        elif key:
            accept = True
            reason = '同一工程，网格与固定热路一致'
        if not accept:
            old.session.close()
            old = None
    rss = memory.process_rss_bytes()
    item = old or Board(key,build())
    saved = False
    try:
        session = item.session
        session.begin_request()
        prepared = item.request(watts)
        diag = dict(mesh_reused=old is not None, assembly_reused=False, retained=False,
                    factor_reused=False, reason=reason, geometry_s=perf_counter()-started,
                    worker_pid=os.getpid(), rss_before_bytes=int(rss))
        yield session,prepared,diag,enabled
        if enabled:
            item.size = session.retained_bytes()
            if _fits(item.size):
                session.model.power.fill(0.)
                _local.board = item
                saved = True
            else:
                diag['reason'] += '。本次超出保留预算，已释放'
        diag.update(retained=saved, retained_bytes=item.size if saved else 0,
                    rss_end_bytes=int(memory.process_rss_bytes()))
    finally:
        if not saved:
            item.session.close()
