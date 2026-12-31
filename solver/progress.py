"""Pure-stdlib, zero-overhead-when-disabled progress reporting for PCB Thermal.

Design guarantees:
- Imports Python standard library modules only (no psutil, ctypes, NumPy, SciPy, or GPU libs).
- Default state has no emitter; every hook is a fast no-op when inactive.
- Thread-local stack of scopes lets outer task owners (e.g. ampacity, electrothermal)
  lock the phase plan so inner calls (e.g. solve_prepared) never overwrite or reset it.
- Stack-based sub_state_scope restores the previous sub-state cleanly on normal or
  exceptional exit, including nested calls.
- Phase transitions and sub-state switches bypass throttling and emit immediately;
  regular substep updates are throttled (~250 ms).
- Payloads contain only scalars and short strings (< 1 KB). Callback errors are
  swallowed so progress reporting can never affect solving, results, or convergence.
"""

from contextlib import contextmanager
import math
import threading
import time

PLANS = {
    'et_steady': (
        ('board', '建板栅格'),
        ('circuit', '电网络与端口'),
        ('thermal_mesh', '热网格准备'),
        ('steady_picard', '稳态 Picard'),
        ('report', '整理报告'),
    ),
    'et_transient': (
        ('board', '建板栅格'),
        ('circuit', '电网络与端口'),
        ('thermal_mesh', '热网格准备'),
        ('pre_steady', '前置稳态'),
        ('transient', '瞬态时间推进'),
        ('report', '整理报告'),
    ),
    'thermal_steady': (
        ('mesh', '建板与热网格'),
        ('steady', '稳态求解'),
        ('pack', '整理结果'),
    ),
    'thermal_transient': (
        ('mesh', '建板与热网格'),
        ('steady_ref', '稳态参考'),
        ('transient', '瞬态时间推进'),
        ('pack', '整理结果与云图'),
    ),
    'dc': (
        ('board', '建板栅格'),
        ('circuit', '电网络求解'),
        ('report', '整理结果'),
    ),
    'ampacity': (
        ('solve', '载流能力反推 · 求解中'),
    ),
    'submodel': (
        ('solve', '局部子模型 · 求解中'),
    ),
    'preview': (
        ('preview', '预览板框与铜层'),
    ),
    'archive': (
        ('archive', '解析 Gerber 压缩包'),
    ),
    'parts': (
        ('parts', '解析元件与焊盘'),
    ),
    'pick': (
        ('pick', '选网连通分析'),
    ),
}

_TASK_LABELS = {
    'et_steady': '电热稳态耦合',
    'et_transient': '电热瞬态耦合',
    'thermal_steady': '纯热稳态',
    'thermal_transient': '纯热瞬态',
    'dc': '冷态直流分析',
    'ampacity': '载流能力反推',
    'submodel': '局部热子模型',
    'preview': '板框与铜层预览',
    'archive': 'Gerber 解析',
    'parts': '元件焊盘识别',
    'pick': '连通网络选取',
}

_ALLOWED_FIELDS = frozenset({
    'sim_time_s',
    'sim_time_total_s',
    'accepted_steps',
    'planned_steps',
    'picard_iteration',
    'native_threads',
    'gpu_pci_bus_id',
    'gpu_device_name',
    'gpu_solver',
    'requested_backend',
    'actual_backend',
    'fallback_reason',
    'thermal_mesh',
    'frames_done',
    'frames_total',
    'message',
    'adaptive_solver',
    'adaptive_fallback',
    'amgcl_reason',
    'cg_iterations',
    'cg_residual_W',
    'direct_est_mb',
    'direct_budget_mb',
})

_INT_FIELDS = frozenset({'accepted_steps', 'planned_steps', 'picard_iteration', 'frames_done', 'frames_total',
                         'cg_iterations', 'native_threads'})
_FLOAT_FIELDS = frozenset({'sim_time_s', 'sim_time_total_s', 'cg_residual_W',
                           'direct_est_mb', 'direct_budget_mb'})
# A probe owns its linear solver. Device changes and accepted-step progress,
# on the other hand, belong to the task and must survive the probe.
_LINEAR_FIELDS = ('adaptive_solver', 'adaptive_fallback', 'native_threads',
                  'amgcl_reason', 'cg_iterations', 'cg_residual_W')
_MAX_STR_LEN = 180

_TLS = threading.local()


@contextmanager
def mesh_scope(callback):
    """Optional desktop rendezvous, kept separate from throttled progress."""
    previous = getattr(_TLS, 'mesh_callback', None)
    _TLS.mesh_callback = callback
    try:
        yield
    finally:
        _TLS.mesh_callback = previous


def mesh_active():
    return getattr(_TLS, 'mesh_callback', None) is not None


def publish_mesh(payload, pause=False):
    # Unlike ordinary progress, a failed rendezvous must never silently
    # continue a solve that the user explicitly asked to pause.
    callback = getattr(_TLS, 'mesh_callback', None)
    if callback is None:
        if pause:
            raise ValueError('当前运行方式无法在网格生成后暂停，请使用桌面端')
        return
    callback(payload, pause)


def _scopes():
    stack = getattr(_TLS, 'scopes', None)
    if stack is None:
        stack = []
        _TLS.scopes = stack
    return stack


def _current():
    stack = getattr(_TLS, 'scopes', None)
    return stack[-1] if stack else None


def _sanitize_value(key, value):
    if value is None:
        return None
    if key in _INT_FIELDS:
        try:
            if isinstance(value, bool):
                return None
            return int(value)
        except Exception:
            return None
    if key in _FLOAT_FIELDS:
        try:
            if isinstance(value, bool):
                return None
            fv = float(value)
            return fv if math.isfinite(fv) else None
        except Exception:
            return None
    try:
        text = str(value)
    except Exception:
        return None
    if len(text) > _MAX_STR_LEN:
        text = text[: _MAX_STR_LEN - 3] + '...'
    return text


class _Scope:
    __slots__ = (
        'emit',
        'job_id',
        'min_interval_s',
        'seq',
        'last_emit_mono',
        'task_type',
        'task_label',
        'phases',
        'phase_map',
        'phase_idx',
        'phase_id',
        'phase_label',
        'sub_state_stack',
        'state',
    )

    def __init__(self, emit, job_id='', min_interval_s=0.25):
        self.emit = emit
        self.job_id = str(job_id or '')
        self.min_interval_s = max(0.0, float(min_interval_s))
        self.seq = 0
        self.last_emit_mono = 0.0
        self.task_type = None
        self.task_label = None
        self.phases = ()
        self.phase_map = {}
        self.phase_idx = 0
        self.phase_id = ''
        self.phase_label = ''
        self.sub_state_stack = []
        self.state = {}

    def apply_fields(self, fields):
        for key, value in fields.items():
            if key not in _ALLOWED_FIELDS:
                continue
            clean = _sanitize_value(key, value)
            if clean is None:
                self.state.pop(key, None)
            else:
                self.state[key] = clean

    def build_payload(self):
        st = self.state
        # The desktop caches the plan at task entry. Avoid repeating it in
        # detailed events so a translated diagnostic fits the 1 KiB envelope.
        hardware = {k: st[k] for k in ('native_threads', 'gpu_pci_bus_id', 'gpu_device_name', 'gpu_solver')
                    if k in st}
        send_plan = self.phase_idx <= 1 or not (
            st.get('adaptive_solver') or st.get('message') or self.sub_state_stack or hardware)
        return {
            **hardware,
            'job_id': self.job_id,
            'seq': self.seq,
            'task_type': self.task_type,
            'task_label': self.task_label,
            'phase_index': self.phase_idx if self.phase_idx > 0 else None,
            'phase_total': len(self.phases) if self.phases else None,
            'phase_id': self.phase_id or None,
            'phase_label': self.phase_label or None,
            'phases': ([{'id': pid, 'label': plabel} for pid, plabel in self.phases]
                       if self.phases and send_plan else None),
            'sub_state': self.sub_state_stack[-1] if self.sub_state_stack else None,
            'sim_time_s': st.get('sim_time_s'),
            'sim_time_total_s': st.get('sim_time_total_s'),
            'accepted_steps': st.get('accepted_steps'),
            'planned_steps': st.get('planned_steps'),
            'picard_iteration': st.get('picard_iteration'),
            'requested_backend': st.get('requested_backend'),
            'actual_backend': st.get('actual_backend'),
            'fallback_reason': st.get('fallback_reason'),
            'thermal_mesh': st.get('thermal_mesh'),
            'frames_done': st.get('frames_done'),
            'frames_total': st.get('frames_total'),
            'message': st.get('message'),
            'adaptive_solver': st.get('adaptive_solver'),
            'adaptive_fallback': st.get('adaptive_fallback'),
            # A CPU probe may use a different factor from the main pulse.
            'amgcl_reason': (st.get('amgcl_reason') if not self.sub_state_stack
                             and st.get('actual_backend') != 'gpu'
                             and st.get('adaptive_solver') in ('cg', 'cg+amg', 'cg+jacobi') else None),
            'cg_iterations': st.get('cg_iterations'),
            'cg_residual_W': st.get('cg_residual_W'),
            'direct_est_mb': st.get('direct_est_mb'),
            'direct_budget_mb': st.get('direct_budget_mb'),
        }

    def send(self, force=False, *, reset_threads=False):
        if self.emit is None:
            return
        now = time.monotonic()
        if not force and self.last_emit_mono > 0.0 and (now - self.last_emit_mono) < self.min_interval_s:
            return
        self.seq += 1
        self.last_emit_mono = now
        try:
            payload = self.build_payload()
            if reset_threads:
                # The desktop merges hardware fields, so omission would keep
                # the previous solver's team when this one has no sample.
                payload.setdefault('native_threads', None)
            self.emit(payload)
        except Exception:
            pass


def is_active():
    """Return True if a progress emitter is active on the current thread."""
    scope = _current()
    return scope is not None and scope.emit is not None


@contextmanager
def progress_scope(emit, job_id='', min_interval_s=0.25):
    """Bind a progress emitter to the current thread using a scope stack."""
    stack = _scopes()
    scope = _Scope(emit, job_id=job_id, min_interval_s=min_interval_s)
    stack.append(scope)
    try:
        yield scope
    finally:
        if stack and stack[-1] is scope:
            stack.pop()
        elif scope in stack:
            stack.remove(scope)


@contextmanager
def task_scope(task_type, task_label=None, *, lock=True):
    """Declare the active task's phase plan.

    If an outer owner already set a plan on this progress scope, this is a
    strict no-op so inner helper calls never clobber or reset the outer plan.
    """
    scope = _current()
    if scope is None or scope.emit is None or scope.task_type is not None:
        yield
        return

    plan = PLANS.get(task_type)
    if not plan:
        label = _sanitize_value('message', task_label) or str(task_type)
        plan = (('solve', label),)

    prev = (
        scope.task_type,
        scope.task_label,
        scope.phases,
        scope.phase_map,
        scope.phase_idx,
        scope.phase_id,
        scope.phase_label,
        scope.state.copy(),
        list(scope.sub_state_stack),
    )
    scope.task_type = task_type
    scope.task_label = _sanitize_value('message', task_label) or _TASK_LABELS.get(task_type, str(task_type))
    scope.phases = tuple(plan)
    scope.phase_map = {pid: (idx + 1, label) for idx, (pid, label) in enumerate(scope.phases)}
    scope.phase_idx = 1
    scope.phase_id, scope.phase_label = scope.phases[0]
    scope.sub_state_stack = []
    scope.state = {}
    scope.send(force=True)
    try:
        yield
    finally:
        (
            scope.task_type,
            scope.task_label,
            scope.phases,
            scope.phase_map,
            scope.phase_idx,
            scope.phase_id,
            scope.phase_label,
            scope.state,
            scope.sub_state_stack,
        ) = prev


def enter_phase(*candidate_ids, message=None, reset_metrics=False):
    """Advance to the first candidate phase ID present in the active task plan.

    If none of the candidate IDs exist in the active plan (for instance when
    solve_prepared runs inside an outer 'ampacity' or 'submodel' generic plan),
    the active phase is left untouched.
    """
    scope = _current()
    if scope is None or scope.emit is None or not scope.phase_map:
        return False
    matched_id = None
    for cid in candidate_ids:
        if cid in scope.phase_map:
            matched_id = cid
            break
    if matched_id is None:
        return False
    idx, label = scope.phase_map[matched_id]
    changed = (matched_id != scope.phase_id)
    scope.phase_idx = idx
    scope.phase_id = matched_id
    scope.phase_label = label
    if reset_metrics and changed:
        for key in ('sim_time_s', 'sim_time_total_s', 'accepted_steps', 'planned_steps',
                    'picard_iteration', 'frames_done', 'frames_total'):
            scope.state.pop(key, None)
    if message is not None:
        clean_msg = _sanitize_value('message', message)
        if clean_msg is None:
            scope.state.pop('message', None)
        else:
            scope.state['message'] = clean_msg
    elif changed:
        scope.state.pop('message', None)
    scope.send(force=True)
    return True


@contextmanager
def sub_state_scope(text, *, solver_probe=False):
    """Restore the enclosing label and, for independent solves, linear diagnostics."""
    scope = _current()
    if scope is None or scope.emit is None:
        yield
        return
    clean = _sanitize_value('message', text)
    if not clean:
        yield
        return
    if solver_probe:
        saved = {key: scope.state.pop(key, None) for key in _LINEAR_FIELDS}
    scope.sub_state_stack.append(clean)
    scope.send(force=True, reset_threads=solver_probe)
    try:
        yield
    finally:
        if scope.sub_state_stack:
            scope.sub_state_stack.pop()
        if solver_probe:
            scope.apply_fields(saved)
        scope.send(force=True, reset_threads=solver_probe)


def update(**fields):
    """Update scalar progress fields and emit if past the throttle interval."""
    scope = _current()
    if scope is None or scope.emit is None:
        return
    scope.apply_fields(fields)
    scope.send(force=False)


def emit_now(**fields):
    """Update scalar progress fields and emit immediately (bypassing throttle)."""
    scope = _current()
    if scope is None or scope.emit is None:
        return
    scope.apply_fields(fields)
    # Omitted hardware fields are merged by the desktop. An explicit None
    # must invalidate the previous kernel's team on fallback or zero iterations.
    scope.send(force=True, reset_threads='native_threads' in fields)
