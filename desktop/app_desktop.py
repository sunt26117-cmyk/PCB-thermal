#!/usr/bin/env python3
"""BLDC PCB Thermal CAE v1.0.0 — Native 64-bit Desktop Launcher & Local Solver Server.

Runs the full FVM + Adaptive Thermal Submodeling solver natively on 64-bit Python
(NumPy / SciPy / optional Intel MKL Pardiso) and serves the existing 2D/3D web UI
inside a native desktop window (pywebview) or local browser on 127.0.0.1.
"""

from __future__ import annotations

import argparse
import collections
import gzip
import multiprocessing
import json
import mimetypes
import os
import secrets
import struct
import sys
import threading
import time
import traceback
import urllib.parse
import webbrowser
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

if __package__:
    from . import amgx_runtime, project_library
    from .runtime_status import RuntimeTelemetrySampler, working_set_bytes
else:
    import amgx_runtime
    import project_library
    from runtime_status import RuntimeTelemetrySampler, working_set_bytes

# Enable 64-bit native solver headroom before importing solver modules
os.environ.setdefault("PCB_THERMAL_NATIVE_64BIT", "1")

# MKL loads CPU-specific kernels at runtime, also in spawned solver workers.
if sys.platform == "win32" and os.environ.get("PCB_THERMAL_DISABLE_PARDISO") != "1":
    _mkl_dir = Path(sys._MEIPASS) if getattr(sys, "frozen", False) else Path(sys.prefix) / "Library" / "bin"
    _runtime = next(_mkl_dir.glob("mkl_rt*.dll"), None)
    if _runtime:
        _mkl_dll_handle = os.add_dll_directory(str(_mkl_dir))
        os.environ["PYPARDISO_MKL_RT"] = str(_runtime)

MAX_BODY_BYTES = 128 * 1024 * 1024  # 128 MB cap for large Gerber ZIP uploads
STEP_ACTIONS = frozenset({"ecu-step", "pcba-step"})
ALLOWED_SOLVE_PATHS = frozenset({"archive", "parts", "preview", "run", "submodel", "recommend", *STEP_ACTIONS})


def resolve_app_paths() -> dict[str, Path]:
    """Locate solver/, public/, and local Three.js assets in both source and PyInstaller frozen modes."""
    if getattr(sys, "frozen", False) and hasattr(sys, "_MEIPASS"):
        base = Path(sys._MEIPASS).resolve()
    else:
        here = Path(__file__).resolve().parent
        if (here / "solver").is_dir() and (here / "public").is_dir():
            base = here
        elif (here.parent / "solver").is_dir() and (here.parent / "public").is_dir():
            base = here.parent
        else:
            base = here

    three_build = base / "vendor" / "three" / "build"
    three_addons = base / "vendor" / "three" / "addons"
    if not three_build.is_dir():
        three_build = base / "node_modules" / "three" / "build"
    if not three_addons.is_dir():
        three_addons = base / "node_modules" / "three" / "examples" / "jsm"

    return {
        "base": base,
        "solver": (base / "solver").resolve(),
        "public": (base / "public").resolve(),
        "three_build": three_build.resolve(),
        "three_addons": three_addons.resolve(),
    }


PATHS = resolve_app_paths()


def desktop_edition(base: Path, frozen: bool) -> str:
    """Identify the installed package even on a PC with no GPU or driver."""
    if not frozen:
        return '源码版'
    # Do not use device availability or an external CUDA add-on as evidence
    # of which EXE was opened. Both editions use the same historical name.
    return '完整版' if (base / 'nvidia/cu12/bin/cudss64_0.dll').is_file() else '轻量版'


EDITION = desktop_edition(PATHS['base'], bool(getattr(sys, 'frozen', False)))
BUILD_LABEL = f'v1.0 L6 · {EDITION}'

if str(PATHS["solver"]) not in sys.path:
    sys.path.insert(0, str(PATHS["solver"]))

# Set caps before importing any numerical backend in the launcher or spawned
# solver. Installation settings can reduce the budget, never exceed affinity.
from pcbthermal.cpu_policy import cpu_profile, large_board_threads

_CPU = cpu_profile()
for _var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[_var] = str(_CPU["threads"])

# Ensure modern JS module MIME types are registered on Windows registry-impaired machines
mimetypes.init()
mimetypes.add_type("application/javascript; charset=utf-8", ".js")
mimetypes.add_type("application/javascript; charset=utf-8", ".mjs")
mimetypes.add_type("text/css; charset=utf-8", ".css")
mimetypes.add_type("text/html; charset=utf-8", ".html")
mimetypes.add_type("application/json; charset=utf-8", ".json")
mimetypes.add_type("image/svg+xml", ".svg")


_FALLBACK_REASON_ZH = (
    ('adaptive_or_variable_matrix', '自适应四叉树或动态热矩阵使用 CPU 求解'),
    ('native_windows_x64_required', '仅支持 Windows 原生 64 位环境'),
    ('disabled_by_environment', '环境变量已禁用 GPU'),
    ('bordered_matrix', '含边界扩展矩阵，使用 CPU 求解'),
    ('outside_validated_size_range', '矩阵规模不在 GPU 适用范围，使用 CPU 求解'),
    ('cuDSS runtime not installed', '未安装 cuDSS 运行库，使用 CPU 求解'),
    ('cpu_thread_limit', '可用线程不足 4 个，使用常规 CPU 求解'),
    ('CUDA_VISIBLE_DEVICES', '找不到可见的 CUDA 设备，使用 CPU 求解'),
    ('PCB_THERMAL_GPU_DEVICE', '指定的 CUDA 设备不可用，使用 CPU 求解'),
    ('VRAM guard', '显存安全余量不足，已自动回退 CPU'),
    ('VRAM budget', '探测显存预算不足，已自动回退 CPU'),
    ('insufficient VRAM', '可用显存不足，已自动回退 CPU'),
    ('NoRoom', '可用显存不足，已自动回退 CPU'),
    ('residual rejected', 'GPU 数值校验未通过，已自动回退 CPU'),
    ('numerical failure', 'GPU 数值分解失败，已自动回退 CPU'),
)


def translate_fallback_reason(reason: str | None) -> str | None:
    if not reason:
        return None
    text = str(reason).strip()
    if not text:
        return None
    for key, label in _FALLBACK_REASON_ZH:
        if key in text:
            return label
    short = text if len(text) <= 80 else text[:77] + '...'
    return f'GPU 不可用或求解失败，已自动回退 CPU（{short}）'


def _new_active_progress(job_id: str, action: str, cpu_backend_label: str) -> dict:
    now = time.monotonic()
    return dict(
        job_id=job_id,
        action=action,
        started_mono=now,
        last_event_mono=now,
        seq=0,
        task_type=None,
        task_label=None,
        phases=[],
        phase_index=None,
        phase_total=None,
        phase_id=None,
        phase_label=None,
        sub_state=None,
        sim_time_s=None,
        sim_time_total_s=None,
        accepted_steps=None,
        planned_steps=None,
        picard_iteration=None,
        native_threads=None,
        gpu_pci_bus_id=None,
        gpu_device_name=None,
        gpu_solver=None,
        requested_backend=None,
        actual_backend=None,
        fallback_reason=None,
        fallback_label=None,
        thermal_mesh=None,
        frames_done=None,
        frames_total=None,
        message=None,
        adaptive_solver=None,
        adaptive_fallback=None,
        amgcl_reason=None,
        mesh_id=None,
        mesh_paused=False,
        _mesh_payload=None,
        cg_iterations=None,
        cg_residual_W=None,
        direct_est_mb=None,
        direct_budget_mb=None,
        cpu_backend_label=cpu_backend_label,
    )


def _apply_progress_payload(active: dict, payload: dict, now: float) -> None:
    if not isinstance(payload, dict):
        return
    seq = payload.get('seq')
    if isinstance(seq, int):
        if seq <= active['seq']:
            return
        active['seq'] = seq
    active['last_event_mono'] = now

    raw_phases = payload.get('phases')
    if isinstance(raw_phases, list) and raw_phases:
        cur_ids = [p['id'] for p in active['phases']]
        new_ids = [str(item.get('id', '')) for item in raw_phases if isinstance(item, dict)]
        if new_ids and new_ids != cur_ids:
            active['phases'] = [
                dict(
                    id=str(item.get('id', '')),
                    label=str(item.get('label', '')),
                    status='pending',
                    started_mono=None,
                    ended_mono=None,
                    elapsed_s=None,
                )
                for item in raw_phases
                if isinstance(item, dict)
            ]

    new_phase_id = payload.get('phase_id')
    if new_phase_id and active['phases']:
        prev_phase_id = active.get('phase_id')
        new_idx = None
        for idx, ph in enumerate(active['phases']):
            if ph['id'] == new_phase_id:
                new_idx = idx
                break
        if new_idx is not None:
            for idx, ph in enumerate(active['phases']):
                if idx < new_idx:
                    if ph['status'] == 'active':
                        ph['ended_mono'] = now
                        if ph['started_mono'] is not None:
                            ph['elapsed_s'] = round(max(0.0, now - ph['started_mono']), 3)
                    ph['status'] = 'done'
                elif idx == new_idx:
                    if prev_phase_id != new_phase_id or ph['status'] != 'active':
                        ph['started_mono'] = ph['started_mono'] if ph['started_mono'] is not None else now
                        ph['ended_mono'] = None
                    ph['status'] = 'active'
                elif ph['status'] == 'active':
                    ph['ended_mono'] = now
                    if ph['started_mono'] is not None:
                        ph['elapsed_s'] = round(max(0.0, now - ph['started_mono']), 3)
                    ph['status'] = 'done'

    for key in (
        'task_type', 'task_label', 'phase_index', 'phase_total', 'phase_id', 'phase_label',
        'sub_state', 'sim_time_s', 'sim_time_total_s', 'accepted_steps', 'planned_steps',
        'picard_iteration', 'requested_backend', 'actual_backend', 'fallback_reason',
        'thermal_mesh', 'frames_done', 'frames_total', 'message',
        'native_threads', 'gpu_pci_bus_id', 'gpu_device_name', 'gpu_solver',
        'adaptive_solver', 'adaptive_fallback', 'amgcl_reason', 'cg_iterations', 'cg_residual_W',
        'direct_est_mb', 'direct_budget_mb',
    ):
        if key in payload:
            active[key] = payload[key]
    active['fallback_label'] = translate_fallback_reason(active.get('fallback_reason'))


def _serialize_phases(phases: list[dict], now: float, finalized: bool = False) -> list[dict]:
    out = []
    for ph in phases:
        elapsed = ph.get('elapsed_s')
        if ph.get('status') == 'active' and ph.get('started_mono') is not None:
            elapsed = round(max(0.0, now - ph['started_mono']), 3)
        status = ph.get('status', 'pending')
        if finalized and status == 'active':
            status = 'stopped'
        out.append(dict(id=ph.get('id'), label=ph.get('label'), status=status, elapsed_s=elapsed))
    return out


def _serialize_active_progress(active: dict | None, now: float) -> dict | None:
    if active is None:
        return None
    return dict(
        job_id=active['job_id'],
        action=active['action'],
        seq=active['seq'],
        elapsed_s=round(max(0.0, now - active['started_mono']), 2),
        stale_s=round(max(0.0, now - active['last_event_mono']), 2),
        mesh_id=active['mesh_id'],
        mesh_ready=active['_mesh_payload'] is not None,
        mesh_paused=active['mesh_paused'],
        timing_note='approximate_parent_receipt',
        task_type=active['task_type'],
        task_label=active['task_label'],
        phase_index=active['phase_index'],
        phase_total=active['phase_total'],
        phase_id=active['phase_id'],
        phase_label=active['phase_label'],
        phases=_serialize_serialize_or_empty(active['phases'], now, finalized=False),
        sub_state=active['sub_state'],
        sim_time_s=active['sim_time_s'],
        sim_time_total_s=active['sim_time_total_s'],
        accepted_steps=active['accepted_steps'],
        planned_steps=active['planned_steps'],
        picard_iteration=active['picard_iteration'],
        native_threads=active['native_threads'],
        gpu_pci_bus_id=active['gpu_pci_bus_id'],
        gpu_device_name=active['gpu_device_name'],
        gpu_solver=active['gpu_solver'],
        requested_backend=active['requested_backend'],
        actual_backend=active['actual_backend'],
        fallback_reason=active['fallback_reason'],
        fallback_label=active['fallback_label'],
        thermal_mesh=active['thermal_mesh'],
        frames_done=active['frames_done'],
        frames_total=active['frames_total'],
        message=active['message'],
        adaptive_solver=active['adaptive_solver'],
        adaptive_fallback=active['adaptive_fallback'],
        amgcl_reason=active['amgcl_reason'],
        cg_iterations=active['cg_iterations'],
        cg_residual_W=active['cg_residual_W'],
        direct_est_mb=active['direct_est_mb'],
        direct_budget_mb=active['direct_budget_mb'],
        cpu_backend_label=active['cpu_backend_label'],
    )


def _serialize_serialize_or_empty(phases, now, finalized=False):
    return _serialize_phases(phases, now, finalized=finalized) if phases else []


def _finalize_progress(active: dict | None, status: str, error: str | None, peak_bytes: int | None) -> dict | None:
    if active is None:
        return None
    if peak_bytes is None:
        peak_bytes = active.get('peak_solver_bytes')
    now = time.monotonic()
    phases = []
    for ph in active.get('phases') or []:
        st = ph.get('status', 'pending')
        elapsed = ph.get('elapsed_s')
        if st == 'active':
            if ph.get('started_mono') is not None:
                elapsed = round(max(0.0, now - ph['started_mono']), 3)
            st = 'done' if status == 'done' else 'stopped'
        phases.append(dict(id=ph.get('id'), label=ph.get('label'), status=st, elapsed_s=elapsed))
    return dict(
        job_id=active['job_id'],
        action=active['action'],
        status=status,
        error=(str(error)[:400] if error else None),
        elapsed_s=round(max(0.0, now - active['started_mono']), 2),
        timing_note='approximate_parent_receipt',
        task_type=active['task_type'],
        task_label=active['task_label'],
        phase_index=active['phase_index'],
        phase_total=active['phase_total'],
        last_phase_id=active['phase_id'],
        last_phase_label=active['phase_label'],
        phases=phases,
        sub_state=active['sub_state'],
        sim_time_s=active['sim_time_s'],
        sim_time_total_s=active['sim_time_total_s'],
        accepted_steps=active['accepted_steps'],
        picard_iteration=active['picard_iteration'],
        native_threads=active['native_threads'],
        gpu_pci_bus_id=active['gpu_pci_bus_id'],
        gpu_device_name=active['gpu_device_name'],
        gpu_solver=active['gpu_solver'],
        requested_backend=active['requested_backend'],
        actual_backend=active['actual_backend'],
        fallback_reason=active['fallback_reason'],
        fallback_label=active['fallback_label'],
        thermal_mesh=active['thermal_mesh'],
        adaptive_solver=active['adaptive_solver'],
        adaptive_fallback=active['adaptive_fallback'],
        amgcl_reason=active['amgcl_reason'],
        cg_iterations=active['cg_iterations'],
        cg_residual_W=active['cg_residual_W'],
        direct_est_mb=active['direct_est_mb'],
        direct_budget_mb=active['direct_budget_mb'],
        cpu_backend_label=active['cpu_backend_label'],
        peak_solver_bytes=peak_bytes,
        finished_at=time.time(),
    )


def _amgcl_status(*, features=None):
    """Keep older CPU libraries available inside their original size envelope."""
    try:
        from adaptive.native_amg import _load_library
        lib = _load_library()
        if lib is None:
            return 'missing'
        # Probe optional exports on the same handle. An earlier large-board
        # DLL can still run the bare-board and fixed Schur paths.
        if features is not None:
            features['block_border_cpu'] = hasattr(lib, 'solve_border_current')
        return ('ready' if all(hasattr(lib, name) for name in
                ('solve_current', 'solve_diagonal_short', 'last_kernel_threads')) else 'legacy')
    except OSError as exc:
        # PyInstaller wraps ctypes.CDLL errors with the loader's OSError as
        # __cause__. Only ERROR_MOD_NOT_FOUND points to a missing dependency.
        code = getattr(exc, 'winerror', None) or getattr(exc.__cause__, 'winerror', None)
        if code == 126:
            system = Path(os.environ.get('SystemRoot', r'C:\Windows')) / 'System32'
            if not (system / 'vcomp140.dll').is_file():
                return 'openmp_missing'
        return 'missing' if code in (None, 2, 3) else 'load_failed'
    except (ImportError, AttributeError, ValueError):
        return 'load_failed'


def _cudss_available():
    # File-level eligibility only. Never open a CUDA context in the launcher.
    if (sys.platform != 'win32' or struct.calcsize('P') != 8
            or os.environ.get('PCB_THERMAL_NATIVE_64BIT') != '1'
            or os.environ.get('PCB_THERMAL_DISABLE_GPU') == '1'
            or os.environ.get('CUDA_VISIBLE_DEVICES', 'auto').strip() in ('', '-1')):
        return False
    import sysconfig
    driver = Path(os.environ.get('SystemRoot', r'C:\Windows')) / 'System32'
    try:
        from electrical.cudss_backend import libraries
        return (sysconfig.get_platform() == 'win-amd64'
                and all((driver/name).is_file() for name in ('nvcuda.dll', 'nvml.dll'))
                and bool(libraries()))
    except (ImportError, OSError, RuntimeError, ValueError):
        return False


def solver_capabilities(amgx=None):
    from importlib.util import find_spec
    frozen = bool(getattr(sys, 'frozen', False))
    base = PATHS['base']
    current = cpu_profile()
    features = {}
    amg = _amgcl_status(features=features)
    large = bool(amg == 'ready' and large_board_threads(current))
    return dict(cpus=current['available'], cpu=current,
                amgcl=amg in ('ready', 'legacy'), amgcl_status=amg,
                large_board_cpu=large,
                block_border_cpu=large and features.get('block_border_cpu', False),
                cad=(base/'cad'/'OCP'/'__init__.py').is_file() if frozen else find_spec('OCP') is not None,
                cudss=_cudss_available(),
                **(amgx or amgx_runtime.RuntimeCheck()).capabilities())


class _SolverRuntime:
    """Lazy-initialized, thread-safe wrapper around the native Python FVM solver."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._loaded = False
        self._engine = None
        self._submodel = None
        self._archive = None
        self._parts = None
        self._progress = None
        self._backend = "SciPy SuperLU (64-bit)"
        self.amgx_ready = False
        self.retire = False

    def _gpu_policy(self, payload):
        cfg = payload.get('electrical') or {}
        if cfg.get('quadtree_amgx') is True and not self.amgx_ready:
            # Authority comes from the parent, never a saved project or a
            # client-supplied library path. Don't substitute cuDSS for AMGX.
            cfg['transient_backend'] = 'cpu'
            for key in ('quadtree_gpu', 'quadtree_gpu_extended', 'large_board_amgx', 'quadtree_amgx',
                        'cudss_refine_reuse', 'cache_gpu_symmetry', 'amgx_reuse'):
                cfg.pop(key, None)
            if self._progress and hasattr(self._progress, 'emit_now'):
                self._progress.emit_now(actual_backend='cpu', fallback_reason='amgx_not_ready')
        # Windows reuses already loaded CUDA dependencies by basename. With
        # two distributions configured, keep each GPU job in its own worker.
        # CPU and single-distribution installations retain the warm worker.
        self.retire = bool(os.environ.get('PCB_THERMAL_AMGX_ROOT')
                           and cfg.get('transient_backend') in ('auto', 'gpu'))

    def ensure_loaded(self) -> None:
        if self._loaded:
            return
        with self._lock:
            if self._loaded:
                return
            import engine
            import progress
            import submodel
            from intake import archive, parts
            from pcbthermal import fvm

            self._engine = engine
            self._progress = progress
            self._submodel = submodel
            self._archive = archive
            self._parts = parts
            self._backend = fvm.solver_backend_name()
            self._loaded = True

    @staticmethod
    def _cpu_scope():
        # A reused solver worker may have been restricted after DLL startup.
        # Do not undo the solver's inner single-thread scopes for CG/AMG.
        from pcbthermal import fvm
        now = cpu_profile()['threads']
        return fvm.mkl_threads(now if now < _CPU['threads'] else None)

    @property
    def backend_name(self) -> str:
        try:
            self.ensure_loaded()
            return self._backend
        except Exception as exc:
            return f"加载异常: {exc}"

    def dispatch(self, action: str, raw_body: bytes, progress_emit=None, job_id: str = "",
                 mesh_emit=None) -> tuple[bytes, bytes | None]:
        """Run a solver action and return (json_utf8_bytes, optional_float32_bytes)."""
        self.ensure_loaded()
        from adaptive import job_cache
        with self._lock, job_cache.guard():
            self._engine.LAST_FIELD_BYTES = None
            if action in STEP_ACTIONS or action == 'archive':
                job_cache.clear()
            with self._cpu_scope(), self._progress.progress_scope(progress_emit, job_id=job_id):
                if action in STEP_ACTIONS:
                    # The parent retires this worker after importing, including
                    # on cancellation. Never accept a library path from the UI.
                    if getattr(sys, 'frozen', False):
                        cad = PATHS['base'] / 'cad'
                        if cad.is_dir():
                            sys.path.insert(0, str(cad))
                    if action == "pcba-step":
                        from pcba_step import read_step
                    else:
                        from ecu_step import read_step
                    with self._progress.task_scope(action, "读取 STEP 装配和实体"):
                        value = read_step(raw_body)
                elif action == "archive":
                    with self._progress.task_scope("archive", "解析 Gerber 压缩包"):
                        value = self._archive(raw_body)
                else:
                    payload = json.loads(raw_body.decode("utf-8"))
                    if action in ('run', 'submodel', 'preview'):
                        scope = payload.pop('_thermal_cache_scope', None)
                        if action == 'preview' and scope is not None:
                            job_cache.select_project(scope)
                    if action in ('run', 'submodel'):
                        self._gpu_policy(payload)
                    if action == "parts":
                        with self._progress.task_scope("parts", "解析元件与焊盘"):
                            value = self._parts(payload)
                    elif action == "recommend":
                        from electrical.coupling import probe_solver
                        with self._progress.task_scope("recommend", "初算电流与热网格"):
                            value = probe_solver(payload)
                    elif action == "preview":
                        value = self._engine.run(payload, True)
                    elif action in ("run", "submodel"):
                        route = ('p3' if action == 'run' and 'independent_thermal' in payload
                                 else 'mixed' if payload.get('hybrid_primary') is True else 'other')
                        with job_cache.job(scope, route), self._progress.mesh_scope(mesh_emit):
                            if action == "submodel":
                                value = self._submodel.run_submodel_ui(payload)
                            else:
                                value = self._engine.run(payload, False)
                    else:
                        raise ValueError(f"Unsupported solver action: {action}")

            field_bytes = self._engine.LAST_FIELD_BYTES
            self._engine.LAST_FIELD_BYTES = None
            json_bytes = json.dumps(value, ensure_ascii=False, allow_nan=False).encode("utf-8")
            return json_bytes, field_bytes


def _solver_child(pipe, resume_reader):
    # Private per-user data, outside the installation and saved project files.
    # An explicitly empty environment override disables disk persistence.
    os.environ.setdefault('PCB_THERMAL_ROM_CACHE_DIR',
                          str(project_library.library_path().parent / 'thermal-rom-cache'))
    runtime = _SolverRuntime()
    try:
        while True:
            msg = pipe.recv()
            job_id, action, raw = msg[:3]
            runtime.amgx_ready = len(msg) == 4 and msg[3] is True
            pipe_broken = False

            def _emit(payload):
                nonlocal pipe_broken
                if pipe_broken or action == '_backend':
                    return
                try:
                    pipe.send(('progress', job_id, payload))
                except (EOFError, OSError, BrokenPipeError):
                    pipe_broken = True
                except Exception:
                    pass

            def _mesh(payload, pause=False):
                # One nonce per publication, including a second mesh for a
                # limit recheck. Keep the same stack, matrix and worker alive.
                mesh_id = secrets.token_hex(16)
                pipe.send(('mesh', job_id, (mesh_id, bool(pause), payload)))
                if pause and resume_reader.recv() != (job_id, mesh_id):
                    raise ValueError('网格继续请求与当前作业不匹配')

            try:
                value = (
                    runtime.backend_name
                    if action == '_backend'
                    else runtime.dispatch(action, raw, progress_emit=_emit, job_id=job_id, mesh_emit=_mesh)
                )
                pipe.send(('retire_result' if runtime.retire else 'result', job_id, value))
                del value
            except Exception as exc:
                if os.environ.get("PCB_THERMAL_DEBUG") == "1":
                    traceback.print_exc()
                pipe.send(('retire_error' if runtime.retire else 'error', job_id, str(exc) or type(exc).__name__))
            finally:
                del raw, msg
            if runtime.retire:
                return
    except (EOFError, OSError):
        pass
    finally:
        if 'adaptive.job_cache' in sys.modules:
            sys.modules['adaptive.job_cache'].clear()
        resume_reader.close()
        pipe.close()


class _ProcessRuntime:
    """One reusable worker. Only the HTTP thread owning the pipe reads or closes it."""

    def __init__(self):
        self.serial = threading.Lock()
        self.library = project_library.LibraryLocation()
        self.state = threading.Lock()
        self.worker = self.pipe = self._resume_writer = self.active = None
        self.closed = False
        self.jobs = {}
        self.early_cancels = {}
        self._backend = None
        self._active_progress = None
        self._last_runs = collections.OrderedDict()
        self._sampler = RuntimeTelemetrySampler()
        self.amgx = amgx_runtime.RuntimeCheck()

    def _record_last_run_locked(self, entry):
        if not entry:
            return
        jid = entry['job_id']
        self._last_runs.pop(jid, None)
        self._last_runs[jid] = entry
        while len(self._last_runs) > 8:
            self._last_runs.popitem(last=False)

    def _discard(self, final_status=None, final_error=None):
        if self._active_progress is not None and final_status:
            self._record_last_run_locked(_finalize_progress(self._active_progress, final_status, final_error, None))
        self._active_progress = None
        self._sampler.set_busy(False, None)
        if self.worker is not None:
            if self.worker.is_alive():
                self.worker.terminate()
            self.worker.join()
            self.worker.close()
            self.pipe.close()
            self._resume_writer.close()
            self.worker = self.pipe = self._resume_writer = None

    def _start(self):
        if self.worker is None or not self.worker.is_alive():
            self._discard()
            ctx = multiprocessing.get_context('spawn')
            parent, child = ctx.Pipe()
            # Resume never enters the task pipe, even if the HTTP request
            # races cancellation, worker replacement or a queued solve.
            reader, writer = ctx.Pipe(duplex=False)
            worker = ctx.Process(target=_solver_child, args=(child, reader), daemon=True)
            try:
                worker.start()
            except BaseException:
                parent.close()
                writer.close()
                raise
            finally:
                child.close()
                reader.close()
            self.worker, self.pipe, self._resume_writer = worker, parent, writer
            self._active_progress = None

    def _mesh_locked(self, job, mesh_id):
        active = self._active_progress
        if (not job or not mesh_id or self.closed or self.active != job or self.jobs.get(job) is not False
                or active is None or active['job_id'] != job or active['mesh_id'] != mesh_id
                or self.worker is None or not self.worker.is_alive()):
            return None
        return active

    def take_mesh(self, job, mesh_id):
        with self.state:
            active = self._mesh_locked(job, mesh_id)
            if active is None or active['_mesh_payload'] is None:
                return None
            payload, active['_mesh_payload'] = active['_mesh_payload'], None
            return dict(job_id=job, mesh_id=mesh_id, paused=active['mesh_paused'], payload=payload)

    def resume_mesh(self, job, mesh_id):
        with self.state:
            active = self._mesh_locked(job, mesh_id)
            if active is None or not active['mesh_paused']:
                return False
            try:
                self._resume_writer.send((job, mesh_id))
            except (EOFError, OSError):
                return False
            active.update(mesh_paused=False, last_event_mono=time.monotonic())
            return True

    def cancel(self, job):
        with self.state:
            if not job:
                return False
            if job not in self.jobs:
                # Cancel can arrive while another HTTP thread reads a large body.
                if len(self.early_cancels) >= 64:
                    self.early_cancels.pop(next(iter(self.early_cancels)))
                self.early_cancels[job] = True
                return False
            self.jobs[job] = True
            if job == self.active and self.worker and self.worker.is_alive():
                if self._active_progress is not None:
                    self._active_progress.update(mesh_id=None, mesh_paused=False, _mesh_payload=None)
                mem = working_set_bytes(self.worker.pid)
                if self._active_progress is not None and mem:
                    self._active_progress['peak_solver_bytes'] = mem.get('peak')
                self.worker.terminate()
            return True

    def close(self):
        with self.state:
            self.closed = True
            if self.worker and self.worker.is_alive():
                self.worker.terminate()
        with self.serial, self.state:
            self._discard()
        self._sampler.close()

    def ensure_loaded(self):
        if self._backend is None:
            self._backend = self.dispatch('_backend', b'')

    @property
    def backend_name(self):
        self.ensure_loaded()
        return self._backend

    def status_snapshot(self, job_id: str = "") -> dict:
        with self.state:
            pid = self.worker.pid if self.worker and self.worker.is_alive() else None
            active_id = self.active
            busy = bool(active_id)
            now = time.monotonic()
            progress_snap = _serialize_active_progress(self._active_progress, now)
            if job_id:
                last_run = self._last_runs.get(job_id)
            elif self._last_runs:
                last_run = next(reversed(self._last_runs.values()))
            else:
                last_run = None
            backend = self._backend
        launcher_mem, solver_mem, telemetry = self._sampler.snapshot(pid, busy)
        return dict(
            launcher=launcher_mem,
            solver=solver_mem,
            solver_pid=pid,
            busy=busy,
            active_job_id=active_id,
            backend=backend,
            telemetry=telemetry,
            progress=progress_snap,
            last_run=dict(last_run) if last_run else None,
        )

    def dispatch(self, action, raw_body, job=''):
        job = job or secrets.token_hex(16)
        track_progress = action != '_backend'
        with self.state:
            if self.closed or job in self.jobs or len(self.jobs) >= 8:
                raise ValueError('Solver unavailable or duplicate job')
            self.jobs[job] = self.early_cancels.pop(job, False)
        with self.serial:
            outcome = 'error'
            outcome_err = None
            peak_solver = None
            retire = False
            try:
                with self.state:
                    if self.closed or self.jobs[job]:
                        outcome = 'cancelled'
                        outcome_err = 'Solve cancelled'
                        raise ValueError('Solve cancelled')
                    self._start()
                    self.active = job
                    pid = self.worker.pid if self.worker else None
                    if track_progress:
                        self._active_progress = _new_active_progress(job, action, self._backend or '')
                        self._sampler.set_busy(True, pid)
                try:
                    self.pipe.send((job, action, raw_body, self.amgx.status == 'ready'))
                    while True:
                        msg = self.pipe.recv()
                        if not isinstance(msg, tuple) or len(msg) != 3:
                            if os.environ.get("PCB_THERMAL_DEBUG") == "1":
                                print(f"[progress] ignored malformed worker message: {type(msg)}", file=sys.stderr)
                            continue
                        kind, msg_job, payload = msg
                        if msg_job != job:
                            if os.environ.get("PCB_THERMAL_DEBUG") == "1":
                                print(f"[progress] ignored stale worker message for {msg_job}: {kind}", file=sys.stderr)
                            continue
                        if kind == 'mesh' and action in ('run', 'submodel'):
                            with self.state:
                                active = self._active_progress
                                if (active is not None and active['job_id'] == job
                                        and not self.closed and not self.jobs[job]):
                                    active.update(mesh_id=payload[0], mesh_paused=payload[1],
                                                  _mesh_payload=payload[2], last_event_mono=time.monotonic())
                            # Do not retain the large IPC tuple while blocked
                            # in recv after the browser has taken the mesh.
                            del msg, payload, active
                            continue
                        if kind == 'progress':
                            try:
                                if not track_progress:
                                    continue
                                now = time.monotonic()
                                with self.state:
                                    if (
                                        self.closed
                                        or self.active != job
                                        or msg_job != job
                                        or self.jobs.get(job)
                                        or self._active_progress is None
                                    ):
                                        continue
                                    _apply_progress_payload(self._active_progress, payload, now)
                                    pci = self._active_progress['gpu_pci_bus_id']
                                    if pci:
                                        self._sampler.select_device(pci)
                            except Exception as pexc:
                                if os.environ.get("PCB_THERMAL_DEBUG") == "1":
                                    print(f"[progress] update error ignored: {pexc}", file=sys.stderr)
                            continue
                        if kind in ('result', 'error', 'retire_result', 'retire_error'):
                            retire = kind.startswith('retire_')
                            success, result = kind in ('result', 'retire_result'), payload
                            break
                        if os.environ.get("PCB_THERMAL_DEBUG") == "1":
                            print(f"[progress] ignored unknown worker message kind: {kind}", file=sys.stderr)
                except (EOFError, OSError) as exc:
                    with self.state:
                        cancelled = self.jobs[job] or self.closed
                        outcome = 'cancelled' if cancelled else 'error'
                        outcome_err = ('Solve cancelled' if cancelled else
                                       'STEP 解析进程意外退出，请检查文件或导出简化装配后重试。' if action in STEP_ACTIONS else
                                       'Solver process exited. Retry with a coarser mesh.')
                        self._discard(
                            final_status=outcome if track_progress else None,
                            final_error=outcome_err if track_progress else None,
                        )
                    raise ValueError(outcome_err) from exc
                with self.state:
                    if self.jobs[job]:
                        outcome = 'cancelled'
                        outcome_err = 'Solve cancelled'
                        raise ValueError('Solve cancelled')
                if not success:
                    outcome = 'error'
                    outcome_err = str(result)
                    raise ValueError(result)
                outcome = 'done'
                outcome_err = None
                return result
            except Exception as exc:
                if outcome_err is None:
                    outcome_err = str(exc) or type(exc).__name__
                raise
            finally:
                if track_progress:
                    with self.state:
                        pid = self.worker.pid if self.worker and self.worker.is_alive() else None
                    mem = working_set_bytes(pid)
                    peak_solver = mem.get('peak') if mem else None
                with self.state:
                    if track_progress and self._active_progress is not None and self._active_progress['job_id'] == job:
                        self._record_last_run_locked(_finalize_progress(self._active_progress, outcome, outcome_err, peak_solver))
                        self._active_progress = None
                    self.active = None
                    if track_progress:
                        self._sampler.set_busy(False, None)
                    if self.jobs.pop(job, False) or action in STEP_ACTIONS or retire:
                        self._discard()


def _safe_resolve_under(base_dir: Path, rel_url_path: str) -> Path | None:
    """Resolve a URL path strictly inside base_dir, rejecting path traversal."""
    unquoted = urllib.parse.unquote(rel_url_path).lstrip("/")
    if not unquoted or "\x00" in unquoted:
        return None
    candidate = (base_dir / unquoted).resolve()
    base_resolved = base_dir.resolve()
    try:
        candidate.relative_to(base_resolved)
    except ValueError:
        return None
    if not candidate.is_file():
        return None
    return candidate


def make_handler(runtime: _ProcessRuntime, session_token: str, port_holder: list[int]):
    class DesktopRequestHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt: str, *args) -> None:
            if os.environ.get("PCB_THERMAL_DEBUG") == "1":
                super().log_message(fmt, *args)

        def _send_bytes(
            self,
            status: int,
            data: bytes,
            content_type: str,
            extra_headers: dict[str, str] | None = None,
        ) -> None:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            if extra_headers:
                for k, v in extra_headers.items():
                    self.send_header(k, v)
            self.end_headers()
            self.wfile.write(data)

        def _send_json(self, status: int, obj: dict) -> None:
            raw = json.dumps(obj, ensure_ascii=False).encode("utf-8")
            self._send_bytes(status, raw, "application/json; charset=utf-8")

        def _is_allowed_loopback_request(self) -> bool:
            port = port_holder[0]
            allowed_hosts = {f"127.0.0.1:{port}", f"localhost:{port}"}
            host = (self.headers.get("Host") or "").strip().lower()
            if host not in allowed_hosts:
                return False
            origin = (self.headers.get("Origin") or "").strip().lower()
            if origin and origin not in {f"http://127.0.0.1:{port}", f"http://localhost:{port}"}:
                return False
            return True

        def do_GET(self) -> None:
            parsed = urllib.parse.urlsplit(self.path)
            route = parsed.path

            if route == "/health":
                self._send_json(
                    HTTPStatus.OK,
                    {
                        "ok": True,
                        "service": "bldc-pcb-thermal-desktop",
                        "mode": "native-64bit",
                    },
                )
                return

            if route in ("/api/runtime-status", "/api/mesh-preview", "/api/amgx-status"):
                valid = self._is_allowed_loopback_request() and secrets.compare_digest(
                    self.headers.get("X-Desktop-Token", ""), session_token)
                if not valid:
                    self._send_json(HTTPStatus.FORBIDDEN, {"error": "Invalid desktop session"})
                    return
                if route == "/api/amgx-status":
                    # Do not create a second CUDA context while a solve is
                    # using device memory. Repeated reads of cached status
                    # never need to queue behind a long job.
                    if runtime.amgx.status in ('pending', 'no_memory', 'timeout'):
                        if not runtime.serial.acquire(blocking=False):
                            self._send_json(HTTPStatus.OK, dict(amgx=False, amgx_status='busy'))
                            return
                        try:
                            caps = runtime.amgx.check()
                        finally:
                            runtime.serial.release()
                    else:
                        caps = runtime.amgx.capabilities()
                    self._send_json(HTTPStatus.OK, caps)
                    return
                query = urllib.parse.parse_qs(parsed.query)
                req_job = (query.get("job") or [""])[0]
                if route == "/api/mesh-preview":
                    preview = None
                    if len(query.get("job", ())) == len(query.get("mesh", ())) == 1:
                        preview = runtime.take_mesh(req_job, query["mesh"][0])
                    if preview is None:
                        self._send_json(HTTPStatus.CONFLICT, {"error": "网格尚未生成、已读取或已过期"})
                    else:
                        self._send_json(HTTPStatus.OK, preview)
                    return
                self._send_json(HTTPStatus.OK, runtime.status_snapshot(req_job))
                return

            if route == "/api/native-info":
                if not self._is_allowed_loopback_request():
                    self._send_json(HTTPStatus.FORBIDDEN, {"error": "Forbidden host/origin"})
                    return
                self._send_json(
                    HTTPStatus.OK,
                    {
                        "native": True,
                        "version": "1.0.0",
                        "build_label": BUILD_LABEL,
                        "backend": runtime.backend_name,
                        "cpus": os.cpu_count() or 1,
                        "capabilities": solver_capabilities(runtime.amgx),
                        "python": sys.version.split()[0],
                        "token": session_token,
                    },
                )
                return

            # Static asset routing with strict directory confinement
            target: Path | None = None
            if route == "/" or route == "/index.html":
                cand = PATHS["public"] / "index.html"
                target = cand if cand.is_file() else None
            elif route.startswith("/vendor/three/addons/"):
                target = _safe_resolve_under(PATHS["three_addons"], route[len("/vendor/three/addons/"):])
            elif route.startswith("/vendor/three/"):
                target = _safe_resolve_under(PATHS["three_build"], route[len("/vendor/three/"):])
            else:
                target = _safe_resolve_under(PATHS["public"], route)

            if target is None:
                self._send_json(HTTPStatus.NOT_FOUND, {"error": "Not found"})
                return

            ctype, _ = mimetypes.guess_type(str(target))
            if not ctype:
                ctype = "application/octet-stream"
            try:
                content = target.read_bytes()
            except OSError:
                self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": "File read error"})
                return
            self._send_bytes(HTTPStatus.OK, content, ctype)

        def _read_body(self, limit: int, size_error: str = "Payload too large") -> bytes | None:
            try:
                length = int(self.headers.get("Content-Length") or "0")
            except ValueError:
                self.close_connection = True
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Invalid Content-Length"})
                return None
            if length < 0 or length > limit:
                self.close_connection = True
                self._send_json(HTTPStatus.REQUEST_ENTITY_TOO_LARGE, {"error": size_error})
                return None
            raw_body = self.rfile.read(length) if length > 0 else b""
            return raw_body if len(raw_body) == length else None

        def do_POST(self) -> None:
            if not self._is_allowed_loopback_request():
                self._send_json(HTTPStatus.FORBIDDEN, {"error": "Forbidden host or origin"})
                return

            if self.headers.get("X-Requested-With") != "BLDC-Thermal-Desktop":
                self._send_json(HTTPStatus.FORBIDDEN, {"error": "Missing desktop request header"})
                return

            req_token = self.headers.get("X-Desktop-Token") or ""
            if not secrets.compare_digest(req_token, session_token):
                self._send_json(HTTPStatus.FORBIDDEN, {"error": "Invalid desktop session token"})
                return

            parsed = urllib.parse.urlsplit(self.path)
            if parsed.path.startswith("/api/projects/"):
                op = parsed.path[len("/api/projects/"):]
                raw = self._read_body(512 * 1024**2 if op == 'save' else 64 * 1024,
                                      "压缩工程超出传输预算，未覆盖原工程" if op == 'save' else "工程库请求过大")
                if raw is not None:
                    status, reply = project_library.handle_request(op, raw, runtime.library)
                    self._send_bytes(status, reply, "application/json; charset=utf-8")
                return
            if not parsed.path.startswith("/api/solve/"):
                self._send_json(HTTPStatus.NOT_FOUND, {"error": "Unknown endpoint"})
                return

            action = parsed.path[len("/api/solve/"):].strip("/")
            job = self.headers.get("X-Solver-Job", "")
            if action == "resume":
                mesh_id = self.headers.get("X-Mesh-Id", "")
                if (len(self.headers.get_all("X-Solver-Job", [])) == len(self.headers.get_all("X-Mesh-Id", [])) == 1
                        and runtime.resume_mesh(job, mesh_id)):
                    self._send_json(HTTPStatus.OK, {"resumed": True})
                else:
                    self._send_json(HTTPStatus.CONFLICT, {"error": "网格已过期或当前未暂停"})
                return
            if action == "cancel":
                self._send_json(HTTPStatus.OK, {"cancelled": runtime.cancel(job)})
                return
            if action not in ALLOWED_SOLVE_PATHS:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": f"Unknown solver action: {action}"})
                return

            limit = 64 * 1024**2 if action in STEP_ACTIONS else MAX_BODY_BYTES
            raw_body = self._read_body(limit)
            if raw_body is None:
                return

            try:
                json_bytes, field_bytes = runtime.dispatch(action, raw_body, job)
            except Exception as exc:
                if os.environ.get("PCB_THERMAL_DEBUG") == "1":
                    traceback.print_exc()
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
                return

            # Binary frame: [uint32LE json_len][json_utf8][raw_float32_field_bytes]
            header = struct.pack("<I", len(json_bytes))
            payload = header + json_bytes + (bytes(field_bytes) if field_bytes else b"")
            headers = {"Vary": "Accept-Encoding"}
            encodings = self.headers.get("Accept-Encoding", "").lower().split(",")
            if len(payload) >= 32768 and "gzip" in (e.strip() for e in encodings):
                packed = gzip.compress(payload, compresslevel=1)
                if len(packed) < len(payload):
                    payload = packed
                    headers["Content-Encoding"] = "gzip"
            self._send_bytes(HTTPStatus.OK, payload, "application/octet-stream", headers)

    return DesktopRequestHandler


class _DesktopServer(ThreadingHTTPServer):
    def shutdown(self):
        super().shutdown()
        self.server_close()

    def server_close(self):
        super().server_close()
        if hasattr(self, 'runtime'):
            self.runtime.close()


def start_server(port: int = 0) -> tuple[ThreadingHTTPServer, int, _ProcessRuntime]:
    runtime = _ProcessRuntime()
    session_token = secrets.token_urlsafe(24)
    port_holder = [port]
    handler_cls = make_handler(runtime, session_token, port_holder)
    server = _DesktopServer(("127.0.0.1", port), handler_cls)
    server.runtime = runtime
    actual_port = int(server.server_address[1])
    port_holder[0] = actual_port
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, actual_port, runtime


# Run only in the isolated --webview-check window. Exercise the same controls
# as a user, without exporting a session token or touching an existing project.
_WEBVIEW_CHECK_JS = r"""(() => {
    const el = id => document.getElementById(id);
    if (!window.chrome?.webview || !window.pywebview) throw Error('Missing WebView2 bridge');
    if (el('offline')?.dataset.state === 'error') throw Error('Desktop solver unavailable');
    if (!window.__NATIVE_DESKTOP__ || !window.__DESKTOP_HOST__ || !el('workProgress')?.hidden
            || el('btnRunSolve')?.disabled || el('btnEcu')?.disabled) return null;
    const layer = i => document.querySelector('#layerStrip [data-layer="' + i + '"]');
    if (!layer(3)) return null;
    if (!window.pcbWindowCheckStarted) {
        for (const [id, value] of [['inCellMm', '4'], ['selRunMode', 'steady']]) {
            el(id).value = value;
            el(id).dispatchEvent(new Event('change', {bubbles:true}));
        }
        window.pcbWindowCheckStarted = true;
        el('btnRunSolve').click();
        return null;
    }
    const peak = parseFloat(el('kpiMaxBoard').textContent);
    if (!Number.isFinite(peak)) return null;
    const gl = document.createElement('canvas').getContext('webgl2');
    if (gl) {
        gl.getExtension('WEBGL_lose_context')?.loseContext();
        el('tabView3D').click();
        if (!el('viewer3dHost').querySelector('canvas')) throw Error('No 3D scene');
    }
    for (const i of [1, 3]) {
        layer(i).click();
        if (layer(i).getAttribute('aria-pressed') !== 'true'
                || (gl && el('selSoloLayer').value !== String(i))) throw Error('Layer selection failed');
    }
    return {native:true, layer:'L4', peak_C:peak, webgl2:!!gl,
            edge_version:navigator.userAgent.match(/Edg\/([\d.]+)/)?.[1] || ''};
})()"""


def _check_webview_window(webview, url, timeout=120):
    import math
    result = dict(status='failed', error='Window closed before validation')
    webview.settings['ALLOW_DOWNLOADS'] = True
    window = webview.create_window('PCB Thermal · WebView2 自检', url, width=1480, height=920)

    def check():
        try:
            # pywebview can fall back to MSHTML even with gui='edgechromium'.
            result['renderer'] = window.gui.renderer
            if result['renderer'] != 'edgechromium':
                raise RuntimeError('WebView2 runtime unavailable')
            if not window.events.loaded.wait(20) or window.get_current_url() != url:
                raise RuntimeError('Desktop workbench did not load on loopback')
            deadline = time.monotonic() + timeout
            while time.monotonic() < deadline:
                sample = window.evaluate_js(_WEBVIEW_CHECK_JS)
                if sample is None:
                    time.sleep(.25)
                    continue
                if (sample.get('native') is not True or sample.get('layer') != 'L4'
                        or not math.isfinite(sample['peak_C'])):
                    raise RuntimeError('Invalid desktop solve or layer selection')
                result.pop('error')
                result.update(sample, status='passed')
                return
            raise TimeoutError('Desktop solve or layer selection timed out')
        except Exception as exc:
            result.update(status='failed', error=str(exc)[:300])
        finally:
            window.destroy()

    webview.start(check, gui='edgechromium', private_mode=True)
    return result


def _webview_check_worker(writer, directory):
    os.environ['LOCALAPPDATA'] = directory
    try:
        import webview
        server, port, runtime = start_server()
        try:
            threading.Thread(target=runtime.ensure_loaded, daemon=True).start()
            result = _check_webview_window(webview, f'http://127.0.0.1:{port}/')
            if result['status'] == 'passed':
                with runtime.state:
                    solved = any(row['action'] == 'run' and row['status'] == 'done'
                                 for row in runtime._last_runs.values())
                if not solved:
                    raise RuntimeError('No completed native solve recorded')
                result['backend'] = runtime.backend_name
        finally:
            server.shutdown()
    except Exception as exc:
        result = dict(status='failed', error=f'{type(exc).__name__}: {str(exc)[:300]}')
    writer.send(result)
    writer.close()


def _webview_check(path, timeout=160):
    """Supervise the GUI from outside its message loop, including native DLL hangs."""
    from tempfile import TemporaryDirectory
    started = time.monotonic()
    result = dict(status='failed', error='Windows x64 required')
    with path.open('x', encoding='utf-8') as output, TemporaryDirectory(ignore_cleanup_errors=True) as root:
        if sys.platform == 'win32' and struct.calcsize('P') == 8:
            ctx = multiprocessing.get_context('spawn')
            reader, writer = ctx.Pipe(duplex=False)
            worker = ctx.Process(target=_webview_check_worker, args=(writer, root))
            try:
                worker.start()
                writer.close()
                worker.join(timeout)
                if worker.is_alive():
                    worker.kill()
                    worker.join(5)
                    result = dict(status='timeout', error='Native WebView2 process timed out')
                elif worker.exitcode != 0:
                    result = dict(status='failed', error=f'Native window exited with code {worker.exitcode}')
                else:
                    result = reader.recv()
            except (OSError, RuntimeError, EOFError) as exc:
                result = dict(status='failed', error=f'{type(exc).__name__}: {str(exc)[:300]}')
            finally:
                reader.close()
                writer.close()
                if not worker.is_alive():
                    worker.close()
        result.update(frozen=bool(getattr(sys, 'frozen', False)), elapsed_s=round(time.monotonic() - started, 3))
        json.dump(result, output, ensure_ascii=False, allow_nan=False, indent=2)
    return int(result['status'] != 'passed')


def main() -> None:
    if sys.argv[1:2] == ['--cpu-check']:
        # The same frozen EXE launches fresh benchmark workers. No web server,
        # webview, Python installation or GPU context is needed in this mode.
        if __package__:
            from . import benchmark_cpu
        else:
            import benchmark_cpu
        raise SystemExit(benchmark_cpu.main(sys.argv[2:]))
    parser = argparse.ArgumentParser(description="BLDC PCB Thermal CAE Native 64-bit Desktop")
    parser.add_argument("--port", type=int, default=0, help="Local 127.0.0.1 port (0 = auto)")
    parser.add_argument("--browser", action="store_true", help="Open in default web browser instead of desktop window")
    parser.add_argument("--headless", action="store_true", help="Run local HTTP server without opening a window/browser")
    parser.add_argument("--webview-check", type=Path, metavar="REPORT.json",
                        help="Check an isolated Windows WebView2 window and write a new JSON report")
    args = parser.parse_args()
    if args.webview_check:
        if args.browser or args.headless or args.port:
            parser.error('--webview-check requires the native window and an automatic port')
        if args.webview_check.exists() or not args.webview_check.parent.is_dir():
            parser.error('--webview-check requires a new report path in an existing directory')
        raise SystemExit(_webview_check(args.webview_check))

    server, actual_port, runtime = start_server(args.port)
    url = f"http://127.0.0.1:{actual_port}/"

    # Warm up solver imports in background so UI appears instantly while NumPy/SciPy load
    threading.Thread(target=runtime.ensure_loaded, daemon=True).start()

    print(f"BLDC PCB Thermal Native 64-bit server running at {url}")

    if args.headless:
        try:
            threading.Event().wait()
        except KeyboardInterrupt:
            pass
        finally:
            server.shutdown()
        return

    if not args.browser:
        try:
            import webview

            # pywebview disables file downloads by default on Windows. The
            # workbench's project/report exports use Blob downloads, so keep
            # that setting enabled for the native window.
            webview.settings['ALLOW_DOWNLOADS'] = True
            window = webview.create_window(
                f"BLDC PCB Thermal CAE {BUILD_LABEL} — 原生 64 位高速求解版",
                url,
                width=1480,
                height=920,
                min_size=(1100, 720),
                text_select=True,
            )
            def choose_project_directory():
                folders = window.create_file_dialog(webview.FileDialog.FOLDER)
                return folders[0] if folders else None
            runtime.library.pick = choose_project_directory
            webview.start()
            server.shutdown()
            return
        except Exception as exc:
            print(f"[Info] Native window unavailable ({exc}); opening in default browser...")

    webbrowser.open(url)
    print("Press Ctrl+C in this window to stop the local solver server.")
    try:
        threading.Event().wait()
    except KeyboardInterrupt:
        pass
    finally:
        server.shutdown()


if __name__ == "__main__":
    multiprocessing.freeze_support()
    main()
