"""Read launcher/solver working sets and optional cached CPU/GPU telemetry.

Never imports solver modules, NumPy, SciPy, or CUDA runtime libraries.
NVML is loaded lazily at most once in the launcher process with backoff on
failure so it never interferes with the solver child's CUDA context.
"""
from __future__ import annotations

import os
import sys
import threading
import time


def working_set_bytes(pid):
    if not pid:
        return None
    try:
        if sys.platform == 'win32':
            import ctypes
            from ctypes import wintypes

            class Counters(ctypes.Structure):
                _fields_ = [('size', wintypes.DWORD), ('faults', wintypes.DWORD)] + [
                    (key, ctypes.c_size_t) for key in (
                        'peak', 'current', 'quota_peak_paged', 'quota_paged',
                        'quota_peak_nonpaged', 'quota_nonpaged', 'pagefile', 'peak_pagefile')]

            kernel = ctypes.WinDLL('kernel32', use_last_error=True)
            kernel.OpenProcess.argtypes = (wintypes.DWORD, wintypes.BOOL, wintypes.DWORD)
            kernel.OpenProcess.restype = wintypes.HANDLE
            kernel.CloseHandle.argtypes = (wintypes.HANDLE,)
            read = ctypes.WinDLL('psapi', use_last_error=True).GetProcessMemoryInfo
            read.argtypes = (wintypes.HANDLE, ctypes.POINTER(Counters), wintypes.DWORD)
            read.restype = wintypes.BOOL
            handle = kernel.OpenProcess(0x1000, False, pid)
            if not handle:
                return None
            try:
                counters = Counters()
                counters.size = ctypes.sizeof(counters)
                if read(handle, ctypes.byref(counters), counters.size):
                    return dict(current=counters.current, peak=counters.peak)
            finally:
                kernel.CloseHandle(handle)
        elif sys.platform.startswith('linux'):
            with open(f'/proc/{pid}/status', encoding='utf8') as stream:
                values = dict(line.strip().split(':', 1) for line in stream if ':' in line)
            return {key: int(values[field].split()[0]) * 1024
                    for key, field in [('current', 'VmRSS'), ('peak', 'VmHWM')]}
    except (OSError, ValueError, KeyError):
        pass
    return None


def _process_cpu_seconds(pid):
    """Return total user + kernel CPU seconds for `pid`, or None if unavailable."""
    if not pid:
        return None
    try:
        if sys.platform == 'win32':
            import ctypes
            from ctypes import wintypes

            class FILETIME(ctypes.Structure):
                _fields_ = [('low', wintypes.DWORD), ('high', wintypes.DWORD)]

            def _to_sec(ft):
                return ((ft.high << 32) | ft.low) * 1e-7

            kernel = ctypes.WinDLL('kernel32', use_last_error=True)
            kernel.OpenProcess.argtypes = (wintypes.DWORD, wintypes.BOOL, wintypes.DWORD)
            kernel.OpenProcess.restype = wintypes.HANDLE
            kernel.CloseHandle.argtypes = (wintypes.HANDLE,)
            kernel.GetProcessTimes.argtypes = (
                wintypes.HANDLE,
                ctypes.POINTER(FILETIME),
                ctypes.POINTER(FILETIME),
                ctypes.POINTER(FILETIME),
                ctypes.POINTER(FILETIME),
            )
            kernel.GetProcessTimes.restype = wintypes.BOOL
            handle = kernel.OpenProcess(0x1000, False, pid)
            if not handle:
                return None
            try:
                created, exited, kern, user = FILETIME(), FILETIME(), FILETIME(), FILETIME()
                if kernel.GetProcessTimes(
                    handle,
                    ctypes.byref(created),
                    ctypes.byref(exited),
                    ctypes.byref(kern),
                    ctypes.byref(user),
                ):
                    return _to_sec(kern) + _to_sec(user)
            finally:
                kernel.CloseHandle(handle)
        elif sys.platform.startswith('linux'):
            with open(f'/proc/{pid}/stat', encoding='utf8') as stream:
                raw = stream.read()
            tail = raw.rsplit(')', 1)[1].split()
            utime, stime = int(tail[11]), int(tail[12])
            hz = os.sysconf('SC_CLK_TCK') or 100
            return (utime + stime) / float(hz)
    except (OSError, ValueError, IndexError, AttributeError):
        pass
    return None


def configured_cpu_threads():
    """Return configured MKL/OMP thread limit (upper bound, not measured usage)."""
    for key in ('MKL_NUM_THREADS', 'OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
        raw = os.environ.get(key)
        if raw:
            try:
                val = int(raw)
                if val > 0:
                    return val
            except ValueError:
                continue
    return max(1, os.cpu_count() or 1)


class _NvmlReader:
    """Lazy, read-only whole-GPU NVML reader with retry backoff on failure."""

    def __init__(self, backoff_s=10.0):
        self._backoff_s = float(backoff_s)
        self._nv = None
        self._handle = None
        self._name = None
        self._pci = None
        self._initialized = False
        self._next_retry_mono = 0.0
        self._last_error = None
        self._lock = threading.Lock()

    def _unavailable(self, reason):
        return dict(available=False, scope='whole_gpu', reason=reason)

    def _ensure_init(self):
        if self._initialized and self._handle is not None:
            return True
        now = time.monotonic()
        if now < self._next_retry_mono:
            return False
        if sys.platform != 'win32':
            self._last_error = '仅原生 Windows 支持 NVML 整卡采样'
            self._next_retry_mono = now + 3600.0
            return False
        try:
            import ctypes
            dll_path = os.path.join(os.environ.get('SystemRoot', r'C:\Windows'), 'System32', 'nvml.dll')
            if not os.path.isfile(dll_path):
                self._last_error = '未检测到 NVIDIA NVML 驱动库'
                self._next_retry_mono = now + 60.0
                return False
            nv = ctypes.WinDLL(dll_path)
            if nv.nvmlInit_v2() != 0:
                self._last_error = 'NVML 初始化失败'
                self._next_retry_mono = now + self._backoff_s
                return False
            self._nv, self._initialized = nv, True
            count = ctypes.c_uint()
            if nv.nvmlDeviceGetCount_v2(ctypes.byref(count)) != 0 or count.value < 1:
                self._shutdown_unlocked()
                self._last_error = '未检测到可用 NVIDIA 显卡'
                self._next_retry_mono = now + self._backoff_s
                return False
            handle = ctypes.c_void_p()
            # CUDA_VISIBLE_DEVICES can reorder the devices. Only monitor the
            # physical adapter selected by the worker, never guess on multi-GPU.
            if self._pci:
                rc = nv.nvmlDeviceGetHandleByPciBusId_v2(self._pci.encode('ascii'), ctypes.byref(handle))
            elif count.value == 1:
                rc = nv.nvmlDeviceGetHandleByIndex_v2(0, ctypes.byref(handle))
            else:
                rc = -1
            if rc != 0:
                self._last_error = ('等待求解器选择 NVIDIA 显卡' if not self._pci and count.value > 1
                                    else '无法获取所选 NVIDIA 显卡句柄')
                self._next_retry_mono = now + self._backoff_s
                self._shutdown_unlocked()
                return False
            buf = ctypes.create_string_buffer(96)
            name = 'NVIDIA GPU'
            if nv.nvmlDeviceGetName(handle, buf, len(buf)) == 0:
                name = buf.value.decode('utf-8', errors='replace').strip() or name
            self._handle = handle
            self._name = name
            self._last_error = None
            return True
        except Exception as exc:
            self._shutdown_unlocked()
            self._last_error = f'NVML 加载失败: {type(exc).__name__}'
            self._next_retry_mono = now + self._backoff_s
            return False

    def _shutdown_unlocked(self):
        if self._initialized and self._nv is not None:
            try:
                self._nv.nvmlShutdown()
            except Exception:
                pass
        self._nv = None
        self._handle = None
        self._initialized = False

    def sample(self, pci=None):
        with self._lock:
            if self._pci != pci:
                self._shutdown_unlocked()
                self._pci = pci
                self._next_retry_mono = 0.
            if not self._ensure_init():
                return self._unavailable(self._last_error or 'GPU 遥测不可用')
            try:
                import ctypes

                class Util(ctypes.Structure):
                    _fields_ = [('gpu', ctypes.c_uint), ('memory', ctypes.c_uint)]

                class Mem(ctypes.Structure):
                    _fields_ = [
                        ('total', ctypes.c_uint64),
                        ('free', ctypes.c_uint64),
                        ('used', ctypes.c_uint64),
                    ]

                nv = self._nv
                h = self._handle
                util = Util()
                mem = Mem()
                rc_m = nv.nvmlDeviceGetMemoryInfo(h, ctypes.byref(mem))
                if rc_m != 0 or mem.total == 0:
                    raise RuntimeError(f'mem:{rc_m}')
                util_pct = None
                if nv.nvmlDeviceGetUtilizationRates(h, ctypes.byref(util)) == 0:
                    util_pct = int(util.gpu)
                temp_c = None
                temp = ctypes.c_uint()
                if nv.nvmlDeviceGetTemperature(h, 0, ctypes.byref(temp)) == 0:
                    temp_c = int(temp.value)
                mib = float(1 << 20)
                return dict(
                    available=True,
                    scope='whole_gpu',
                    name=self._name,
                    pci_bus_id=self._pci,
                    util_pct=util_pct,
                    mem_used_mb=round(mem.used / mib, 1),
                    mem_total_mb=round(mem.total / mib, 1),
                    temp_c=temp_c,
                )
            except Exception as exc:
                self._shutdown_unlocked()
                self._last_error = f'NVML 采样异常，稍后重试 ({type(exc).__name__})'
                self._next_retry_mono = time.monotonic() + self._backoff_s
                return self._unavailable(self._last_error)

    def close(self):
        with self._lock:
            self._shutdown_unlocked()


class RuntimeTelemetrySampler:
    """Single background sampler active only while a solve job is running.

    HTTP handlers call `snapshot()` and receive the latest cached dict without
    blocking on NVML or Win32 process queries.
    """

    def __init__(self, interval_s=0.5, nvml_reader=None):
        self.interval_s = max(0.1, float(interval_s))
        self._nvml = nvml_reader if nvml_reader is not None else _NvmlReader()
        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._active_event = threading.Event()
        self._busy = False
        self._target_pid = None
        self._pci = None
        self._last_pid = None
        self._last_cpu_s = None
        self._last_wall_s = None
        self._cached = None
        self._last_gpu = dict(available=False, scope='whole_gpu', reason='尚未采样')
        self._thread = threading.Thread(target=self._run, name='PCB-Telemetry', daemon=True)
        self._thread.start()

    def set_busy(self, busy, pid=None):
        with self._lock:
            was_busy = self._busy
            old_pid = self._target_pid
            self._busy = bool(busy)
            self._target_pid = pid if busy else None
            if not busy:
                self._last_pid = None
                self._last_cpu_s = None
                self._last_wall_s = None
                self._cached = None
                self._active_event.clear()
                return
            if not was_busy or pid != old_pid:
                self._pci = None
                self._last_gpu = dict(available=False, scope='whole_gpu', reason='等待采样')
                self._last_pid = None
                self._last_cpu_s = None
                self._last_wall_s = None
                self._cached = None
            self._active_event.set()

    def select_device(self, pci):
        # IPC path only updates a key. All driver calls stay on the sampler.
        with self._lock:
            if self._busy and pci != self._pci:
                self._pci = pci
                self._cached = None
                self._last_gpu = dict(available=False, scope='whole_gpu', reason='正在切换至所选显卡')

    def _sample_once(self):
        with self._lock:
            if not self._busy:
                return
            pid = self._target_pid
            pci = self._pci
            prev_pid = self._last_pid
            prev_cpu = self._last_cpu_s
            prev_wall = self._last_wall_s

        now = time.monotonic()
        launcher_mem = working_set_bytes(os.getpid())
        solver_mem = working_set_bytes(pid)
        cpu_s = _process_cpu_seconds(pid)
        cores_used = None
        if pid is not None and pid == prev_pid and prev_cpu is not None and prev_wall is not None and cpu_s is not None:
            dw = now - prev_wall
            if dw > 0.05:
                cores_used = round(max(0.0, (cpu_s - prev_cpu) / dw), 2)
        gpu = self._nvml.sample(pci) if pci else self._nvml.sample()
        snap = dict(
            launcher=launcher_mem,
            solver=solver_mem,
            cpu=dict(configured_threads=configured_cpu_threads(), cores_used=cores_used),
            gpu=gpu,
            sampled_mono=now,
        )
        with self._lock:
            if not self._busy or self._target_pid != pid or self._pci != pci:
                return
            self._last_gpu = gpu
            if pid != prev_pid:
                self._last_pid = pid
                self._last_cpu_s = cpu_s
                self._last_wall_s = now
            elif cpu_s is not None:
                self._last_cpu_s = cpu_s
                self._last_wall_s = now
            self._cached = snap

    def _run(self):
        try:
            while not self._stop_event.is_set():
                if not self._active_event.wait(timeout=0.5):
                    continue
                if self._stop_event.is_set():
                    break
                self._sample_once()
                self._stop_event.wait(timeout=self.interval_s)
        finally:
            # Never block the UI acquiring a driver lock after join times out.
            self._nvml.close()

    def snapshot(self, pid, busy):
        with self._lock:
            cached = self._cached
            last_gpu = dict(self._last_gpu) if self._last_gpu else dict(available=False, scope='whole_gpu')
        if busy and cached is not None:
            return (
                cached['launcher'],
                cached['solver'],
                dict(
                    sampling=True,
                    cpu=dict(cached['cpu']),
                    gpu=dict(cached['gpu']),
                    sample_age_s=round(max(0.0, time.monotonic() - cached['sampled_mono']), 2),
                ),
            )
        return (
            working_set_bytes(os.getpid()),
            working_set_bytes(pid),
            dict(
                sampling=bool(busy),
                cpu=dict(configured_threads=configured_cpu_threads(), cores_used=None),
                gpu=last_gpu if busy else dict(last_gpu),
                sample_age_s=None,
            ),
        )

    def close(self):
        self._stop_event.set()
        self._active_event.set()
        if self._thread.is_alive():
            self._thread.join(timeout=2.0)
