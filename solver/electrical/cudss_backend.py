"""Optional Windows cuDSS 0.7.1 / CUDA 12 FP64 transient solver.

Imported lazily on native x64 only. One owner thread for CUDA, one read-only
NVML sampler. Global free memory is a conservative signal, not a hard quota.
"""
import ctypes as ct
import os
import sys
import threading
from contextlib import ExitStack
from pathlib import Path
from time import monotonic

import numpy as np
import scipy.sparse as sp

P, Z, I, L, ref = ct.c_void_p, ct.c_size_t, ct.c_int, ct.c_int64, ct.byref
MIB = 1 << 20
RESERVE = 3072 * MIB
BUDGET = 2048 * MIB
# Names relative to a trusted pip --target directory or the frozen payload.
LIBS = ('nvidia/cuda_runtime/bin/cudart64_12.dll', 'nvidia/cublas/bin/cublasLt64_12.dll',
        'nvidia/cublas/bin/cublas64_12.dll', 'nvidia/cu12/bin/cudss64_0.dll')


class NoRoom(RuntimeError):
    """An additional planned allocation would leave too little headroom."""


def check(ok, reason):
    if not ok:
        raise RuntimeError(reason)


def call(fn, *args):
    code = fn(*args)
    if code:
        raise RuntimeError(f'{fn.__name__}: {code}')


def libraries():
    override = os.environ.get('PCB_THERMAL_CUDA_ROOT')
    root = Path(override) if override else (Path(sys._MEIPASS) if getattr(sys, 'frozen', False)
                                         else Path(sys.prefix) / 'Lib' / 'site-packages')
    check(root.is_absolute(), 'CUDA runtime requires an absolute path')
    paths = [root / name for name in LIBS]
    check(all(p.is_file() for p in paths), 'cuDSS runtime not installed')
    return paths


class Monitor:
    def __init__(self, stats):
        self.stats = stats
        self.stop = threading.Event()
        self.failure = None
        self.worker = None
        self.nv = ct.WinDLL(str(Path(os.environ['SystemRoot']) / 'System32' / 'nvml.dll'))
        self.handle = P()
        call(self.nv.nvmlInit_v2)
        try:
            count = ct.c_uint()
            call(self.nv.nvmlDeviceGetCount_v2, ref(count))
            check(count.value == 1, 'requires one NVIDIA device')
            call(self.nv.nvmlDeviceGetHandleByIndex_v2, 0, ref(self.handle))
            self.base = self.low = self.sample()
            stats['start_free_mib'] = self.base // MIB
            self.guard(1200 * MIB)
            self.worker = threading.Thread(target=self.watch, daemon=True, name='PCB-NVML')
            self.worker.start()
        except Exception:
            self.nv.nvmlShutdown()
            raise

    def sample(self):
        mem = (ct.c_uint64 * 3)()  # nvmlMemory_t: total, free, used
        call(self.nv.nvmlDeviceGetMemoryInfo, self.handle, ref(mem))
        check(0 < mem[1] <= mem[0], 'invalid NVML sample')
        return mem[1]

    def observe(self):
        free = self.sample()
        self.low = min(self.low, free)
        check(free >= RESERVE and self.base - free <= BUDGET, 'VRAM guard tripped')
        return free

    def watch(self):
        try:
            while not self.stop.wait(.15):
                self.observe()
                self.heartbeat = monotonic()
        except Exception as exc:
            self.failure = str(exc) or 'NVML failed'

    def guard(self, extra=0):
        if self.worker is None:
            self.heartbeat = monotonic()
        check(not self.failure, self.failure)
        check(monotonic() - self.heartbeat < 2., 'stale NVML monitor')
        free = self.observe()
        if free - extra < RESERVE + 128*MIB or self.base - free + extra > BUDGET - 128*MIB:
            raise NoRoom('insufficient VRAM headroom')

    def close(self):
        self.stop.set()
        self.worker.join(timeout=2.)
        self.stats['min_free_mib'] = self.low // MIB
        self.stats['observed_delta_mib'] = (self.base - self.low + MIB - 1) // MIB
        if not self.worker.is_alive():
            call(self.nv.nvmlShutdown)


class Slot:
    """One immutable host snapshot and one numeric factor for a fixed pattern."""
    def __init__(self, owner):
        self.owner = owner
        self.cu, self.ds = owner.cu, owner.ds
        self.guard = owner.monitor.guard
        self.stack = ExitStack()
        self.prev = None
        self.h, self.cfg, self.data, self.a, self.x, self.b = (P() for _ in range(6))

    def upload(self, arr):
        ptr = P()
        check(arr.flags.c_contiguous, 'non-contiguous GPU buffer')
        call(self.cu.cudaMalloc, ref(ptr), Z(arr.nbytes))
        self.stack.callback(call, self.cu.cudaFree, ptr)
        self.copy(ptr, arr)
        return ptr

    def copy(self, ptr, arr):
        call(self.cu.cudaMemcpy, ptr, P(arr.ctypes.data), Z(arr.nbytes), 1)

    def get(self, key, dest):
        size = Z()
        call(self.ds.cudssDataGet, self.h, self.data, key, ref(dest), Z(ct.sizeof(dest)), ref(size))
        return size.value

    def phase(self, phase):
        call(self.ds.cudssExecute, self.h, phase, self.cfg, self.data, self.a, self.x, self.b)
        call(self.cu.cudaDeviceSynchronize)
        self.guard()
        if phase != 3:
            info = I()
            check(self.get(0, info) >= 4 and info.value == 0, 'cuDSS numerical failure')

    def setup(self, upper):
        n = upper.shape[0]
        ds = self.ds
        self.guard(512*MIB + upper.nnz*32 + n*64)
        call(ds.cudssCreate, ref(self.h))
        self.stack.callback(call, ds.cudssDestroy, self.h)
        call(ds.cudssConfigCreate, ref(self.cfg))
        self.stack.callback(call, ds.cudssConfigDestroy, self.cfg)
        row, col, self.values = map(self.upload, (upper.indptr, upper.indices, upper.data))
        self.pb, self.px = self.upload(np.zeros(n)), self.upload(np.zeros(n))
        # cuda int32, float64, SPD, upper triangle, zero based (0.7.1 headers).
        call(ds.cudssMatrixCreateCsr, ref(self.a), L(n), L(n), L(upper.nnz), row, None,
             col, self.values, 10, 1, 3, 2, 0)
        self.stack.callback(call, ds.cudssMatrixDestroy, self.a)
        for handle, ptr in ((self.x, self.px), (self.b, self.pb)):
            call(ds.cudssMatrixCreateDn, ref(handle), L(n), L(1), L(n), ptr, 1, 0)
            self.stack.callback(call, ds.cudssMatrixDestroy, handle)
        call(ds.cudssDataCreate, self.h, ref(self.data))
        self.stack.callback(call, ds.cudssDataDestroy, self.h, self.data)
        self.guard(384*MIB)
        self.phase(3)  # analysis
        estimates = (L*16)()
        check(self.get(12, estimates) >= 16 and min(estimates[:2]) > 0, 'no cuDSS memory estimate')
        self.guard(max(estimates[:2]) + 320*MIB)

    def solve(self, matrix, rhs, stats):
        self.guard(64*MIB)
        m = matrix.tocsc(copy=True)
        m.sum_duplicates()
        m.sort_indices()
        b = np.ascontiguousarray(rhs)
        n = m.shape[0]
        check(m.shape == (n, n) and b.shape == (n,) and m.dtype == b.dtype == np.float64
              and np.isfinite(m.data).all() and np.isfinite(b).all(), 'invalid FP64 operands')
        first = self.prev is None
        if not first:
            check(m.shape == self.prev.shape and np.array_equal(m.indptr, self.prev.indptr)
                  and np.array_equal(m.indices, self.prev.indices), 'matrix pattern changed')
        if first or not np.array_equal(m.data, self.prev.data):
            check(abs(m-m.T).max() < 1e-13 and m.diagonal().min() > 0, 'non-SPD candidate')
            u = sp.triu(m, format='csr')
            u.sort_indices()
            check(u.indices.dtype == u.indptr.dtype == np.int32, 'cuDSS requires int32 indices')
            if first:
                self.setup(u)
            else:
                self.copy(self.values, u.data)
            self.guard(128*MIB)
            self.phase(4 if first else 8)
            self.prev = m
            stats['factors'] += 1
        else:
            stats['reuse'] += 1
        y = np.empty_like(b)
        self.copy(self.pb, b)
        self.phase(1008)  # all solve phases
        call(self.cu.cudaMemcpy, P(y.ctypes.data), self.px, Z(y.nbytes), 2)
        err = float(np.linalg.norm(matrix @ y - b, 1))
        check(np.isfinite(y).all() and err < 1e-10, 'cuDSS residual rejected')
        stats['max_l1_W'] = max(stats['max_l1_W'], err)
        return y

    def close(self):
        self.prev = None
        self.stack.close()


class Session:
    """Local to one PicardStepper. Never call CUDA from the sampling thread."""
    def __init__(self, stats):
        self.stack = ExitStack()
        self.slots = {}
        self.stats = stats
        self.skip_probe = False
        try:
            paths = libraries()
            self.monitor = Monitor(stats)
            self.stack.callback(self.monitor.close)
            for folder in {p.parent for p in paths}:
                self.stack.enter_context(os.add_dll_directory(str(folder)))
            self.cu, self.lt, self.blas, self.ds = [ct.CDLL(str(p)) for p in paths]
            ver = I()
            call(self.cu.cudaRuntimeGetVersion, ref(ver))
            check(ver.value == 12090, 'expected CUDA runtime 12.9')
            for key, expected in enumerate((0, 7, 1)):
                call(self.ds.cudssGetProperty, key, ref(ver))
                check(ver.value == expected, 'expected cuDSS 0.7.1')
            call(self.cu.cudaGetDeviceCount, ref(ver))
            check(ver.value == 1, 'expected one CUDA device')
            call(self.cu.cudaSetDevice, 0)
            self.monitor.guard(768*MIB)
        except Exception:
            self.close()
            raise

    def solve(self, matrix, rhs, probe):
        if probe and self.skip_probe:
            self.monitor.guard()
            return None
        if probe not in self.slots:
            self.slots[probe] = Slot(self)
        try:
            return self.slots[probe].solve(matrix, rhs, self.stats['probe' if probe else 'main'])
        except NoRoom:
            if not probe:
                raise
            self.slots.pop(True).close()
            self.skip_probe = True
            self.stats['probe_fallback'] = 'VRAM budget'
            self.monitor.guard()
            return None

    def close(self):
        for slot in self.slots.values():
            self.stack.callback(slot.close)
        self.slots.clear()
        try:
            self.stack.close()
        except Exception as exc:
            self.stats['cleanup_error'] = str(exc)[:160]
