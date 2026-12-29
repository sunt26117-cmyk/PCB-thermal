"""Optional Windows cuDSS 0.7.1 / CUDA 12 FP64 transient solver.

Imported lazily on native x64 only. One owner thread for CUDA, one read-only
NVML sampler. Global free memory is a conservative signal, not a hard quota.
"""
import ctypes as ct
import os
import re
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
MARGIN = 128 * MIB
PREFLIGHT = 1200 * MIB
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
    check(root.is_absolute() and not root.as_posix().startswith('//'),
          'cuDSS runtime not installed: CUDA root requires an absolute local path')
    # Resolve junctions as well as file links before registering DLL search
    # directories. Never pass the original unchecked paths to the loader.
    root = root.resolve()
    check(not root.as_posix().startswith('//'), 'CUDA root resolves to a network path')
    paths = [(root / name).resolve() for name in LIBS]
    check(all(p.is_relative_to(root) for p in paths), 'CUDA DLL resolves outside the trusted root')
    check(all(p.is_file() for p in paths), 'cuDSS runtime not installed')
    return paths


def vram_limits(total_bytes, free_bytes):
    """Return (reserve, maximum observed increase) in bytes, before the margin."""
    check(0 <= free_bytes <= total_bytes and 0 < total_bytes < 2**64-1, 'invalid NVML sample')
    # Round up to a nominal GiB so an 8 GiB board with some driver-reserved
    # memory retains the full 3 GiB reserve. Never spend more than 2 GiB.
    # Compute from the same whole MiB values recorded in the run report.
    total_mib, free_mib = total_bytes // MIB, free_bytes // MIB
    gib = (total_mib + 1023) // 1024
    reserve = min(RESERVE, max(1536*MIB, gib*384*MIB))
    budget = min(BUDGET, (total_mib*3//8)*MIB, max(0, free_mib*MIB - reserve))
    return reserve, budget


class _PciInfo(ct.Structure):
    """nvmlPciInfo_t for nvmlDeviceGetPciInfo_v3 (includes the legacy ID)."""
    _fields_ = [('busIdLegacy', ct.c_char * 16), ('domain', ct.c_uint),
                ('bus', ct.c_uint), ('device', ct.c_uint), ('pciDeviceId', ct.c_uint),
                ('pciSubSystemId', ct.c_uint), ('busId', ct.c_char * 32)]


def _pci_id(value):
    # CUDA uses four domain digits, NVML may use eight. Retain the PCI function.
    value = value.lower()
    check(re.fullmatch(r'(?:0000)?[0-9a-f]{4}:[0-9a-f]{2}:[01][0-9a-f]\.[0-7]', value),
          'invalid GPU PCI bus ID')
    return value[-12:]


def nvml_handle(nv, pci_bus_id):
    """Resolve a physical device, then independently verify NVML's returned ID."""
    bus = _pci_id(pci_bus_id)
    handle = P()
    call(nv.nvmlDeviceGetHandleByPciBusId_v2, bus.encode('ascii'), ref(handle))
    check(handle.value, 'missing NVML handle')
    info = _PciInfo()
    call(nv.nvmlDeviceGetPciInfo_v3, handle, ref(info))
    check(_pci_id(info.busId.decode('ascii')) == bus, 'NVML/CUDA PCI mismatch')
    return handle


def _cuda_bus(cu, index):
    buf = ct.create_string_buffer(32)
    call(cu.cudaDeviceGetPCIBusId, buf, len(buf), index)
    return _pci_id(buf.value.decode('ascii'))


def _memory(nv, handle):
    mem = (ct.c_uint64 * 3)()  # nvmlMemory_t: total, free, used
    call(nv.nvmlDeviceGetMemoryInfo, handle, ref(mem))
    check(0 <= mem[1] <= mem[0] and mem[0] > 0, 'invalid NVML sample')
    return mem[0], mem[1]


def _select_device(cu, nv, stats):
    # Let CUDA enumerate logical ordinals, including reordered or UUID-based
    # CUDA_VISIBLE_DEVICES masks. NVML ordinal order can be entirely different.
    count = I()
    call(cu.cudaGetDeviceCount, ref(count))
    requested = os.getenv('PCB_THERMAL_GPU_DEVICE')
    rows = []
    stats.update(visible_devices=count.value, device_candidates=rows,
                 device_selection='auto' if requested is None else 'explicit')
    check(count.value > 0, 'no visible CUDA device')
    if requested is not None:
        requested = requested.strip()
        check(requested.isascii() and requested.isdecimal() and int(requested) < count.value,
              'PCB_THERMAL_GPU_DEVICE must be a visible CUDA ordinal')
        requested = int(requested)
    for index in range(count.value):
        row = dict(device_index=index)
        rows.append(row)
        try:
            row['device_pci_bus_id'] = _cuda_bus(cu, index)
        except (RuntimeError, UnicodeError) as exc:
            row['reason'] = str(exc)
    buses = [row.get('device_pci_bus_id') for row in rows]
    choices = []
    for row in rows:
        index = row['device_index']
        if requested is not None and index != requested:
            row['reason'] = 'not requested'
            continue
        if 'reason' in row:
            continue
        try:
            bus = row['device_pci_bus_id']
            check(buses.count(bus) == 1, 'ambiguous CUDA PCI bus ID')
            handle = nvml_handle(nv, bus)
            # A physical GPU's free memory cannot stand in for a MIG slice.
            mig = getattr(nv, 'nvmlDeviceGetMigMode', None)
            check(mig is not None, 'NVML MIG query unavailable')
            current, pending = ct.c_uint(1), ct.c_uint()
            code = mig(handle, ref(current), ref(pending))
            # 3 is NVML_ERROR_NOT_SUPPORTED. Missing or failed queries
            # cannot certify that a visible device owns the physical VRAM.
            check(code == 3 or (code == 0 and not current.value), 'unverified or active MIG mode')
            total, free = _memory(nv, handle)
            reserve, budget = vram_limits(total, free)
            name = ct.create_string_buffer(128)
            if nv.nvmlDeviceGetName(handle, name, len(name)) != 0:
                name.value = b''
            row.update(device_name=name.value.decode('utf8', 'replace') or 'NVIDIA GPU',
                       total_mib=total//MIB, start_free_mib=free//MIB,
                       reserve_mib=reserve//MIB, budget_mib=budget//MIB)
            if budget < PREFLIGHT + MARGIN:
                row['reason'] = 'insufficient VRAM headroom'
                continue
            choices.append(((budget, free, total, -index), row, handle))
        except (RuntimeError, UnicodeError) as exc:
            row['reason'] = str(exc)
    if not choices:
        errors = [r['reason'] for r in rows if r['reason'] != 'not requested']
        if 'insufficient VRAM headroom' in errors:
            raise NoRoom('insufficient VRAM headroom')
        raise RuntimeError(errors[0])
    (budget, free, total, _), selected, handle = max(choices, key=lambda match: match[0])
    stats.update(selected)
    stats['device_reason'] = ('PCB_THERMAL_GPU_DEVICE' if requested is not None
                              else 'highest guarded budget, then free and total memory')
    return handle, total, free


class Monitor:
    reserve, budget = RESERVE, BUDGET

    def __init__(self, stats, cu=None):
        self.stats = stats
        self.stop = threading.Event()
        self.failure = None
        self.worker = None
        if cu is None:
            cu = ct.CDLL(str(libraries()[0]))
        self.nv = ct.WinDLL('nvml.dll', winmode=0x800)  # LOAD_LIBRARY_SEARCH_SYSTEM32
        call(self.nv.nvmlInit_v2)
        try:
            self.handle, self.total, self.base = _select_device(cu, self.nv, stats)
            self.low = self.base
            self.reserve, self.budget = vram_limits(self.total, self.base)
            self.guard(PREFLIGHT)
            self.worker = threading.Thread(target=self.watch, daemon=True, name='PCB-NVML')
            self.worker.start()
        except Exception:
            self._shutdown()
            raise

    def sample(self):
        total, free = _memory(self.nv, self.handle)
        check(total == self.total, 'NVML device capacity changed')
        return free

    def observe(self):
        free = self.sample()
        self.low = min(self.low, free)
        check(free >= self.reserve and self.base - free <= self.budget, 'VRAM guard tripped')
        return free

    def watch(self):
        try:
            while not self.stop.wait(.15):
                self.observe()
                self.heartbeat = monotonic()
        except Exception as exc:
            self.failure = str(exc) or 'NVML failed'
        finally:
            # If an NVML query stalls past close()'s timeout, release its
            # shared library reference when it does finally return.
            self.stop.wait()
            self._shutdown()

    def _shutdown(self):
        try:
            call(self.nv.nvmlShutdown)
        except Exception as exc:
            self.stats['cleanup_error'] = str(exc)[:160]

    def guard(self, extra=0):
        started = monotonic()
        if self.worker is None:
            self.heartbeat = started
        check(not self.failure, self.failure)
        check(started - self.heartbeat < 2., 'stale NVML monitor')
        free = self.observe()
        # This direct sample can outlive the sampler heartbeat if a native
        # driver call stalls. Recheck before authorising another allocation.
        check(not self.failure, self.failure)
        check(monotonic() - min(started, self.heartbeat) < 2., 'stale NVML monitor')
        if (free - extra < self.reserve + MARGIN
                or max(0, self.base - free) + extra > self.budget - MARGIN):
            raise NoRoom('insufficient VRAM headroom')

    def close(self):
        self.stop.set()
        self.worker.join(timeout=2.)
        self.stats['min_free_mib'] = self.low // MIB
        self.stats['observed_delta_mib'] = (self.base - self.low + MIB - 1) // MIB
        if self.worker.is_alive():
            self.stats['cleanup_error'] = 'NVML monitor shutdown timed out'


class Slot:
    """One immutable host snapshot and one numeric factor for a fixed pattern."""
    def __init__(self, owner):
        self.owner = owner
        self.cu, self.ds = owner.cu, owner.ds
        self.guard = owner.monitor.guard
        self.stack = ExitStack()
        self.prev = None
        self.extended = owner.stats.get('experimental_extended') is True
        self.upper_mask = None
        self.h, self.cfg, self.data, self.a, self.x, self.b = (P() for _ in range(6))

    def upload(self, arr):
        ptr = P()
        check(arr.flags.c_contiguous, 'non-contiguous GPU buffer')
        self.guard(arr.nbytes)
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
        self.owner.check_device()
        self.guard(64*MIB)
        # Keep a private snapshot even when the caller updates CSR data in place.
        m = matrix.tocsr(copy=True) if self.extended else matrix.tocsc(copy=True)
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
            if self.upper_mask is not None:
                # Canonical CSR and the full pattern comparison above guarantee
                # identical row/column ordering. Gather fresh values for K(T).
                self.copy(self.values, m.data[self.upper_mask])
            else:
                u = sp.triu(m, format='csr')
                u.sort_indices()
                check(u.indices.dtype == u.indptr.dtype == np.int32, 'cuDSS requires int32 indices')
                if first:
                    if self.extended:
                        self.upper_mask = m.indices >= np.repeat(np.arange(n, dtype=np.int32), np.diff(m.indptr))
                        check(np.array_equal(m.data[self.upper_mask], u.data), 'invalid upper triangle order')
                    self.setup(u)
                else:
                    self.copy(self.values, u.data)
            self.guard(128*MIB)
            self.phase(4 if first else 8)
            self.prev = m
            stats['factors'] += 1
            if not first and self.extended:
                stats['refactors'] += 1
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
        self.upper_mask = None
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
            for folder in {p.parent for p in paths}:
                self.stack.enter_context(os.add_dll_directory(str(folder)))
            self.cu, self.lt, self.blas, self.ds = [ct.CDLL(str(p)) for p in paths]
            ver = I()
            call(self.cu.cudaRuntimeGetVersion, ref(ver))
            check(ver.value == 12090, 'expected CUDA runtime 12.9')
            for key, expected in enumerate((0, 7, 1)):
                call(self.ds.cudssGetProperty, key, ref(ver))
                check(ver.value == expected, 'expected cuDSS 0.7.1')
            self.monitor = Monitor(stats, self.cu)
            self.stack.callback(self.monitor.close)
            self.thread = threading.get_ident()
            self.index, self.bus = stats['device_index'], stats['device_pci_bus_id']
            call(self.cu.cudaSetDevice, self.index)
            self.check_device()
            self.monitor.guard(768*MIB)
        except Exception:
            self.close()
            raise
        try:
            import progress
            if progress.is_active():
                progress.emit_now(gpu_pci_bus_id=stats['device_pci_bus_id'],
                                  gpu_device_name=stats['device_name'])
        except Exception:
            pass

    def check_device(self):
        check(threading.get_ident() == self.thread, 'wrong CUDA owner thread')
        active = I()
        call(self.cu.cudaGetDevice, ref(active))
        check(active.value == self.index and _cuda_bus(self.cu, active.value) == self.bus,
              'CUDA selected a different device')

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
