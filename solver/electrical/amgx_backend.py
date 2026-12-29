"""Opt-in Windows x64 AMGX 2.5.0, one device and one fixed CSR graph per pass.

The caller owns admission, host budgets and the final full-operator check.
Use in a solver process. AMGX has process-global callbacks, pools and factories.
"""
import ctypes as ct
from contextlib import ExitStack, contextmanager
import json
import os
from pathlib import Path
import sys
import threading
from time import perf_counter

import numpy as np

from .cudss_backend import I, MIB, Monitor, NoRoom, P, SymmetryIndex, _cuda_bus, call, check, ref


MODE_DDI = 8193  # AMGX_mode_dDDI, include/amgx_config.h (device, double, double, int)
MAX_ITERS = 500
MAX_LEVELS = 32
STANDARD_LIMITS = (700000, 6000000)
LARGE_BOARD_LIMITS = (2000000, 16000000)
DLLS = ('cudart64_12.dll', 'cublasLt64_12.dll', 'cublas64_12.dll',
        'nvJitLink_120_0.dll', 'cusparse64_12.dll', 'cusolver64_11.dll', 'amgxsh.dll')
_EXCLUSIVE = threading.Lock()
_PRINT = ct.CFUNCTYPE(None, P, I)
_LAST_MESSAGE = ''


@_PRINT
def _output(message, size):
    # The desktop worker reserves stdout for its protocol. AMGX retains this
    # function pointer globally, including after AMGX_finalize.
    global _LAST_MESSAGE
    if message and size > 0:
        _LAST_MESSAGE = ct.string_at(message, min(size, 256)).decode('utf8', 'replace').strip()


def _config(mode):
    check(mode in ('rebuild', 'resetup'), 'invalid AMGX reuse policy')
    # A single fixed, symmetric V-cycle per PCG iteration. Keep coarse grids
    # sparse even if aggregation stalls on a weakly connected graph.
    smoother = dict(solver='BLOCK_JACOBI', scope='jacobi', relaxation_factor=0.75,
                    monitor_residual=0, print_solve_stats=0)
    amg = dict(solver='AMG', scope='amg', algorithm='AGGREGATION', selector='SIZE_4',
               max_levels=MAX_LEVELS, cycle='V', max_iters=1, monitor_residual=0,
               smoother=smoother, presweeps=2, postsweeps=2, coarsest_sweeps=8,
               coarse_solver='NOSOLVER', error_scaling=0, print_grid_stats=0,
               structure_reuse_levels=MAX_LEVELS if mode == 'resetup' else 0)
    pcg = dict(solver='PCG', scope='main', preconditioner=amg, monitor_residual=1,
               norm='L2', convergence='RELATIVE_INI', tolerance=1e-13,
               max_iters=MAX_ITERS, print_solve_stats=0)
    # Use return codes. Do not install signal handlers or use AMGX_SAFE_CALL.
    return json.dumps(dict(config_version=2, exception_handling=0, determinism_flag=1,
                           solver=pcg)).encode('ascii')


def large_board_size(n, nnz):
    return n > STANDARD_LIMITS[0] or nnz > STANDARD_LIMITS[1]


def large_board_host_bytes(n, nnz):
    """Additional host working set above the caller's live RSS."""
    return 768*MIB + 240*(n + nnz)


def _setup_bytes(n, nnz, resetup=False):
    if resetup:
        return 192*MIB + 48*nnz + 96*n
    return 320*MIB + 112*nnz + 192*n


def _upload_bytes(n, nnz):
    return 128*MIB + 24*nnz + 32*n


def large_board_vram_bytes(n, nnz):
    """Preflight the initial upload and setup while the graph is still on the host."""
    # The upload workspace has its own phase guard. Charge the CSR and vector
    # staging to setup as potentially live, plus the row-scaled solve work.
    matrix_and_vectors = 24*nnz + 32*n
    return max(_upload_bytes(n, nnz), matrix_and_vectors + _setup_bytes(n, nnz) + 96*n)


def libraries():
    root = Path(os.environ.get('PCB_THERMAL_AMGX_ROOT', ''))
    check(root.is_absolute() and not root.as_posix().startswith('//'),
          'PCB_THERMAL_AMGX_ROOT requires an absolute local directory')
    root = root.resolve(strict=True)
    check(root.is_dir() and not root.as_posix().startswith('//'), 'invalid AMGX directory')
    paths = [(root / name).resolve() for name in DLLS]
    check(all(p == root / name and p.is_file() for name, p in zip(DLLS, paths)),
          'AMGX runtime missing or outside the trusted root')
    if os.name == 'nt':
        kernel = ct.WinDLL('kernel32.dll', winmode=0x800)
        check(kernel.GetDriveTypeW(root.anchor) in (2, 3, 6), 'AMGX requires a local drive')
        # Windows can resolve a dependency by basename from a previous load,
        # before consulting the search flags supplied to LoadLibraryEx.
        kernel.GetModuleHandleW.restype = P
        for path in paths:
            handle = kernel.GetModuleHandleW(path.name)
            if handle:
                buf = ct.create_unicode_buffer(32768)
                length = kernel.GetModuleFileNameW(P(handle), buf, len(buf))
                check(0 < length < len(buf) and Path(buf.value).resolve() == path,
                      'conflicting loaded DLL ' + path.name)
    return paths


def _load():
    check(sys.platform == 'win32' and ct.sizeof(P) == 8
          and os.getenv('PCB_THERMAL_NATIVE_64BIT') == '1', 'native Windows x64 required')
    check(os.getenv('PCB_THERMAL_DISABLE_GPU') != '1', 'GPU disabled')
    paths = libraries()
    # LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR | LOAD_LIBRARY_SEARCH_SYSTEM32.
    # Neither PATH nor the application/working directory is a search root.
    cu, api = (ct.CDLL(str(path), winmode=0x900) for path in (paths[0], paths[-1]))
    pint, phandle, string = ct.POINTER(I), ct.POINTER(P), ct.c_char_p
    signatures = dict(
        get_api_version=(pint, pint), get_build_info_strings=(ct.POINTER(string),)*3,
        register_print_callback=(_PRINT,), initialize=(), finalize=(),
        config_create=(phandle, string), config_destroy=(P,),
        resources_create=(phandle, P, P, I, pint), resources_destroy=(P,),
        matrix_create=(phandle, P, I), matrix_destroy=(P,),
        matrix_upload_all=(P, I, I, I, I, P, P, P, P),
        matrix_replace_coefficients=(P, I, I, P, P),
        vector_create=(phandle, P, I), vector_destroy=(P,),
        vector_upload=(P, I, I, P), vector_set_zero=(P, I, I), vector_download=(P, P),
        solver_create=(phandle, P, I, P), solver_destroy=(P,),
        solver_setup=(P, P), solver_resetup=(P, P), solver_solve_with_0_initial_guess=(P, P, P),
        solver_get_status=(P, pint), solver_get_iterations_number=(P, pint))
    for name, args in signatures.items():
        function = getattr(api, 'AMGX_' + name)
        function.argtypes, function.restype = args, I
    return cu, api


class Session:
    def __init__(self, stats):
        self.stats = stats
        self.mode = stats.setdefault('amgx_reuse', 'resetup')
        self.large_board = stats.get('large_board_amgx') is True
        self.limits = LARGE_BOARD_LIMITS if self.large_board else STANDARD_LIMITS
        config = _config(self.mode)
        self.main = stats['main']
        self.symmetry = SymmetryIndex(stats)
        self.main.update(setups=0, resetups=0, iterations=0, max_iterations=0, refinements=0,
                         matrix_upload_seconds=0., replace_seconds=0., setup_seconds=0.,
                         resetup_seconds=0., vector_upload_seconds=0., solve_seconds=0.,
                         download_seconds=0., residual_seconds=0.)
        self.stack = ExitStack()
        self.prev = None
        self.updating = False
        self.thread = threading.get_ident()
        self.closed = False
        check(_EXCLUSIVE.acquire(blocking=False), 'AMGX session already active')
        self.stack.callback(_EXCLUSIVE.release)
        try:
            start = perf_counter()
            self.cu, self.api = _load()
            runtime, major, minor = I(), I(), I()
            version, date, time = ct.c_char_p(), ct.c_char_p(), ct.c_char_p()
            call(self.cu.cudaRuntimeGetVersion, ref(runtime))
            check(runtime.value == 12090, 'expected CUDA runtime 12.9')
            self._call('get_api_version', ref(major), ref(minor))
            self._call('get_build_info_strings', ref(version), ref(date), ref(time))
            check((major.value, minor.value, version.value) == (1, 0, b'2.5.0'),
                  'expected AMGX 2.5.0 and C API 1.0')
            stats.update(amgx_version=version.value.decode(), amgx_mode='dDDI')
            self.monitor = Monitor(stats, self.cu)
            self.stack.callback(self.monitor.close)
            self.index, self.bus = stats['device_index'], stats['device_pci_bus_id']
            call(self.cu.cudaSetDevice, self.index)
            self._guard(768*MIB)
            self._call('register_print_callback', _output)
            self._call('initialize')
            self.stack.callback(self._call, 'finalize')
            cfg = self._create('config', config)
            self._guard(512*MIB)
            res = self._create('resources', cfg, None, 1, ref(I(self.index)))
            self._guard(128*MIB)
            self.a = self._create('matrix', res, MODE_DDI)
            self.b = self._create('vector', res, MODE_DDI)
            self.x = self._create('vector', res, MODE_DDI)
            self.solver = self._create('solver', res, MODE_DDI, cfg)
            self._guard()
            stats['amgx_init_seconds'] = perf_counter() - start
        except BaseException:
            self.close()
            raise

    def _call(self, name, *args):
        global _LAST_MESSAGE
        _LAST_MESSAGE = ''
        code = getattr(self.api, 'AMGX_' + name)(*args)
        if code:
            raise RuntimeError(f'AMGX_{name} returned {code} {_LAST_MESSAGE}'.strip())

    def _create(self, kind, *args):
        handle = P()
        try:
            self._call(kind + '_create', ref(handle), *args)
        except BaseException:
            # AMGX 2.5 config_create publishes a managed handle before parsing.
            # Unwind it before finalize without masking the original parse error.
            if kind == 'config' and handle.value:
                self.stack.callback(self._call, 'config_destroy', handle)
            raise
        check(handle.value, 'missing AMGX ' + kind)
        self.stack.callback(self._call, kind + '_destroy', handle)
        return handle

    def _guard(self, extra=0):
        check(not self.closed and self.thread == threading.get_ident(), 'invalid AMGX owner')
        active = I()
        call(self.cu.cudaGetDevice, ref(active))
        check(active.value == self.index and _cuda_bus(self.cu, active.value) == self.bus,
              'AMGX CUDA device changed')
        self.monitor.guard(extra)

    def _preflight_large(self, phase, extra):
        self.stats['amgx_large_vram_required_bytes'] = max(
            extra, self.stats.get('amgx_large_vram_required_bytes', 0))
        try:
            self._guard(extra)
        except NoRoom as exc:
            planned_mib = (extra + MIB - 1) // MIB
            self.stats['amgx_large_vram_rejection'] = dict(phase=phase, required_bytes=extra)
            raise NoRoom(f'AMGX large-board {phase} preflight needs {planned_mib} MiB: {exc}') from exc

    @contextmanager
    def _phase(self, name, extra):
        self._guard(extra)
        start = perf_counter()
        try:
            yield
            call(self.cu.cudaDeviceSynchronize)
        finally:
            self.main[name + '_seconds'] += perf_counter() - start
        self._guard()

    def _update(self, matrix, large):
        # An interrupted replacement may have updated the device matrix even
        # when the hierarchy could not be refreshed. Never reuse that pair.
        check(not self.updating, 'incomplete AMGX update')
        m = matrix.tocsr(copy=True)
        m.check_format(full_check=True)
        m.sum_duplicates()
        m.sort_indices()
        n = m.shape[0]
        check(m.indices.dtype == m.indptr.dtype == np.int32 and 0 < m.nnz <= self.limits[1],
              'invalid AMGX int32 CSR')
        check(np.isfinite(m.data).all(), 'invalid AMGX matrix values')
        first = self.prev is None
        if not first:
            check(m.shape == self.prev.shape and np.array_equal(m.indptr, self.prev.indptr)
                  and np.array_equal(m.indices, self.prev.indices), 'matrix pattern changed')
            if np.array_equal(m.data, self.prev.data):
                self.main['reuse'] += 1
                return
        self.symmetry.check(m, self.main)
        check(all(a.flags.c_contiguous for a in (m.indptr, m.indices, m.data)), 'invalid CSR layout')
        resetup = not first and self.mode == 'resetup'
        setup_bytes = _setup_bytes(n, m.nnz, resetup)
        if large and not first:
            replacement_bytes = m.data.nbytes
            self._preflight_large('resetup' if resetup else 'rebuild',
                                  max(64*MIB + replacement_bytes, setup_bytes + replacement_bytes + 96*n))
        self.updating = True
        if first:
            with self._phase('matrix_upload', _upload_bytes(n, m.nnz)):
                self._call('matrix_upload_all', self.a, n, m.nnz, 1, 1, P(m.indptr.ctypes.data),
                           P(m.indices.ctypes.data), P(m.data.ctypes.data), None)
        else:
            with self._phase('replace', 64*MIB + m.data.nbytes):
                self._call('matrix_replace_coefficients', self.a, n, m.nnz, P(m.data.ctypes.data), None)
        # AMGX 2.5.0 has no cuDSS-style peak query. Budget working matrices
        # and vectors before the native call, and sample throughout with NVML.
        # structure_reuse_levels=0 makes solver_setup discard the old hierarchy.
        if not resetup:
            with self._phase('setup', setup_bytes):
                self._call('solver_setup', self.solver, self.a)
            self.main['setups'] += 1
        else:
            with self._phase('resetup', setup_bytes):
                self._call('solver_resetup', self.solver, self.a)
            self.main['resetups'] += 1
        self.prev = m
        self.updating = False
        self.main['factors'] += 1
        if not first:
            self.main['refactors'] += 1

    def _solve_zero(self, rhs):
        n = len(rhs)
        with self._phase('vector_upload', 64*MIB + n*16):
            self._call('vector_upload', self.b, n, 1, P(rhs.ctypes.data))
            self._call('vector_set_zero', self.x, n, 1)
        status, count = I(-1), I(-1)
        with self._phase('solve', 128*MIB + n*96):
            self._call('solver_solve_with_0_initial_guess', self.solver, self.b, self.x)
            self._call('solver_get_status', self.solver, ref(status))
            self._call('solver_get_iterations_number', self.solver, ref(count))
        check(0 <= count.value <= MAX_ITERS, 'invalid AMGX iteration count')
        self.main['iterations'] += count.value
        self.main['max_iterations'] = max(self.main['max_iterations'], count.value)
        check(status.value == 0, f'AMGX status {status.value} after {count.value} iterations')
        answer = np.empty(n, dtype=np.float64)
        with self._phase('download', 0):
            self._call('vector_download', self.x, P(answer.ctypes.data))
        check(np.isfinite(answer).all(), 'nonfinite AMGX solution')
        return answer

    def solve(self, matrix, rhs, probe=False):
        check(not probe, 'AMGX requires a main equation')
        self._guard(64*MIB)
        n, nnz = matrix.shape[0], matrix.nnz
        check(0 < n <= self.limits[0] and 0 < nnz <= self.limits[1], 'outside AMGX matrix size range')
        check(matrix.shape == (n, n) and rhs.shape == (n,)
              and matrix.dtype == rhs.dtype == np.float64 and np.isfinite(rhs).all(),
              'invalid FP64 operands')
        large = large_board_size(n, nnz)
        if large and self.prev is None:
            self._preflight_large('setup', large_board_vram_bytes(n, nnz))
        self._update(matrix, large)
        y = self._solve_zero(np.ascontiguousarray(rhs))
        # PCG tracks a recursive residual. If the full FP64 product disagrees,
        # solve up to two error equations on this very same operator.
        for attempt in range(3):
            start = perf_counter()
            r = rhs - matrix @ y
            error = float(np.linalg.norm(r, 1))
            self.main['residual_seconds'] += perf_counter() - start
            check(np.isfinite(error), 'nonfinite AMGX residual')
            if error < 1e-10:
                self.main['max_l1_W'] = max(self.main['max_l1_W'], error)
                self._guard()
                return y
            if attempt < 2:
                self.main['refinements'] += 1
                y += self._solve_zero(np.ascontiguousarray(r))
        raise RuntimeError(f'AMGX L1 residual rejected ({error:.6g} W)')

    def close(self):
        if self.closed:
            return
        self.closed = True
        self.prev = None
        self.symmetry.pairs = None
        try:
            self.stack.close()
        except Exception as exc:
            self.stats['cleanup_error'] = str(exc)[:160]
