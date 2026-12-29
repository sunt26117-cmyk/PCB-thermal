"""Windows CPU backend for a fixed SPD operator or a guarded K(T) sequence."""
import ctypes as ct
import sys
from threading import Lock
from time import perf_counter

import numpy as np
from pcbthermal import memory
from pcbthermal.cpu_policy import cpu_profile, native_library_path


def _bind(lib):
    ptr, integer = ct.c_void_p, ct.c_int
    lib.create.argtypes = [integer, ptr, ptr, ptr, integer]
    lib.create.restype = ptr
    if hasattr(lib, 'create_chebyshev'):
        lib.create_chebyshev.argtypes = lib.create.argtypes
        lib.create_chebyshev.restype = ptr
    lib.solve.argtypes = [ptr, ptr, ptr]
    lib.solve.restype = integer
    if hasattr(lib, 'solve_current'):
        lib.solve_current.argtypes = [ptr, integer, integer, ptr, ptr, ptr, ptr, ptr]
        lib.solve_current.restype = integer
    if hasattr(lib, 'solve_diagonal'):
        lib.solve_diagonal.argtypes = [integer, integer, integer, ptr, ptr, ptr, ptr, ptr]
        lib.solve_diagonal.restype = integer
    lib.destroy.argtypes = [ptr]
    lib.destroy.restype = None
    return lib


def _load_library():
    path = native_library_path('amg_cpu.dll')
    # Restrict dependency search to the DLL directory and System32.
    return _bind(ct.CDLL(str(path), winmode=0x1100))


def _check_threads(threads):
    # A native handle fixes its team size at creation. If affinity or an
    # explicit process limit shrinks, let FrozenFactor fall back safely.
    if sys.platform == 'win32' and not 1 <= threads <= cpu_profile()['threads']:
        raise ValueError('cpu_thread_limit')


def required_bytes(matrix):
    return int(memory.process_rss_bytes() + 200*matrix.nnz + 256*matrix.shape[0])


def solve_diagonal(matrix, rhs, initial, threads):
    """Multicore PCG without a hierarchy. Only a borrowed transient CSR is admitted."""
    n = matrix.shape[0]
    if (matrix.format != 'csr' or matrix.shape != (n, n) or matrix.dtype != np.float64
            or not 100000 <= n <= 700000 or not n <= matrix.nnz <= 6000000
            or matrix.indptr.dtype != np.int32 or matrix.indices.dtype != np.int32
            or matrix.indptr.size != n+1 or matrix.indices.size != matrix.nnz
            or matrix.data.size != matrix.nnz or not matrix.has_canonical_format
            or not all(v.ndim == 1 and v.flags.c_contiguous and v.flags.aligned
                       for v in (matrix.indptr, matrix.indices, matrix.data))
            or rhs.shape not in ((n,), (n, 1)) or threads not in (4, 8)
            or (initial is not None and initial.shape != rhs.shape)):
        raise ValueError('unsupported transient diagonal operator')
    # 5 native FP64 vectors, RHS, solution, true residual and thread runtime.
    required = memory.process_rss_bytes() + 96*n + (64 << 20)
    if not memory.check_desktop_budget('diagonal_cg', required)[0]:
        raise MemoryError('diagonal CG host budget')
    _check_threads(threads)
    matrix.check_format(full_check=True)
    b = np.require(rhs, dtype=np.float64, requirements=['C','A']).reshape(-1)
    x = np.zeros(n) if initial is None else np.array(initial, dtype=np.float64, order='C', copy=True).ravel()
    it = _load_library().solve_diagonal(threads, n, matrix.nnz, matrix.indptr.ctypes.data,
                                        matrix.indices.ctypes.data, matrix.data.ctypes.data,
                                        b.ctypes.data, x.ctypes.data)
    if it == -8:
        raise MemoryError('diagonal CG allocation failed')
    if not 0 <= it < 5000:
        raise RuntimeError(f'diagonal CG rejected ({it})')
    residual = float(np.linalg.norm(b - matrix @ x))
    if not np.isfinite(residual) or residual > 1e-10*(1+np.linalg.norm(b)):
        raise RuntimeError('diagonal CG solution rejected')
    return x.reshape(rhs.shape), it, residual


class FixedAMG:
    def __init__(self, matrix, stats):
        self._lock = Lock()
        self.handle = None
        n = matrix.shape[0]
        if (matrix.shape != (n, n) or matrix.format not in ('csr', 'csc')
                or matrix.dtype != np.float64 or not matrix.has_canonical_format):
            raise ValueError('expected canonical FP64 CSR/CSC')
        # Reserve a snapshot and conversion scratch in addition to the PyAMG budget.
        required = required_bytes(matrix)
        ok, _ = memory.check_desktop_budget('amg_setup', required)
        if not ok:
            raise MemoryError('AMGCL host budget')
        self.threads = stats['threads']
        _check_threads(self.threads)
        start = perf_counter()
        self.lib = _load_library()
        self.changing = stats.get('variable_copper') is True
        if self.changing and not hasattr(self.lib, 'solve_current'):
            raise OSError('AMGCL current operator unavailable')
        # The fixed path keeps its original mutation guard. In the dynamic
        # path AMGCL owns the reference hierarchy and borrows today's CSR.
        self.matrix = None if self.changing else matrix
        self.saved = None if self.changing else matrix.copy()
        self.order = n
        a = (matrix if self.changing else self.saved).tocsr()
        a.check_format(full_check=True)
        if (a.indices.dtype != np.int32 or a.indptr.dtype != np.int32
                or not all(v.flags.c_contiguous and v.flags.aligned for v in (a.data, a.indices, a.indptr))
                or not np.isfinite(a.data).all() or a.diagonal().min() <= 0
                or abs(a-a.T).max() > 1e-12*abs(a).max()):
            raise ValueError('AMGCL matrix validation failed')
        args = n, a.indptr.ctypes.data, a.indices.ctypes.data, a.data.ctypes.data, self.threads
        if stats.get('chebyshev') and not stats.get('chebyshev_fallback'):
            create = getattr(self.lib, 'create_chebyshev', None)
            if create is not None:
                self.handle = create(*args)
            if self.handle:
                stats['chebyshev_setups'] = stats.get('chebyshev_setups', 0) + 1
            else:
                stats['chebyshev_fallback'] = 'hierarchy rejected' if create else 'older DLL'
        if not self.handle:
            self.handle = self.lib.create(*args)
        if not self.handle:
            raise RuntimeError('AMGCL hierarchy rejected')
        self.setup_s = perf_counter()-start
        stats['setups'] += 1

    def solve(self, matrix, rhs, initial):
        return self.solve_with_image(matrix, rhs, initial)[:3]

    def solve_with_image(self, matrix, rhs, initial):
        """Serialize ctypes calls with destroy, including the interval without the GIL."""
        with self._lock:
            if not self.handle:
                raise RuntimeError('AMGCL factor closed')
            _check_threads(self.threads)
            return self._solve_with_image(matrix, rhs, initial)

    def _solve_with_image(self, matrix, rhs, initial):
        n = matrix.shape[0]
        if self.changing:
            # This dispatch is limited to the anchored unbordered thermal
            # network. A new dt/weight constructs a new FrozenFactor.
            if (n != self.order or matrix.shape != (n, n) or matrix.format not in ('csr', 'csc')
                    or matrix.dtype != np.float64 or not matrix.has_canonical_format):
                raise ValueError('current operator layout changed')
            a = matrix.tocsr()
            a.check_format(full_check=True)
            if (a.indices.dtype != np.int32 or a.indptr.dtype != np.int32
                    or a.indptr.size != n + 1 or not 0 < a.nnz <= 6000000
                    # The native scan checks exact structure against the initial
                    # CSR, finite entries, diagonal and symmetry without A-A.T.
                    or a.data.size != a.nnz or a.indices.size != a.nnz
                    or not all(v.flags.c_contiguous and v.flags.aligned for v in (a.data, a.indices, a.indptr))):
                raise ValueError('invalid current thermal operator')
        elif matrix is not self.matrix or not all(
                np.array_equal(getattr(matrix, k), getattr(self.saved, k))
                for k in ('indptr', 'indices', 'data')):
            raise ValueError('AMGCL operator changed')
        if rhs.shape not in ((n,), (n, 1)) or (initial is not None and initial.shape != rhs.shape):
            raise ValueError('AMGCL requires one RHS')
        b = np.ascontiguousarray(rhs, dtype=np.float64).reshape(-1)
        x = np.zeros(n) if initial is None else np.array(initial, dtype=np.float64, order='C', copy=True).ravel()
        if not np.isfinite(b).all() or not np.isfinite(x).all():
            raise ValueError('nonfinite AMGCL vector')
        if self.changing:
            if not (b.flags.aligned and x.flags.aligned and x.flags.writeable):
                raise ValueError('invalid current AMGCL vectors')
            iterations = self.lib.solve_current(self.handle, n, a.nnz, a.indptr.ctypes.data,
                                                a.indices.ctypes.data, a.data.ctypes.data,
                                                b.ctypes.data, x.ctypes.data)
        else:
            iterations = self.lib.solve(self.handle, b.ctypes.data, x.ctypes.data)
        if iterations == -8:
            raise MemoryError('AMGCL current solve allocation failed')
        if iterations < 0:
            raise RuntimeError(f'AMGCL solve rejected ({iterations})')
        ax = matrix @ x
        residual = float(np.linalg.norm(b-ax))
        if (not 0 <= iterations < 5000 or not np.isfinite(x).all() or not np.isfinite(residual)
                or residual > 1e-10*(1+np.linalg.norm(b))):
            raise RuntimeError(f'AMGCL solution rejected ({iterations}, {residual:.3g} W)')
        return x.reshape(rhs.shape), iterations, residual, ax

    def close(self):
        with self._lock:
            handle, self.handle = self.handle, None
            if handle:
                self.lib.destroy(handle)
