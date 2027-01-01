"""Windows CPU backend for a fixed SPD operator or a guarded K(T) sequence."""
import ctypes as ct
import sys
from threading import Lock
from time import perf_counter

import numpy as np
from pcbthermal import memory
from pcbthermal.cpu_policy import cpu_profile, native_library_path


# Only the explicitly requested desktop large-board path can cross the
# original validation envelope. Count assembled rows, including dielectrics.
LARGE_MIN_ROWS = 650_000
LARGE_MAX_ROWS = 3_000_000
LARGE_MAX_NNZ = 24_000_000


def supported_size(matrix, *, large=False):
    rows = matrix.shape[0]
    if large and rows >= LARGE_MIN_ROWS:
        return rows <= LARGE_MAX_ROWS and rows <= matrix.nnz <= LARGE_MAX_NNZ
    return 100_000 <= rows <= 700_000 and 0 < matrix.nnz <= 6_000_000


def large_rows_requested(data, rows):
    cfg = data.get('electrical') or {}
    return (cfg.get('large_board_cpu') is True and cfg.get('thermal_mode') == 'smart'
            and cfg.get('action', 'coupled') == 'coupled'
            and 'fast_pulse_cpu' not in (cfg.get('cpu_opt_out') or ())
            and rows >= LARGE_MIN_ROWS)


def large_requested(data, matrix):
    return matrix is not None and large_rows_requested(data, matrix.shape[0])


def keep_pulse_grid(data, solver, rows, reference_rows):
    """Protect automatic stepping when a dense smart grid still saves board DOF.

    This is a mesh decision only. The assembled nnz, library and CPU admission
    checks in prefer_large_pulse must still run before recommending AMGCL.
    """
    cfg = data.get('electrical') or {}
    return (data.get('runMode') == 'pulse' and solver in ('cg', 'auto')
            and cfg.get('transient_backend', 'cpu') == 'cpu'
            and cfg.get('auto_time_step') is True and not cfg.get('quadtree_gpu')
            and large_rows_requested(data, rows)
            and rows <= LARGE_MAX_ROWS and rows < reference_rows)


def prefer_large_pulse(data, matrix, *, detail=None, block_border=0):
    """Auto mode, after assembly. Never override an explicit solver or device."""
    cfg = data.get('electrical') or {}
    if detail is not None:
        detail.pop('auto_cpu_skip', None)
        detail.pop('auto_cpu_limit', None)
    if (data.get('runMode') != 'pulse' or cfg.get('transient_backend', 'cpu') != 'cpu'
            or not large_requested(data, matrix)):
        return False

    def skipped(code):
        # Record the result of this admission attempt. A second check, for
        # example after allocating a direct factor, can see a different budget.
        if detail is not None:
            detail['auto_cpu_skip'] = code
        return False
    if cfg.get('quadtree_gpu'):
        return skipped('gpu_requested')
    if cfg.get('auto_time_step') is not True:
        return skipped('manual_time_step')
    if not supported_size(matrix, large=True):
        return skipped('large_operator_size')
    from pcbthermal.cpu_policy import large_board_threads
    cpu = cpu_profile()
    if not large_board_threads(cpu):
        if detail is not None:
            detail['auto_cpu_limit'] = cpu.get('reason', 'unknown_topology')
        return skipped('cpu_thread_limit')
    if not memory.check_desktop_growth('amg_auto', setup_growth(matrix, block=bool(block_border)))[0]:
        return skipped('memory_budget')
    try:
        lib = _load_library()
        if not all(hasattr(lib, name) for name in ('solve_current', 'solve_diagonal_short', 'last_kernel_threads')):
            return skipped('old_library')
        if block_border and not hasattr(lib, 'solve_border_current'):
            return skipped('old_library')
        return True
    except (ImportError, OSError, AttributeError, ValueError):
        return skipped('load_failed')


def _bind(lib):
    ptr, integer = ct.c_void_p, ct.c_int
    lib.create.argtypes = [integer, ptr, ptr, ptr, integer]
    lib.create.restype = ptr
    if hasattr(lib, 'create_chebyshev'):
        lib.create_chebyshev.argtypes = lib.create.argtypes
        lib.create_chebyshev.restype = ptr
    lib.solve.argtypes = [ptr, ptr, ptr]
    lib.solve.restype = integer
    if hasattr(lib, 'last_kernel_threads'):
        lib.last_kernel_threads.argtypes = []
        lib.last_kernel_threads.restype = integer
    for name in ('solve_current', 'solve_estimate_current'):
        if hasattr(lib, name):
            method = getattr(lib, name)
            method.argtypes = [ptr, integer, integer, ptr, ptr, ptr, ptr, ptr]
            method.restype = integer
    if hasattr(lib, 'solve_border_current'):
        lib.solve_border_current.argtypes = [ptr, integer, integer, integer, ptr, ptr, ptr, ptr, ptr]
        lib.solve_border_current.restype = integer
    for name in ('solve_diagonal', 'solve_diagonal_short', 'solve_diagonal_steady'):
        if hasattr(lib, name):
            method = getattr(lib, name)
            method.argtypes = [integer, integer, integer, ptr, ptr, ptr, ptr, ptr]
            method.restype = integer
    if _has_diagonal_workspace(lib):
        lib.create_diagonal_workspace.argtypes = [integer, integer]
        lib.create_diagonal_workspace.restype = ptr
        lib.solve_diagonal_workspace.argtypes = [ptr, integer, integer, integer, integer, ptr, ptr, ptr, ptr, ptr]
        lib.solve_diagonal_workspace.restype = integer
        lib.destroy_diagonal_workspace.argtypes = [ptr]
        lib.destroy_diagonal_workspace.restype = None
    lib.destroy.argtypes = [ptr]
    lib.destroy.restype = None
    return lib


def _load_library():
    path = native_library_path('amg_cpu.dll')
    # Restrict dependency search to the DLL directory and System32.
    return _bind(ct.CDLL(str(path), winmode=0x1100))


class ThreadLimitChanged(ValueError):
    """The team chosen for a handle no longer fits the live Windows limit."""
    def __init__(self, requested, profile):
        super().__init__('cpu_thread_limit')
        self.requested = requested
        self.available = profile['threads']
        self.reason = profile.get('reason')


def _check_threads(threads):
    # A native handle fixes its team size at creation. If affinity or an
    # explicit process limit shrinks, let FrozenFactor fall back safely.
    if sys.platform == 'win32':
        profile = cpu_profile()
        if not 1 <= threads <= profile['threads']:
            raise ThreadLimitChanged(threads, profile)


def setup_growth(matrix, *, block=False):
    n, nnz = int(matrix.shape[0]), int(matrix.nnz)
    return 200*nnz + 256*n + (40*nnz + 96*n if block else 0)


def required_bytes(matrix):
    return int(memory.process_rss_bytes() + setup_growth(matrix))


def block_required_bytes(matrix):
    # Extraction of the sparse principal block plus CG's full-size vectors.
    # The high-degree air/wall rows never enter an AMG coarsening product.
    return int(memory.process_rss_bytes() + setup_growth(matrix, block=True))


def _observe_team(lib, stats, method='amg', iterations=None):
    """Count only verified solves and only samples taken in actual PCG work."""
    measure = getattr(lib, 'last_kernel_threads', None)
    if stats is None:
        return
    # last_team_threads on legacy builds sampled validation passes. Do not
    # attribute them to the solver, or use a previous method's sample.
    stats.pop('actual_threads', None)
    if iterations == 0:
        stats['zero_iterations'] = stats.get('zero_iterations', 0) + 1
        return
    if measure is None:
        return
    used = measure()
    if type(used) is int and 1 <= used <= 64:
        stats['team_source'] = 'preconditioner'
        stats['actual_threads'] = used
        stats['min_observed_threads'] = min(used, stats.get('min_observed_threads', used))
        stats['team_samples'] = stats.get('team_samples', 0) + 1
        stats[method + '_threads'] = min(used, stats.get(method + '_threads') or used)
        stats[method + '_samples'] = stats.get(method + '_samples', 0) + 1
        if 'steady_team_samples' in stats:
            stats['main_team_samples'] = stats['team_samples'] - stats['steady_team_samples']
            stats['main_min_observed_threads'] = min(used, stats.get('main_min_observed_threads', used))
            name = 'main_' + method
            stats[name + '_threads'] = min(used, stats.get(name + '_threads', used))
            stats[name + '_samples'] = stats.get(name + '_samples', 0) + 1


class InvalidThermalOperator(ValueError):
    """An invalid SPD operator cannot be repaired by switching CG backends."""


def _validate_storage(matrix):
    """Reject corrupt CSR/CSC before a format conversion or a solver fallback."""
    try:
        matrix.check_format(full_check=True)
    except (ValueError, IndexError, OverflowError) as exc:
        raise InvalidThermalOperator('invalid thermal matrix storage') from exc
    if not matrix.has_canonical_format:
        raise ValueError('expected canonical thermal matrix')


def check_thermal_operator(matrix):
    """Check symmetry at each edge's own scale, including explicit zeros."""
    a = matrix.tocsr()
    if not np.isfinite(a.data).all() or np.any(a.diagonal() <= 0):
        raise InvalidThermalOperator('nonfinite thermal matrix or invalid diagonal')
    mirror = a.T.tocsr()
    if not (np.array_equal(a.indptr, mirror.indptr) and np.array_equal(a.indices, mirror.indices)):
        # Explicit zero on only one side is allowed in assembled sparse sums.
        a = a.copy()
        a.eliminate_zeros()
        mirror.eliminate_zeros()
        if not (np.array_equal(a.indptr, mirror.indptr) and np.array_equal(a.indices, mirror.indices)):
            raise InvalidThermalOperator('asymmetric thermal sparsity')
    for start in range(0, a.nnz, 262144):
        v = a.data[start:start + 262144]
        u = mirror.data[start:start + 262144]
        if not np.array_equal(u, v) and np.any(np.abs(u-v) > 1.e-12 * np.maximum(np.abs(u), np.abs(v))):
            raise InvalidThermalOperator('asymmetric thermal conductance')


def _has_diagonal_workspace(lib):
    return all(hasattr(lib, name) for name in ('create_diagonal_workspace',
               'solve_diagonal_workspace', 'destroy_diagonal_workspace'))


class DiagonalWorkspace:
    """One solve sequence owns the native scratch. Never retain x, rhs or CSR."""
    def __init__(self):
        self._lock = Lock()
        self._handle = self._lib = self._stats = None
        self.nbytes = 0

    def _release(self):
        if self._handle:
            handle, lib, stats = self._handle, self._lib, self._stats
            self._handle = self._lib = self._stats = None
            self.nbytes = 0
            lib.destroy_diagonal_workspace(handle)
            if stats is not None:
                stats['diagonal_workspace_bytes'] = 0
                stats['diagonal_workspace_releases'] = stats.get('diagonal_workspace_releases', 0) + 1

    def close(self):
        with self._lock:
            self._release()

    def __del__(self):
        self._release()

    def _prepare(self, lib, threads, n, stats):
        if self._handle:
            counter = 'diagonal_workspace_reuses'
        else:
            self._lib = lib
            self._handle = lib.create_diagonal_workspace(threads, n)
            if not self._handle:
                self._lib = None
                raise MemoryError('diagonal CG allocation failed')
            self._stats = stats
            self.nbytes = int(40*n)
            counter = 'diagonal_workspace_builds'
        if stats is not None:
            stats[counter] = stats.get(counter, 0) + 1
            stats['diagonal_workspace_bytes'] = self.nbytes
        return self._handle


def _diagonal_growth(matrix):
    # Covers five FP64 vectors, RHS, solution, steady certificate scratch,
    # independent residual and thread runtime even on the first cached call.
    return int(96*matrix.shape[0] + (64 << 20))


def diagonal_required_bytes(matrix):
    return int(memory.process_rss_bytes() + _diagonal_growth(matrix))


def solve_diagonal(matrix, rhs, initial, threads, *, large=False, short=False, stats=None,
                   enclosure=False, steady=False, workspace=None):
    """Multicore PCG with independent steady and transient admission checks."""
    if workspace is None:
        return _solve_diagonal(matrix, rhs, initial, threads, large, short, stats, enclosure, steady, None)
    with workspace._lock:
        try:
            return _solve_diagonal(matrix, rhs, initial, threads, large, short, stats, enclosure, steady, workspace)
        except BaseException:
            workspace._release()
            raise


def _solve_diagonal(matrix, rhs, initial, threads, large, short, stats, enclosure, steady, workspace):
    n = matrix.shape[0]
    # The steady DLL proves exact symmetry before doing any CG work. It can
    # therefore borrow CSC as rows of A.T, with no additional sparse copy.
    # The independent residual below always uses the original operator.
    formats = ('csr', 'csc') if steady else ('csr',)
    if ((steady and short) or matrix.format not in formats or matrix.shape != (n, n) or matrix.dtype != np.float64
            or not supported_size(matrix, large=large) or matrix.nnz < n
            or matrix.indptr.dtype != np.int32 or matrix.indices.dtype != np.int32
            or matrix.indptr.size != n+1 or matrix.indices.size != matrix.nnz
            or matrix.data.size != matrix.nnz or not matrix.has_canonical_format
            or not all(v.ndim == 1 and v.flags.c_contiguous and v.flags.aligned
                       for v in (matrix.indptr, matrix.indices, matrix.data))
            or rhs.shape not in ((n,), (n, 1)) or threads not in ((2, 4, 8) if large else (4, 8))
            or (initial is not None and initial.shape != rhs.shape)):
        raise ValueError('unsupported diagonal operator')
    extra = _diagonal_growth(matrix)
    if workspace is not None:
        if workspace.nbytes != 40*n or workspace._stats is not stats:
            workspace._release()
        extra -= workspace.nbytes
    reclaim = stats is None or not stats.get('diagonal_reclaim_attempted')
    ok, info = memory.check_desktop_growth('diagonal_cg', extra, reclaim=reclaim)
    if stats is not None and info.get('reclaim') is not None:
        stats['diagonal_reclaim_attempted'] = True
    if not ok:
        raise MemoryError('diagonal CG host budget')
    _check_threads(threads)
    _validate_storage(matrix)
    b = np.require(rhs, dtype=np.float64, requirements=['C','A']).reshape(-1)
    x = np.zeros(n) if initial is None else np.array(initial, dtype=np.float64, order='C', copy=True).ravel()
    lib = workspace._lib if workspace is not None and workspace._handle else _load_library()
    args = (threads, n, matrix.nnz, matrix.indptr.ctypes.data, matrix.indices.ctypes.data,
            matrix.data.ctypes.data, b.ctypes.data, x.ctypes.data)
    if workspace is not None and _has_diagonal_workspace(lib):
        handle = workspace._prepare(lib, threads, n, stats)
        it = lib.solve_diagonal_workspace(handle, 2 if steady else 1 if short else 0, *args)
        if it < 0:
            workspace._release()  # before any diagnostic sparse copies
    else:
        if steady:
            solve = lib.solve_diagonal_steady  # never substitute a transient call
        else:
            solve = lib.solve_diagonal_short if short else lib.solve_diagonal
        it = solve(*args)
    if it == -8:
        raise MemoryError('diagonal CG allocation failed')
    if steady and it in (-4, -5, -9):
        if it == -9:
            raise InvalidThermalOperator('前置稳态矩阵无法确认正定，请检查孤立热区和散热路径')
        raise InvalidThermalOperator('前置稳态热导矩阵或载荷未通过多核校验')
    if it == -5:
        # Standalone Jacobi additionally requires *strict* row dominance.
        # A valid, anchored graph may have only weakly dominant rows. If
        # the operator itself is valid, retry this step with the full solver.
        if enclosure:
            # On a rejected full shell the symmetry diagnostic may materialize
            # both a transpose and a zero-pruned copy. Refuse an unsafe check.
            check_bytes = 40*matrix.nnz + 48*n + (64 << 20)
            if not memory.check_desktop_growth('diagonal_validation', check_bytes)[0]:
                raise memory.MemoryGuardError('外壳矩阵对称性复核超出内存预算')
        check_thermal_operator(matrix)
        raise RuntimeError('diagonal CG trial rejected (-5)')
    if not 0 <= it < (40 if short else 5000):
        raise RuntimeError(f'diagonal CG rejected ({it})')
    error = b - matrix @ x
    residual = float(np.linalg.norm(error))
    if not np.isfinite(residual) or residual > 1e-10*(1+np.linalg.norm(b)):
        raise RuntimeError('diagonal CG solution rejected')
    if (enclosure or steady) and abs(error.sum()) > 1e-10*(1+np.linalg.norm(b, 1)):
        raise RuntimeError('diagonal heat balance rejected')
    method = 'pre_steady_diagonal' if steady else 'short' if short else 'diagonal'
    _observe_team(lib, stats, method, it)
    return x.reshape(rhs.shape), it, residual


class FixedAMG:
    def __init__(self, matrix, stats, *, border=0):
        self._lock = Lock()
        self.handle = None
        n = matrix.shape[0]
        self.large = stats.get('large_board') is True
        fixed_block = stats.get('fixed_block') is True and stats.get('step_reuse') is True
        if border and (border not in (1, 3) or not self.large or n <= border or
                       stats.get('block_border') != border or
                       not (fixed_block or stats.get('variable_copper') is True
                            or stats.get('changing_boundary') is True)):
            raise ValueError('invalid enclosure block')
        self.border = border
        if n >= LARGE_MIN_ROWS and not supported_size(matrix, large=self.large):
            raise ValueError('AMGCL matrix size exceeds configured limit')
        if (matrix.shape != (n, n) or matrix.format not in ('csr', 'csc')
                or matrix.dtype != np.float64):
            raise ValueError('expected canonical FP64 CSR/CSC')
        _validate_storage(matrix)
        # Reserve a snapshot and conversion scratch in addition to the PyAMG budget.
        ok, budget = memory.check_desktop_growth('amg_setup', setup_growth(matrix, block=bool(border)))
        if self.large and stats.get('step_reuse') and budget and 'budget_bytes' in budget:
            # Keep the tightest actual admission snapshot in each phase.
            # Do not infer freed pages from handle size or a prior peak RSS.
            phase = 'main' if 'steady_team_samples' in stats else 'steady'
            key = phase + '_setup_budget'
            margin = int(budget['budget_bytes'] - budget.get('required_bytes', 0))
            if key not in stats or margin < stats[key]['margin_bytes']:
                stats[key] = dict(budget, margin_bytes=margin)
        if not ok:
            raise MemoryError('AMGCL host budget')
        self.threads = stats['threads']
        self.stats = stats
        _check_threads(self.threads)
        start = perf_counter()
        self.lib = _load_library()
        if border and not hasattr(self.lib, 'solve_border_current'):
            raise OSError('AMGCL enclosure operator unavailable')
        self.changing = (stats.get('variable_copper') is True or stats.get('changing_boundary') is True
                         or stats.get('step_reuse') is True)
        if self.changing and not border and not hasattr(self.lib, 'solve_current') and (
                stats.get('step_reuse') and not stats.get('variable_copper') and not stats.get('changing_boundary')):
            # Older installations can still use a fresh fixed operator each step.
            stats['step_reuse'] = self.changing = False
        if self.changing and not hasattr(self.lib, 'solve_current'):
            raise OSError('AMGCL current operator unavailable')
        # The fixed path keeps its original mutation guard. In the dynamic
        # path AMGCL owns the reference hierarchy and borrows today's CSR.
        self.matrix = None if self.changing else matrix
        self.saved = None if self.changing else matrix.copy()
        self.order = n
        a = (matrix if self.changing else self.saved).tocsr()
        if (a.indices.dtype != np.int32 or a.indptr.dtype != np.int32
                or not all(v.flags.c_contiguous and v.flags.aligned for v in (a.data, a.indices, a.indptr))):
            raise ValueError('AMGCL matrix validation failed')
        check_thermal_operator(a)
        if border:
            # The SPD principal submatrix includes the diagonal contribution
            # of every air/wall edge. Remove only the coupling columns/rows
            # from setup. Every residual and PCG product uses the full matrix.
            a = a[:-border, :-border].tocsr()
            if (a.indptr.dtype != np.int32 or a.indices.dtype != np.int32
                    or not a.has_canonical_format or not all(
                        v.flags.c_contiguous and v.flags.aligned for v in (a.data, a.indices, a.indptr))):
                raise ValueError('AMGCL enclosure block layout')
        args = n-border, a.indptr.ctypes.data, a.indices.ctypes.data, a.data.ctypes.data, self.threads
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
            # The operator can change with temperature or dt. Only the
            # preconditioner may be reused, never the old matrix product.
            if (n != self.order or matrix.shape != (n, n) or matrix.format not in ('csr', 'csc')
                    or matrix.dtype != np.float64):
                raise ValueError('current operator layout changed')
            _validate_storage(matrix)
            a = matrix.tocsr()
            if (a.indices.dtype != np.int32 or a.indptr.dtype != np.int32
                    or a.indptr.size != n + 1 or not 0 < a.nnz <= (LARGE_MAX_NNZ if self.large else 6_000_000)
                    # The native scan checks the current values, diagonals and
                    # symmetry. Only unbordered reuse needs the original pattern.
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
        norm_b = np.linalg.norm(b)
        estimate = False
        if self.changing:
            if not (b.flags.aligned and x.flags.aligned and x.flags.writeable):
                raise ValueError('invalid current AMGCL vectors')
            args = (n, a.nnz, a.indptr.ctypes.data, a.indices.ctypes.data,
                    a.data.ctypes.data, b.ctypes.data, x.ctypes.data)
            if self.border:
                iterations = self.lib.solve_border_current(self.handle, self.border, *args)
            elif (self.large and self.stats.get('estimate_transient') is True
                  and self.stats.get('step_reuse') is True and norm_b >= .002
                  and hasattr(self.lib, 'solve_estimate_current')):
                # Limit the relaxed absolute stopping floor to at most
                # 1e-8 of this load. Both independent acceptance gates remain.
                iterations = self.lib.solve_estimate_current(self.handle, *args)
                estimate = True
            else:
                iterations = self.lib.solve_current(self.handle, *args)
        else:
            iterations = self.lib.solve(self.handle, b.ctypes.data, x.ctypes.data)
        if iterations == -8:
            raise MemoryError('AMGCL current solve allocation failed')
        # The unbordered path also returns -4 on a valid sparsity change.
        # The block kernel accepts changed sparsity, so here -4 means a
        # broken row layout (including an empty row with no positive diagonal).
        if iterations == -5 or (self.border and iterations == -4):
            raise InvalidThermalOperator('invalid current thermal operator')
        if iterations < 0:
            raise RuntimeError(f'AMGCL solve rejected ({iterations})')
        ax = matrix @ x
        residual = float(np.linalg.norm(b-ax))
        if (not 0 <= iterations < 5000 or not np.isfinite(x).all() or not np.isfinite(residual)
                or residual > 1e-10*(1+norm_b)):
            raise RuntimeError(f'AMGCL solution rejected ({iterations}, {residual:.3g} W)')
        _observe_team(self.lib, self.stats, 'amg', iterations)
        if self.border:
            self.stats['block_calls'] = self.stats.get('block_calls', 0) + 1
        if estimate:
            self.stats['estimate_calls'] = self.stats.get('estimate_calls', 0) + 1
        return x.reshape(rhs.shape), iterations, residual, ax

    def close(self):
        with self._lock:
            handle, self.handle = self.handle, None
            if handle:
                self.lib.destroy(handle)
