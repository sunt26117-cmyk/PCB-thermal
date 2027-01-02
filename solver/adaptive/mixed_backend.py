"""Checked FP64 linear solves for grounded mixed-mesh electric and heat systems."""
import os
from time import perf_counter
import sys
from weakref import WeakSet

import numpy as np
import scipy.sparse as sp

from pcbthermal import fvm, memory
from pcbthermal.cpu_policy import cpu_profile
from .native_amg import FixedAMG
from .hybrid_mesh import PLAN_NODE_BYTES


_SOLVE_ERRORS = (ImportError, OSError, MemoryError, RuntimeError, ValueError, AttributeError,
                 FloatingPointError, np.linalg.LinAlgError)


def _check_total(stage, required, *, growth=False):
    if growth:
        ok, snapshot = memory.check_desktop_growth('mixed_' + stage, required,
                                                  reclaim=stage in ('assembly', 'matrix', 'cg', 'shell'))
        required = snapshot.get('required_bytes', required)
    else:
        ok, snapshot = memory.check_desktop_budget('mixed_' + stage, required)
    if not ok:
        label = {'assembly':'矩阵组装', 'layer_nodes':'叠层节点', 'matrix':'矩阵检查',
                 'direct':'直接法', 'shell':'外壳耦合', 'gpu_host':'GPU 主机端',
                 'symbolic':'符号分析', 'numeric':'数值分解'}.get(stage, stage)
        limit = snapshot.get('budget_bytes')
        budget = '' if limit is None else f'，预算 {limit/1.e9:.3f} GB'
        raise MemoryError(f'混合网格{label}内存不足（预计 {required/1.e9:.3f} GB{budget}）')


def _budget(stage, extra):
    _check_total(stage, int(extra), growth=True)


def direct_bytes(matrix):
    """Shared admission estimate including fill around package/terminal rows."""
    n = matrix.shape[0]
    if n <= 700000 and matrix.nnz <= 16*n:
        high = np.maximum(np.diff(matrix.indptr).astype(np.float64)-24, 0.)
        return (4096*n*max(1., np.sqrt(n/318320)) +
                96*matrix.nnz + 32*np.dot(high, high))
    return memory.FEM_DIRECT_BYTES*n + 32*matrix.nnz


def _gpu_session(route, stats):
    if (sys.platform != 'win32' or np.dtype(np.intp).itemsize != 8
            or os.getenv('PCB_THERMAL_NATIVE_64BIT') != '1'):
        raise OSError('native Windows x64 required')
    if (os.getenv('PCB_THERMAL_DISABLE_GPU') == '1'
            or os.getenv('CUDA_VISIBLE_DEVICES', 'auto').strip() in ('', '-1')):
        raise OSError('GPU disabled')
    if route == 'amgx':
        from electrical.amgx_backend import Session
        return Session(stats)
    from electrical.cudss_backend import Session
    return Session(stats,acceptance=_mixed_gpu_acceptance)


def _pyamg(matrix):
    from pyamg import ruge_stuben_solver
    from .boundaries import _fixed_v_cycle
    # A stalled coarsening must never invoke a dense coarse inverse.
    sweep = ('gauss_seidel', dict(sweep='symmetric', iterations=2))
    hierarchy = ruge_stuben_solver(matrix, max_levels=12, max_coarse=32, coarse_solver=sweep)
    if hierarchy.operator_complexity() > 4:
        raise ValueError('PyAMG operator complexity exceeds 4')
    return _fixed_v_cycle(hierarchy)


def _checked_matrix(A):
    if not sp.issparse(A) or A.ndim != 2 or A.shape[0] != A.shape[1] or not A.shape[0]:
        raise ValueError('需要非空方形稀疏矩阵')
    if A.dtype.kind not in 'fiu':
        raise ValueError('需要实系数矩阵')
    _budget('matrix', 32*A.nnz + 64*A.shape[0])
    a = sp.csr_matrix(A, dtype=np.float64, copy=True)
    a.check_format(full_check=True)
    a.sum_duplicates()
    a.sort_indices()
    if not np.isfinite(a.data).all() or np.any(a.diagonal() <= 0):
        raise ValueError('混合网格矩阵含无效值或孤立自由度')
    return a


def _checked_rhs(rhs, size):
    b = np.asarray(rhs)
    if b.dtype.kind not in 'fiu' or b.ndim not in (1, 2) or b.shape[0] != size:
        raise ValueError('右端项维度或类型错误')
    b = np.ascontiguousarray(b, dtype=np.float64)
    if not np.isfinite(b).all():
        raise ValueError('右端项含非有限值')
    return b


def _stiff(matrix):
    diagonal = matrix.diagonal()
    return diagonal.max() > 1.e4*np.median(diagonal)


def _valid_solution(x, b):
    return (isinstance(x, np.ndarray) and x.dtype == np.float64 and x.shape == b.shape
            and np.isfinite(x).all())


def _residual(a, b, x, norm_b, *, roundoff=False):
    return _checked_defect(a, b, x, norm_b, roundoff)[:3]


def _checked_defect(a, b, x, norm_b, roundoff):
    """Check the true FP64 residual, including the componentwise SpMV error floor."""
    r = b - a @ x
    absolute = float(np.linalg.norm(r))
    relative = absolute/max(norm_b, 1.e-300)
    if np.isfinite(relative) and relative <= 1.e-9:
        return True, absolute, relative, r
    if not roundoff or not np.isfinite(relative) or relative > 1.e-6:
        return False, absolute, relative, r
    # Nearly coincident CAD boundaries can give an otherwise well-anchored
    # operator 1e6 W/K local coefficients. Test every row against its own
    # FP64 rounding allowance. An unrelated stiff row cannot hide an error.
    magnitude = abs(a) @ abs(x)
    floor = (np.diff(a.indptr)+2)*np.finfo(float).eps*(magnitude+abs(b))
    excess = np.maximum(abs(r)-floor, 0.)
    ok = (np.linalg.norm(excess) <= 1.e-9*norm_b
          and abs(r.sum()) <= 1.e-8 * np.linalg.norm(b, 1))
    return bool(ok), absolute, relative, r


def _mixed_gpu_acceptance(matrix,b,y):
    """Use the existing CPU/mixed precision gate plus signed conservation."""
    ok,absolute,relative,defect=_checked_defect(matrix,b,y,float(np.linalg.norm(b)),_stiff(matrix))
    balance=float(abs(defect.sum()))
    limit=1.e-8*float(np.linalg.norm(b,1))+1.e-12
    passed=bool(ok and np.isfinite(balance) and balance<=limit)
    return passed,dict(absolute=absolute,relative=relative,balance=balance,balance_limit=limit,accepted=passed)


def _same_graph(a, b):
    return (a.shape == b.shape and np.array_equal(a.indptr, b.indptr)
            and np.array_equal(a.indices, b.indices))


class Backend:
    """Own device resources for one run. Pass a previous factor to reuse its graph.

    A factor owns a private immutable operator snapshot. Updating it consumes the
    old factor. A direct factor always belongs to its exact numeric snapshot.
    Defect correction against a temporary operator never updates this snapshot.
    """
    def __init__(self, requested='auto', config=None):
        if requested not in ('auto', 'direct', 'mkl', 'cg', 'amgcl', 'amgx', 'cudss'):
            raise ValueError(f'未知混合网格求解后端 {requested!r}')
        self.requested = requested
        self.config = dict(config or {})
        self.stats = dict(requested=requested)
        if self.config.get('gpu_route_reason') == 'ampacity_amgx_not_ready':
            self.stats.update(requested_preference='amgx',request_reason='ampacity_amgx_not_ready')
        for kind in ('thermal', 'electric'):
            self.stats[kind] = dict(actual=None, calls=0, factors=0, reuses=0, iterations=0,
                                    max_relative_residual=0., max_absolute_residual=0., calls_by_backend={}, fallbacks=[])
        self.stats['thermal'].update(frozen_reuses=0, frozen_corrections=0, frozen_rejections=0)
        # Restrict the cap to a frozen transient operator whose physical
        # solve actually used multiple refinement steps. A failed trial
        # disables it for the remainder of this run.
        self.refine_reference_once = os.getenv('PCB_THERMAL_REFERENCE_REFINE1', '1') != '0'
        self._factors = WeakSet()
        self.unavailable = {}
        self.session = self.gpu_key = None
        # Opt-in only until native GPU lifetime and memory-pressure tests pass.
        self._retain_cudss_slots = self.config.get('retain_cudss_slots') is True
        self._retained_cudss = None
        self._retained_stats = None
        self._retained_details = {}
        self._retained_owners = {}
        self._steady_cache_limit = 0
        self._cached_superlu = self._steady_factor = None

    def begin_steady_cache(self, cached, byte_limit):
        """Scope one optional CPU factor to the final, fixed steady heat solve."""
        if self.requested in ('auto', 'direct'):
            self._steady_cache_limit = byte_limit
            self._cached_superlu = cached if cached is not None and cached[2] <= byte_limit else None

    def take_steady_cache(self):
        """Transfer ownership of a checked SuperLU and its private CSR snapshot."""
        cached, self._steady_factor = self._steady_factor, None
        return cached

    @classmethod
    def from_project(cls, data):
        cfg = data.get('electrical') or {}
        requested = cfg.get('mixed_backend') or data.get('mixed_backend')
        if requested is None:
            solver = cfg.get('adaptive_solver') or (cfg.get('adaptive_mesh') or {}).get('solver')
            device = cfg.get('transient_backend', 'cpu')
            if device == 'gpu' or (device == 'auto' and cfg.get('auto_cudss') is True):
                requested = 'amgx' if cfg.get('quadtree_amgx') else 'cudss'
            elif solver == 'direct':
                requested = 'direct'
            elif solver == 'cg':
                requested = 'amgcl' if cfg.get('fast_pulse_cpu') else 'cg'
            else:
                requested = 'auto'
        return cls(requested, cfg)

    def check_layer_nodes(self, rows):
        _check_total('layer_nodes', PLAN_NODE_BYTES*rows)

    def check_assembly(self, rows, *, layered=False):
        if layered:
            self.check_layer_nodes(rows)
        # Sparse local P1/Q1 stencils, mass, index maps and conversion workspace.
        # The realized nnz determines separate solve/setup budgets after assembly.
        _budget('assembly', 1536*rows)

    def _routes(self, n, *, layered=False, stiff=False):
        if self.requested in ('amgx', 'cudss'):
            routes = [self.requested]
        else:
            routes = []
        if self.requested == 'amgcl' or (
                self.requested == 'auto' and not layered and n > memory.FEM_DIRECT_MAX and sys.platform == 'win32'
                and 'fast_pulse_cpu' not in (self.config.get('cpu_opt_out') or ())):
            routes.append('amgcl')
        if self.requested in ('direct', 'mkl') or (
                (layered or n <= memory.FEM_DIRECT_MAX) and self.requested not in ('cg', 'amgcl')):
            routes.append('direct')
        if (not stiff and self.requested in ('auto', 'cudss', 'amgx') and 'amgcl' not in routes
                and sys.platform == 'win32' and n > memory.FEM_DIRECT_MAX
                and 'fast_pulse_cpu' not in (self.config.get('cpu_opt_out') or ())):
            routes.append('amgcl')
        routes.extend(['pyamg', 'cg'])
        if 'direct' not in routes:
            routes.append('direct')
        return routes

    def factor(self, A, *, kind='thermal', reuse=None):
        if kind not in ('electric', 'thermal'):
            raise ValueError('未知混合网格物理场')
        a = _checked_matrix(A)
        if reuse is not None:
            if not isinstance(reuse, _Factor) or reuse.backend is not self or reuse.kind != kind:
                raise ValueError('混合网格因子不属于当前求解器或物理场')
            if reuse.matrix is not None and _same_graph(reuse.matrix, a):
                if np.array_equal(reuse.matrix.data, a.data):
                    reuse.stats['matrix_matches'] = reuse.stats.get('matrix_matches', 0) + 1
                else:
                    reuse.update(a)
                return reuse
            reuse.close()
        result = _Factor(self, kind, a)
        self._factors.add(result)
        if kind == 'thermal' and self._steady_cache_limit > 0:
            limit, self._steady_cache_limit = self._steady_cache_limit, 0
            cached, self._cached_superlu = self._cached_superlu, None
            if (result.route == 'direct'
                    and not (fvm.USE_PARDISO and a.shape[0] >= fvm.PARDISO_MIN_DOF)):
                result.cache_limit = limit
                if (cached is not None and _same_graph(cached[0], a)
                        and np.array_equal(cached[0].data, a.data)):
                    result.solver = cached[1]
                    result.from_steady_cache = True
        return result

    def _release_gpu(self):
        if self.session is not None:
            session, self.session, self.gpu_key = self.session, None, None
            session.close()

    def _release_retained_cudss(self):
        session, self._retained_cudss = self._retained_cudss, None
        shared, self._retained_stats = self._retained_stats, None
        details = tuple(self._retained_details.values())
        self._retained_details.clear()
        self._retained_owners.clear()
        try:
            if session is not None:
                session.close()
        finally:
            # NVML writes observed peak/minimum free and cleanup diagnostics at
            # session close. Publish these after close without changing gates.
            if shared is not None:
                for detail in details:
                    detail.update(shared)
                if 'observed_delta_mib' in shared:
                    self.stats['retained_peak_observed_delta_mib'] = max(
                        self.stats.get('retained_peak_observed_delta_mib',0),shared['observed_delta_mib'])
                if 'min_free_mib' in shared:
                    self.stats['retained_min_free_mib'] = min(
                        self.stats.get('retained_min_free_mib',shared['min_free_mib']),shared['min_free_mib'])
                if shared.get('cleanup_error'):
                    self.stats.setdefault('retained_cleanup_errors',[]).append(shared['cleanup_error'])

    def _release_factor_gpu(self, factor, *, keep=False):
        if self.gpu_key is factor.gpu_key:
            self._release_gpu()
        if self._retained_owners.get(factor.kind) is factor.gpu_key and not keep:
            # A GPU exception or caller residual rejection invalidates the
            # retained session. Never let a failed slot remain a reference.
            self._release_retained_cudss()

    def _retained_cudss_solve(self, factor, b):
        a, kind = factor.matrix, factor.kind
        n, nnz = a.shape[0], a.nnz
        detail = self._retained_details.get(kind)
        if detail is None:
            detail = dict(main=dict(factors=0, refactors=0, reuse=0, max_l1_W=0.),
                          retained_slots=True)
            self._retained_details[kind] = detail
        factor.stats['gpu'] = detail
        try:
            if self._retained_cudss is None:
                _budget('gpu_host', (768 << 20) + 240*(nnz + n))
                shared = dict(experimental_extended=True,
                              cache_gpu_symmetry=self.config.get('cache_gpu_symmetry') is True)
                self._retained_stats = shared
                self._retained_cudss = _gpu_session('cudss', shared)
                self.stats['retained_gpu_sessions'] = self.stats.get('retained_gpu_sessions', 0) + 1
            session = self._retained_cudss
            other = 'electric' if kind == 'thermal' else 'thermal'

            def evict_other():
                if other not in self._retained_owners:
                    return False
                session.close_named(other)
                self._retained_owners.pop(other)
                self.stats['retained_gpu_evictions'] = self.stats.get('retained_gpu_evictions', 0) + 1
                return True

            if session.named_graph_matches(kind, a):
                # Even a warm call needs the finite CSR snapshot and RHS.
                needed = 32*nnz + 64*n
                self.stats['retained_gpu_graph_hits'] = self.stats.get('retained_gpu_graph_hits', 0) + 1
            else:
                # Retire a mismatched physical graph before charging new setup.
                session.close_named(kind)
                needed = (768 << 20) + 240*(nnz + n)
            try:
                _budget('gpu_host', needed)
            except MemoryError:
                if not evict_other():
                    raise
                _budget('gpu_host', needed)
            main = detail['main']
            before = main['factors']
            self._retained_owners[kind] = factor.gpu_key
            from electrical.cudss_backend import NoRoom
            try:
                x = session.solve_named(kind, a, b, main)
            except NoRoom:
                # Retention is optional. If a second slot cannot fit, evict
                # it and retry the same requested RHS once under the same
                # live GPU checks. No residual or memory guard is relaxed.
                if not evict_other():
                    raise
                _budget('gpu_host', (768 << 20) + 240*(nnz + n))
                x = session.solve_named(kind, a, b, main)
            factor.stats['factors'] += main['factors'] - before
            detail.update(self._retained_stats)
            return x
        except BaseException as exc:
            # Preserve reason and device/monitor diagnostics. No retries
            # using a damaged or incompatible retained numeric factor.
            if self._retained_stats is not None:
                detail.update(self._retained_stats)
            self._release_retained_cudss()
            if isinstance(exc, (OSError, ImportError)):
                self.unavailable['cudss'] = str(exc)
            raise

    def _gpu(self, factor, b):
        route, a = factor.route, factor.matrix
        if route in self.unavailable:
            raise OSError(self.unavailable[route])
        n, nnz = a.shape[0], a.nnz
        large = route == 'amgx' and self.config.get('large_board_amgx') is True
        max_n, max_nnz = (2000000, 16000000) if large else (700000, 6000000)
        if n > max_n or nnz > max_nnz:
            raise ValueError('矩阵超出 GPU 后端容量')
        if route == 'cudss' and self._retain_cudss_slots:
            return self._retained_cudss_solve(factor, b)
        if self.gpu_key is not factor.gpu_key:
            # AMGX has process-global state and accepts a single graph per
            # session. Retire it before switching between thermal/electric.
            self._release_gpu()
            _budget('gpu_host', (768 << 20) + 240*(nnz + n))
            detail = dict(main=dict(factors=0, refactors=0, reuse=0, max_l1_W=0.),
                          experimental_extended=True, large_board_amgx=large,
                          amgx_reuse=self.config.get('amgx_reuse', 'resetup'),
                          cache_gpu_symmetry=self.config.get('cache_gpu_symmetry') is True)
            factor.stats['gpu'] = detail
            try:
                self.session = _gpu_session(route, detail)
            except (OSError, ImportError) as exc:
                self.unavailable[route] = str(exc)
                raise
            self.gpu_key = factor.gpu_key
        main = factor.stats['gpu']['main']
        before = main['factors']
        x = self.session.solve(a, b, False)
        factor.stats['factors'] += main['factors'] - before
        return x

    def close(self):
        for factor in list(self._factors):
            factor.close()
        self._steady_factor = self._cached_superlu = None
        self._release_gpu()
        self._release_retained_cudss()


class MixedShellFactor:
    """Schur solve with three lumped rows or one shared air row for STEP.

    The full matrix is never sent to a sparse direct factorization. Its
    high-degree air and wall nodes would appear to require quadratic fill.
    Keep the ordinary board admission checks, and verify the reconstructed
    solution against all rows. Distributed wall tiles stay in the sparse block.
    """
    def __init__(self, backend, border=3):
        if border not in (1, 3):
            raise ValueError('Invalid mixed enclosure border')
        self.border = border
        self.backend = backend
        self.board = None
        self.matrix = None

    @property
    def route(self):
        return self.board.route if self.board is not None else None

    def retain_linear_stage(self):
        """Carry only a first-choice native symbolic analysis across time steps.

        A failed route must be retried normally on the next stage. In particular
        do not carry a fallback or an iterative preconditioner between stages.
        """
        board = self.board
        if not (board is not None and board.primary_route == board.route == 'direct'
                and isinstance(board.solver, fvm._PardisoFactor)
                and board.solver._use_phases):
            return False
        # Do not hold a cached LU into the next assembly if its presence
        # would already exhaust the normal direct admission budget.
        if not memory.check_desktop_growth('mixed_stage_reuse', board.direct_bytes)[0]:
            stats = board.stats
            stats['stage_cache_drops'] = stats.get('stage_cache_drops', 0) + 1
            return False
        return True

    def close(self):
        if self.board is not None:
            self.board.close()
        self.board = self.matrix = self.response = self.coupling = None

    def prepare(self, matrix):
        a = _checked_matrix(matrix)
        if self.matrix is not None and _same_graph(self.matrix, a) and np.array_equal(self.matrix.data, a.data):
            return
        self.matrix = None
        _budget('shell', 24*a.nnz + 160*a.shape[0])
        n = a.shape[0] - self.border
        self.board = self.backend.factor(a[:n, :n], reuse=self.board)
        b = a[:n, n:].toarray()
        self.coupling = a[n:, :n]
        self.response = np.zeros_like(b)
        for col in range(self.border):
            if np.any(b[:, col]):
                self.response[:, col] = self.board.solve(b[:, col])
        self.small = a[n:, n:].toarray() - self.coupling @ self.response
        self.matrix = a
        self.stiff = _stiff(a)

    def _solve(self, b, initial):
        n = len(b) - self.border
        x = self.board.solve(b[:n], initial=None if initial is None else initial[:n])
        try:
            shell = np.linalg.solve(self.small, b[n:] - self.coupling @ x)
        except np.linalg.LinAlgError as exc:
            raise ValueError('混合板与外壳热网络奇异') from exc
        return np.concatenate((x - self.response @ shell, shell))

    def solve(self, rhs, initial=None):
        b = _checked_rhs(rhs, self.matrix.shape[0])
        if b.ndim == 2:
            return np.column_stack([self.solve(col, None if initial is None else initial[:, i])
                                    for i, col in enumerate(b.T)])
        x = self._solve(b, initial)
        norm = np.linalg.norm(b)
        for correction in range(3):
            ok, residual, relative, defect = _checked_defect(self.matrix, b, x, norm, self.stiff)
            if ok:
                stats = self.board.stats
                stats['shell_solves'] = stats.get('shell_solves', 0) + 1
                stats['shell_max_residual_W'] = max(stats.get('shell_max_residual_W', 0.), residual)
                return x
            if correction < 2 and np.isfinite(residual):
                x += self._solve(defect, None)
            else:
                raise ValueError(f'混合板与外壳完整方程真残差未通过（相对残差 {relative:.3g}）')


class _Factor:
    def __init__(self, backend, kind, matrix):
        self.backend, self.kind, self.matrix = backend, kind, matrix
        self.stats = backend.stats[kind]
        n = matrix.shape[0]
        # The 318,320-DOF four-layer P1/Q1 board used 0.54 GiB with MMD.
        # Apply the board-specific allowance only to comparable sparse stencils.
        sparse_board = n <= 700000 and matrix.nnz <= 16*n
        self.direct_bytes = direct_bytes(matrix)
        self.stiff = _stiff(matrix)
        self.routes = backend._routes(n, layered=sparse_board and n <= 400000, stiff=self.stiff)
        self.primary_route = self.routes[0]
        self.route = self.routes[0]
        self.gpu_key = object()
        self.solver = self.previous_lu = self.preconditioner = None
        self.actual = None
        self.transient_reference = False
        self.from_steady_cache = False
        self.cache_limit = 0

    def update(self, matrix):
        # The native hierarchy (step_reuse) or PyAMG V-cycle acts as an inverse
        # approximation only. CG and residual verification use the new matrix.
        self.from_steady_cache = False
        if self.route == 'direct':
            if isinstance(self.solver, fvm._PardisoFactor):
                self.previous_lu = self.solver
            self.solver = None
        elif self.route == 'pyamg' and self.solver is not None:
            self.solver = None
            self.stats['hierarchy_reuses'] = self.stats.get('hierarchy_reuses', 0) + 1
        elif self.route == 'cg':
            self.solver = None
        elif self.route == 'amgcl' and self.solver is not None and not self.solver.changing:
            self._release()
        self.matrix = matrix
        if self.kind == 'thermal' and self.route == 'direct':
            self.stiff = _stiff(matrix)

    def _release(self, *, keep_cached_gpu=False):
        self.from_steady_cache = False
        self.backend._release_factor_gpu(self, keep=keep_cached_gpu)
        for handle in (self.solver, self.previous_lu):
            if hasattr(handle, 'close'):
                handle.close()
        self.solver = self.previous_lu = self.preconditioner = None

    def close(self):
        self._release(keep_cached_gpu=self.actual == 'cudss' and self.route == 'cudss')
        self.matrix = None

    def __del__(self):
        self.close()

    def _cache_checked_superlu(self):
        limit, self.cache_limit = self.cache_limit, 0
        if not isinstance(self.solver, sp.linalg.SuperLU):
            return
        a = self.matrix
        # nnz is available without materializing L/U. Allow for supernode
        # metadata, permutations and the private CSR. A large factor must
        # fall out of scope before the engine allocates its output frames.
        size = (24*self.solver.nnz + 128*a.shape[0] + (1 << 20)
                + a.data.nbytes + a.indices.nbytes + a.indptr.nbytes)
        if size <= limit and memory.check_desktop_growth('mixed_cache', size)[0]:
            self.backend._steady_factor = a, self.solver, size

    def _direct_factor(self, a):
        try:
            _budget('direct', self.direct_bytes)
        except MemoryError as exc:
            # Only a bounded sparse SPD board may try analysis on its own.
            # Keep the high-degree fill allowance, CSR conversion workspace,
            # and current RSS. No unbudgeted fallback to generic LU.
            n = a.shape[0]
            if (sys.platform != 'win32' or not fvm.USE_PARDISO or not fvm.SYMMETRIC_LU
                    or not fvm.PARDISO_MIN_DOF <= n <= 400000 or a.nnz > 16*n):
                raise
            self.stats['direct_budget_reason'] = str(exc)
        else:
            return fvm.lu_factor(a, reuse=self.previous_lu)

        if self.previous_lu is not None:
            self.previous_lu.close()
            self.previous_lu = None
        symbolic = self.direct_bytes - (4096-1536)*n
        _budget('symbolic', symbolic)

        def guard(peak):
            self.stats['pardiso_peak_bytes'] = int(peak)
            # Even after symbolic analysis, reserve the entire reported
            # peak in addition to resident data, CSR copies and solve vectors.
            _budget('numeric', peak + 32*a.nnz + 128*n)

        return fvm.lu_factor(a, pardiso_guard=guard)

    def _solve(self, b, initial=None):
        route, a = self.route, self.matrix
        n, nnz = a.shape[0], a.nnz
        self.actual = route
        if route in ('amgx', 'cudss'):
            return self.backend._gpu(self, b)
        if self.solver is None:
            if route == 'direct':
                started = perf_counter()
                self.solver = self._direct_factor(a)
                self.stats['numeric_factor_s'] = self.stats.get('numeric_factor_s', 0.) + (perf_counter()-started)
                if self.solver is self.previous_lu and self.solver._use_phases:
                    self.stats['symbolic_reuses'] = self.stats.get('symbolic_reuses', 0) + 1
                self.previous_lu = None
                if self.backend.requested == 'mkl' and not isinstance(self.solver, fvm._PardisoFactor):
                    self.stats['mkl_fallback'] = ('MKL unavailable or disabled' if not fvm.USE_PARDISO
                                                  else 'Pardiso size or numeric admission')
            elif route == 'amgcl':
                stats = self.stats.setdefault('amgcl', dict(setups=0))
                stats.update(threads=cpu_profile()['threads'], step_reuse=True,
                             large_board=n >= 650000, chebyshev=self.backend.config.get('cpu_chebyshev') is True)
                if route in self.backend.unavailable:
                    raise OSError(self.backend.unavailable[route])
                try:
                    self.solver = FixedAMG(a, stats)
                except (OSError, ImportError) as exc:
                    self.backend.unavailable[route] = str(exc)
                    raise
            else:
                from .coupled import JacobiCG
                _budget('cg', 144*n + 16*nnz)
                if route == 'pyamg' and self.preconditioner is None:
                    _budget('pyamg', 160*nnz + 192*n)
                    self.preconditioner = _pyamg(a)
                self.solver = JacobiCG(a, self.preconditioner, maxiter=256 if self.stiff else 5000)
            self.stats['factors'] += 1
        if route == 'direct':
            self.actual = 'pardiso' if isinstance(self.solver, fvm._PardisoFactor) else 'superlu'
            return self.solver.solve(b)
        if route == 'amgcl':
            x, it, _ = self.solver.solve(a, b, initial)
        else:
            before = self.solver.iterations
            x = self.solver.solve(b, initial=initial)
            it = self.solver.iterations - before
        self.stats['iterations'] += int(it)
        return x

    @property
    def _limited_reference(self):
        return (self.kind == 'thermal' and self.transient_reference
                and self.backend.refine_reference_once
                and (getattr(self.solver, 'physical_refinements', None) or 0) > 1)

    def _reference_solve(self, rhs, *, correction=False):
        # Count attempts, including failed solves and retries. A fresh factor
        # solves the unmodified physical problem if a phase 33 call fails.
        self.stats['reference_backsolves'] = self.stats.get('reference_backsolves', 0) + 1
        try:
            return fvm.solve_tagged(self.solver, rhs, 'correction' if correction else 'reference',
                                    thermal_reference_refine1=self._limited_reference)
        except Exception:
            # PyPardisoError inherits directly from Exception.
            return None

    def _correct(self, a, b, x, norm_b, stiff, limit):
        """Apply the reference inverse only to defects of the current system.

        x is private scratch. All residuals, including the first check with
        no backsolve, use the original RHS norm and the current operator.
        """
        previous = np.inf
        for step in range(limit + 1):
            if not _valid_solution(x, b):
                return None
            ok, residual, relative, defect = _checked_defect(a, b, x, norm_b, stiff)
            if ok:
                return x, residual, relative, step
            if step == limit or not np.isfinite(residual) or residual >= .9*previous:
                return None
            previous = residual
            self.stats['frozen_corrections'] = self.stats.get('frozen_corrections', 0) + 1
            delta = self._reference_solve(defect, correction=True)
            if not _valid_solution(delta, b):
                return None
            x += delta

    def try_electric(self, matrix, rhs, initial):
        """Check a unit-current candidate without consuming the reference LU."""
        if self.kind != 'electric' or self.route != 'direct' or self.solver is None:
            return None
        a = _checked_matrix(matrix)
        b = _checked_rhs(rhs, a.shape[0])
        before = self.stats['factors']
        result = None
        if b.ndim == 1 and _same_graph(self.matrix, a) and _valid_solution(initial, b):
            try:
                result = self._correct(a, b, initial.copy(), float(np.linalg.norm(b)), _stiff(a), 2)
            except _SOLVE_ERRORS:
                pass
        if result is None:
            self.stats['frozen_rejections'] = self.stats.get('frozen_rejections', 0) + 1
            return None
        x, residual, relative, count = result
        self.stats['frozen_reuses'] = self.stats.get('frozen_reuses', 0) + 1
        # The old path already skipped refactorization for identical matrices.
        if np.array_equal(a.data, self.matrix.data):
            self.stats['exact_unit_hits'] = self.stats.get('exact_unit_hits', 0) + 1
        if not count:
            self.stats['zero_backsolves'] = self.stats.get('zero_backsolves', 0) + 1
        self._record(False, before, residual, relative)
        return x

    def try_frozen(self, matrix, rhs, initial=None):
        """Try one heat RHS with the reference LU, leaving its exact CSR untouched.

        A poor Picard increment must not force a refactorization. Retry the
        ordinary frozen solve first, then let the caller factor the current A.
        """
        if (self.kind != 'thermal' or self.route != 'direct' or self.solver is None
                or self.from_steady_cache or self.cache_limit):
            return None
        a = _checked_matrix(matrix)
        if not _same_graph(self.matrix, a):
            return None
        if np.array_equal(self.matrix.data, a.data):
            self.stats['matrix_matches'] = self.stats.get('matrix_matches', 0) + 1
            return self.solve(rhs)
        b = _checked_rhs(rhs, a.shape[0])
        if b.ndim == 2 and b.shape[1] != 1:
            return None
        shape, b = b.shape, b.ravel()
        before = self.stats['factors']
        result = None
        try:
            norm_b = float(np.linalg.norm(b))
            stiff = _stiff(a)
            if isinstance(initial, np.ndarray) and initial.shape == (b.size, 1):
                initial = initial[:, 0]
            warm = _valid_solution(initial, b)
            if warm or self._limited_reference:
                if warm:
                    self.stats['increment_trials'] = self.stats.get('increment_trials', 0) + 1
                try:
                    x = initial.copy() if warm else self._reference_solve(b.copy())
                    result = self._correct(a, b, x, norm_b, stiff, 3)
                except _SOLVE_ERRORS:
                    pass
                if warm and result is not None:
                    hist = self.stats.setdefault('increment_backsolves', {})
                    key = str(result[3])
                    hist[key] = hist.get(key, 0) + 1
            if result is None:
                if self._limited_reference:
                    self.backend.refine_reference_once = False
                    self.stats['refinement_resets'] = self.stats.get('refinement_resets', 0) + 1
                x = self._reference_solve(b.copy())
                result = self._correct(a, b, x, norm_b, stiff, 3)
        except _SOLVE_ERRORS:
            return None
        if result is None:
            return None
        x, residual, relative, _ = result
        self.stats['frozen_reuses'] += 1
        self._record(False, before, residual, relative)
        return x.reshape(shape)

    def solve(self, rhs, initial=None):
        if self.matrix is None:
            raise ValueError('混合网格因子已关闭')
        b = _checked_rhs(rhs, self.matrix.shape[0])
        if b.ndim == 2:
            return np.column_stack([self.solve(col, None if initial is None else initial[:, i])
                                    for i, col in enumerate(b.T)]) if b.shape[1] else b.copy()
        norm_b = float(np.linalg.norm(b))
        first_solve = self.actual is None
        failures = []
        while self.routes:
            self.route = self.routes[0]
            before = self.stats['factors']
            try:
                seed = None
                if (initial is not None and self.kind == 'thermal'
                        and self.route in ('amgcl', 'cg', 'pyamg') and norm_b):
                    if np.linalg.norm(b-self.matrix @ initial) < .85*norm_b:
                        seed = initial
                        self.stats['warm_starts'] = self.stats.get('warm_starts', 0)+1
                x = self._solve(b, seed)
                if not _valid_solution(x, b):
                    raise RuntimeError('后端解向量无效')
                ok, residual, relative = _residual(self.matrix, b, x, norm_b, roundoff=self.stiff)
                if not ok and self.route == 'direct':
                    # Reuse the factor to correct the actual requested RHS,
                    # including any loss of accuracy in a stiff terminal row.
                    for _ in range(2):
                        defect = b-self.matrix @ x
                        x += fvm.solve_tagged(self.solver, defect, 'direct_correction')
                        ok, residual, relative = _residual(self.matrix, b, x, norm_b, roundoff=self.stiff)
                        if ok:
                            break
                if not ok:
                    raise RuntimeError(f'FP64 真残差未通过（相对残差 {relative:.3g}）')
            except _SOLVE_ERRORS as exc:
                message = f'{self.route}: {exc}'[:240]
                if message not in self.stats['fallbacks'] and len(self.stats['fallbacks']) < 12:
                    self.stats['fallbacks'].append(message)
                self._release()
                failures.append(message)
                self.routes.pop(0)
                if not self.routes:
                    field = '电网络' if self.kind == 'electric' else '热网络'
                    raise ValueError(f'混合网格{field}求解失败，'+'；'.join(failures)) from exc
                continue
            self._record(first_solve, before, residual, relative)
            return x
        raise ValueError('混合网格后端已耗尽')

    def _record(self, first_solve, before, residual, relative):
        if relative > 1.e-9:
            self.stats['roundoff_limited'] = self.stats.get('roundoff_limited', 0) + 1
        if self.stats['factors'] == before:
            self.stats['reuses'] += 1
        if self.from_steady_cache:
            self.stats['cross_run_reuses'] = 1
            self.from_steady_cache = False
        if self.cache_limit:
            self._cache_checked_superlu()
        # A predictor can have used the same route before the main solver
        # reset the device status. Confirm it on the new factor's first RHS.
        if self.kind == 'thermal' and (first_solve or self.stats['actual'] != self.actual):
            import progress
            if progress.is_active():
                gpu = self.actual in ('amgx', 'cudss')
                progress.emit_now(thermal_mesh=getattr(self.backend, 'mesh_tag', 'mixed'), requested_backend=self.backend.requested,
                                  actual_backend='gpu' if gpu else 'cpu', adaptive_solver=self.actual,
                                  gpu_solver=self.actual if gpu else None,
                                  fallback_reason=next(reversed(self.stats['fallbacks']), None))
        calls = self.stats['calls_by_backend']
        calls[self.actual] = calls.get(self.actual, 0) + 1
        self.stats.update(actual=self.actual, calls=self.stats['calls']+1,
                          max_relative_residual=max(self.stats['max_relative_residual'], relative),
                          max_absolute_residual=max(self.stats['max_absolute_residual'], residual))


