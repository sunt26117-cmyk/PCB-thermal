"""Optional desktop PCG for the linear interior of one thermal window."""
from contextlib import contextmanager, ExitStack
import os
from time import perf_counter

import numpy as np

from pcbthermal import cpu_policy, fvm


_RECOVERABLE = (ImportError, OSError, AttributeError, ValueError, RuntimeError,
                MemoryError, FloatingPointError, np.linalg.LinAlgError)


class _Window:
    def __init__(self, mode, stats):
        self.mode = mode
        self.phase = stats
        self.stage = 0
        self.active = None
        self.scope = ExitStack()
        self.seed = None
        self.disabled = False

    def close(self):
        try:
            if self.active is not None:
                self.active.close()
        finally:
            self.active = None
            self.scope.close()

    def fallback(self, reason):
        self.disabled = True
        self.seed = None
        self.close()
        self.stats['fallback'] = reason
        self.stats['fallbacks'] += 1

    def factor(self, matrix, direct):
        self.close()
        self.stage += 1
        if self.stage == 2:
            # The first transient starts from the interpolated coarse field.
            # Its RHS is unrelated to the preceding steady solution.
            self.seed = None
        if self.disabled:
            return direct(matrix)
        n = int(matrix.shape[0])
        stats = self.stats = self.phase.setdefault('native', dict(
            mode=self.mode, threads=0, calls=0, setups=0, iterations=0,
            warm_starts=0, max_residual_W=0., setup_s=0., solve_s=0.,
            fallbacks=0, max_rows=0))
        stats['max_rows'] = max(stats['max_rows'], n)
        reason = None
        if self.mode == 'direct':
            reason = 'direct'
        elif self.mode == 'auto' and n < 100_000:
            reason = 'below_threshold'
        elif os.environ.get('PCB_THERMAL_NATIVE_64BIT') != '1' or np.dtype(np.intp).itemsize != 8:
            reason = 'non_desktop'
        if reason:
            self.disabled = True
            stats['skipped'] = reason
            return direct(matrix)

        if self.stage == 1:
            stats['threads'] = cpu_policy.large_board_threads(cpu_policy.cpu_profile())
        if stats['threads'] < 2:
            self.fallback('cpu_thread_limit')
            return direct(matrix)
        try:
            from adaptive import native_amg
            from adaptive.boundaries import _amgcl_code
        except (ImportError, OSError):
            self.fallback('native_library')
        if self.disabled:
            return direct(matrix)
        if ((n >= 100_000 and not native_amg.supported_size(matrix, large=True))
                or matrix.nnz > native_amg.LARGE_MAX_NNZ):
            self.disabled = True
            stats['skipped'] = 'unsupported_size'
            return direct(matrix)
        stats['large_board'] = n >= native_amg.LARGE_MIN_ROWS
        start = perf_counter()
        try:
            # FixedAMG validates the CSC, checks its memory budget, and keeps
            # an immutable snapshot. Only one hierarchy is live at a time.
            # Avoid rescanning process DLLs on every RHS. The native kernels
            # select their own OpenMP team. Restore BLAS before any fallback.
            self.scope.enter_context(fvm.mkl_threads(1))
            self.active = native_amg.FixedAMG(matrix, stats)
        except native_amg.InvalidThermalOperator:
            raise
        except _RECOVERABLE as exc:
            self.fallback(_amgcl_code(exc))
        finally:
            stats['setup_s'] += perf_counter() - start
        if self.disabled:
            return direct(matrix)
        return _Stage(self, matrix, direct)


class _Stage:
    """On failure retry the same RHS and keep one direct factor for this stage."""
    def __init__(self, window, matrix, direct):
        self.window = window
        self.matrix = matrix
        self.direct = direct
        self.lu = None
        self.native = window.active

    def solve(self, rhs):
        if self.lu is not None:
            return self.lu.solve(rhs)
        from adaptive import native_amg
        from adaptive.boundaries import _amgcl_code
        window = self.window
        stats = window.stats
        if self.native is not window.active:
            raise RuntimeError('expired local thermal stage')
        start = perf_counter()
        try:
            # solve_with_image recomputes A @ x in SciPy on this exact matrix,
            # checks ||b-Ax||₂ and rejects nonfinite or unconverged solutions.
            x, iterations, residual, image = self.native.solve_with_image(
                self.matrix, rhs, window.seed)
            # Also bound the signed heat imbalance over all interior nodes.
            # A small relative norm alone can conceal drift for tiny dt.
            imbalance = abs(float(np.sum(rhs.ravel() - image)))
            if not imbalance <= 1e-8:
                raise RuntimeError('AMGCL solution rejected (energy)')
        except native_amg.InvalidThermalOperator:
            raise
        except _RECOVERABLE as exc:
            window.fallback(_amgcl_code(exc))
            self.native = None  # Release the CSC snapshot before rebuilding.
        else:
            stats['calls'] += 1
            stats['iterations'] += int(iterations)
            stats['warm_starts'] += int(window.seed is not None)
            stats['max_residual_W'] = max(stats['max_residual_W'], residual)
            window.seed = x
            return x
        finally:
            stats['solve_s'] += perf_counter() - start
        # Leave the exception handler and the single-thread BLAS scope before
        # allocating the direct factor. The caller owns its release and reuse.
        self.lu = self.direct(self.matrix)
        return self.lu.solve(rhs)


@contextmanager
def create_session(mode, stats):
    """Yield factor(A, direct) for the steady matrix followed by CN stages."""
    if mode not in ('auto', 'direct', 'amgcl'):
        raise ValueError('Unknown local thermal CPU solver')
    window = _Window(mode, stats)
    try:
        yield window.factor
    finally:
        window.close()
        window.seed = None
