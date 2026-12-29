"""Fixed-matrix CPU AMGCL with a small dense enclosure Schur complement."""
from time import perf_counter

import numpy as np

from pcbthermal import memory
from .native_amg import FixedAMG, check_thermal_operator, supported_size as native_size


def enclosure_border(data):
    """Match thermal_ports.extend. A block count alone cannot identify an enclosure."""
    env = (data.get('environment') or {}).get('mode')
    if env == 'ecu' and (data.get('ecu') or {}).get('enabled') is True:
        return 1  # only Air; the distributed walls stay in the sparse operator
    if env in ('metal', 'plastic') and not any(
            b.get('dynamic') and b.get('pads') for b in data.get('heatsinkBlocks', ())):
        return 3  # Air, Shell_in, Shell_out
    return 0


def variable_border(data, matrix):
    """Admit only the known one- and three-node enclosures for large CPU pulses."""
    from .native_amg import large_requested
    cfg = data.get('electrical') or {}
    if (data.get('runMode') != 'pulse' or cfg.get('transient_backend') != 'cpu'
            or not large_requested(data, matrix) or cfg.get('quadtree_gpu')
            or cfg.get('bordered_amg_cpu') is False
            or 'bordered_amg_cpu' in (cfg.get('cpu_opt_out') or ())
            or any(b.get('dynamic') and b.get('pads') for b in data.get('heatsinkBlocks', ()))):
        return 0
    return enclosure_border(data)


def supported_size(matrix, border, *, large=False):
    n = matrix.shape[0]
    return border in (1, 3) and 100000 <= n-border and native_size(matrix, large=large)


def required_bytes(matrix, border):
    # Same native hierarchy reserve as FixedAMG, plus full operator snapshot,
    # sparse split/conversion scratch, dense B and Y, and recovery vectors.
    n = matrix.shape[0]
    return int(memory.process_rss_bytes() + 200*matrix.nnz + 256*n
               + 40*matrix.nnz + (96 + 16*border)*n)


class FixedBorderedAMG:
    """Solve [[A,B],[B.T,D]] without putting high-degree air nodes into AMG.

    One owner per fixed operator. Its lifetime never crosses a change in dt,
    integration weight, thermal coefficients or simulation.
    """
    def __init__(self, matrix, stats, border):
        self.inner = self.history = None
        start = perf_counter()
        n = matrix.shape[0] - border
        if (border not in (1, 3) or n <= 0 or matrix.shape != (n+border, n+border)
                or matrix.format not in ('csr', 'csc') or matrix.dtype != np.float64
                or not matrix.has_canonical_format):
            raise ValueError('Schur requires a canonical FP64 CSR/CSC operator')
        reserve = required_bytes(matrix, border)
        ok, _ = memory.check_desktop_budget('amg_setup', reserve)
        stats['schur_required_bytes'] = reserve
        if not ok:
            raise MemoryError('enclosure Schur host budget')
        self.matrix = matrix
        self.saved = matrix.copy()
        self.saved.check_format(full_check=True)
        check_thermal_operator(self.saved)
        self.n = n
        self.a = self.saved[:n, :n].tocsr()
        coupling = self.saved[:n, n:].tocsc()
        self.active = np.flatnonzero(np.diff(coupling.indptr))
        self.b = coupling[:, self.active].toarray()
        del coupling
        d = self.saved[n:, n:].toarray()
        self.y = np.zeros_like(self.b)
        self.stats = stats
        setup_iterations = 0
        try:
            self.inner = FixedAMG(self.a, stats)
            for j in range(len(self.active)):
                if np.any(self.b[:, j]):
                    col, it, _ = self.inner.solve(self.a, self.b[:, j], None)
                    self.y[:, j] = col
                    setup_iterations += it
            s = d.copy()
            s[np.ix_(self.active, self.active)] -= self.b.T @ self.y
            if (not np.isfinite(s).all()
                    or np.linalg.norm(s-s.T, np.inf) > 1.e-10*np.linalg.norm(s, np.inf)):
                raise ValueError('invalid or asymmetric enclosure Schur complement')
            # Validate positive definiteness separately; solve the original small block.
            np.linalg.cholesky((s+s.T)*.5)
            self.schur = s
        except BaseException:
            self.close()
            raise
        self.setup_s = perf_counter() - start
        stats['schur_setups'] = stats.get('schur_setups', 0) + 1
        stats['schur_setup_iterations'] = stats.get('schur_setup_iterations', 0) + setup_iterations
        stats['schur_setup_s'] = stats.get('schur_setup_s', 0.) + self.setup_s

        if (border == 3 and stats.get('krylov_history') and stats.get('chebyshev')
                and not stats.get('chebyshev_fallback') and 'krylov_disabled' not in stats):
            # Ten history vectors plus space for projections and Ax. This
            # check is additive. A refusal keeps the original AMG hierarchy.
            try:
                required = max(reserve, memory.process_rss_bytes()) + 16 * n * 8
                if memory.check_desktop_budget('krylov_history', required)[0]:
                    from .krylov_history import KrylovHistory
                    self.history = KrylovHistory(self.a, stats)
                else:
                    stats['krylov_disabled'] = 'budget'
            except (MemoryError, ImportError, OSError) as exc:
                stats['krylov_disabled'] = type(exc).__name__

    def _disable_history(self, exc):
        self.history = None
        self.stats['krylov_disabled'] = type(exc).__name__

    def solve(self, matrix, rhs, initial, *, history_step=None):
        if (self.inner is None or matrix is not self.matrix or matrix.shape != self.saved.shape
                or matrix.format != self.saved.format or matrix.dtype != self.saved.dtype
                or not all(np.array_equal(getattr(matrix, k), getattr(self.saved, k))
                           for k in ('indptr', 'indices', 'data'))):
            raise ValueError('enclosure operator changed or closed')
        size = matrix.shape[0]
        if (rhs.shape not in ((size,), (size, 1)) or not np.isfinite(rhs).all()
                or (initial is not None and
                    (initial.shape != rhs.shape or not np.isfinite(initial).all()))):
            raise ValueError('Schur requires one finite RHS and matching initial state')
        n = self.n
        q = rhs.ravel()
        # u = x + Y z. The seed must be in the reduced coordinates.
        seed = None
        if initial is not None:
            v = initial.ravel()
            seed = v[:n] + self.y @ v[n:][self.active]
        history = self.history
        if history is not None:
            if history_step is None or history_step.get('reset'):
                history.clear()
            if history_step is None:
                history = None
        prediction = seed
        if history is not None:
            try:
                prediction = history.before(q[:n], seed, history_step)
            except (ArithmeticError, RuntimeError, ValueError, MemoryError, np.linalg.LinAlgError) as exc:
                self._disable_history(exc)
                history = None
        outcome = None
        if history is not None:
            try:
                u, iterations, _, ax = self.inner.solve_with_image(self.a, q[:n], prediction)
                outcome = self._recover(matrix, q, u)
            except (ArithmeticError, RuntimeError, ValueError, MemoryError, np.linalg.LinAlgError) as exc:
                if prediction is seed:
                    raise
                self._disable_history(exc)
                history = prediction = u = ax = None
                self.stats['krylov_retries'] = self.stats.get('krylov_retries', 0) + 1
            else:
                # Commit only after both the interior and full balance checks.
                try:
                    history.after(u, ax, history_step)
                except (ArithmeticError, RuntimeError, ValueError, MemoryError, np.linalg.LinAlgError) as exc:
                    self._disable_history(exc)
        if outcome is None:
            # This is also the original default path. Its failures still
            # propagate to FrozenFactor for normal CPU fallback.
            u, iterations, _ = self.inner.solve(self.a, q[:n], seed)
            outcome = self._recover(matrix, q, u)
        solution, residual, balance = outcome
        stats = self.stats
        stats['schur_calls'] = stats.get('schur_calls', 0) + 1
        stats['schur_max_balance_W'] = max(stats.get('schur_max_balance_W', 0.), balance)
        stats['schur_max_residual_W'] = max(stats.get('schur_max_residual_W', 0.), residual)
        return solution.reshape(rhs.shape), iterations, residual

    def _recover(self, matrix, q, u):
        n = self.n
        reduced = np.array(q[n:], dtype=np.float64, copy=True)
        reduced[self.active] -= self.b.T @ u
        z = np.linalg.solve(self.schur, reduced)
        solution = np.concatenate((u - self.y @ z[self.active], z))
        # Never use just the reduced residual to approve a coupled solve.
        error = q - matrix @ solution
        residual = float(np.linalg.norm(error))
        balance = float(abs(error.sum()))
        if (not np.isfinite(solution).all() or not np.isfinite(residual)
                or residual > 1.e-10*(1+np.linalg.norm(q))
                or balance > 1.e-10*(1+np.linalg.norm(q, 1))):
            raise ValueError('enclosure full residual or balance rejected')
        return solution, residual, balance

    def close(self):
        self.history = None
        inner, self.inner = self.inner, None
        if inner is not None:
            inner.close()
