"""FP64 PCG for the uniform V24 diagnostic with compact plated-hole terms.

The true operator is B + E.T U.T U E. E selects the touched global rows.
Keep B as assembled and never expand a fine-grid footprint outer product.
Only the preconditioner uses Galerkin aggregation. Run this module directly
for manufactured small-matrix checks.
"""
from threading import RLock
from time import perf_counter

import numpy as np
from scipy import sparse
from scipy.linalg.blas import daxpy
from scipy.sparse.linalg import LinearOperator

from pcbthermal import memory


STRIP = 1 << 19
TRANSFER = 1 << 21
MAX_ITER = 5000


def _guard(stage, extra, report):
    """The process cap is absolute. Available RAM limits additional allocations."""
    extra = int(extra)
    rss = int(memory.process_rss_bytes())
    limit = int(memory.limit_bytes())
    ok, check = memory.check_desktop_budget(stage, extra)
    check.update(extra_bytes=extra, required_total_bytes=rss+extra, process_limit_bytes=limit)
    checks = report.setdefault('budgets', [])
    # Keep the highest projected peak per phase, including a failed check.
    failed = not ok or rss+extra > limit
    if not checks or checks[-1]['stage'] != stage or failed:
        checks.append(check)
    elif rss+extra > checks[-1]['required_total_bytes']:
        checks[-1] = check
    if failed:
        raise memory.MemoryGuardError(f'{stage}: {check}')


class CompactK(LinearOperator):
    """Borrow a canonical, symmetric positive definite FP64 CSR board matrix."""

    def __init__(self, bare, touched, U):
        n = bare.shape[0]
        touched = np.asarray(touched)
        if (not n or bare.shape != (n, n) or getattr(bare, 'format', None) != 'csr'
                or bare.dtype != np.float64 or not bare.has_canonical_format
                or bare.indptr.dtype != np.int32 or bare.indices.dtype != np.int32
                or not bare.data.flags.c_contiguous):
            raise ValueError('Expected a canonical FP64 board CSR with int32 indices')
        if (touched.ndim != 1 or touched.dtype.kind not in 'iu'
                or (touched.size and (touched.min() < 0 or touched.max() >= n))
                or np.unique(touched).size != touched.size
                or getattr(U, 'format', None) != 'csr' or U.dtype != np.float64
                or U.shape[1] != touched.size or not np.isfinite(U.data).all()):
            raise ValueError('Invalid compact via matrix or row selector')
        self.bare, self.U = bare, U
        self.touched = touched.astype(np.int32, copy=False)
        self.nnz = int(bare.nnz+U.nnz)
        self.lock = RLock()
        super().__init__(dtype=np.dtype(np.float64), shape=bare.shape)

    def via(self, local):
        return self.U.T @ (self.U @ local)

    def _matvec(self, x):
        x = np.asarray(x).ravel()
        with self.lock:
            out = self.bare @ x
        if self.U.nnz:
            out[self.touched] += self.via(x[self.touched])
        return out

    _rmatvec = _matvec


def _galerkin(K, owner, groups, report):
    """Sum entries with common projected endpoints one bounded row strip at a time."""
    B = K.bare
    shape = (groups, groups)
    A = sparse.csr_matrix(shape, dtype=np.float64)
    for start in range(0, len(owner), STRIP):
        end = min(start+STRIP, len(owner))
        ptr = B.indptr[start:end+1]
        first, last = int(ptr[0]), int(ptr[-1])
        # COO row/column indices, CSR conversion, old and new accumulators.
        _guard('compact_galerkin', 64*(last-first)+24*A.nnz+48*groups+16*1024**2, report)
        rows = np.repeat(owner[start:end], np.diff(ptr))
        cols = owner[B.indices[first:last]]
        part = sparse.csr_matrix((B.data[first:last], (rows, cols)), shape=shape)
        A = A + part
        del rows, cols, part
    if K.U.nnz:
        U = K.U
        # Form UP only on the selected rows. Coalesce each footprint before
        # calculating an upper bound on the expanded coarse products.
        V = sparse.csr_matrix((U.data.copy(), owner[K.touched][U.indices], U.indptr.copy()),
                              shape=(U.shape[0], groups))
        V.sum_duplicates()
        V.eliminate_zeros()
        width = np.diff(V.indptr).astype(np.int64)
        terms = int(width @ width)
        _guard('compact_via_galerkin', 48*terms+24*A.nnz+48*groups+16*1024**2, report)
        A = A + V.T @ V
        del V
    # Remove summation-order noise only on the coarse matrix.
    _guard('compact_coarse_symmetry', 48*A.nnz+32*groups+16*1024**2, report)
    A = A + A.T
    A.data *= .5
    A.sort_indices()
    if not np.isfinite(A.data).all() or not (A.diagonal() > 0).all():
        raise ValueError('Invalid Galerkin matrix')
    return A


class _Smoother:
    """A forward triangular solve followed by its adjoint after coarse correction.

    B = L + D + L.T, H = E.T U.T U E, K = B + H and T = L + D + S.
    For b = |U|.T |U| 1, Cauchy-Schwarz gives H <= diag(E.T b).
    Choose diagonal S >= 0 so T + T.T - K = D + 2 S - H is positive definite.
    The paired sweeps thus give T^(-T) (D + 2 S - H) T^(-1) > 0. The
    coarse correction adds (I - T^(-T) K) P M_c P.T (I - K T^(-1)),
    positive semidefinite for the fixed symmetric coarse V-cycle M_c.
    """

    def __init__(self, K, report):
        from pyamg.relaxation.relaxation import gauss_seidel

        self.K, self.gs = K, gauss_seidel
        B, ids = K.bare, K.touched
        with K.lock:
            pos, end = B.indptr[ids], B.indptr[ids+1]
            while True:
                if np.any(pos >= end):
                    raise ValueError('Missing diagonal in a via row')
                move = B.indices[pos] != ids
                if not move.any():
                    break
                pos[move] += 1
            diag = B.data[pos]
        mag = abs(K.U)
        bound = mag.T @ (mag @ np.ones(len(ids)))
        change = bound >= diag*(1.-1.e-12)
        # Only the small set of affected diagonals can change. Use the actual
        # floating-point difference in the adjoint right-hand side.
        shifted = diag.copy()
        shifted[change] = np.nextafter(diag[change]+.5*bound[change], np.inf)
        self.delta = shifted-diag
        if (not np.isfinite(shifted).all() or not (diag+2*self.delta > bound).all()
                or (change.any() and not B.data.flags.writeable)):
            raise ValueError('Could not certify the shifted triangular smoother')
        self.pos, self.before, self.after = pos[change], diag[change], shifted[change]
        report.update(shifted_rows=len(self.pos), touched_rows=len(ids), compact_pairs=K.U.shape[0])

    def sweep(self, x, rhs, direction):
        K = self.K
        with K.lock:
            if not self.pos.size:
                self.gs(K.bare, x, rhs, sweep=direction)
                return
            try:
                K.bare.data[self.pos] = self.after
                self.gs(K.bare, x, rhs, sweep=direction)
            finally:
                K.bare.data[self.pos] = self.before

    def cycle(self, owner, groups, coarse):
        K = self.K
        strips = [slice(i, i+TRANSFER) for i in range(0, len(owner), TRANSFER)]

        def apply(rhs):
            rhs = np.asarray(rhs).ravel()
            x = np.zeros_like(rhs)
            self.sweep(x, rhs, 'forward')
            work = K @ x
            np.subtract(rhs, work, out=work)
            # R = P.T. Bound bincount's conversion to pointer-sized indices.
            residual = np.zeros(groups)
            for part in strips:
                residual += np.bincount(owner[part], weights=work[part], minlength=groups)
            correction = coarse @ residual
            for part in strips:
                x[part] += correction[owner[part]]
            # GS on B+S with rhs+(S-H)x applies exactly x+T^(-T)(rhs-Kx).
            if K.U.nnz:
                work[:] = rhs
                local = x[K.touched]
                work[K.touched] += self.delta*local-K.via(local)
                rhs = work
            self.sweep(x, rhs, 'backward')
            return x

        return LinearOperator(K.shape, matvec=apply, dtype=np.float64)


class CompactCG:
    """BlockCG-compatible fixed preconditioner and memory-bounded FP64 PCG."""

    def __init__(self, K, owner, *, report):
        from adaptive.boundaries import _fixed_v_cycle
        from pyamg import ruge_stuben_solver

        start = perf_counter()
        if not isinstance(K, CompactK):
            raise ValueError('Expected CompactK')
        n = K.shape[0]
        owner = np.asarray(owner)
        if owner.shape != (n,) or owner.dtype.kind not in 'iu' or owner.min() < 0 or owner.max() >= n:
            raise ValueError('Invalid aggregate indices')
        groups = int(owner.max())+1
        _guard('compact_inputs', 16*n+groups+64*K.U.nnz+32*1024**2, report)
        owner = np.ascontiguousarray(owner, dtype=np.int32)
        seen = np.zeros(groups, dtype=bool)
        seen[owner] = True
        if not seen.all() or not (K.bare.diagonal() > 0).all():
            raise ValueError('Empty aggregate or nonpositive diagonal')
        del seen
        report.update(method='compact_amg_pcg', rows=n, nnz=K.nnz, bare_nnz=int(K.bare.nnz),
                      via_nnz=int(K.U.nnz), coarse_rows=groups, solves=0, iterations=0,
                      solve_s=0., max_residual_W=0., history=[])
        smoother = _Smoother(K, report)
        A = _galerkin(K, owner, groups, report)
        # PCG keeps x, r and p, plus two fine work vectors in the cycle.
        # Allow two more for BLAS, residual checks and array conversions.
        # Reserve a separate seven vectors for the outer Picard iteration
        # before its state, old candidate, heat load and RHS are allocated.
        self.solve_bytes = int(7*8*n + 128*groups + 64*K.U.nnz + 128*1024**2)
        setup = int(160*A.nnz + 192*groups)
        outer = int(7*8*n)
        report.update(coarse_nnz=int(A.nnz), amg_workspace_estimate_bytes=setup,
                      solve_workspace_bytes=self.solve_bytes, picard_reserve_bytes=outer)
        _guard('compact_amg', setup+self.solve_bytes+outer, report)
        hierarchy = ruge_stuben_solver(
            A, max_levels=16, max_coarse=32, coarse_solver='cholesky',
            presmoother=('gauss_seidel', dict(sweep='forward')),
            postsmoother=('gauss_seidel', dict(sweep='backward')))
        last = hierarchy.levels[-1].A.shape[0]
        report.update(amg_levels=len(hierarchy.levels), last_rows=int(last),
                      amg_complexity=float(hierarchy.operator_complexity()))
        if last > 128 or report['amg_complexity'] > 4:
            raise RuntimeError('Coarse hierarchy exceeds the diagnostic budget')
        self.K, self.report = K, report
        self.M = smoother.cycle(owner, groups, _fixed_v_cycle(hierarchy))
        report.update(setup_s=perf_counter()-start, setup_peak_bytes=memory.peak_rss_bytes(),
                      setup_rss_bytes=int(memory.process_rss_bytes()))

    def solve(self, b, initial=None):
        if self.K is None:
            raise RuntimeError('CompactCG has been closed')
        started = perf_counter()
        # Outer vectors and the assembled hierarchy are now present in RSS.
        _guard('compact_pcg', self.solve_bytes, self.report)
        b = np.asarray(b, dtype=np.float64, order='C')
        if b.shape != (self.K.shape[0],) or not np.isfinite(b).all():
            raise ValueError('Invalid thermal load')
        if initial is None:
            x, r = np.zeros_like(b), b.copy()
        else:
            x = np.array(initial, dtype=np.float64, order='C', copy=True)
            if x.shape != b.shape or not np.isfinite(x).all():
                raise ValueError('Invalid thermal initial guess')
            r = self.K @ x
            np.subtract(b, r, out=r)
        limit = 1.e-10*(1+float(np.linalg.norm(b)))
        steps = 0
        p = None
        previous = None
        while np.linalg.norm(r) > .1*limit and steps < MAX_ITER:
            z = self.M @ r
            rho = float(r @ z)
            if not np.isfinite(rho) or rho <= 0.:
                raise RuntimeError('PCG preconditioner lost positivity')
            if p is None:
                p = z
            else:
                p *= rho/previous
                p += z
            del z
            previous = rho
            q = self.K @ p
            denominator = float(p @ q)
            if not np.isfinite(denominator) or denominator <= 0.:
                raise RuntimeError('PCG operator lost positivity')
            alpha = rho/denominator
            x = daxpy(p, x, a=alpha)
            r = daxpy(q, r, a=-alpha)
            del q
            steps += 1
        del p, r
        # Independent true residual with every touched diagonal restored.
        error = self.K @ x
        np.subtract(b, error, out=error)
        residual = float(np.linalg.norm(error))
        status = int(steps == MAX_ITER or not np.isfinite(residual) or residual > limit)
        report = self.report
        elapsed = perf_counter()-started
        report['solves'] += 1
        report['iterations'] += steps
        report['solve_s'] += elapsed
        report['peak_bytes'] = memory.peak_rss_bytes()
        report['max_residual_W'] = max(report['max_residual_W'], residual)
        report['history'].append(dict(iterations=steps, residual_W=residual, limit_W=limit,
                                      status=status, seconds=elapsed))
        if status:
            raise RuntimeError(f'Compact PCG failed at iteration {steps}, residual {residual:g}, limit {limit:g}')
        return x

    def close(self):
        self.M = self.K = None


def self_test():
    """Exercise clipped strips and both shifted and unshifted footprints."""
    from contextlib import closing
    import sys
    from unittest.mock import patch
    from pyamg.gallery import poisson

    rng = np.random.default_rng(5721)
    layers, ny, nx = 3, 20, 25
    cells = ny*nx
    n = layers*cells
    B = sparse.csr_matrix(poisson((layers, ny, nx), format='csr'))
    B.sort_indices()
    saved = B.data.copy()
    k, y, x = np.indices((layers, ny, nx))
    groups = n//25
    order = rng.permutation(groups)
    owner = order[(k*ny//5+y//5)*(nx//5)+x//5].astype(np.int32).ravel()
    P = sparse.csr_matrix((np.ones(n), (np.arange(n), owner)), shape=(n, groups))
    ids = np.array([1, 2, cells+1, cells+2, 2*cells+1, 2*cells+2], dtype=np.int32)
    u = np.array([[.75, .25, -.75, -.25, 0., 0.], [0., 0., .4, .6, -.4, -.6]])
    a, b = rng.standard_normal((2, n))
    module = sys.modules[__name__]
    with patch.object(module, 'STRIP', 137), patch.object(module, 'TRANSFER', 113):
        for scale in (0., .1, 8.):
            via = sparse.csr_matrix(scale*u if scale else np.empty((0, 0)))
            K = CompactK(B, ids if scale else ids[:0], via)
            V = sparse.csr_matrix((via.data, ids[via.indices], via.indptr), shape=(via.shape[0], n))
            A = B+V.T @ V
            np.testing.assert_allclose(K @ a, A @ a, rtol=1.e-13, atol=1.e-13)
            np.testing.assert_allclose(K @ b[:, None], (A @ b)[:, None], atol=1.e-13)
            ac = _galerkin(K, owner, groups, {})
            np.testing.assert_allclose(ac.toarray(), (P.T @ A @ P).toarray(), atol=1.e-12)
            report = {}
            with closing(CompactCG(K, owner, report=report)) as cg:
                assert bool(report['shifted_rows']) == (scale == 8.)
                ma, mb = cg.M @ a, cg.M @ b
                assert a @ ma > 0 and b @ mb > 0
                np.testing.assert_allclose(a @ mb, b @ ma, rtol=1.e-12, atol=1.e-12)
                rhs = A @ a
                np.testing.assert_allclose(cg.solve(rhs), a, atol=1.e-8, rtol=0.)
                np.testing.assert_allclose(cg.solve(rhs, b), a, atol=1.e-8, rtol=0.)
                assert cg.solve(np.zeros(n)).max() == 0.
                assert report['solves'] == 3 and all(
                    t['residual_W'] <= t['limit_W'] for t in report['history'])
                if scale == 8.:
                    def fail(*args, **kwargs):
                        assert not np.array_equal(B.data, saved)
                        raise RuntimeError('deliberate sweep failure')
                    with patch('pyamg.relaxation.relaxation.gauss_seidel', fail), closing(
                            CompactCG(K, owner, report={})) as broken:
                        try:
                            broken.solve(b)
                        except RuntimeError as exc:
                            assert str(exc) == 'deliberate sweep failure'
                        else:
                            raise AssertionError('Sweep failure was suppressed')
                np.testing.assert_array_equal(B.data, saved)
            print(f"compact PCG scale={scale:g} shifted={report['shifted_rows']} "
                  f"max residual={report['max_residual_W']:.3g} W", flush=True)
    with patch.object(memory, 'limit_bytes', return_value=1):
        try:
            CompactCG(K, owner, report={})
        except memory.MemoryGuardError:
            pass
        else:
            raise AssertionError('Process limit ignored')
    np.testing.assert_array_equal(B.data, saved)


if __name__ == '__main__':
    self_test()
