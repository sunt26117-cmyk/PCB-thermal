"""Reusable FP64 PCG for the independent V24 rectangular-grid diagnostic."""
from time import perf_counter

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import LinearOperator, cg

from pcbthermal import memory


def _guard(stage, workspace, report):
    required = memory.process_rss_bytes() + workspace
    ok, check = memory.check_desktop_budget(stage, required)
    report.setdefault('budgets', []).append(check)
    if not ok:
        raise memory.MemoryGuardError(f'{stage} requires {int(required)} bytes, '
                                      f'budget {check["budget_bytes"]} bytes')


def _galerkin(K, owner, groups):
    """R = P.T, P[i, owner[i]] = 1. No fine-grid data copy for K @ P."""
    n = owner.size
    R = sparse.csr_matrix((np.ones(n), (owner, np.arange(n, dtype=np.int32))),
                          shape=(groups, n))
    # Duplicate columns here are intentional. CSR multiplication sums them
    # before any smoothing, including the positive footprint couplings.
    KP = sparse.csr_matrix((K.data, owner[K.indices], K.indptr), shape=(n, groups))
    A = R @ KP
    del KP
    # Opposite faces may be summed in different orders. Remove roundoff
    # asymmetry in the preconditioner only, leaving K untouched.
    A = A + A.T
    A.data *= .5
    A.sort_indices()
    return R, A


def _two_level(K, owner, groups, report):
    from adaptive.boundaries import _fixed_v_cycle
    from pyamg import ruge_stuben_solver
    from pyamg.relaxation.relaxation import gauss_seidel

    # Redirection indices, restriction and temporary coarse CSR arrays.
    # nnz of the Galerkin operator cannot exceed nnz(K) for one-hot P.
    _guard('block_galerkin', 48*K.nnz + 48*owner.size, report)
    R, A = _galerkin(K, owner, groups)
    report.update(coarse_nnz=int(A.nnz))
    # Same setup allowance per coarse nonzero/row as the desktop AMG path,
    # plus space for fine CG vectors, smoothing and residual verification.
    report['amg_workspace_estimate_bytes'] = int(160*A.nnz + 192*groups + 96*owner.size)
    _guard('block_amg', report['amg_workspace_estimate_bytes'], report)
    hierarchy = ruge_stuben_solver(
        A, max_levels=16, max_coarse=32, coarse_solver='cholesky',
        presmoother=('gauss_seidel', dict(sweep='forward')),
        postsmoother=('gauss_seidel', dict(sweep='backward')))
    last = hierarchy.levels[-1].A.shape[0]
    report.update(amg_levels=len(hierarchy.levels), last_rows=int(last),
                  amg_complexity=float(hierarchy.operator_complexity()))
    # A stalled hierarchy must never request an unbounded dense factor.
    if last > 128 or report['amg_complexity'] > 4:
        raise RuntimeError('Coarse AMG hierarchy exceeds the block diagnostic budget')
    cycle = _fixed_v_cycle(hierarchy)

    def apply(rhs):
        # One fixed linear V-cycle. Backward GS is the adjoint of forward
        # GS, and the coarse correction is restricted/prolonged by R/R.T.
        rhs = np.asarray(rhs).ravel()
        x = np.zeros_like(rhs)
        gauss_seidel(K, x, rhs, sweep='forward')
        coarse = cycle @ (R @ (rhs - K @ x))
        x += coarse[owner]
        gauss_seidel(K, x, rhs, sweep='backward')
        return x

    return LinearOperator(K.shape, matvec=apply, dtype=np.float64)


class BlockCG:
    """Fixed SPD preconditioner for all load cases sharing one thermal K."""

    def __init__(self, K, owner, *, report):
        start = perf_counter()
        n = K.shape[0]
        if (getattr(K, 'format', None) != 'csr' or K.shape != (n, n)
                or n == 0 or K.dtype != np.float64):
            raise ValueError('Expected a nonempty square FP64 CSR matrix')
        owner = np.asarray(owner)
        if (owner.shape != (n,) or owner.dtype.kind not in 'iu'
                or owner.min() < 0 or owner.max() >= n):
            raise ValueError('Invalid block owner')
        owner = np.ascontiguousarray(owner, dtype=np.int32)
        groups = int(owner.max())+1
        if not np.bincount(owner).all():
            raise ValueError('Block owners must form a contiguous range from zero')
        if not K.has_canonical_format:
            K = K.copy()
            K.sum_duplicates()
        diag = K.diagonal()
        if not np.all(np.isfinite(diag) & (diag > 0)):
            raise ValueError('Expected positive finite thermal diagonal')
        self.K, self.report = K, report
        report.update(rows=n, nnz=int(K.nnz), coarse_rows=groups, solves=0,
                      iterations=0, solve_s=0., max_residual_W=0., history=[])
        if n < 4096:
            report.update(method='jacobi_pcg')
            inv = 1./diag
            self.M = LinearOperator(K.shape, matvec=lambda x: inv*x.ravel(), dtype=np.float64)
        else:
            report.update(method='block_amg_pcg')
            self.M = _two_level(K, owner, groups, report)
        report.update(setup_s=perf_counter()-start, setup_peak_bytes=memory.peak_rss_bytes(),
                      setup_rss_bytes=int(memory.process_rss_bytes()))

    def solve(self, b, initial=None):
        if self.K is None:
            raise RuntimeError('BlockCG has been closed')
        start = perf_counter()
        b = np.asarray(b, dtype=np.float64)
        if b.shape != (self.K.shape[0],) or not np.isfinite(b).all():
            raise ValueError('Invalid thermal load vector')
        if initial is not None:
            initial = np.asarray(initial, dtype=np.float64)
            if initial.shape != b.shape or not np.isfinite(initial).all():
                raise ValueError('Invalid thermal initial guess')
        iterations = 0

        def count(_):
            nonlocal iterations
            iterations += 1

        limit = 1.e-10*(1+float(np.linalg.norm(b)))
        x, info = cg(self.K, b, x0=initial, M=self.M, rtol=0., atol=.1*limit,
                     callback=count, maxiter=5000)
        residual = float(np.linalg.norm(b-self.K @ x))
        elapsed = perf_counter()-start
        report = self.report
        report['solves'] += 1
        report['iterations'] += iterations
        report['solve_s'] += elapsed
        report['peak_bytes'] = memory.peak_rss_bytes()
        report['max_residual_W'] = max(report['max_residual_W'], residual)
        report['history'].append(dict(iterations=iterations, residual_W=residual,
                                      limit_W=limit, status=int(info), seconds=elapsed))
        if info or not np.isfinite(residual) or residual > limit:
            raise RuntimeError(f'Block PCG failed ({info}), residual {residual:g} W, limit {limit:g} W')
        return x

    def close(self):
        self.M = self.K = None
