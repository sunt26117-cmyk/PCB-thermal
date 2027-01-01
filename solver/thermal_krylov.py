"""Real, multi-input rational Krylov projection of C dT/dt + K T = B p(t).

Each distinct shift s contributes the columns of (K + s C)^-1 B. Galerkin
projection then interpolates those full temperature fields at s, including the
steady state at zero. Keeping C in descriptor form permits massless nodes.
A constant test function enforces global heat balance during time stepping.
"""
from dataclasses import dataclass
from operator import index
from time import perf_counter

import numpy as np
import scipy.sparse as sp
from scipy.linalg.blas import dgemv, dnrm2

from pcbthermal import fvm
from thermal_ports import Bordered


@dataclass(frozen=True)
class Basis:
    V: np.ndarray
    Kr: np.ndarray
    Cr: np.ndarray
    stats: dict

    @property
    def rank(self):
        return self.V.shape[1]

    @property
    def nbytes(self):
        return self.V.nbytes + self.Kr.nbytes + self.Cr.nbytes


def _capacities(C, n):
    if sp.issparse(C):
        if C.shape != (n, n) or (C - sp.diags(C.diagonal())).count_nonzero():
            raise ValueError('C must be diagonal')
        C = C.diagonal()
    C = np.asarray(C, dtype=np.float64)
    if C.shape == (n, n):
        if np.count_nonzero(C) != np.count_nonzero(C.diagonal()):
            raise ValueError('C must be diagonal')
        C = C.diagonal()
    if C.size != n or not np.isfinite(C).all() or np.any(C < 0):
        raise ValueError('Expected a finite nonnegative heat capacity per node')
    return C.ravel()


def _balance_column(K, C, B, out):
    # The FVM gives off-board and unused laminate cells isolated, pinned
    # diagonals. Including them would introduce a fictitious sink. On a
    # symmetric matrix with a positive diagonal the column count also gives
    # the row count. Keep connected algebraic nodes even with zero capacity.
    active = (np.diff(K.indptr) > 1) | (C > 0)
    if sp.issparse(B):
        active[B.indices[B.data != 0]] = True
    else:
        for j in range(B.shape[1]):
            active |= B[:, j] != 0
    count = np.count_nonzero(active)
    if not count:
        raise ValueError('No active thermal nodes')
    np.divide(active, np.sqrt(count), out=out)


def _append(V, rank, x):
    """Two passes of classical Gram-Schmidt with one full-length work vector."""
    norm = dnrm2(x)
    if not np.isfinite(norm):
        raise ValueError('Non-finite shifted thermal solve')
    if norm == 0:
        return rank
    if rank:
        Q = V[:, :rank]
        for _ in range(2):
            coeff = dgemv(1., Q, x, trans=1)
            x = dgemv(-1., Q, coeff, beta=1., y=x, overwrite_y=1)
        residual = dnrm2(x)
        # Relative to this snapshot, independent of the source units and shift.
        if residual <= 1.e-11 * norm:
            return rank
        norm = residual
    if rank == V.shape[1]:
        raise ValueError(f'Thermal Krylov basis exceeds max_rank={rank}')
    np.divide(x, norm, out=V[:, rank])
    return rank + 1


def _project(K, C, V, previous):
    """Stream the new upper triangle, preserving cached blocks exactly."""
    rank = V.shape[1]
    Kr = np.empty((rank, rank))
    Cr = np.empty_like(Kr)
    start = 0
    if previous is not None:
        start = previous.rank
        Kr[:start, :start] = previous.Kr
        Cr[:start, :start] = previous.Cr
    for j in range(start, rank):
        Q = V[:, :j+1]
        Kr[:j+1, j] = Q.T @ (K @ V[:, j])
        Cr[:j+1, j] = Q.T @ (C * V[:, j])
        Kr[j, :j] = Kr[:j, j]
        Cr[j, :j] = Cr[:j, j]
    if not np.isfinite(Kr).all() or not np.isfinite(Cr).all():
        raise ValueError('Non-finite projected thermal operator')
    np.linalg.cholesky(Kr)
    return Kr, Cr


class _VectorBordered(Bordered):
    """Adapt the existing Schur solver's column API to a single snapshot."""

    def solve(self, rhs):
        return super().solve(rhs[:, None])[:, 0]

    def close(self):
        fvm._close_factor(self.lu)


def shifted_factor(K, C, shift, border, reuse=None):
    matrix = K if shift == 0 else K + sp.diags(shift*C, format='csc')
    if border:
        return _VectorBordered(matrix.tocsc(), border)
    return fvm.lu_factor(matrix, reuse=reuse)


def build_basis(K, C, B, shifts, *, previous=None, max_rank=128, border=0):
    """Build or extend an orthonormal basis for a fixed grounded thermal system.

    B contains only the requested source columns, either dense or sparse. A
    fresh build always includes DC. For extensions pass exactly the shifts to
    solve (include 0 for a new source). The caller must match previous to the
    same K, C and node order. Counters measure only work done in this call.
    """
    started = perf_counter()
    if any(np.iscomplexobj(a) for a in (K, C, B)):
        raise ValueError('Thermal operators and source columns must be real')
    K = sp.csc_matrix(K, dtype=np.float64)
    n = K.shape[0]
    if not n or K.shape != (n, n) or not np.isfinite(K.data).all():
        raise ValueError('Expected a finite square thermal conductance matrix')
    if not K.has_canonical_format or np.any(K.data == 0.):
        K = K.copy()
        K.sum_duplicates()
        K.eliminate_zeros()
    if abs(K-K.T).max() > 1.e-12 * abs(K).max():
        raise ValueError('Thermal conductance matrix must be symmetric')
    C = _capacities(C, n)
    if sp.issparse(B):
        B = sp.csc_matrix(B, dtype=np.float64)
        if not B.has_canonical_format:
            B = B.copy()
            B.sum_duplicates()
    else:
        B = np.asarray(B)
        if B.ndim == 1:
            B = B[:, None]
    if B.ndim != 2 or B.shape[0] != n or not B.shape[1]:
        raise ValueError('Expected nonempty source columns matching K')
    requested = [float(s) for s in shifts]
    if previous is None:
        requested.insert(0, 0.)
    shifts = list(dict.fromkeys(requested))
    if not shifts or not all(np.isfinite(s) and s >= 0 for s in shifts):
        raise ValueError('Expected finite nonnegative real shifts')

    max_rank = index(max_rank)
    rank = 0 if previous is None else previous.rank
    if max_rank <= 0 or rank > max_rank:
        raise ValueError('Invalid max_rank for thermal Krylov basis')
    if previous is not None and previous.V.shape[0] != n:
        raise ValueError('Previous thermal basis has incompatible dimensions')
    cols = B.shape[1]
    # One Fortran-ordered allocation keeps each prefix contiguous for BLAS.
    balance_rank = int(previous is None)
    capacity = min(n, max_rank, rank + balance_rank + cols * len(shifts))
    V = np.empty((n, capacity), order='F')
    stats = dict(previous_rank=rank, balance_rank=balance_rank, source_columns=cols, shifts=shifts,
                 factorizations=0, rhs_solves=0, factor_s=0., solve_s=0., orthogonalize_s=0.)
    if previous is None:
        _balance_column(K, C, B, V[:, 0])
        rank = 1
    else:
        V[:, :rank] = previous.V
    rhs = np.empty(n)
    factor = None
    try:
        for s in shifts:
            start = perf_counter()
            # Reuse Pardiso's symbolic analysis only. SuperLU must be dropped
            # before building the next factor, including on rank overflow.
            factor = shifted_factor(K, C, s, border, reuse=factor)
            stats['factor_s'] += perf_counter() - start
            stats['factorizations'] += 1
            for j in range(cols):
                start = perf_counter()
                if sp.issparse(B):
                    a, b = B.indptr[j:j+2]
                    rhs.fill(0.)
                    rhs[B.indices[a:b]] = B.data[a:b]
                else:
                    rhs[:] = B[:, j]
                if not np.isfinite(rhs).all():
                    raise ValueError('Non-finite thermal source')
                x = fvm.solve_tagged(factor, rhs, 'thermal_krylov')
                stats['solve_s'] += perf_counter() - start
                stats['rhs_solves'] += 1
                start = perf_counter()
                rank = _append(V, rank, x)
                del x
                stats['orthogonalize_s'] += perf_counter() - start
            if not isinstance(factor, fvm._PardisoFactor):
                fvm._close_factor(factor)
                factor = None
    finally:
        fvm._close_factor(factor)

    V.resize((n, rank))
    start = perf_counter()
    Kr, Cr = _project(K, C, V, previous)
    added = rank - stats['previous_rank']
    stats.update(rank=rank, added_rank=added, deflated=stats['rhs_solves'] - (added - balance_rank),
                 project_s=perf_counter() - start, total_s=perf_counter() - started)
    return Basis(V, Kr, Cr, stats)
