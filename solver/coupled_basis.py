"""Incremental Galerkin projection for a fixed linear thermal operator.

The coupled driver supplies full-order temperature solves or corrections as
training directions. It checks the true residual of each reduced prediction
and decides when a new full-order solve is necessary.
"""
from operator import index

import numpy as np
import scipy.sparse as sp
from scipy.linalg import cho_factor, cho_solve
from scipy.linalg.blas import dgemv, dnrm2

from thermal_krylov import Basis, _balance_column, _capacities, _project


class OnlineBasis:
    """Append-only thermal subspace, scoped to one grounded K and diagonal C.

    The caller must match previous to the same operator and node ordering.
    A warm solve reads its cached vectors directly. The first independent
    addition reserves a Fortran-ordered workspace and copies the prefix once.
    """

    def __init__(self, K, C, *, previous=None, max_rank=64, rtol=1.e-11):
        if np.iscomplexobj(K) or np.iscomplexobj(C) or np.ndim(C) != 1:
            raise ValueError('Expected a real conductance matrix and a capacity vector')
        matrix = sp.csc_matrix if getattr(K, 'format', None) == 'csc' else sp.csr_matrix
        K = matrix(K, dtype=np.float64)
        n = K.shape[0]
        if not n or K.shape != (n, n) or not np.isfinite(K.data).all():
            raise ValueError('Expected a finite square thermal matrix')
        if not K.has_canonical_format or not K.data.all():
            K = K.copy()
            K.sum_duplicates()
            K.eliminate_zeros()
        diagonal = K.diagonal()
        if np.any(diagonal <= 0.) or abs(K-K.T).max() > 1.e-12 * diagonal.max():
            raise ValueError('Expected symmetric conductance with positive diagonal')
        self._K, self._C = K, _capacities(C, n)
        self._limit = min(n, index(max_rank))
        self._rtol = float(rtol)
        if self._limit < 1 or not 0. < self._rtol < 1.:
            raise ValueError('Invalid max_rank or dependence tolerance')
        self._initial = 0 if previous is None else previous.rank
        if previous is not None:
            r = self._initial
            if (not 1 <= r <= self._limit or previous.V.shape != (n, r)
                    or previous.Kr.shape != (r, r) or previous.Cr.shape != (r, r)):
                raise ValueError('Incompatible previous thermal basis or max_rank')
        self._basis = previous
        self._storage = None
        self._coefficients = None

    @property
    def rank(self):
        return self._basis.rank if self._basis is not None else 0

    @property
    def added_rank(self):
        return self.rank - self._initial

    def _vector(self, x):
        if np.iscomplexobj(x):
            raise ValueError('Expected a real thermal vector')
        x = np.asarray(x, dtype=np.float64)
        if x.shape != self._C.shape or not np.isfinite(x).all():
            raise ValueError('Expected a finite thermal vector matching K')
        return x

    def _reserve(self):
        if self._storage is None:
            self._storage = np.empty((self._C.size, self._limit), order='F')
            if self.rank:
                self._storage[:, :self.rank] = self._basis.V
        return self._storage

    def observe(self, x):
        """Return True on growth, False for zero, dependent or over-limit data.

        The first nonzero observation also supplies the active-node indicator
        for heat balance. An isolated, massless, unpowered pin has zero rise.
        """
        if self.rank == self._limit:
            return False
        x = self._vector(x).copy()
        norm = dnrm2(x)
        if norm == 0.:
            return False
        if self.rank:
            Q = self._basis.V
        else:
            Q = self._reserve()[:, :1]
            _balance_column(self._K, self._C, x[:, None], Q[:, 0])

        # Reorthogonalize before applying the relative dependence test.
        for _ in range(2):
            coeff = dgemv(1., Q, x, trans=1)
            x = dgemv(-1., Q, coeff, beta=1., y=x, overwrite_y=1)
        residual = dnrm2(x)
        width = Q.shape[1]
        if residual <= self._rtol * norm:
            if self.rank:
                return False
            # A constant first solution is already represented exactly.
        else:
            if width == self._limit:
                return False
            np.divide(x, residual, out=self._reserve()[:, width])
            width += 1

        V = self._storage[:, :width]
        # Only the new columns require K and C products. Older snapshots
        # retain the same prefix and their own small projected matrices.
        Kr, Cr = _project(self._K, self._C, V, self._basis)
        self._basis = Basis(V, Kr, Cr, {})
        self._coefficients = None
        return True

    def solve(self, rhs, *, mass=0., weight=1.):
        """Galerkin approximation to (mass * C + weight * K) x = rhs."""
        if not self.rank:
            raise ValueError('Empty thermal basis requires a full-order observation')
        rhs = self._vector(rhs)
        mass, weight = float(mass), float(weight)
        if not (np.isfinite(mass) and mass >= 0 and np.isfinite(weight) and weight > 0):
            raise ValueError('Expected finite mass >= 0 and weight > 0')
        b = self._basis
        if self._coefficients != (mass, weight):
            self._factor = cho_factor(mass*b.Cr + weight*b.Kr)
            self._coefficients = (mass, weight)
        return b.V @ cho_solve(self._factor, b.V.T @ rhs)

    def snapshot(self):
        """Read-only active prefix for immediate serialization by thermal_rom_cache."""
        if not self.rank:
            raise ValueError('Cannot cache an empty thermal basis')
        b = self._basis
        arrays = [a.view() for a in (b.V, b.Kr, b.Cr)]
        for a in arrays:
            a.setflags(write=False)
        return Basis(*arrays, dict(rank=self.rank, previous_rank=self._initial,
                                   added_rank=self.added_rank))
