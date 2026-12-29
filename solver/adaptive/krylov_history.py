"""Initial guesses for a sequence of solves on one fixed SPD operator.

The caller owns the operator, runs the original solve and all residual checks,
and discards this object on a failed/rejected step. No probes or Schur columns.
For enclosure solves all vectors are in reduced coordinates before back substitution.
"""
import math

import numpy as np
from scipy.linalg.blas import daxpy


def _norm2(x):
    return float(x @ x)


class _History:
    """Rolling secants (v, Av). Only one row of the Gram matrix changes."""
    def __init__(self, depth):
        self.depth = depth
        self.pairs = []
        self.gram = np.zeros((depth, depth))

    def append(self, x, ax, anchor):
        if len(self.pairs) == self.depth:
            v, w = self.pairs.pop(0)
            self.gram[:-1, :-1] = self.gram[1:, 1:]
        else:
            v, w = np.empty_like(x), np.empty_like(ax)
        np.subtract(ax, anchor[1], out=w)
        ww = _norm2(w)
        if not math.isfinite(ww) or ww <= (2.e-13)**2:
            return False
        np.subtract(x, anchor[0], out=v)
        j = len(self.pairs)
        for i, (_, prev) in enumerate(self.pairs):
            self.gram[j, i] = self.gram[i, j] = w @ prev
        self.gram[j, j] = ww
        self.pairs.append((v, w))
        return True

    def project(self, g, gg):
        """Minimise ||g - W c||. Drop older directions on poor conditioning."""
        n = len(self.pairs)
        dots = np.array([w @ g for _, w in self.pairs])
        for i in range(n):
            gram = self.gram[i:n, i:n]
            b = dots[i:]
            if i == n - 1:
                c = b / gram[0, 0]
            else:
                scale = np.sqrt(gram.diagonal())
                # The condition threshold applies to the scaled Gram matrix.
                try:
                    lam, q = np.linalg.eigh(gram / scale[:, None] / scale)
                except np.linalg.LinAlgError:
                    continue
                if lam[0] <= 1.e-10 * lam[-1]:
                    continue
                c = (q @ ((q.T @ (b / scale)) / lam)) / scale
            if not float(np.abs(c).sum()) <= 12.:
                continue
            # At a least squares minimum, ||g-Wc||^2 = g.g - c.(W.T g).
            remaining = gg - float(c @ b)
            if -1.e-7 * gg <= remaining <= gg:
                return c, max(0., remaining)
        return (), gg


class KrylovHistory:
    """Fischer-style residual projection centred on the latest verified solve.

    Keep four steady directions or two each for the first and second
    transient iterations. Use the verified Ax from the interior solve.
    """
    def __init__(self, A, stats):
        self.A = A
        self.stats = stats
        self.depth = dict(first=2, second=2, steady=4)
        self.history = {}
        self.last = self.anchor = None
        # The retained arrays are at most ten FP64 vectors, including x and Ax.
        self.roundoff2 = A.shape[0] * (128 * np.finfo(float).eps)**2

    def _count(self, key, value=1):
        key = 'k_' + key
        self.stats[key] = self.stats.get(key, 0) + value

    def clear(self):
        if self.last is not None:
            self._count('resets')
        self.history.clear()
        self.last = self.anchor = None

    @staticmethod
    def _phase(m):
        if m['stage'] == 'steady':
            return 'steady'
        if m['stage'] == 'transient' and m['weight'] == .5:
            return {1: 'first', 2: 'second'}.get(m['iteration'])
        return None

    def _continuous(self, m):
        if self.last is None:
            return False
        stage, iteration, dt, weight, scale, start = self.last
        if stage != m['stage']:
            return False
        if stage == 'steady':
            return m['iteration'] == iteration + 1
        if (dt, weight, scale) != (m['dt'], m['weight'], m['scale']):
            return False
        if m['iteration'] == 1:
            return iteration == 2 and start + dt == m['start']
        return iteration == 1 and start == m['start']

    def before(self, rhs, initial, meta):
        phase = self._phase(meta)
        if phase is None or not self._continuous(meta):
            self.clear()
            return initial
        if self.anchor is None:
            return initial
        hist = self.history.get(phase)
        if phase != 'steady' and (hist is None or not hist.pairs):
            return initial
        x, ax = self.anchor
        g = np.empty_like(rhs)
        if phase != 'steady':
            # Schur reduction and (guess - before) can round differently.
            # A genuine mismatch means this is not the warm start we expect.
            if initial is None or not _norm2(np.subtract(initial, x, out=g)) <= self.roundoff2:
                self._count('seed_mismatch')
                self.clear()
                return initial
        np.subtract(rhs, ax, out=g)
        gg = _norm2(g)
        if not math.isfinite(gg):
            self.clear()
            return initial
        base = gg
        if phase == 'steady':
            # The original seed is relaxed and generally differs from x.
            if initial is None:
                base = _norm2(rhs)
            elif not np.array_equal(initial, x):
                self._count('steady_seed_spmv')
                base = _norm2(rhs - self.A @ initial)
        if not math.isfinite(base) or base <= (2.e-13)**2:
            self._count(phase + '_small')
            return initial
        c, remaining = (), gg
        if hist and hist.pairs and gg > (2.e-13)**2:
            c, remaining = hist.project(g, gg)
            if len(c) < len(hist.pairs):
                self._count(phase + '_truncated')
        if remaining >= .9**2 * base:
            self._count(phase + '_no_gain')
            return initial
        # Reuse g as the returned buffer. No alias to caller or history.
        np.copyto(g, x)
        if len(c):
            for a, (v, _) in zip(c, hist.pairs[-len(c):]):
                g = daxpy(v, g, a=a)
        if not np.isfinite(g).all():
            self.clear()
            return initial
        self._count(phase + '_used')
        self._count(phase + '_dirs', len(c))
        self._count(phase + '_est_ratio_sum', math.sqrt(remaining / base))
        return g

    def after(self, solution, ax, meta):
        phase = self._phase(meta)
        if phase is None:
            return
        self.last = tuple(meta[k] for k in ('stage', 'iteration', 'dt', 'weight', 'scale', 'start'))
        if self.anchor is None:
            self.anchor = solution.copy(), ax.copy()
        else:
            if phase not in self.history:
                self.history[phase] = _History(self.depth[phase])
            if not self.history[phase].append(solution, ax, self.anchor):
                self._count(phase + '_tiny_direction')
            np.copyto(self.anchor[0], solution)
            np.copyto(self.anchor[1], ax)
        vectors = 2 * (1 + sum(len(h.pairs) for h in self.history.values()))
        self.stats['k_max_bytes'] = max(self.stats.get('k_max_bytes', 0), vectors * solution.nbytes)
