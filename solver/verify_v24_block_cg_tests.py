"""Tiny SPD diagnostics for verify_v24_block_cg. No board or artifact required."""
from contextlib import closing
import json
from unittest.mock import patch

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import spsolve

from pcbthermal import memory
from verify_v24_block_cg import BlockCG, _galerkin


def problem(side, seed=20261229):
    rng = np.random.default_rng(seed)
    ids = np.arange(4*side**2, dtype=np.int32).reshape(4, side, side)
    n = ids.size
    u, v, weights = [], [], []
    for axis in range(3):
        plane = np.moveaxis(ids, axis, 0)
        left, right = plane[:-1].ravel(), plane[1:].ravel()
        u.append(left)
        v.append(right)
        if axis:
            weights.append(rng.choice([.00003, .014], size=len(left), p=[.25, .75]))
        else:
            weights.append(np.full(len(left), 1.7e-5))
    i, j, g = np.concatenate(u), np.concatenate(v), np.concatenate(weights)
    K = sparse.csr_matrix((np.r_[g, g, -g, -g], (np.r_[i, j, i, j], np.r_[i, j, j, i])),
                          shape=(n, n))
    K += sparse.diags(np.full(n, 1.e-7))
    # A shared thermal via adds a positive semidefinite rank-one stamp
    # with both signs off diagonal.
    via = np.zeros(n)
    via[ids[0, :2, :2]] = .25
    via[ids[-1, :2, :2]] = -.25
    V = sparse.csr_matrix(via[None, :])
    K += .05*(V.T @ V)
    assert (K - sparse.diags(K.diagonal())).max() > 0
    blocks = np.arange(n//9, dtype=np.int32).reshape(4, side//3, side//3)
    owner = blocks.repeat(3, axis=1).repeat(3, axis=2).ravel()
    p = rng.permutation(n)
    return K[p][:, p].tocsr(), owner[p]


def check(side):
    K, owner = problem(side)
    K.sort_indices()
    before = K.copy()
    n = len(owner)
    R, A = _galerkin(K, owner, int(owner.max())+1)
    P = sparse.csr_matrix((np.ones(n), (np.arange(n), owner)))
    assert (R != P.T).nnz == 0
    assert abs(A-P.T @ K @ P).max() < 1.e-14
    assert (A != A.T).nnz == 0
    rng = np.random.default_rng(42)
    u, v = rng.normal(size=(2, n))
    b = np.zeros(n)
    b[10:20] = .1
    report = {}
    with closing(BlockCG(K, owner, report=report)) as solver:
        M = solver.M
        Mu, Mv = M @ u, M @ v
        assert u @ Mu > 0 and v @ Mv > 0
        assert np.isclose(u @ Mv, v @ Mu, rtol=1.e-11)
        assert np.allclose(M @ (u+v), Mu+Mv, rtol=1.e-11, atol=1.e-10)
        x = solver.solve(b)
        true_r = np.linalg.norm(b-K @ x)
        assert true_r <= 1.e-10*(1+np.linalg.norm(b))
        if n < 1024:
            direct = spsolve(K, b)
            assert np.linalg.norm(x-direct) < 1.e-8*np.linalg.norm(direct)
        x0 = x.copy()
        y = solver.solve(b, initial=x0)
        assert np.array_equal(x0, x)
        assert np.linalg.norm(b-K @ y) <= 1.e-10*(1+np.linalg.norm(b))
        assert np.all(solver.solve(0*b, initial=x) == 0)
    assert report['solves'] == 3
    assert (K != before).nnz == 0
    json.dumps(report, allow_nan=False)
    print(n, report['method'], report['iterations'], true_r)
    if n >= 4096:
        with patch.object(memory, 'check_desktop_budget', return_value=(False, {'budget_bytes': 0})):
            with np.testing.assert_raises(memory.MemoryGuardError):
                BlockCG(K, owner, report={})


if __name__ == '__main__':
    check(6)
    check(33)
