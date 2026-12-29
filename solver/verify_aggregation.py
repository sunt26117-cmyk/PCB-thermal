"""Small, independent checks of the fixed rectangular-stack preconditioner."""
import json
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import cg, spsolve

from adaptive import aggregation
from adaptive.boundaries import FrozenFactor
from adaptive.coupled import CoupledNetwork
from adaptive.native_amg import InvalidThermalOperator
from adaptive.quadtree import Mesh, build
from pcbthermal import copper, memory
from pcbthermal.model import Problem
from stage_archive import matrix_hash


def board():
    p = Problem.new(3.2, 2., 4)
    p.imported = copper.imported_from_rasters(np.full((4, 80, 128), 255, dtype=np.uint8), .025)
    p.add_via(1.4, .85, .25)
    p.add_via(.35, .35, .1)
    mesh = build(p, .2, 1, 2, allow_coarse_raster=True, via_targets=((.35e-3, .35e-3, .125e-3),))
    legacy = CoupledNetwork(p, mesh, True, mesh.shape)
    net = CoupledNetwork(p, mesh, True, mesh.shape)
    assert net.hanging.size and len(net.links.via_records) == 2
    data = {'nonlinear': {}, 'environment': {'mode': 'bare'}}
    net.aggregate_steady = True
    # Recreate the former out-of-place update independently. The two
    # assembled networks share geometry only. Their CSR storage is private.
    original = legacy.K
    before = matrix_hash(original)
    assert matrix_hash(net.K) == before and not np.shares_memory(original.data, net.K.data)
    old_ground = legacy.g
    legacy.attach_boundary(data, [])
    reference = original + sparse.diags((legacy.g_amb-old_ground).ravel(), format='csr')
    after = matrix_hash(reference)
    assert before != after and matrix_hash(original) == before
    assert matrix_hash(legacy.K) == after and matrix_hash(net.K) == before
    private = net.K
    storage = private.indptr, private.indices, private.data
    net.attach_boundary(data, [])
    assert net.K is private and net.anchors_preserved
    for old, new in zip(storage, (net.K.indptr, net.K.indices, net.K.data)):
        assert np.shares_memory(old, new)
    np.testing.assert_array_equal(net.g_amb, legacy.g_amb)
    assert matrix_hash(net.K) == matrix_hash(legacy.K) == after
    assert legacy.finalize_fixed_steady() and legacy.K.format == 'csc'
    assert net.finalize_fixed_steady() and net.K is private
    assert matrix_hash(net.K) == matrix_hash(legacy.K.tocsr()) == after
    assert matrix_hash(original) == before
    print('PASS independent legacy and in-place boundary CSR hashes through steady finalization')
    return net


def check_alignment():
    # An extra dyadic dive scales root and pixel count together. V24 has
    # 1000 x 1000 cells before two local dives to a 25 um raster.
    for sub in (1, 2, 4):
        shape = (1000*sub, 1000*sub)
        pitch = (1.e-4/sub, 1.e-4/sub)
        assert aggregation.aligned_rectangle(shape, pitch, 2*sub)
        assert not aggregation.aligned_rectangle(shape, pitch, 8*sub)
    for shape, pitch, root in (((8, 10), (1., 1.), 2), ((4, 4), (1., 2.), 1),
                               ((0, 4), (1., 1.), 1), ((8, 4), (0., 0.), 1),
                               ((8, 4), (np.nan, 1.), 1), ((6, 6), (1., 1.), 3),
                               ((4., 4), (1., 1.), 2), ((4, 4), (1., 1.), 2.)):
        assert not aggregation.aligned_rectangle(shape, pitch, root)
    print('PASS paired-root eligibility on base and refined lattices')


def check_projection(net):
    mesh, K = net.mesh, net.K
    # Independent construction from physical centers, in a distinct order
    # from the fine CSR traversal, including a batch break within each layer.
    pitch = 2*mesh.root_size*mesh.pitch
    x, y = np.floor(mesh.centers/pitch).astype(int).T
    nx, ny = np.array(mesh.shape[::-1])//(2*mesh.root_size)
    ids = np.ravel_multi_index((np.arange(len(net.C))[:, None], y, x), (len(net.C), ny, nx))
    P = sparse.csr_matrix((np.ones(net.C.size), (np.arange(net.C.size), ids.ravel())))
    exact = (P.T @ K @ P).toarray()
    with patch.object(aggregation, '_BATCH', 73):
        owner, A = aggregation._galerkin(net, K, {})
    np.testing.assert_array_equal(owner, ids.ravel())
    np.testing.assert_allclose(A.toarray(), exact, atol=1.e-14, rtol=1.e-13)
    assert (A-A.T).nnz == 0
    np.linalg.cholesky(A.toarray())
    assert matrix_hash(A) == matrix_hash(aggregation._galerkin(net, K, {})[1])
    print('PASS explicit P.T K P and batch independence, max abs W/K', np.abs(A.toarray()-exact).max())


def check_pcg(net):
    K = net.K
    report = {}
    M = aggregation.build(net, K, report)
    assert report['amg_levels'] > 1 and report['last_rows'] <= 128
    assert [b['stage'] for b in report['budgets']] == [
        'aggregation_layout', 'aggregation_galerkin', 'aggregation_amg', 'aggregation_solve']
    rng = np.random.default_rng(444)
    for u, v in rng.normal(size=(3, 2, K.shape[0])):
        a, b = M @ u, M @ v
        assert u @ a > 0 and v @ b > 0
        np.testing.assert_allclose(u @ b, v @ a, rtol=1.e-11)
        np.testing.assert_allclose(M @ (u+2*v), a+2*b, rtol=1.e-10, atol=1.e-9)
        np.testing.assert_array_equal(M @ u, a)
    rhs = np.zeros(net.C.size)
    rhs[36] = .003
    steps = []
    rise, info = cg(K, rhs, M=M, rtol=0., atol=1.e-12, maxiter=500,
                    callback=lambda _: steps.append(1))
    residual = np.linalg.norm(rhs-K @ rise)
    error = np.max(np.abs(rise-spsolve(K, rhs)))
    assert info == 0 and residual < 1.e-11 and error < 1.e-7
    report.update(iterations=len(steps), residual_W=residual, max_error_K=error)
    print('PASS fixed linear operator and PCG vs direct', json.dumps(report, allow_nan=False))


def check_dense_spd():
    # One coarse column in X. Probe every basis vector, including the
    # single-level Cholesky fallback of the common PyAMG V-cycle.
    origin = np.column_stack(np.indices((6, 2))[::-1].reshape(2, -1))
    cells = len(origin)
    mesh = Mesh((6, 2), np.ones(2), origin, np.ones(cells, dtype=int), None, None, {})
    net = SimpleNamespace(mesh=mesh, C=np.ones((2, cells)), g_amb=np.full((2, cells), .1))
    xy = np.abs(origin[:, None]-origin[None, :]).sum(axis=2) == 1
    adj = np.kron(np.eye(2), xy) + np.kron([[0, 1], [1, 0]], np.eye(cells))
    K = sparse.csr_matrix(np.diag(.1 + adj.sum(axis=1))-adj)
    M = aggregation.build(net, K, {})
    dense = M @ np.eye(K.shape[0])
    np.testing.assert_allclose(dense, dense.T, atol=1.e-14, rtol=1.e-13)
    np.linalg.cholesky(dense)
    # Break just one column's spanning chain while keeping a valid SPD
    # matrix, all row sums, and all nonzero off-diagonals negative.
    disconnect = sparse.csr_matrix(([1., 1., -1., -1.],
                                    ([0, cells, 0, cells], [0, cells, cells, 0])), shape=K.shape)
    with np.testing.assert_raises_regex(InvalidThermalOperator, 'shared vertical chain'):
        aggregation.build(net, K-disconnect, {})
    print('PASS direct SPD check of every operator column')


def check_rejections(net):
    K, mesh = net.K, net.mesh
    cells = net.C.shape[1]

    def reject(matrix=K, expected=InvalidThermalOperator):
        digest = matrix_hash(matrix)
        with np.testing.assert_raises(expected) as error:
            aggregation.build(net, matrix, {})
        assert type(error.exception) is expected
        assert matrix_hash(matrix) == digest

    duplicate = mesh.origin.copy()
    i, j = np.flatnonzero(mesh.size == mesh.size[0])[:2]
    duplicate[i] = duplicate[j]
    for target, key, value in (
            (mesh, 'shape', (mesh.shape[0]-1, mesh.shape[1])), (mesh, 'origin', duplicate),
            (mesh, 'cover', np.ones(cells)), (mesh, 'pitch', np.array([1., 2.])),
            (mesh, 'residual_multi_island', 1), (mesh, 'face_aperture', np.ones(1)),
            (mesh, 'omitted_faces', np.array([[0, 1, 0]])),
            (net.boundary, 'variable', True), (net.boundary, 'enclosed', True),
            (net.boundary, 'law', object())):
        with patch.object(target, key, value):
            reject(expected=ValueError)
    for key, value in (('g_amb', np.zeros_like(net.g_amb)), ('g_amb', net.g_amb[:, :-1]),
                       ('C', np.zeros_like(net.C)), ('C', np.full_like(net.C, np.inf))):
        with patch.object(net, key, value):
            reject()
    reject(K.tocsc())
    reject(K.astype(np.float32))
    reject(K[:-1, :-1])
    reject(sparse.block_diag((K, [[1.]]), format='csr'))
    for key, value in (('indices', K.indices.astype(np.int64)), ('indptr', K.indptr[:-1])):
        bad = K.copy()
        setattr(bad, key, value)
        reject(bad)
    bad = K.copy()
    bad.indices[1] = K.shape[0]
    reject(bad)
    bad = K.copy()
    bad.indices[1] = bad.indices[0]
    reject(bad)
    for value in (np.nan, 1., -1.):
        bad = K.copy()
        bad.data[1] = value
        reject(bad)
    bad = K.copy()
    # Preserve all row sums to exercise symmetry validation independently.
    bad.data[0] += 1.
    bad.data[1] -= 1.
    reject(bad)
    # A bad fine operator must not trigger a second solve with Jacobi.
    with patch.object(net, 'aggregate_steady', True), \
            patch('adaptive.coupled.JacobiCG', side_effect=AssertionError('unsafe fallback')):
        factor = FrozenFactor(net, 0)
        for _ in range(2):
            with np.testing.assert_raises_regex(InvalidThermalOperator, 'Asymmetric'):
                factor.solve(bad, np.ones(K.shape[0]), None)
        with patch.object(memory, 'check_desktop_budget', return_value=(False, dict(budget_bytes=0))):
            for _ in range(2):
                with np.testing.assert_raises(memory.MemoryGuardError):
                    factor.solve(K, np.ones(K.shape[0]), None)
        factor.close()
    for j in (cells+1, cells-1):
        # Grounded positive conductance to the wrong vertical or planar cell.
        link = sparse.csr_matrix(([1., 1., -1., -1.], ([0, j, 0, j], [0, j, j, 0])), shape=K.shape)
        reject(K+link)
    reject(sparse.eye(K.shape[0], format='csr'))
    for stage in ('layout', 'galerkin', 'amg', 'solve'):
        def budget(name, required):
            ok = name != 'aggregation_'+stage
            return ok, dict(stage=name, budget_bytes=int(required) if ok else 0)

        report = {}
        with patch.object(memory, 'check_desktop_budget', side_effect=budget):
            with np.testing.assert_raises(memory.MemoryGuardError):
                aggregation.build(net, K, report)
        assert report['budgets'][-1]['stage'] == 'aggregation_'+stage
    with patch('pyamg.ruge_stuben_solver', side_effect=MemoryError('allocation denied')):
        with np.testing.assert_raises(MemoryError):
            aggregation.build(net, K, {})
    for rows, complexity in ((129, 1.), (32, 4.1), (32, np.nan)):
        stalled = SimpleNamespace(levels=[SimpleNamespace(A=sparse.eye(rows))],
                                  operator_complexity=lambda: complexity)
        with patch('pyamg.ruge_stuben_solver', return_value=stalled):
            with np.testing.assert_raises_regex(RuntimeError, 'hierarchy exceeds budget'):
                aggregation.build(net, K, {})
    print('PASS invalid layouts, operators, all four budget refusals and AMG allocation failure')


if __name__ == '__main__':
    check_alignment()
    net = board()
    before = matrix_hash(net.K)
    check_projection(net)
    check_pcg(net)
    check_dense_spd()
    check_rejections(net)
    assert matrix_hash(net.K) == before
    print('PASS unmodified fine CSR', before)
