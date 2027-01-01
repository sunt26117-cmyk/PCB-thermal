"""Fixed PCG preconditioner for a rectangular, layer-major thermal stack.

Only the preconditioner is coarsened. One aggregate comprises 2 x 2 roots
on a single plane. P is stored as one owner per row. Assemble P.T K P in
bounded row batches without a fine transpose, R, or a redirected K.
"""
from time import perf_counter

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import LinearOperator

from pcbthermal import memory


_BATCH = 8192


def _guard(stage, extra, report):
    ok, check = memory.check_desktop_growth('aggregation_' + stage, extra)
    report.setdefault('budgets', []).append(check)
    if not ok:
        required = check.get('required_bytes', extra)
        raise memory.MemoryGuardError(f'Aggregation {stage} requires {int(required)} bytes, '
                                      f'budget {check["budget_bytes"]} bytes')


def aligned_rectangle(shape, pitch, root_size):
    """Check either the base lattice or the final lattice after dyadic dives."""
    if not isinstance(root_size, (int, np.integer)) or isinstance(root_size, bool):
        return False
    root = int(root_size)
    if root <= 0 or root & (root-1):
        return False
    shape, pitch = np.asarray(shape), np.asarray(pitch)
    if (shape.shape != (2,) or shape.dtype.kind not in 'iu' or pitch.shape != (2,)
            or pitch.dtype.kind not in 'fiu' or not np.isfinite(pitch).all() or np.any(pitch <= 0)):
        return False
    ny, nx = map(int, shape)
    side = 2*root
    return (nx > 0 and ny > 0 and nx % side == 0 and ny % side == 0
            and bool(np.isclose(*pitch, rtol=1.e-12, atol=0.)))


def _layout(net, K, report):
    from .native_amg import InvalidThermalOperator

    mesh = net.mesh
    boundary = getattr(net, 'boundary', None)
    if (getattr(boundary, 'enclosed', False) or getattr(boundary, 'variable', False)
            or getattr(boundary, 'law', None) is not None or getattr(boundary, 'blocks', None)
            or getattr(boundary, 'ecu', None) is not None):
        raise ValueError('Aggregation requires fixed bare-board coefficients')
    if (net.C.ndim != 2 or net.C.shape != net.g_amb.shape or net.C.size == 0
            or net.C.dtype != np.float64 or net.g_amb.dtype != np.float64
            or not net.C.flags.c_contiguous or not net.g_amb.flags.c_contiguous):
        raise InvalidThermalOperator('Expected matching layer-major capacities and ground links')
    layers, cells = net.C.shape
    n = net.C.size
    if (not sparse.isspmatrix_csr(K) or K.shape != (n, n) or K.dtype != np.float64
            or K.indices.dtype != np.int32 or K.indptr.dtype != np.int32
            or K.indptr.shape != (n+1,) or K.indices.ndim != 1 or K.data.ndim != 1
            or not all(a.flags.c_contiguous for a in (K.data, K.indptr, K.indices))):
        raise InvalidThermalOperator('Expected board-only FP64 CSR with int32 indices')
    omitted = getattr(mesh, 'omitted_faces', None)
    if (not aligned_rectangle(mesh.shape, mesh.pitch, mesh.root_size)
            or mesh.cover is not None or mesh.face_aperture is not None
            or (omitted is not None and np.size(omitted))
            or getattr(mesh, 'residual_multi_island', 0)):
        raise ValueError('Expected a complete rectangular grid of aligned root pairs')
    ny, nx = map(int, mesh.shape)
    root = int(mesh.root_size)
    side = 2*root
    if (mesh.origin.shape != (cells, 2) or mesh.size.shape != (cells,)
            or mesh.origin.dtype.kind != 'i' or mesh.size.dtype.kind != 'i'):
        raise ValueError('Invalid leaf arrays')
    width = nx//side
    plane = width*(ny//side)
    groups = layers*plane
    if groups*(layers+4) > np.iinfo(np.int32).max or plane*4 > cells:
        raise ValueError('Invalid coarse operator size')
    report.update(rows=n, nnz=int(K.nnz), coarse_rows=groups, side_pixels=side)
    _guard('layout', nx*ny + 128*cells + 16*n + (16 << 20), report)
    if (K.indptr[0] != 0 or K.nnz != K.indices.size
            or K.nnz != K.data.size or np.any(K.indptr[1:] <= K.indptr[:-1])
            or np.diff(K.indptr).max() > layers+8 or K.indices.min() < 0 or K.indices.max() >= n
            or not K.has_canonical_format):
        raise InvalidThermalOperator('Invalid CSR rows for a balanced thermal stack')
    if (not np.isfinite(net.C).all() or np.any(net.C <= 0) or not np.isfinite(net.g_amb).all()
            or np.any(net.g_amb < 0) or not np.all(net.g_amb.max(axis=0) > 0)):
        raise InvalidThermalOperator('Expected positive capacity and a ground in each column')
    x, y = mesh.origin.astype(np.int64, copy=False).T
    size = mesh.size.astype(np.int64, copy=False)
    if (np.any(size <= 0) or np.any(size > root) or (size & (size-1)).any()
            or x.min() < 0 or y.min() < 0 or np.any(x > nx-size) or np.any(y > ny-size)
            or (x % size).any() or (y % size).any() or size @ size != nx*ny):
        raise ValueError('Invalid dyadic leaf alignment or area')
    # Equal total area plus complete coverage excludes overlaps, even
    # when the face array has already been retired after assembly.
    covered = np.zeros((ny, nx), dtype=bool)
    for s in np.unique(size):
        hit = size == s
        covered.reshape(ny//s, s, nx//s, s)[y[hit]//s, :, x[hit]//s, :] = True
    if not covered.all():
        raise ValueError('Duplicate or missing rectangular leaf')
    xy = (y//side)*width + x//side
    owner = np.arange(layers, dtype=np.intp)[:, None]*plane + xy
    return owner.ravel(), width, plane


def _check_faces(mesh, i, j):
    """Require one touching normal and positive tangential overlap."""
    from .native_amg import InvalidThermalOperator

    a, b = mesh.size[i].astype(np.int64, copy=False), mesh.size[j].astype(np.int64, copy=False)

    def overlap(axis):
        left, right = mesh.origin[i, axis], mesh.origin[j, axis]
        return np.minimum(left+a, right+b) - np.maximum(left, right)

    x, y = overlap(0), overlap(1)
    if not np.all(((x == 0) & (y > 0)) | ((x > 0) & (y == 0))):
        raise InvalidThermalOperator('Non-neighbour planar link')


def _galerkin(net, K, report):
    """Sum each inter-aggregate conductance once and mirror its FP64 sum."""
    from .native_amg import InvalidThermalOperator

    owner, width, plane = _layout(net, K, report)
    layers, cells = net.C.shape
    groups = layers*plane
    # Upper triangle has at most one link per other layer and +X,+Y.
    # Include extraction, COO -> CSR, symmetry, row batches and final CSR.
    _guard('galerkin', 64*(layers+2)*groups + 96*groups
           + 128*(layers+8)*min(_BATCH, owner.size) + (16 << 20), report)
    bands = np.zeros((groups, layers+2))
    counts = np.zeros((layers, layers), dtype=np.int64)
    ground = net.g_amb.ravel()
    anchored = np.zeros(cells, dtype=bool)
    edges = 0
    for start in range(0, len(owner), _BATCH):
        end = min(start+_BATCH, len(owner))
        ptr = K.indptr[start:end+1]
        row = np.repeat(np.arange(start, end, dtype=np.int32), np.diff(ptr))
        col = K.indices[ptr[0]:ptr[-1]]
        data = K.data[ptr[0]:ptr[-1]]
        if np.any((row[1:] == row[:-1]) & (col[1:] <= col[:-1])):
            raise InvalidThermalOperator('Duplicate or unsorted conductance')
        diag = data[row == col]
        if (diag.size != end-start or not np.isfinite(data).all() or np.any(diag <= 0)
                or np.any(data[row != col] >= 0)):
            raise InvalidThermalOperator('Invalid thermal diagonal or conductance')
        sums = np.add.reduceat(data, ptr[:-1]-ptr[0])
        tolerance = 64*np.finfo(float).eps*diag
        if np.any(np.abs(sums-ground[start:end]) > tolerance):
            raise InvalidThermalOperator('Thermal row sums disagree with the fixed ground')
        anchored[(start+np.flatnonzero(sums > tolerance)) % cells] = True
        upper = row < col
        i, j, v = row[upper], col[upper], data[upper]
        edges += len(i)
        if i.size and not np.array_equal(np.asarray(K[j, i]).ravel(), v):
            raise InvalidThermalOperator('Asymmetric thermal conductances')
        z = i//cells != j//cells
        if np.any(i[z] % cells != j[z] % cells):
            raise InvalidThermalOperator('Expected same-column vertical links')
        _check_faces(net.mesh, i[~z] % cells, j[~z] % cells)
        counts += np.bincount((i[z]//cells)*layers + j[z]//cells,
                              minlength=layers*layers).reshape(counts.shape)
        a, b = owner[i], owner[j]
        keep = a != b
        lo, hi = np.minimum(a, b)[keep], np.maximum(a, b)[keep]
        vertical = z[keep]
        east = (hi == lo+1) & (hi % width != 0)
        if np.any(~vertical & ~east & (hi != lo+width)):
            raise InvalidThermalOperator('Non-neighbour planar link')
        slot = np.where(vertical, hi//plane, np.where(east, layers, layers+1))
        np.add.at(bands, (lo, slot), v[keep])
    if 2*edges + len(owner) != K.nnz:
        raise InvalidThermalOperator('Unpaired thermal conductances')
    # Canonical, same-column links occurring in every cell give the
    # common spanning graph of each stack. Every stack has a ground.
    chain = sparse.csr_matrix(counts == cells)
    if (not anchored.all() or
            sparse.csgraph.connected_components(chain, directed=False, return_labels=False) != 1):
        raise InvalidThermalOperator('Missing ground or shared vertical chain')
    r, slot = np.nonzero(bands)
    c = np.where(slot < layers, slot*plane+r % plane, r+np.where(slot == layers, 1, width))
    upper = sparse.csr_matrix((bands[r, slot], (r, c)), shape=(groups, groups))
    del bands, r, c, slot
    A = upper + upper.T
    del upper
    # P.T K P is a grounded Laplacian. Internal faces cancel. Recover the
    # diagonal from physical grounds to avoid subtracting large internal sums.
    diag = np.bincount(owner, weights=ground, minlength=groups) - np.asarray(A.sum(axis=1)).ravel()
    if not np.isfinite(diag).all() or np.any(diag <= 0):
        raise InvalidThermalOperator('Invalid coarse diagonal')
    A = A + sparse.diags(diag, format='csr')
    A.sort_indices()
    report['coarse_nnz'] = int(A.nnz)
    return owner, A


def build(net, K, report):
    """Return a symmetric FP64 LinearOperator. K must remain fixed while in use."""
    start = perf_counter()
    owner, A = _galerkin(net, K, report)
    groups = A.shape[0]
    report['amg_workspace_estimate_bytes'] = int(160*A.nnz + 192*groups)
    _guard('amg', report['amg_workspace_estimate_bytes'], report)
    from pyamg import ruge_stuben_solver
    from pyamg.relaxation.relaxation import gauss_seidel
    from .boundaries import _fixed_v_cycle

    hierarchy = ruge_stuben_solver(
        A, max_levels=16, max_coarse=32, coarse_solver='cholesky',
        presmoother=('gauss_seidel', dict(sweep='forward')),
        postsmoother=('gauss_seidel', dict(sweep='backward')))
    last = hierarchy.levels[-1].A.shape[0]
    complexity = float(hierarchy.operator_complexity())
    report.update(amg_levels=len(hierarchy.levels), last_rows=int(last), amg_complexity=complexity)
    if last > 128 or not np.isfinite(complexity) or complexity > 4:
        raise RuntimeError('Aggregation AMG hierarchy exceeds budget')
    cycle = _fixed_v_cycle(hierarchy)
    _guard('solve', 96*owner.size + 96*groups, report)

    def apply(rhs):
        b = np.asarray(rhs, dtype=np.float64).ravel()
        x = np.zeros_like(b)
        gauss_seidel(K, x, b, sweep='forward')
        restricted = np.bincount(owner, weights=b-K @ x, minlength=groups)
        x += (cycle @ restricted)[owner]
        gauss_seidel(K, x, b, sweep='backward')
        return x

    report.update(setup_s=perf_counter()-start, setup_peak_bytes=memory.peak_rss_bytes(),
                  setup_rss_bytes=int(memory.process_rss_bytes()))
    return LinearOperator(K.shape, matvec=apply, rmatvec=apply, dtype=np.float64)
