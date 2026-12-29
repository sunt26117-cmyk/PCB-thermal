"""Offline uniform V24 matrix, excluding the separate barrel contribution.

The 25 um source lattice is aligned with every control volume. All faces
are orthogonal, so no deferred flux correction is needed. The solver and
electrical mapping belong to the caller. Run this file for small tests.
"""
from time import perf_counter
from types import SimpleNamespace as NS

import numpy as np
from scipy import sparse

from pcbthermal import laminate, memory
import verify_v24_accuracy as v24
import verify_v24_blocks as blocks
from verify_v24_accuracy import require
from verify_v24_block_faces import _mixed

_STRIP_CELLS = 32768


def _mesh(nx, ny, step):
    n = nx*ny
    bounds = np.empty((ny, nx, 4), dtype=np.int32)
    bounds[:, :, 0] = np.arange(nx)*step
    bounds[:, :, 1] = np.arange(ny)[:, None]*step
    bounds[:, :, 2:] = bounds[:, :, :2]+step
    bounds.shape = n, 4
    centers = bounds[:, :2].astype(float)
    centers += .5*step
    owner = np.empty((ny, step, nx, step), dtype=np.int32)
    owner[:] = np.arange(n, dtype=np.int32).reshape(ny, 1, nx, 1)
    owner.shape = ny*step, nx*step
    return NS(bounds=bounds, centers=centers, owner=owner, pitch=blocks.UM,
              n=n, shape=(ny, nx), area=np.full(n, step**2*blocks.UM**2),
              max_ratio=1., scale=1, quartered=None, parent=None)


class _Stencil:
    """Write each undirected conductance to both final CSR slots once.

    Every row is sorted: lower-index Z neighbours, -Y, -X, diagonal, +X,
    +Y, higher-index Z neighbours. Omit missing planar neighbours at edges.
    """
    def __init__(self, mesh, nl, pairs):
        self.n = n = mesh.n
        self.ny, self.nx = mesh.shape
        self.nz = z = [[] for _ in range(nl)]
        require(len(pairs) == nl-1, 'Unexpected number of through-plane links')
        for a, b in pairs.tolist():
            require(a != b and b not in z[a], 'Repeated or invalid through-plane link')
            z[a].append(b)
            z[b].append(a)
        # All horizontal faces are strictly positive. Contract each connected
        # sheet to one vertex before testing stack connectivity.
        graph = sparse.csr_matrix((np.ones(len(pairs)), pairs.T), shape=(nl, nl))
        require(sparse.csgraph.connected_components(graph, directed=False, return_labels=False) == 1,
                'Disconnected laminate')
        self.low = [sum(j < k for j in row) for k, row in enumerate(z)]
        self.high = [len(row)-self.low[k] for k, row in enumerate(z)]
        degree = np.full(mesh.shape, 5, dtype=np.int32)
        degree[[0, -1], :] -= 1
        degree[:, [0, -1]] -= 1
        ptr = self.ptr = np.empty(n*nl+1, dtype=np.int32)
        ptr[0] = 0
        for k, row in enumerate(z):
            np.add(degree.ravel(), len(row), out=ptr[k*n+1:(k+1)*n+1])
        np.cumsum(ptr, out=ptr, dtype=np.int32)
        self.idx = np.full(int(ptr[-1]), -1, dtype=np.int32)
        self.val = np.empty(len(self.idx))
        self.skew = 0.

    def _pair(self, a, b, ia, ib, g):
        require(np.all(self.idx[ia] == -1) and np.all(self.idx[ib] == -1), 'Occupied stencil slot')
        self.idx[ia], self.idx[ib] = b, a
        self.val[ia] = self.val[ib] = -g
        # These slots cannot be overwritten. Read back both directions
        # while their locations are available, without constructing K.T.
        self.skew = max(self.skew, float(np.max(np.abs(self.val[ia]-self.val[ib]))))

    def vertical(self, ids, a, b, g):
        def slot(k, other):
            pos = sorted(self.nz[k]).index(other)
            if other < k:
                return self.ptr[k*self.n+ids]+pos
            return self.ptr[k*self.n+ids+1]+pos-len(self.nz[k])
        self._pair(a*self.n+ids, b*self.n+ids, slot(a, b), slot(b, a), g)

    def lateral(self, k, axis, i, g):
        a = i+k*self.n
        b = a+(self.nx if axis else 1)
        after = self.ptr[a+1]-1-self.high[k]
        before = self.ptr[b]+self.low[k]
        if not axis:
            after -= i < self.n-self.nx
            before += i >= self.nx
        self._pair(a, b, after, before, g)

    def finish(self, ground, report):
        require(ground.max() > 0., 'No positive ambient conductance')
        defect = diagonal = 0.
        for k, lower in enumerate(self.low):
            for start in range(0, self.n, 65536):
                i = np.arange(start, min(start+65536, self.n), dtype=np.int32)
                rows = i+k*self.n
                links = self.ptr[rows[0]:rows[-1]+2]
                data = self.val[links[0]:links[-1]]
                pos = links[:-1]+lower+(i >= self.nx)+(i % self.nx != 0)
                require(np.all(self.idx[pos] == -1), 'Unexpected off-diagonal count')
                self.idx[pos] = rows
                local = links[:-1]-links[0]
                # Match the old adjacency.sum(axis=1) before adding ground.
                off = np.delete(data, pos-links[0])
                degree = -np.add.reduceat(off, local-np.arange(len(rows)))
                self.val[pos] = degree+ground[rows]
                require(np.isfinite(self.val[pos]).all() and degree.min() > 0., 'Invalid stencil diagonal')
                diagonal = max(diagonal, float(self.val[pos].max()))
                # K @ ones in CSR column order without two board-sized vectors.
                length = np.diff(links)
                sums = data[local]
                for j in range(1, int(length.max())):
                    sums += np.where(length > j, data[np.minimum(local+j, len(data)-1)], 0.)
                defect = max(defect, float(np.max(np.abs(sums-ground[rows]))))
        require(self.idx.min() >= 0 and max(defect, self.skew/diagonal) < 1.e-12,
                'Incomplete, asymmetric or unbalanced stencil')
        K = sparse.csr_matrix((self.val, self.idx, self.ptr), shape=(len(ground),)*2, copy=False)
        require(K.has_canonical_format and K.has_sorted_indices
                and all(np.shares_memory(a, b) for a, b in zip(
                    (K.data, K.indices, K.indptr), (self.val, self.idx, self.ptr))),
                'CSR not canonical or copied on construction')
        report.update(symmetry=self.skew/diagonal, constant_defect_W=defect, rows=K.shape[0], nnz=K.nnz)
        return K


def _columns(problem, mesh, nl, step, masks, report):
    """Use the original laminate build on strips with global exposure tests."""
    ny, nx = mesh.shape
    count = len(masks)
    ground = np.empty((nl, mesh.n))
    full = np.empty((count, mesh.n))
    heat = 0.
    area = np.zeros(count)
    minimum = np.full(nl, np.inf)
    maximum = np.full(nl, -np.inf)
    total = np.zeros(nl)
    batch = max(1, _STRIP_CELLS//nx)
    for j in range(0, ny, batch):
        stop = min(j+batch, ny)
        ids = np.arange(j*nx, stop*nx, dtype=np.int32)
        block = slice(j*nx, stop*nx)
        tile = NS(bounds=mesh.bounds[block], area=mesh.area[block], n=len(ids), owner=mesh.owner,
                  delta=np.broadcast_to(np.int32(step), (len(ids), 2)))
        fill = np.empty((count, len(ids)))
        for k, image in enumerate(masks):
            cells = image[j*step:stop*step].reshape(stop-j, step, nx, step)
            fill[k] = cells.sum(axis=(1, 3), dtype=np.int32).ravel()/(255*step**2)
        area += fill.sum(axis=1)*mesh.area[0]
        stack = blocks.laminate_stack(problem, tile, fill)
        if j == 0:
            pairs = stack.layer_pairs
            added = stack.added
            matrix = _Stencil(mesh, nl, pairs)
        require(np.array_equal(pairs, stack.layer_pairs) and len(stack.capacity) == nl,
                'Inconsistent laminate plans')
        require(np.isfinite(stack.vertical).all() and stack.vertical.min() > 0.
                and np.isfinite(stack.ground).all() and stack.ground.min() >= 0.,
                'Invalid ground or through-plane link')
        for (a, b), g in zip(pairs.tolist(), stack.vertical, strict=True):
            matrix.vertical(ids, a, b, g)
        heat += float(stack.capacity.sum())
        ground[:, block] = stack.ground
        full[:, block] = stack.full
        # Same constant retained sheet check as blocks.lateral_links. Keep
        # the original, unmodified full sheets for the via well model.
        base = stack.sheet
        base[:count] -= added[:, None]*fill
        minimum = np.minimum(minimum, base.min(axis=1))
        maximum = np.maximum(maximum, base.max(axis=1))
        total += base.sum(axis=1)
        del stack, base, fill
    require(np.all(minimum > 0.) and np.all(maximum-minimum < 1.e-15)
            and np.array_equal(minimum[count:], maximum[count:]), 'Variable retained sheet')
    require(np.all(added >= 0.) and np.isfinite(added).all(), 'Invalid copper conductance')
    raw_area = np.array([a.sum(dtype=np.uint64) for a in masks])*blocks.UM**2/255.
    error = float(abs(area-raw_area).max()/(mesh.n*mesh.area[0]))
    require(error <= 1.e-12, 'Copper area changed')
    report.update(capacity_J_K=heat, copper_area_mm2=(area*1.e6).tolist(), copper_area_error_fraction=error)
    base = total/mesh.n
    base[count:] = minimum[count:]
    return matrix, ground.ravel(), full, base, added


def _lateral(mesh, step, masks, matrix, base, added, report):
    """Uniform even steps give exactly one uncut window per shared face."""
    ny, nx = mesh.shape
    faces = 2*mesh.n-nx-ny
    # Preserve the original face scan, grouping, and sparse micro-solve
    # batch sizes. _window_flux includes a batch-dependent regularizer.
    batch = (1 << 20)//step**2
    width = np.ones(step)
    report['faces_by_layer'] = []
    smallest, largest = np.inf, -np.inf
    for k, sheet in enumerate(base):
        start = perf_counter()
        metal = k < len(masks)
        if metal:
            counters = dict(faces=faces, shapes=2, uniform=0, whole_windows=0, partial_windows=0)
            per_byte = added[k]/255.
        for axis, (rows, cols) in enumerate(((ny, nx), (nx, ny))):
            if metal:
                image = masks[k].T if axis else masks[k]
                view = image[:, step//2:-step//2].reshape(rows, step, cols-1, step)
                windows = view.transpose(0, 2, 1, 3)
            size = rows*(cols-1)
            for begin in range(0, size, batch):
                u, v = np.divmod(np.arange(begin, min(begin+batch, size), dtype=np.int32), cols-1)
                i = v*nx+u if axis else u*nx+v
                if metal:
                    pixels = windows[u, v]
                    lo = pixels.min(axis=(1, 2))
                    uniform = lo == pixels.max(axis=(1, 2))
                    counters['uniform'] += int(uniform.sum())
                    g = np.empty(len(i))
                    # Same half-pixel coordinate formula as _axis, with
                    # equal half-cell resistances and a square window.
                    r = (2*step)/(sheet+per_byte*lo[uniform])
                    g[uniform] = (4*step)/(r+r)
                    if not uniform.all():
                        mixed = ~uniform
                        film = np.full(int(mixed.sum()), sheet)
                        g[mixed] = _mixed(pixels[mixed], width, width, step*.5,
                                          film, film, per_byte, counters)
                else:
                    g = np.full(len(i), 2.*step/(step/sheet+step/sheet))
                require(np.isfinite(g).all() and g.min() > 0., 'Nonpositive shared-face conductance')
                smallest = min(smallest, float(g.min()))
                largest = max(largest, float(g.max()))
                matrix.lateral(k, axis, i, g)
        if metal:
            report['faces_by_layer'].append(dict(counters, seconds=perf_counter()-start))
    report.update(n_faces=faces, minimum_W_K=smallest, maximum_W_K=largest)


def grid(problem, src, step, report):
    """Return a Y-up uniform mesh, bare CSR, flat ambient links and well sheets."""
    b = problem.board
    require(type(step) is int and step in (2, 4) and 2 <= b.layers <= 4
            and not b.mesh_rings and not b.plated_slots and not problem.heatsinks
            and abs(src.pix-blocks.UM) < 1.e-14, 'Expected rectangular V24 board and 25 um coverage')
    ny, nx = shape = tuple(round(d/(step*blocks.UM)) for d in (b.height, b.width))
    require(min(shape) >= 2 and np.allclose(np.array(shape)*step*blocks.UM, [b.height, b.width],
                                          atol=1.e-12, rtol=0.), 'Control volumes do not tile the board')
    if b.has_outline():
        from pcbthermal.geometry import polygon_area_signed
        require(abs(abs(polygon_area_signed(b.outline))/(b.width*b.height)-1.) < 1.e-12,
                'Expected a full rectangular outline')
    nl = 1+sum(laminate.n_for_gap(d, *laminate.parameters()) for d in b.gap_thicknesses())
    n = nx*ny
    rows = nl*n
    nnz = rows+2*((2*n-nx-ny)*nl+(nl-1)*n)
    require(nnz <= np.iinfo(np.int32).max and nx <= 32768, 'Outside compact CSR range')
    csr_bytes = nnz*12+(rows+1)*4
    # Owner, byte rasters, bounds, area, centers, ground, and well sheets.
    fixed = (4+b.layers)*n*step**2 + n*(40+8*b.layers)+8*rows
    # Laminate strip, validators, gathered windows and bounded sparse solves.
    extra = csr_bytes+fixed+256*1024**2
    report.update(bare_csr_bytes=csr_bytes, assembly_extra_bytes=extra,
                  assembly_budget=v24.check_room('v24_uniform_csr', extra))
    masks = [src.raster(k)[::-1] for k in range(b.layers)]
    require(all(a.shape == (ny*step, nx*step) and a.dtype == np.uint8 for a in masks),
            'Expected complete top-down uint8 coverage')
    mesh = _mesh(nx, ny, step)
    matrix, ground, full, base, added = _columns(problem, mesh, nl, step, masks, report)
    _lateral(mesh, step, masks, matrix, base, added, report)
    bare = matrix.finish(ground, report)
    require(bare.nnz == nnz, 'Incorrect number of thermal links')
    report.update(layers=b.layers, stack_layers=nl, control_volumes=n, max_neighbor_ratio=1.,
                  grid_peak_rss_bytes=memory.peak_rss_bytes())
    return mesh, bare, ground, full


def self_test():
    """Compare every CSR entry against the old FVM on two small stacks."""
    from unittest.mock import patch
    from verify_submodel import _base_payload
    import engine
    import sys

    for layers, thickness in ((4, 1.6), (2, .35)):
        problem, _ = engine.board(_base_payload(2., 1.5, cu=[35]*layers, thick=thickness))
        rng = np.random.default_rng(528)
        masks = rng.integers(0, 256, (layers, 60, 80), dtype=np.uint8)
        masks[:, :12] = 255
        masks[:, 32:48, 11:66] = 0
        src = NS(pix=blocks.UM, raster=masks.__getitem__)
        for step in (2, 4):
            labels = np.full((3, 4), 20//step, dtype=np.int32)
            old = blocks.rectangle_grid(labels, 'coarse')
            before, after = {}, {}
            net = blocks.assemble(problem, old, src, before)
            stack = blocks.laminate_stack(problem, old, blocks.copper_fill(old, src, layers))
            order = old.owner[::step, ::step].ravel()
            take = (np.arange(net.nl)[:, None]*old.n + order).ravel()
            expected = net.K[take][:, take]
            expected.sort_indices()
            with patch.object(sys.modules[__name__], '_STRIP_CELLS', 137):
                mesh, bare, ground, sheet = grid(problem, src, step, after)
            np.testing.assert_array_equal(mesh.bounds, old.bounds[order])
            np.testing.assert_array_equal(mesh.centers, old.centers[order])
            np.testing.assert_array_equal(order[mesh.owner], old.owner)
            np.testing.assert_array_equal(mesh.area, old.area[order])
            np.testing.assert_array_equal(sheet, stack.full[:, order])
            np.testing.assert_array_equal(ground, net.ground[take])
            np.testing.assert_array_equal(bare.indptr, expected.indptr)
            np.testing.assert_array_equal(bare.indices, expected.indices)
            np.testing.assert_allclose(bare.data, expected.data, rtol=2.e-13, atol=1.e-18)
            require(bare.indices.dtype == bare.indptr.dtype == np.int32 and bare.dtype == np.float64
                    and bare.has_canonical_format and (bare != bare.T).nnz == 0, 'Invalid compact CSR')
            defect = float(np.max(np.abs(bare @ np.ones(bare.shape[0])-ground)))
            require(after['symmetry'] == 0. and after['constant_defect_W'] == defect < 1.e-15,
                    'Incorrect symmetry or row-sum report')
            for key in ('n_faces', 'minimum_W_K', 'maximum_W_K', 'capacity_J_K', 'copper_area_mm2'):
                np.testing.assert_allclose(after[key], before[key], rtol=1.e-13)
            for a, b in zip(after['faces_by_layer'], before['faces_by_layer'], strict=True):
                require(all(a[k] == b[k] for k in b if k != 'seconds'), 'Different face solve counts')
            print('PASS', step*25, 'um,', net.nl, 'layers,', bare.nnz, 'entries, max error',
                  float(np.max(abs(bare.data-expected.data))), 'W/K')
    problem.board.h_top = problem.board.h_bottom = problem.board.h_side = 0.
    try:
        grid(problem, src, 4, {})
    except v24.Unverified as exc:
        require('ambient' in str(exc), 'Unexpected rejection')
    else:
        raise AssertionError('Unanchored system accepted')
    print('PASS unanchored stack rejected')


if __name__ == '__main__':
    self_test()
