"""Check streamed PCB assembly against the full graph. --bench compares fresh processes."""
import argparse
import json
import subprocess
import sys
from time import process_time
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import scipy.sparse as sp

from adaptive import assembly
from adaptive.coupled import CoupledNetwork
from adaptive.quadtree import Mesh, build
from adaptive.recovery import gradient_operators
from electrical.barrel import BarrelModel
from pcbthermal import copper, memory
from pcbthermal.model import Problem
from stage_archive import matrix_hash


def reference(links, faces, ground):
    # Explicit endpoint tables and whole-graph CSR from 3e23309.
    idx = np.arange(ground.size).reshape(ground.shape)
    i, j, _ = faces.T
    via_i, via_j, via_g = links.vias
    upper, lower = links.layer_pairs.T
    start = np.r_[idx[:, i].ravel(), idx[upper].ravel(), via_i]
    end = np.r_[idx[:, j].ravel(), idx[lower].ravel(), via_j]
    g = np.r_[(links.foil + links.substrate).ravel(), links.vertical.ravel(), via_g]
    matrix = assembly.conductance_matrix(start, end, g, ground.ravel())
    return start, end, g, matrix


def compact(links, faces, ground):
    start, end, g = assembly._edge_arrays(links, faces)
    return start, end, g, assembly._stack_matrix(start, end, g, ground, links)


def compare(expected, actual):
    for a, b in zip(expected[:3], actual[:3]):
        np.testing.assert_array_equal(a, b)
    assert actual[0].dtype == actual[1].dtype == np.int32
    a, b = expected[-1], actual[-1]
    b.check_format(full_check=True)
    assert matrix_hash(a) == matrix_hash(b)
    assert (b-b.T).nnz == 0 and np.all(b.diagonal() > 0)


def board_cases():
    for layers in (1, 2, 4, 6):
        p = Problem.new(12, 8, layers)
        p.add_zone(1, rect=(1., 2., 9., 5.))
        p.add_heater(1, .5, rect=(2., 2., 3., 3.))
        if layers > 1:
            p.add_via(4.25, 3.25, .25)
        m = build(p, 2., 2, 1)
        net = CoupledNetwork(p, m, True, m.shape)
        assert net.hanging.size
        expected = reference(net.links, m.faces, net.g)
        compare(expected, (net.start, net.end, net.G, net.K))
        theta = np.random.default_rng(layers).normal(size=net.C.size)
        rhs = expected[-1] @ theta
        np.testing.assert_array_equal(rhs, net.K @ theta)
    print('PASS layered boards, vias, hanging faces and exact archive hashes')


def fixture(cells, faces, vias):
    # Four copper layers first, with three internal dielectric layers.
    pairs = np.array([[0, 4], [4, 1], [1, 5], [5, 2], [2, 6], [6, 3]])
    rng = np.random.default_rng(31)
    return SimpleNamespace(capacity=np.ones((7, cells)), layer_pairs=pairs,
                           vertical=rng.uniform(.01, .02, (6, cells)),
                           foil=rng.uniform(.001, .004, (7, len(faces))),
                           substrate=rng.uniform(.0001, .0002, (7, len(faces))),
                           vias=vias)


def check_anchors():
    faces = np.array([[0, 1, 0], [3, 2, 1]])
    empty = np.array([], dtype=np.intp)
    links = fixture(4, faces, (empty, empty, np.array([], dtype=float)))
    ground = np.zeros_like(links.capacity)
    ground[6, 0] = 1.
    for method in (reference, compact):
        with np.testing.assert_raises_regex(ValueError, 'Unanchored'):
            method(links, faces, ground)
    ground[2, 3] = 2.
    for u, v in [([], []), ([0], [16]), ([0, 0], [16, 16]), ([0], [6]), ([0, 0], [0, 0])]:
        # Single parallel link, repeated barrels, a non-column link and self-loops.
        links.vias = (np.array(u, dtype=int), np.array(v, dtype=int), np.arange(1., len(u)+1))
        expected = reference(links, faces, ground)
        actual = compact(links, faces, ground)
        compare(expected, actual)
        np.linalg.cholesky(actual[-1].toarray())
    for value in (0., np.nan, -1.):
        links.vias = (empty, empty, np.array([], dtype=float))
        links.vertical[1, 3] = value
        with np.testing.assert_raises_regex(ValueError, 'Invalid'):
            compact(links, faces, ground)
    print('PASS disconnected anchors, coincident links, cross-column fallback and invalid conductances')


def check_parallel_order():
    """Repeated, reversed and dielectric-parallel links with disparate weights."""
    cells = 12
    faces = np.column_stack((np.arange(cells-1), np.arange(1, cells), np.zeros(cells-1, dtype=int)))
    rng = np.random.default_rng(731)
    for count in (2, 3, 16, 97):
        i, j = [], []
        for a, b, column in ((0, 4, 3), (4, 0, 3), (0, 1, 3), (2, 3, 11), (6, 3, 0)):
            i.extend([a*cells+column]*count)
            j.extend([b*cells+column]*count)
        order = rng.permutation(len(i))
        via = (np.array(i)[order], np.array(j)[order], 10.**rng.uniform(-19., -1., len(i)))
        links = fixture(cells, faces, via)
        ground = np.zeros_like(links.capacity)
        ground[0] = .001
        expected = reference(links, faces, ground)
        with patch.object(assembly, 'conductance_matrix', side_effect=AssertionError('whole graph')):
            compare(expected, compact(links, faces, ground))
    print('PASS repeated via sums in both directions and on dielectric links')


def _barrel_map(net):
    """Project each barrel load through the same records used by the DC solver."""
    mesh, p = net.mesh, net.problem
    layers = p.board.layers
    rows, barrels = [], []
    for k, via in enumerate(p.vias):
        pixel = np.floor([via.x, via.y]/mesh.pitch).astype(int)
        inside = (mesh.origin <= pixel) & (pixel < mesh.origin+mesh.size[:, None])
        cell, = np.flatnonzero(inside.all(axis=1))
        rows.extend(cell+np.arange(layers)*len(mesh.size))
        barrels.append((k, via, k*layers+np.arange(layers)))
    size = len(rows)
    mapping = sp.csr_matrix((np.ones(size), (rows, np.arange(size))), shape=(net.C.size, size))
    circuit = SimpleNamespace(mapping=mapping, barrels=barrels, foil_count=0, size=size)
    wall = BarrelModel(circuit, net)
    np.testing.assert_allclose(circuit.mapping.sum(axis=0), 1., atol=1.e-12, rtol=0.)
    return matrix_hash(circuit.mapping), wall.h, wall.gap, wall.contact


def check_pixel_footprints():
    """A local 25 um refinement leaves the other hole on 100 um cells."""
    p = Problem.new(3.2, 2., 4)
    p.imported = copper.imported_from_rasters(np.full((4, 80, 128), 255, dtype=np.uint8), .025)
    p.add_via(1.4, .85, .25)
    p.add_via(.35, .35, .1)
    m = build(p, .2, 1, 2, allow_coarse_raster=True, via_targets=((.35e-3, .35e-3, .125e-3),))
    with patch.object(assembly, '_stack_matrix',
                      lambda i, j, g, ground, links: assembly.conductance_matrix(i, j, g, ground.ravel())):
        original = CoupledNetwork(p, m, True, m.shape)
    with patch.object(assembly, 'conductance_matrix', side_effect=AssertionError('whole graph')):
        net = CoupledNetwork(p, m, True, m.shape)
    vi, vj, _ = net.links.vias
    pairs = len(set(zip(vi, vj)))
    assert 0 < pairs < len(vi) and len(net.links.via_records) == 2
    compare((original.start, original.end, original.G, original.K), (net.start, net.end, net.G, net.K))
    for old, new in zip(_barrel_map(original), _barrel_map(net)):
        np.testing.assert_array_equal(old, new)
    print('PASS repeated pixel footprints and barrel map', net.C.size, 'rows,',
          len(vi), 'via links,', pairs, 'unique pairs, K', matrix_hash(net.K))


def measure(mode):
    n = 350
    cells = n*n
    ids = np.arange(cells).reshape(n, n)
    faces = np.column_stack((np.r_[ids[:, :-1].ravel(), ids[:-1].ravel()],
                             np.r_[ids[:, 1:].ravel(), ids[1:].ravel()],
                             np.repeat([0, 1], n*(n-1))))
    via = np.arange(0, cells, 400)
    repeated = mode in ('via_full', 'via_stream')
    if repeated:
        # Synthetic four-leaf footprints, 16 pixel contributions per leaf.
        # All six pairs of copper layers share the same 307 footprints.
        pixels = np.repeat(via, 64) + np.tile(np.repeat(np.arange(4), 16), len(via))
        a, b = np.triu_indices(4, 1)
        weights = np.random.default_rng(43).uniform(.5, 1.5, (len(via), 64))
        weights *= .02/weights.sum(axis=1, keepdims=True)
        vias = ((a[:, None]*cells+pixels).ravel(), (b[:, None]*cells+pixels).ravel(),
                np.tile(weights.ravel(), len(a)))
    else:
        vias = (via, via+cells, np.full(len(via), .02))
    links = fixture(cells, faces, vias)
    ground = np.zeros_like(links.capacity)
    ground[0] = .001
    start = process_time()
    if repeated:
        # The old duplicate fallback already used int32 endpoints. Isolate
        # just the change in matrix assembly, in separate fresh processes.
        i, j, g = assembly._edge_arrays(links, faces)
        if mode == 'via_full':
            matrix = assembly.conductance_matrix(i, j, g, ground.ravel())
        else:
            with patch.object(assembly, 'conductance_matrix', side_effect=AssertionError('whole graph')):
                matrix = assembly._stack_matrix(i, j, g, ground, links)
    else:
        i, j, g, matrix = (compact if mode == 'compact' else reference)(links, faces, ground)
    elapsed = process_time()-start
    peak = memory.peak_rss_bytes()
    print(json.dumps(dict(method=mode, nodes=ground.size, links=len(g), via_links=len(vias[0]), nnz=matrix.nnz,
                          index_bytes=i.nbytes+j.nbytes, peak_bytes=peak, cpu_s=elapsed,
                          matrix_hash=matrix_hash(matrix))))


def reference_correction(m, h):
    # Full 3e23309 gradient fits and sparse gather on the coarse side.
    i, j, axis = m.faces.T
    xy = m.centers
    tangent = 1-axis[h]
    delta = xy[j[h], tangent] - xy[i[h], tangent]
    return sum(sp.diags(delta*(tangent == a)) @ op[i[h]]
               for a, op in enumerate(gradient_operators(m)))


def check_rows(m, ids):
    selected = gradient_operators(m, rows=ids)
    for ref, got in zip(gradient_operators(m), selected):
        assert got.shape == (len(ids), ref.shape[1])
        assert matrix_hash(ref[ids]) == matrix_hash(got)


def check_mesh(name, p, m):
    net = CoupledNetwork(p, m, True, m.shape)
    h = net.hanging
    assert len(h)
    i = m.faces[h, 0]
    assert len(np.unique(i)) < len(i)
    check_rows(m, i[::-1])
    actual = matrix_hash(net.correction)
    assert matrix_hash(reference_correction(m, h)) == actual
    print('PASS', name, json.dumps(dict(leaves=len(m.size), coarse=len(np.unique(i)),
                                        hanging=len(h), correction_hash=actual)))


def check_gradients():
    from verify_stage2a_topology import _gray_bridge_raw, _raw_problem
    raw = _gray_bridge_raw(160)
    p = _raw_problem(raw, layers=[raw, np.full_like(raw, 255)])
    p.board.mesh_rings = (
        np.array([[0, 0], [8, 0], [8, 4], [0, 4]])*1e-3,
        np.array([[2.07, 1.07], [2.07, 2.54], [2.22, 2.54], [2.22, 1.07]])*1e-3)
    mesh = build(p, 3.2, 2, 2, allow_coarse_raster=True)
    assert len(mesh.omitted_faces) and np.any(mesh.cover < 1.)
    check_mesh('slot', p, mesh)
    check_rows(mesh, np.array([], dtype=int))
    check_rows(mesh, np.arange(len(mesh.size))[::-1])
    check_rows(mesh, np.flatnonzero(mesh.cover < 1.))
    with np.testing.assert_raises(IndexError):
        gradient_operators(mesh, [-1])
    # Pseudoinverse on a one-cell-wide strip and a single isolated leaf.
    strip = SimpleNamespace(faces=np.array([[0, 1, 0], [1, 2, 0]]),
                            centers=np.array([[0., 0.], [1., 0.], [2., 0.], [5., 0.]]))
    check_rows(strip, np.array([3, 1, 0, 1]))
    assert assembly._correction_operator(strip, np.empty(0, dtype=int)) is None


def check_q3():
    from verify_v24_patch import problem
    p, _ = problem()
    mesh = build(p, .8, 3, 2, allow_coarse_raster=True)
    check_mesh('Q3', p, mesh)


def striped_mesh():
    """Alternate 8-pixel-wide strips of 2x2 coarse and 1x1 fine cells."""
    ny, nx = 512, 1024
    x, y = np.arange(nx), np.arange(ny)
    coarse = (x % 16 < 8)
    origin = np.column_stack(np.nonzero(~coarse | ((x % 2 == 0) & (y[:, None] % 2 == 0))))[:, ::-1]
    size = 1+coarse[origin[:, 0]].astype(np.int32)
    grid = np.empty((ny, nx), dtype=np.int32)
    grid[origin[:, 1], origin[:, 0]] = np.arange(len(size))
    grid[1::2, coarse] = grid[::2, coarse]
    grid[:, coarse & (x % 2 == 1)] = grid[:, coarse & (x % 2 == 0)]
    faces = []
    for axis, owners in enumerate((grid, grid.T)):
        left, right = owners[:, :-1], owners[:, 1:]
        valid = (left != right) & ((np.arange(len(owners))[:, None] % 2 == 0)
                                  | (size[left] == 1) | (size[right] == 1))
        i, j = left[valid], right[valid]
        swap = size[i] < size[j]
        faces.append(np.column_stack((np.where(swap, j, i), np.where(swap, i, j), np.full_like(i, axis))))
    return Mesh(grid.shape, np.array([.025e-3, .025e-3]), origin, size,
                np.zeros((1, len(size)), dtype=bool), np.vstack(faces), {})


def measure_gradients(mode):
    mesh = striped_mesh()
    i, j, _ = mesh.faces.T
    h = np.flatnonzero(mesh.size[i] > mesh.size[j])
    start = process_time()
    correction = (reference_correction if mode == 'full' else assembly._correction_operator)(mesh, h)
    elapsed = process_time()-start
    peak = memory.peak_rss_bytes()
    print(json.dumps(dict(method=mode, leaves=len(mesh.size), coarse=len(np.unique(i[h])),
                          hanging=len(h), nnz=correction.nnz, peak_bytes=peak, cpu_s=elapsed,
                          matrix_hash=matrix_hash(correction))))


def benchmark(modes):
    rows = []
    for mode in modes:
        text = subprocess.check_output([sys.executable, '-B', __file__, '--child', mode], text=True)
        rows.append(json.loads(text))
    a, b = rows
    assert a['matrix_hash'] == b['matrix_hash'] and b.get('index_bytes', 0) <= a.get('index_bytes', 0)
    print(json.dumps(rows, allow_nan=False))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bench', action='store_true')
    parser.add_argument('--bench-vias', action='store_true', help='Compare repeated vias in fresh processes')
    parser.add_argument('--q3', action='store_true', help='Also check the real Q3 raster in the repository')
    parser.add_argument('--child', choices=('reference', 'compact', 'full', 'selected', 'via_full', 'via_stream'),
                        help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.child in ('full', 'selected'):
        measure_gradients(args.child)
    elif args.child:
        measure(args.child)
    else:
        board_cases()
        check_anchors()
        check_parallel_order()
        check_pixel_footprints()
        check_gradients()
        if args.q3:
            check_q3()
        if args.bench:
            benchmark(('reference', 'compact'))
            benchmark(('full', 'selected'))
        if args.bench_vias:
            benchmark(('via_full', 'via_stream'))
