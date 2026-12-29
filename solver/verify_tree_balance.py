"""Ordered 2:1 mesh equivalence. Add --benchmark for single-thread balance timings."""
import argparse
import random
from statistics import median
from time import process_time
from unittest.mock import patch

import numpy as np

from adaptive import quadtree as qt


def old_neighbors(leaves, root, nx=None, ny=None):
    """The original unrestricted ancestor walk, including its face ordering."""
    lookup = {cell: i for i, cell in enumerate(leaves)}
    limits = (nx, ny)
    for i, (x, y, size) in enumerate(leaves):
        for axis, (u, v) in enumerate(((x, y), (y, x))):
            limit = limits[axis]
            for edge in (u - 1, u + size):
                if limit is not None and (edge < 0 or edge >= limit):
                    continue
                side = size
                while side <= root:
                    a, b = edge // side * side, v // side * side
                    key = (a, b, side) if axis == 0 else (b, a, side)
                    j = lookup.get(key)
                    if j is not None:
                        if side > size or j < i:
                            yield j, i, axis
                        break
                    side *= 2


def old_balance(leaves, root, budget, *, nx=None, ny=None):
    """Original balance rounds for plain materials (including SI's empty lists)."""
    while True:
        faces = list(old_neighbors(leaves, root, nx, ny))
        sizes = [cell[2] for cell in leaves]
        split = {j for j, i, _ in faces if sizes[j] > 2 * sizes[i]}
        if not split:
            return leaves, np.asarray(faces, dtype=np.intp).reshape(-1, 3)
        if budget and len(leaves) + 3 * len(split) > budget:
            raise ValueError('四叉树平衡加密超出内存预算')
        updated = {}
        for index, (cell, material) in enumerate(leaves.items()):
            if index in split:
                for child in list(qt._children(*cell)):
                    updated[child] = material.copy()
            else:
                updated[cell] = material
        leaves = updated


def forest(root, nx, ny, seed):
    rng = random.Random(seed)
    cells = []

    def visit(x, y, size):
        if x >= nx or y >= ny:
            return
        if size > 1 and (x + size > nx or y + size > ny or rng.random() < .48):
            for child in qt._children(x, y, size):
                visit(*child)
        elif rng.random() > .16:
            cells.append((x, y, size))

    for y in range(0, ny, root):
        for x in range(0, nx, root):
            visit(x, y, root)
    rng.shuffle(cells)
    return {cell: [index, index % 3] for index, cell in enumerate(cells)}


def compare(leaves, root, nx, ny):
    cells = list(leaves)
    old_faces = list(old_neighbors(leaves, root, nx, ny))
    old_split = {cells[j] for j, i, _ in old_faces if cells[j][2] > 2 * cells[i][2]}
    assert qt._unbalanced_leaves(leaves, root, nx, ny) == old_split
    ref, ref_faces = old_balance(leaves, root, None, nx=nx, ny=ny)
    with patch.object(qt, '_neighbors', wraps=qt._neighbors) as neighbors:
        result, faces = qt._balance(leaves, root, None, nx=nx, ny=ny)
    assert neighbors.call_count == 1
    assert list(result.items()) == list(ref.items())
    np.testing.assert_array_equal(faces, ref_faces)
    assert faces.dtype == ref_faces.dtype
    assert list(qt._neighbors(leaves, root, nx, ny)) == old_faces


def random_cases():
    for seed in range(50):
        root = 2 ** (seed % 6)
        nx, ny = 2 * root + 3, root + 7
        leaves = forest(root, nx, ny, seed)
        compare(leaves, root, nx, ny)
        compare(leaves, root, None, None)
    compare({}, 16, 3, 5)
    # A 16:1 jump, untouched missing quadrants and a second root-sized neighbour.
    leaves = {(0, 0, 16): [], (16, 0, 1): [], (0, 16, 16): []}
    compare(leaves, 16, 17, 32)
    ref, _ = old_balance(leaves, 16, None, nx=17, ny=32)
    for budget in range(len(leaves), len(ref) + 1):
        for balance in (old_balance, qt._balance):
            try:
                result, _ = balance(leaves, 16, budget, nx=17, ny=32)
            except ValueError as exc:
                assert budget < len(ref) and str(exc) == '四叉树平衡加密超出内存预算'
            else:
                assert budget == len(ref) and list(result.items()) == list(ref.items())
    print('50 shuffled forests with and without bounds, empty forest and multi-round budgets passed')


def cut_cell():
    from verify_geometry_stage1 import board_problem

    notch = np.array([(0, 0), (8, 0), (8, 4), (4, 4), (4, 1.5), (0, 1.5)]) * 1e-3
    problem = board_problem(8, 4, (notch,))
    problem.add_zone(1, rect=(.5, .5, 1.5, 1.4))
    parent, fine = (0, 0, 4), (4, 0, 1)
    leaves = {parent: np.zeros(2, bool), fine: np.zeros(2, bool)}
    cover, edge = {parent: .375}, {parent: .011}
    args = dict(nx=8, ny=4, pitch=np.array([.001, .001]), sub=4, rings=[notch],
                board=problem.board, zones=problem.zones, leaf_cover=cover, leaf_edge=edge)
    # Two children survive, but the conservative pre-split budget still charges three.
    try:
        qt._balance(leaves, 4, 4, **args)
    except ValueError as exc:
        assert str(exc) == '四叉树平衡加密超出内存预算'
    else:
        raise AssertionError('cut-cell balance exceeded its budget')
    assert cover == {parent: .375} and edge == {parent: .011}
    result, faces = qt._balance(leaves, 4, 5, **args)
    left, right = (0, 0, 2), (2, 0, 2)
    assert list(result) == [left, right, fine] and set(edge) == {left, right}
    np.testing.assert_allclose([cover[left], cover[right]], [.75, .75], atol=1e-14, rtol=0)
    np.testing.assert_array_equal(result[left], [True, False])
    np.testing.assert_array_equal(result[right], [False, False])
    np.testing.assert_array_equal(faces, list(old_neighbors(result, 4, 8, 4)))


def board_cases():
    import engine
    from verify_geometry_stage1 import board_problem
    from verify_geometry_stage2 import _outline_with_holes_gerber
    from verify_si_board_caps import board_for, plates
    from signal_integrity import board_caps

    outer = [(0, 0), (19, 0), (19, 11), (0, 11)]
    outline = engine.gerber.read_outline(_outline_with_holes_gerber(outer))
    drill = engine.gerber.read_drill(
        "M48\nMETRIC,TZ\n;TYPE=NON_PLATED\nT1C1.234\n%\nT1\nX5.137Y5.273\n"
        "X10.100Y6.100G85X15.100Y6.100\nM30\n", 'NPTH.drl')
    rings = engine._mesh_rings(outline, [drill], outline.bbox)
    assert len(rings) == 3
    problem = board_problem(19, 11, rings)
    problem.add_zone(1, rect=(2, 3, 15, 9))
    mesh = qt.build(problem, cell_mm=4, max_level=3)
    qt.validate_mesh_topology(mesh)

    # Use the old face-based split criterion with the same physical cut-cell code.
    def old_marks(leaves, root, nx, ny):
        cells = list(leaves)
        return {cells[j] for j, i, _ in old_neighbors(leaves, root, nx, ny)
                if cells[j][2] > 2 * cells[i][2]}

    with patch.object(qt, '_unbalanced_leaves', old_marks), patch.object(
            qt, '_neighbors', lambda leaves, root, nx, ny, balanced: old_neighbors(leaves, root, nx, ny)):
        ref = qt.build(problem, cell_mm=4, max_level=3)
    for name in ('origin', 'size', 'faces', 'copper', 'cover', 'edge_length',
                 'face_aperture', 'omitted_faces', 'extra_level', 'root_size'):
        np.testing.assert_array_equal(getattr(mesh, name), getattr(ref, name))
    assert mesh.cut_copper.keys() == ref.cut_copper.keys()
    for layer in mesh.cut_copper:
        np.testing.assert_array_equal(mesh.cut_copper[layer], ref.cut_copper[layer])

    board = board_for(plates())
    args = (board, {'GND': 0, 'U': 1, 'H_A': 2}, .25, .5, 'GND')
    actual_si = board_caps._mesh(*args)
    with patch.object(board_caps, '_balance', old_balance):
        expected_si = board_caps._mesh(*args)
    for actual, expected in zip(actual_si[:-1], expected_si[:-1]):
        np.testing.assert_array_equal(actual, expected)
    assert actual_si[-1] == expected_si[-1]
    print(f'Drill and routed slot {len(mesh.size)} leaves/{len(mesh.faces)} faces, '
          f'SI {len(actual_si[0])} leaves/{len(actual_si[1])} faces passed')


def timed_case(label, leaves, root, budget, nx, ny, *, new=qt._balance):
    samples = [[], []]
    for idx in (0, 1, 1, 0, 0, 1, 1, 0, 0, 1):
        start = process_time()
        result, faces = (old_balance, new)[idx](leaves, root, budget, nx=nx, ny=ny)
        samples[idx].append((process_time() - start) * 1000)
        if idx == 0:
            ref, ref_faces = result, faces
        else:
            assert list(result) == list(ref)
            np.testing.assert_array_equal(list(result.values()), list(ref.values()))
            np.testing.assert_array_equal(faces, ref_faces)
    old, new = map(median, samples)
    print(f'{label} {len(leaves)} -> {len(result)} leaves, median process time '
          f'old {old:.2f} ms, new {new:.2f} ms ({old / new:.2f}x)')
    return result, faces


def thermal_benchmark():
    """Compare the actual thermal forest, before the first balance pass."""
    from benchmark_bldc_pulse import reconstructed
    from electrical.coupling import probe_solver
    balance = qt._balance
    seen = []

    def measure(leaves, root, budget, **kw):
        # The simple reference copies material at splits. Restrict it to
        # rectangular masks with no vector-zone or cut-cell resampling.
        assert not kw['rings'] and not kw['zones']
        seen.append(len(leaves))
        def actual(cells, root, budget, **bounds):
            return balance(cells, root, budget, **kw)
        return timed_case('BLDC thermal', leaves, root, budget, kw['nx'], kw['ny'], new=actual)

    # Explicitly exercise the sparse balance pass, even when production
    # would choose the rectangular pyramid (see verify_raster_tree.py).
    with patch.object(qt, '_use_raster_pyramid', return_value=False), patch.object(qt, '_balance', measure):
        probe_solver(reconstructed())
    assert seen


def benchmark():
    from signal_integrity import board_caps
    from verify_si_board_caps import bldc_input, board_for

    nx, ny, root = 192, 144, 8
    dense = {(x, y, 1): [] for y in range(ny) for x in range(nx)}
    mixed = forest(root, nx, ny, 2026)
    balanced, _ = old_balance(mixed, root, None, nx=nx, ny=ny)
    for label, leaves in [('uniform single pass', dense), ('mixed single pass', balanced),
                          ('mixed multiple passes', mixed)]:
        timed_case(label, leaves, root, None, nx, ny)

    def measure_si(leaves, root, budget, *, nx, ny):
        result, faces = timed_case('BLDC SI', leaves, root, budget, nx, ny)
        timed_case('BLDC SI balanced single pass', result, root, budget, nx, ny)
        return result, faces

    board = board_for(bldc_input())
    with patch.object(board_caps, '_balance', measure_si):
        board_caps._mesh(board, {'GND': 0, 'U': 1, 'H_A': 2}, .5, 2., 'GND')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--benchmark', action='store_true')
    parser.add_argument('--thermal', action='store_true', help='Also time BLDC thermal balancing')
    args = parser.parse_args()
    random_cases()
    cut_cell()
    board_cases()
    if args.benchmark:
        benchmark()
    if args.thermal:
        thermal_benchmark()
