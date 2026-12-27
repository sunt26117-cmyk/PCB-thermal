"""Native phase 1 acceptance (provisional V22 area/capacity and V23 slot topology)."""
import json
import math

import numpy as np
from scipy.sparse.csgraph import connected_components
from shapely import Polygon, box, intersection, area

import engine
from adaptive.assembly import Network
from electrical.topology import Topology
from pcbthermal import fvm, model
from verify_adaptive import gap as check_resin_gap
from verify_submodel import _make_outline_gerber


def report(name, **values):
    print(name, json.dumps(values, allow_nan=False), flush=True)


def relative_error(actual, reference):
    difference = abs(actual - reference)
    return difference / abs(reference) if reference else difference


def board_problem(width_mm, height_mm, rings):
    board = model.Board(width=width_mm * 1e-3, height=height_mm * 1e-3,
                        layers=2, thickness=1.6e-3, copper_thickness=[35e-6, 35e-6],
                        outline=rings[0], mesh_rings=rings, h_top=12., h_bottom=10., h_side=0.)
    problem = model.Problem(board=board)
    problem.add_heater(1, .1, rect=(1., 1., 2., 2.))
    return problem


def v22():
    # Import an off-grid NPTH through the production drill-to-ring path.
    outline_mm = [(0., 0.), (18., 0.), (18., .027), (3.067, 12.), (0., 12.)]
    outline = engine.gerber.read_outline(_make_outline_gerber(outline_mm))
    drill = engine.gerber.read_drill(
        "M48\nMETRIC,TZ\n;TYPE=NON_PLATED\nT1C1.234\n%\nT1\nX5.137Y5.273\nM30\n", "NPTH.drl")
    rings = engine._mesh_rings(outline, [drill], outline.bbox)
    assert len(rings) == 2 and len(rings[1]) == 128, "NPTH must have exactly 128 distinct vertices"
    assert np.unique(rings[1], axis=0).shape[0] == 128

    # Independent GEOS geometry in millimetres; production rings use metres.
    radius = .617
    angles = 2 * math.pi * np.arange(128) / 128
    hole_mm = np.column_stack((5.137 + radius*np.cos(angles), 5.273 + radius*np.sin(angles)))
    domain = Polygon(outline_mm, [hole_mm])
    area_m2 = domain.area * 1e-6
    round_error = relative_error(Polygon(hole_mm).area, math.pi * radius**2)
    assert round_error < .000402

    x, y = np.meshgrid(np.arange(36) * .5, np.arange(24) * .5)
    fractions = area(intersection(box(x, y, x + .5, y + .5), domain)) / .25
    tiny = fractions[(fractions > 1e-12) & (fractions < .01)]
    assert tiny.size > 0
    problem = board_problem(18, 12, rings)
    # One known 2 mm x 2 mm patch is wholly inside the board.
    problem.add_zone(1, rect=(1., 1., 3., 3.))
    board = problem.board
    mat = board.materials
    copper_volume = 4e-6 * board.copper_thickness[0]
    capacity_ref = ((area_m2 * board.thickness - copper_volume) * mat.rho_fr4 * mat.cp_fr4
                    + copper_volume * mat.rho_copper * mat.cp_copper)
    fnet = fvm.Network(problem, 36, 24)
    qnet = Network(problem, cell_mm=2, max_level=2)
    for name, measured_area, measured_capacity in (
            ('regular', fnet.cover.sum()*fnet.dx*fnet.dy, fnet.C.sum()),
            ('quadtree', qnet.mesh.area.sum(), qnet.C.sum())):
        area_error = relative_error(measured_area, area_m2)
        capacity_error = relative_error(measured_capacity, capacity_ref)
        report('V22', mesh=name, area_ref_m2=area_m2, area_m2=float(measured_area),
               capacity_ref_J_K=capacity_ref, capacity_J_K=float(measured_capacity),
               area_relative_error=area_error, capacity_relative_error=capacity_error,
               circle_approximation_error=round_error, slivers=int(tiny.size),
               minimum_sliver_fraction=float(tiny.min()))
        assert area_error <= 1e-10 and capacity_error <= 1e-10, (name, area_error, capacity_error)


def check_partition(name, matrix, xcoords, ground, physical):
    matrix = matrix.tocsr()[physical][:, physical]
    ground = ground[physical]
    left = xcoords[physical] < .010
    assert left.any() and (~left).any()
    cross = matrix[left][:, ~left]
    reverse = matrix[~left][:, left]
    assert cross.count_nonzero() == 0 and reverse.count_nonzero() == 0
    matrix_norm = np.asarray(abs(matrix).sum(axis=1)).max()
    skew_norm = np.asarray(abs(matrix - matrix.T).sum(axis=1)).max()
    symmetry_error = relative_error(skew_norm, 0.) / matrix_norm if matrix_norm else abs(skew_norm)
    assert symmetry_error <= 1e-12

    components, labels = connected_components(matrix, directed=False)
    assert components == 2, (name, components)
    assert np.unique(labels[left]).size == np.unique(labels[~left]).size == 1
    anchors = np.bincount(labels, weights=ground, minlength=components)
    assert np.all(anchors > 0)
    report('V23', mesh=name, connected_components=int(components),
           nonzero_cross_slot_edges=int(cross.count_nonzero()+reverse.count_nonzero()),
           minimum_component_ground_W_K=float(anchors.min()), relative_inf_symmetry_error=symmetry_error)


def v23():
    # A 0.15 mm air slot separates all copper and FR-4 on a board with 0.5 mm thermal cells.
    outer = np.array([[0, 0], [20, 0], [20, 10], [0, 10]]) * 1e-3
    slot = np.array([[9.925, -.5], [9.925, 10.5], [10.075, 10.5], [10.075, -.5]]) * 1e-3
    problem = board_problem(20, 10, (outer, slot))
    problem.add_full_copper()
    fnet = fvm.Network(problem, 40, 20)
    regular_x = np.broadcast_to((np.arange(fnet.nx) + .5) * fnet.dx, fnet.C.shape)
    check_partition('regular', fnet.K, regular_x.ravel(), fnet.g_amb.ravel(), fnet.C.ravel() > 0)
    qnet = Network(problem, cell_mm=2, max_level=2)
    qt_x = np.broadcast_to(qnet.mesh.centers[:, 0], qnet.C.shape)
    check_partition('quadtree', qnet.K, qt_x.ravel(), qnet.g.ravel(), qnet.C.ravel() > 0)
    topology = Topology(problem, {}, {'pixel_mm': .05})
    left = dict(layer=1, x_mm=2., y_mm=5., w_mm=1., h_mm=1.)
    right = dict(left, x_mm=18.)
    topology.select([left, dict(left, x_mm=4.)])  # Positive control on one side.
    try:
        topology.select([left, right])
    except ValueError as exc:
        assert '未导通' in str(exc), exc
    else:
        raise AssertionError('Connected electrical ports across through-slot')
    check_resin_gap()  # A copper gap filled with FR-4 retains its physical series resistance.
    report('V23', same_island_electrical='connected', cross_slot_electrical='disconnected')


if __name__ == '__main__':
    v22()
    v23()
    print('PASS V22 V23')
