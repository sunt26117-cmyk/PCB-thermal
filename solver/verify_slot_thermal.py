"""Offline plated-slot checks on real Excellon syntax and small thermal grids."""
import math

import numpy as np
import scipy.sparse as sp
import shapely

import engine
from adaptive.coupled import CoupledNetwork
from adaptive.quadtree import build
from pcbthermal import fvm, gerber, slotwall, viawell
from pcbthermal.model import Problem
from verify_excellon import board, mill
from verify_submodel import _make_outline_gerber


STRAIGHT = "G00X4000Y4000\nM15\nG01X6000"
ARC = "G00X6000Y4000\nM15\nG03X4000A1000"


def fixture(layers=2, plated=True, moves=STRAIGHT):
    p = Problem.new(10, 8, layers, 1.6)
    slots = []
    raw = mill(moves, "Plated" if plated else "Non-Plated", ".800")
    p.board.mesh_rings = engine._mesh_rings(None, [gerber.read_drill(raw)], (0, 0, 10, 8),
                                            plated_slots=slots)
    p.board.plated_slots = tuple(slots)
    p.add_full_copper()
    p.add_heater(layer=1, power=.3, rect=(1, 3, 2, 5))
    p.board.h_side = 7.
    return p


def expect_rejection(fn, text):
    try:
        fn()
    except ValueError as exc:
        assert text in str(exc), exc
    else:
        raise AssertionError(text)


def check_geometry():
    # The two copies of the operation describe just one opening, never a round via.
    text = mill(STRAIGHT+"\nM16\n"+STRAIGHT, diameter=".800")
    d, p, _ = board(text)
    assert not p.vias and len(p.board.plated_slots) == 1 and len(p.board.mesh_rings) == 2
    slot, = p.board.plated_slots
    assert not shapely.LinearRing(slot.ring).is_ccw
    np.testing.assert_allclose(slot.perimeter, (4+.8*math.pi)*1e-3, atol=1e-15)
    xy, normal = slot.samples(64)
    np.testing.assert_allclose(np.linalg.norm(normal, axis=1), 1.)
    region = shapely.Polygon(slot.ring)
    assert shapely.contains_xy(region, *(xy-normal*1e-9).T).all()
    assert not shapely.contains_xy(region, *(xy+normal*1e-9).T).any()
    d['vias'] = [[5., 4., .3]]
    expect_rejection(lambda: engine.board(d), "圆孔相交")
    expect_rejection(lambda: slot.copper_area(.4e-3), "镀铜厚度")
    expect_rejection(lambda: fixture(moves=STRAIGHT.replace("X4000", "X100")), "开边槽")
    expect_rejection(lambda: fixture(moves=STRAIGHT+"\nM16\nG00X5000Y4000\nM15\nG01X7000"), "相交")
    slots = p.board.plated_slots
    local, = slotwall.window_slots(slots, (.002, .002), (.006, .005))
    np.testing.assert_allclose(local.path, slot.path - .002)
    assert not slotwall.window_slots(slots, (.007, 0.), (.003, .008))
    expect_rejection(lambda: slotwall.window_slots(slots, (.005, 0.), (.005, .008)), "跨越子域")
    print("Excellon deduplication, wall normals, submodel offsets and invalid openings OK")


def check_profile_duplicate():
    """The profile may reproduce a plated cut, never override another drill."""
    p = fixture()
    base = fvm.Network(p, 20, 16)
    pth = gerber.read_drill(mill(STRAIGHT, diameter=".800"))
    npth = gerber.read_drill(mill(STRAIGHT, "Non-Plated", ".800"))
    outer = _make_outline_gerber([(0, 0), (10, 0), (10, 8), (0, 8)])
    edge = gerber.read_outline(outer.replace("M02*", """G75*
G01X40000Y36000D02*
X60000Y36000D01*
G03X60000Y44000I0J4000D01*
G01X40000Y44000D01*
G03X40000Y36000I0J-4000D01*
M02*"""))
    profile, = edge.polygons[0].holes
    (sweep, _), = engine._slot_rings(pth.holes[0])
    assert len(profile) != len(sweep)
    assert len(engine._mesh_rings(edge, [pth], edge.bbox)) == 2

    def resolve(cut, drills=(pth,)):
        e = edge._replace(polygons=[edge.polygons[0]._replace(holes=[cut])])
        slots = []
        rings = engine._mesh_rings(e, drills, edge.bbox, plated_slots=slots)
        return rings, tuple(slots)

    for cut in (np.roll(sweep, 3, axis=0), sweep.round(4), profile):
        rings, slots = resolve(cut)
        assert len(rings) == 2 and len(slots) == 1
        np.testing.assert_array_equal(rings[1], slots[0].ring)
        p.board.mesh_rings, p.board.plated_slots = rings, slots
        net = fvm.Network(p, 20, 16)
        np.testing.assert_array_equal(net.C, base.C)
        assert (net.K-base.K).nnz == 0
    # A 2 µm shift is smaller than arc tolerance but is a real mismatch.
    expect_rejection(lambda: resolve(profile + [.002, 0.]), "相交")
    expect_rejection(lambda: resolve(profile + [1., 0.]), "相交")
    expect_rejection(lambda: resolve(profile, (pth, npth)), "NPTH")
    expect_rejection(lambda: resolve(profile, (npth, pth)), "NPTH")
    rings, slots = resolve(profile + [0., .801])
    assert len(rings) == 3 and len(slots) == 1
    print("Profile + PTH: exact, rounded and re-chorded cutouts preserve C and K; conflicts rejected")


def check_balance(net):
    """Check the steady solver and a backward Euler step including hanging-face fluxes."""
    tree = isinstance(net, CoupledNetwork)
    q = net.Q.ravel()
    ambient = net.g_amb.ravel()
    t = (net.solve().temperature - net.ambient if tree else net.solve_steady()[0]).ravel()
    steady = abs(q.sum() - ambient @ t)
    dt = .05
    storage = net.C.ravel()/dt
    matrix = net.K + sp.diags(storage)
    lu = fvm.lu_factor(matrix)
    step = lu.solve(q)
    if tree:
        for _ in range(60):
            residual = q + net.correction_rhs(step) - matrix @ step
            if max(abs(residual)) < 1e-13:
                break
            step += .8*lu.solve(residual)
        assert max(abs(residual)) < 1e-13
    else:
        # Check the production transient integrator against the complete-state balance.
        b = net.problem.board
        result = fvm.transient_from_network(net, b.ambient, dt, n_out=1, substeps=1,
                                            theta_scheme=1., log_times=False)
        np.testing.assert_allclose(result.frames[-1] - b.ambient,
                                   step.reshape(net.C.shape)[:b.layers], atol=1e-12)
    transient = abs(q.sum() - (ambient+storage) @ step)
    assert t.max() > step.max() > 0.
    assert max(steady, transient) < 1e-10
    return steady, transient


def check_window_clearance():
    from submodel import plan_submodel_window
    slots = fixture().board.plated_slots
    for x in (1.5, 8.5):
        for limit in (10000, 180):
            plan = plan_submodel_window(
                10, 8, 2, 10, 8, [['Q1', 1, x, 4, .6, .6, .1]], [],
                margin_mm=1.5, fine_cell_mm=.25, max_cells=limit, plated_slots=slots)
            assert plan['x_I_min'] + plan['dx_f'] <= 3.6
            assert plan['x_I_max'] - plan['dx_f'] >= 6.4
            assert 2*plan['nx_f']*plan['ny_f'] <= limit
            origin = np.array([plan['sub_x0'], plan['sub_y0']])*.001
            extent = np.array([plan['sub_w'], plan['sub_h']])*.001
            local, = slotwall.window_slots(slots, origin, extent)
            np.testing.assert_allclose(local.ring + origin, slots[0].ring, atol=1e-14)
            np.testing.assert_allclose(local.copper_area(25e-6), slots[0].copper_area(25e-6))
    print('Slot submodel clearance in both directions including reduced refinement OK')


def check_terms(net, reference, area):
    """Subtract an otherwise identical NPTH network to isolate the actual liner."""
    b = net.problem.board
    material = b.materials
    cells = net.C[0].size
    delta = net.K - reference.K
    np.testing.assert_allclose((delta - delta.T).data, 0., atol=1e-14)
    np.testing.assert_allclose(delta @ np.ones(delta.shape[0]), 0., atol=1e-14)
    edge = sp.triu(delta, k=1).tocoo()
    assert np.all(edge.data < 0.) and np.all(edge.row % cells == edge.col % cells)
    if b.layers == 1:
        bottom = len(net.C)-1 if isinstance(net, CoupledNetwork) else net.laminate_layers[-1]
        assert np.all(edge.col//cells == bottom)
        distance = np.array([b.total_thickness()-b.copper_thickness[0]/2])
    else:
        assert np.all(edge.col//cells == edge.row//cells + 1)
        distance = viawell.barrel_length(b, b.gap_thicknesses())
    actual = np.bincount(edge.row//cells, weights=-edge.data)
    expected = material.k_copper*area/distance
    np.testing.assert_allclose(actual, expected, rtol=1e-12)
    capacity = (net.C-reference.C).reshape(len(net.C), cells)
    assert np.min(capacity) >= 0.
    storage = material.cp_copper*material.rho_copper*area*b.total_thickness()
    np.testing.assert_allclose(capacity.sum(), storage, rtol=1e-12)
    wall = np.unique(edge.row % cells)
    assert len(wall) > 4 and np.array_equal(wall, np.flatnonzero(capacity.sum(axis=0)))
    if isinstance(net, fvm.Network):
        assert np.all(net.active.ravel()[wall])
        np.testing.assert_allclose((net._assemble()-net.K).data, 0., atol=1e-14)
        np.testing.assert_array_equal(net.g_side, reference.g_side)
    else:
        np.testing.assert_array_equal(net.g, reference.g)
    return actual, capacity.sum()


def check_layers(layers, moves):
    p, bare = (fixture(layers, plated, moves) for plated in (True, False))
    assert not bare.board.plated_slots and not bare.vias and not p.vias
    for x, y in zip(p.board.rings(), bare.board.rings(), strict=True):
        np.testing.assert_array_equal(x, y)
    t = p.board.via_plating
    slot, = p.board.plated_slots
    if moves == STRAIGHT:
        area = 2*.002*t + math.pi*((.0004)**2-(.0004-t)**2)
    else:
        # A half-circle tool path has two concentric arcs and two half-circle caps.
        exact = t*(2*math.pi*.001+math.pi*(.0008-t))
        area = slot.copper_area(t)
        np.testing.assert_allclose(area, exact, rtol=.003)
    mesh = build(p, 1., max_level=2, max_extra_level=0)
    cases = [('FVM', lambda x: fvm.Network(x, 40, 32)),
             ('tree', lambda x: CoupledNetwork(x, mesh, False, (32, 40)))]
    if layers == 1:
        cases.append(('legacy', lambda x: fvm.Network(x, 40, 32, ladder=False)))
    for name, factory in cases:
        net = factory(p)
        conductance, capacity = check_terms(net, factory(bare), area)
        steady, transient = check_balance(net)
        print(f'{"arc" if moves == ARC else "line"} {layers}L {name}: '
              f'Gz={conductance[0]:.10g} W/K per gap, C={capacity:.10g} J/K, '
              f'steady={steady:.2e} W, BE={transient:.2e} W')


if __name__ == '__main__':
    check_geometry()
    check_window_clearance()
    check_profile_duplicate()
    for count in (1, 2, 4):
        check_layers(count, STRAIGHT)
    check_layers(2, ARC)
