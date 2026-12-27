"""Stage 2 adversarial acceptance suite (Tasks 2.1.1, 2.2.1-2.2.4)."""
import json
import math

import numpy as np
from scipy import ndimage
from scipy.sparse.csgraph import connected_components
import scipy.sparse as sp
from shapely import Polygon, box as shapely_box

import engine
from adaptive import assembly as adaptive_assembly, interfaces as adaptive_interfaces, materials, quadtree
from electrical.dc import Circuit
from electrical.topology import Topology
from pcbthermal import copper, geometry, model
from verify_submodel import _gerber_rect, _make_outline_gerber, _wrap_gerber


def _outline_with_holes_gerber(outer_mm, holes_mm=()):
    def mm(v):
        return int(round(v * 10000))
    lines = ['%FSLAX44Y44*%', '%MOMM*%', '%ADD10C,0.1000*%', 'D10*']
    for loop in (outer_mm, *holes_mm):
        lines.append(f'X{mm(loop[0][0])}Y{mm(loop[0][1])}D02*')
        for x, y in list(loop[1:]) + [loop[0]]:
            lines.append(f'X{mm(x)}Y{mm(y)}D01*')
    lines.append('M02*')
    return '\n'.join(lines)


def report(name, **values):
    print(name, json.dumps(values, ensure_ascii=False, allow_nan=False), flush=True)


def relative_error(actual, reference):
    diff = abs(float(actual) - float(reference))
    return diff / abs(float(reference)) if reference else diff


def _assert_unique_and_complete_faces(mesh):
    """Independently enumerate all touching active leaf pairs and compare with mesh.faces."""
    quadtree.validate_mesh_topology(mesh)
    n = len(mesh.size)
    origin = mesh.origin
    size = mesh.size
    lookup = {(int(x), int(y), int(s)): i for i, (x, y, s) in enumerate(zip(origin[:, 0], origin[:, 1], size))}
    ny, nx = mesh.shape
    root = int(mesh.root_size)
    expected = set()
    for i, (x, y, s) in enumerate(zip(origin[:, 0].tolist(), origin[:, 1].tolist(), size.tolist())):
        for axis, (u, v) in enumerate(((x, y), (y, x))):
            limit = nx if axis == 0 else ny
            for edge in (u - 1, u + s):
                if edge < 0 or edge >= limit:
                    continue
                side = s
                while side <= root:
                    a, b = edge // side * side, v // side * side
                    key = (a, b, side) if axis == 0 else (b, a, side)
                    j = lookup.get(key)
                    if j is not None:
                        pair = (j, i) if side > s or j < i else (i, j)
                        expected.add((pair[0], pair[1], axis))
                        break
                    side *= 2
    actual = {(int(a), int(b), int(ax)) for a, b, ax in mesh.faces.tolist()}
    assert actual.issubset(expected), f'Unexpected face(s) in mesh.faces: {actual - expected}'
    if mesh.face_aperture is None:
        assert actual == expected, f'Missing shared face(s): {expected - actual}'
    else:
        assert len(mesh.face_aperture) == len(mesh.faces)
        assert np.all(mesh.face_aperture > 0.0) and np.all(mesh.face_aperture <= 1.0 + 1e-12)
    return len(actual), len(expected)


def _check_matrix_symmetry_and_ground(matrix, ground, physical=None):
    if physical is None:
        m = matrix.tocsr()
        g = np.asarray(ground, dtype=float).ravel()
    else:
        m = matrix.tocsr()[physical][:, physical]
        g = np.asarray(ground, dtype=float).ravel()[physical]
    row_norm = float(np.asarray(abs(m).sum(axis=1)).max())
    skew_norm = float(np.asarray(abs(m - m.T).sum(axis=1)).max())
    sym_err = skew_norm / row_norm if row_norm else skew_norm
    assert sym_err <= 1e-12, f'Symmetry error {sym_err} > 1e-12'
    n_comp, labels = connected_components(m, directed=False)
    anchors = np.bincount(labels, weights=g, minlength=n_comp)
    assert np.all(anchors > 0.0), f'Unanchored thermal component: {anchors}'
    return sym_err, int(n_comp), float(anchors.min())


def test_2_1_1_irregular_balance_and_unique_faces():
    # Non-power-of-2 prime sizes & high aspect ratios.
    cases = [
        ('prime_37x19', 37.0, 19.0, 4.0, 3),
        ('aspect_100x7', 100.0, 7.0, 4.0, 3),
        ('aspect_6x53', 6.0, 53.0, 4.0, 3),
    ]
    summary = {}
    for label, w, h, cell_mm, lvl in cases:
        p = model.Problem.new(w, h, 2, h_top=12.0, h_bottom=10.0, h_side=5.0)
        p.add_full_copper()
        p.add_heater(1, 0.5, rect=(w * 0.25, h * 0.25, w * 0.5, h * 0.5))
        mesh = quadtree.build(p, cell_mm=cell_mm, max_level=lvl)
        n_act, n_exp = _assert_unique_and_complete_faces(mesh)
        assert n_act == n_exp
        net = adaptive_assembly.Network(p, mesh=mesh)
        sym_err, n_comp, _ = _check_matrix_symmetry_and_ground(net.K, net.g)
        area_err = relative_error(mesh.area.sum(), w * h * 1e-6)
        assert area_err <= 1e-10
        summary[label] = dict(leaves=len(mesh.size), faces=n_act, sym_err=sym_err, components=n_comp)

    # Concave L-shape with 3 holes: 128-gon NPTH + rectangular cutout + routed stadium slot.
    outer_mm = [(0.0, 0.0), (30.0, 0.0), (30.0, 12.0), (18.0, 12.0), (18.0, 20.0), (0.0, 20.0)]
    cutout_mm = [(4.0, 4.0), (4.0, 8.0), (8.0, 8.0), (8.0, 4.0)]
    outline = engine.gerber.read_outline(_outline_with_holes_gerber(outer_mm, holes_mm=[cutout_mm]))
    drills = engine.gerber.read_drill(
        "M48\nMETRIC,TZ\n;TYPE=NON_PLATED\nT1C2.345\nT2C1.200\n%\n"
        "T1\nX12.317Y14.113\nT2\nX21.000Y6.000G85X26.000Y6.000\nM30\n",
        "NPTH.drl",
    )
    rings = engine._mesh_rings(outline, [drills], outline.bbox)
    assert len(rings) == 4 and len(rings[2]) == 128
    domain_m2 = geometry.board_region(rings)
    board = model.Board(
        width=30e-3, height=20e-3, layers=2, thickness=1.6e-3,
        copper_thickness=[35e-6, 35e-6], outline=rings[0], mesh_rings=rings,
        h_top=12.0, h_bottom=10.0, h_side=5.0,
    )
    p = model.Problem(board=board)
    p.add_zone(1, rect=(1.0, 1.0, 3.0, 3.0))
    p.add_heater(1, 0.5, rect=(1.0, 1.0, 3.0, 3.0))
    mat = board.materials
    cu_vol = 4e-6 * board.copper_thickness[0]
    cap_ref = (domain_m2.area * board.thickness - cu_vol) * mat.rho_fr4 * mat.cp_fr4 + cu_vol * mat.rho_copper * mat.cp_copper

    net = adaptive_assembly.Network(p, cell_mm=4.0, max_level=3)
    n_act, _ = _assert_unique_and_complete_faces(net.mesh)
    area_err = relative_error(net.mesh.area.sum(), domain_m2.area)
    cap_err = relative_error(net.C.sum(), cap_ref)
    assert area_err <= 1e-10 and cap_err <= 1e-10, (area_err, cap_err)
    sym_err, n_comp, _ = _check_matrix_symmetry_and_ground(net.K, net.g, net.C.ravel() > 0)
    assert n_comp == 1
    summary['concave_3holes'] = dict(
        leaves=len(net.mesh.size), faces=n_act, area_err=area_err, cap_err=cap_err, sym_err=sym_err
    )
    report('2.1.1', **summary)


def test_2_2_1_narrow_gap_local_dive():
    # Case A: 1-level dive (0.65 mm copper gap at step_base=1.0 mm).
    p1 = model.Problem.new(24.0, 16.0, 2, h_top=12.0, h_bottom=10.0, h_side=0.0)
    p1.add_zone(1, rect=(2.0, 4.0, 11.675, 12.0))
    p1.add_zone(1, rect=(12.325, 4.0, 22.0, 12.0))
    p1.add_heater(1, 0.5, rect=(4.0, 6.0, 8.0, 10.0))
    m1 = quadtree.build(p1, cell_mm=4.0, max_level=2)
    assert m1.extra_level == 1, f'Expected extra_level=1, got {m1.extra_level}'
    quadtree.validate_mesh_topology(m1)
    # Gap at x=12.0 mm must contain finest (size=1) leaves.
    gap_ids = np.flatnonzero(
        (m1.centers[:, 0] > 11.5e-3) & (m1.centers[:, 0] < 12.5e-3) &
        (m1.centers[:, 1] > 5.0e-3) & (m1.centers[:, 1] < 11.0e-3)
    )
    assert gap_ids.size > 0 and np.any(m1.size[gap_ids] == 1)

    # Case B: 2-level dive (0.15 mm air slot + 0.12 mm copper gap + 128-gon NPTH on 40x20 mm board).
    outer_mm = [(0.0, 0.0), (40.0, 0.0), (40.0, 20.0), (0.0, 20.0)]
    slot_mm = [(19.925, 5.0), (19.925, 15.0), (20.075, 15.0), (20.075, 5.0)]
    outline = engine.gerber.read_outline(_outline_with_holes_gerber(outer_mm, holes_mm=[slot_mm]))
    drills = engine.gerber.read_drill(
        "M48\nMETRIC,TZ\n;TYPE=NON_PLATED\nT1C1.800\n%\nT1\nX8.000Y10.000\nM30\n", "NPTH.drl"
    )
    rings = engine._mesh_rings(outline, [drills], outline.bbox)
    domain = geometry.board_region(rings)
    board = model.Board(
        width=40e-3, height=20e-3, layers=2, thickness=1.6e-3,
        copper_thickness=[35e-6, 35e-6], outline=rings[0], mesh_rings=rings,
        h_top=12.0, h_bottom=10.0, h_side=2.0,
    )
    p2 = model.Problem(board=board)
    p2.add_zone(1, rect=(28.0, 6.0, 31.94, 14.0))
    p2.add_zone(1, rect=(32.06, 6.0, 36.0, 14.0))
    p2.add_heater(1, 0.5, rect=(29.0, 8.0, 31.0, 12.0))
    net2 = adaptive_assembly.Network(p2, cell_mm=2.0, max_level=2)
    m2 = net2.mesh
    assert m2.extra_level == 2, f'Expected extra_level=2, got {m2.extra_level}'
    quadtree.validate_mesh_topology(m2)
    uniform_fine = int(m2.shape[0]) * int(m2.shape[1])
    ratio = len(m2.size) / uniform_fine
    assert ratio < 0.25, f'Local dive not localized: {len(m2.size)} / {uniform_fine} = {ratio:.3f}'
    area_err = relative_error(m2.area.sum(), domain.area)
    assert area_err <= 1e-10, f'Area error {area_err}'
    # Copper gap at x=32.0 mm must reach finest pitch (size=1).
    cg_ids = np.flatnonzero(
        (m2.centers[:, 0] > 31.8e-3) & (m2.centers[:, 0] < 32.2e-3) &
        (m2.centers[:, 1] > 7.0e-3) & (m2.centers[:, 1] < 13.0e-3)
    )
    assert cg_ids.size > 0 and np.any(m2.size[cg_ids] == 1)
    # Cross-slot faces must be strictly zero.
    fi, fj, _ = m2.faces.T
    cx, cy = m2.centers[:, 0], m2.centers[:, 1]
    cross_slot = (
        (((cx[fi] < 20e-3) & (cx[fj] > 20e-3)) | ((cx[fi] > 20e-3) & (cx[fj] < 20e-3))) &
        (cy[fi] > 5.5e-3) & (cy[fi] < 14.5e-3)
    )
    assert not np.any(cross_slot), f'Found {int(cross_slot.sum())} faces crossing air slot'
    report('2.2.1', l1_leaves=len(m1.size), l2_leaves=len(m2.size),
           l2_uniform_fine=uniform_fine, l2_ratio=ratio, l2_area_err=area_err)


def test_2_2_2_zero_cross_gap_shared_and_hanging():
    # (a) Sub-cell 0.05 mm air slot with max_extra_level=0 (strictly coarser than slot).
    outer = np.array([[0.0, 0.0], [20e-3, 0.0], [20e-3, 10e-3], [0.0, 10e-3]])
    slot = np.array([[9.975e-3, -0.5e-3], [9.975e-3, 10.5e-3], [10.025e-3, 10.5e-3], [10.025e-3, -0.5e-3]])
    b_slot = model.Board(
        width=20e-3, height=10e-3, layers=2, thickness=1.6e-3,
        copper_thickness=[35e-6, 35e-6], outline=outer, mesh_rings=(outer, slot),
        h_top=12.0, h_bottom=10.0, h_side=0.0,
    )
    p_slot = model.Problem(board=b_slot)
    p_slot.add_full_copper()
    p_slot.add_heater(1, 2.0, rect=(2.0, 2.0, 6.0, 8.0))
    m_slot = quadtree.build(p_slot, cell_mm=2.0, max_level=2, max_extra_level=0)
    fi, fj, _ = m_slot.faces.T
    assert not np.any(((m_slot.centers[fi, 0] < 10e-3) & (m_slot.centers[fj, 0] > 10e-3)) |
                      ((m_slot.centers[fi, 0] > 10e-3) & (m_slot.centers[fj, 0] < 10e-3)))
    net_slot = adaptive_assembly.Network(p_slot, mesh=m_slot)
    res_slot = net_slot.solve()
    right_rise = float(np.max(np.abs(res_slot.temperature[:, m_slot.centers[:, 0] > 10.05e-3] - b_slot.ambient)))
    assert right_rise < 1e-12, right_rise

    # (b) Sub-cell 0.06 mm FR-4 copper gap on shared faces (both max_extra_level=0 and default 2).
    p_gap = model.Problem.new(16.0, 12.0, 2, h_top=12.0, h_bottom=10.0, h_side=0.0)
    p_gap.add_zone(1, rect=(1.0, 2.0, 7.97, 10.0))
    p_gap.add_zone(1, rect=(8.03, 2.0, 15.0, 10.0))
    p_gap.add_heater(1, 1.0, rect=(2.0, 4.0, 6.0, 8.0))
    resin = p_gap.board.layer_laminate()[0][0]
    k_cu = p_gap.board.materials.k_copper
    t_cu = p_gap.board.copper_thickness[0]
    for extra in (0, 2):
        mg = quadtree.build(p_gap, cell_mm=4.0, max_level=3, max_extra_level=extra)
        net_g = adaptive_assembly.Network(p_gap, mesh=mg)
        mg = net_g.mesh
        gi, gj, gax = mg.faces.T
        gcx, gcy = mg.centers[:, 0], mg.centers[:, 1]
        cross = ((gax == 0) & (np.minimum(gcx[gi], gcx[gj]) < 8.0e-3) &
                 (np.maximum(gcx[gi], gcx[gj]) > 8.0e-3) &
                 (gcy[gi] > 3.0e-3) & (gcy[gi] < 9.0e-3))
        assert np.any(cross)
        assert np.all(net_g.links.foil_copper[0, cross] == 0.0), 'Non-zero direct copper across FR-4 gap!'
        dx = float(mg.pitch[0]) * 0.5 * (mg.size[gi[cross]] + mg.size[gj[cross]])
        w = float(mg.pitch[1]) * mg.size[gj[cross]]
        gap_m = 0.06e-3
        expected = t_cu * w / ((dx - gap_m) / k_cu + gap_m / resin)
        np.testing.assert_allclose(net_g.links.foil[0, cross], expected, rtol=1e-10, atol=0.0)

    # (c) Explicit 2:1 hanging face straddling a 0.06 mm FR-4 copper gap + CopperLaw k(T) check.
    p_hang = model.Problem.new(8.0, 4.0, 2, h_top=12.0, h_bottom=10.0, h_side=0.0)
    p_hang.add_zone(1, rect=(0.0, 0.0, 3.97, 4.0))
    p_hang.add_zone(1, rect=(4.03, 0.0, 8.0, 4.0))
    # Build a manual 2:1 balanced mesh:
    # Left x=[0..4] (size 2 at origin (0,0) and (0,2), wait: 4x4 grid -> size 2 coarse leaves on left, size 1 fine on right)
    # Use pitch=1 mm, shape=(4, 8): left has size-2 leaves (0,0,2),(0,2,2),(2,0,2),(2,2,2); right has size-1 leaves at x=4..7
    origins = [(0, 0), (0, 2), (2, 0), (2, 2)]
    sizes = [2, 2, 2, 2]
    for ry in range(4):
        for rx in range(4, 8):
            origins.append((rx, ry))
            sizes.append(1)
    leaves_dict = {(x, y, s): np.array([True, False], dtype=bool) for (x, y), s in zip(origins, sizes)}
    leaves_dict, faces_h = quadtree._balance(leaves_dict, 2, None, nx=8, ny=4)
    cells_h = np.asarray(list(leaves_dict), dtype=np.intp)
    # Mark all leaves on the gap seam (x=2..4 coarse and x=4..5 fine) in cut_copper.
    cut_ids = np.flatnonzero((cells_h[:, 0] == 2) | (cells_h[:, 0] == 4))
    mesh_h = quadtree.Mesh(
        shape=(4, 8), pitch=np.array([1e-3, 1e-3]), origin=cells_h[:, :2], size=cells_h[:, 2],
        copper=np.stack(list(leaves_dict.values()), axis=1), faces=faces_h,
        cut_copper={0: cut_ids}, extra_level=0, base_size=1, root_size=2,
    )
    quadtree.validate_mesh_topology(mesh_h)
    hi, hj, hax = mesh_h.faces.T
    hcx = mesh_h.centers[:, 0]
    h_gap = np.flatnonzero((hax == 0) & (np.minimum(hcx[hi], hcx[hj]) < 4.0e-3) &
                           (np.maximum(hcx[hi], hcx[hj]) > 4.0e-3))
    assert h_gap.size == 4
    assert np.all(mesh_h.size[hi[h_gap]] == 2) and np.all(mesh_h.size[hj[h_gap]] == 1)
    net_h = adaptive_assembly.Network(p_hang, mesh=mesh_h)
    assert np.all(net_h.links.foil_copper[0, h_gap] == 0.0), 'Non-zero foil_copper on 2:1 hanging gap face!'
    # Coarse center x=3.0 mm, fine center x=4.5 mm => distance=1.5 mm, gap=0.06 mm, fine width=1.0 mm.
    expected_h = t_cu * 1e-3 / ((1.5e-3 - 0.06e-3) / k_cu + 0.06e-3 / resin)
    np.testing.assert_allclose(net_h.links.foil[0, h_gap], expected_h, rtol=1e-10, atol=0.0)
    # Check CopperLaw temperature-dependent update preserves symmetry & zero cross-gap copper.
    net_h.problem = p_hang
    net_h.board_size = mesh_h.copper.size
    law = materials.CopperLaw(net_h, dict(level=2, kRef=398.0, aK=-0.13, tRef=25.0))
    rise = np.linspace(0.0, 80.0, net_h.C.size)
    dK, hanging_g = law.update(rise)
    K_hot = net_h.K + dK
    sym_hot, _, _ = _check_matrix_symmetry_and_ground(K_hot, net_h.g)
    # Confirm updated hanging conductance matches exact series resistance with local k_Cu(T).
    k_hot_i = materials.copper_k_at_temp(net_h.ambient + rise[hi[h_gap]], 398.0, -0.13, 25.0)
    k_hot_j = materials.copper_k_at_temp(net_h.ambient + rise[hj[h_gap]], 398.0, -0.13, 25.0)
    expected_hot = t_cu * 1e-3 / ((1.0e-3 - 0.03e-3) / k_hot_i + (0.5e-3 - 0.03e-3) / k_hot_j + 0.06e-3 / resin)
    h_pos = np.searchsorted(net_h.hanging, h_gap)
    np.testing.assert_allclose(
        hanging_g[0, h_pos] - net_h.links.substrate[0, net_h.hanging[h_pos]],
        expected_hot, rtol=1e-10, atol=0.0,
    )

    # (d) Concave outer notch with max_extra_level=0: zero faces across notch.
    notch = np.array([
        [0.0, 0.0], [20e-3, 0.0], [20e-3, 10e-3], [10.05e-3, 10e-3],
        [10.05e-3, 3.0e-3], [9.95e-3, 3.0e-3], [9.95e-3, 10e-3], [0.0, 10e-3],
    ])
    b_n = model.Board(
        width=20e-3, height=10e-3, layers=1, thickness=1.6e-3,
        copper_thickness=[35e-6], outline=notch, mesh_rings=(notch,),
        h_top=12.0, h_bottom=10.0, h_side=0.0,
    )
    p_n = model.Problem(board=b_n)
    p_n.add_heater(1, 1.0, rect=(2.0, 5.0, 6.0, 8.0))
    m_n = quadtree.build(p_n, cell_mm=2.0, max_level=2, max_extra_level=0)
    nfi, nfj, _ = m_n.faces.T
    ncx, ncy = m_n.centers[:, 0], m_n.centers[:, 1]
    bad = (
        (((ncx[nfi] < 10e-3) & (ncx[nfj] > 10e-3)) | ((ncx[nfi] > 10e-3) & (ncx[nfj] < 10e-3))) &
        (ncy[nfi] > 3.5e-3) & (ncy[nfj] > 3.5e-3)
    )
    assert not np.any(bad)
    report('2.2.2', air_slot_rise_K=right_rise, hanging_gap_faces=int(h_gap.size),
           copper_law_hot_sym=sym_hot, concave_notch_cross_faces=int(bad.sum()))


def _expect_raises(fn, substr):
    try:
        fn()
    except ValueError as exc:
        assert substr in str(exc), f'Expected {substr!r} in {exc!r}'
        return str(exc)
    raise AssertionError(f'Expected ValueError containing {substr!r}')


def test_2_2_3_electrical_tiered_interception():
    # (a) Sub-pixel 0.06 mm manual copper gap at pixel_mm=0.2 mm:
    # Island A=[0, 4.91], Island B=[4.97, 10.0] -> pixel col 24 ([4.8, 5.0]) overlaps BOTH islands!
    p = model.Problem.new(10.0, 4.0, 2)
    cfg_gap = dict(
        pixel_mm=0.2, cell_mm=0.2,
        rects=[
            dict(layer=1, x_mm=2.455, y_mm=2.0, w_mm=4.91, h_mm=4.0),
            dict(layer=1, x_mm=7.485, y_mm=2.0, w_mm=5.03, h_mm=4.0),
        ],
    )
    topo_g = Topology(p, {}, cfg_gap)
    assert topo_g.spurious_connections_removed > 0
    assert any(c['kind'] == 'subpixel_gap' for c in topo_g.conflicts)
    _expect_raises(lambda: topo_g.select([
        dict(layer=1, x_mm=2.0, y_mm=2.0, w_mm=0.6, h_mm=0.6),
        dict(layer=1, x_mm=8.0, y_mm=2.0, w_mm=0.6, h_mm=0.6),
    ]), '未导通')
    same_ports = [
        dict(name='IN', layer=1, x_mm=1.0, y_mm=2.0, w_mm=0.4, h_mm=0.4),
        dict(name='OUT', layer=1, x_mm=3.5, y_mm=2.0, w_mm=0.4, h_mm=0.4),
    ]
    # High-power (10 A) touching conflict must be BLOCKED.
    _expect_raises(lambda: Circuit(topo_g, dict(cfg_gap, action='dc', current_A=10.0, ports=same_ports)), '阻断')
    # Weak/passive (0.05 A) must succeed with warnings.
    c_weak = Circuit(topo_g, dict(cfg_gap, action='dc', current_A=0.05, ports=same_ports))
    assert c_weak.topology_warnings
    rep_weak = c_weak.report(0.05, 25.0, False)
    assert rep_weak.get('topology_warnings')
    # Pick action is passive and warns.
    mask_p, contacts_p, _ = topo_g.select([dict(layer=1, x_mm=2.0, y_mm=2.0)], point=True)
    tier_p, _, warns_p = topo_g.check_net_conflicts(mask_p, contacts_p, cfg_gap, action='pick')
    assert tier_p == 'passive' and warns_p

    # (b) Sub-pixel 0.08 mm air slot at pixel_mm=0.2 mm + C-shaped wrap-around path.
    outer = np.array([[0.0, 0.0], [10e-3, 0.0], [10e-3, 6e-3], [0.0, 6e-3]])
    slot_c = np.array([[4.96e-3, -0.5e-3], [4.96e-3, 4.0e-3], [5.04e-3, 4.0e-3], [5.04e-3, -0.5e-3]])
    b_c = model.Board(width=10e-3, height=6e-3, layers=1, thickness=1.6e-3,
                      copper_thickness=[35e-6], outline=outer, mesh_rings=(outer, slot_c))
    p_c = model.Problem(board=b_c)
    topo_c = Topology(p_c, {}, dict(pixel_mm=0.2))
    assert topo_c.spurious_connections_removed > 0
    c_ports = [
        dict(name='IN', layer=1, x_mm=2.5, y_mm=1.0, w_mm=0.6, h_mm=0.6),
        dict(name='OUT', layer=1, x_mm=7.5, y_mm=1.0, w_mm=0.6, h_mm=0.6),
    ]
    cir_c = Circuit(topo_c, dict(pixel_mm=0.2, cell_mm=0.2, alpha_per_K=0.0, ports=c_ports))
    r_c = cir_c.report(1.0, 25.0, False)['effective_mOhm']
    # Compare with an identical unslotted board (straight-line path across y=1 must be strictly lower R).
    p_flat = model.Problem.new(10.0, 6.0, 1)
    cir_flat = Circuit(Topology(p_flat, {}, dict(pixel_mm=0.2)), dict(pixel_mm=0.2, cell_mm=0.2, alpha_per_K=0.0, ports=c_ports))
    r_flat = cir_flat.report(1.0, 25.0, False)['effective_mOhm']
    assert r_c > r_flat * 1.5, f'C-shaped net shorted across air slot: R_slot={r_c:.4f} vs R_flat={r_flat:.4f} mOhm'

    # Full-height sub-pixel air slot disconnects left from right.
    slot_full = np.array([[4.96e-3, -0.5e-3], [4.96e-3, 6.5e-3], [5.04e-3, 6.5e-3], [5.04e-3, -0.5e-3]])
    b_sf = model.Board(width=10e-3, height=6e-3, layers=1, thickness=1.6e-3,
                       copper_thickness=[35e-6], outline=outer, mesh_rings=(outer, slot_full))
    _expect_raises(lambda: Topology(model.Problem(board=b_sf), {}, dict(pixel_mm=0.2)).select(c_ports), '未导通')

    # (c) Adversarial Gerber with 0.06 mm gap rasterized at pixel_mm=0.1 mm.
    # Gap [4.97, 5.03] sits astride x=5.0 mm; each adjacent 0.1 mm pixel gets 70% copper (>128/255!).
    g_edge = _make_outline_gerber([(0, 0), (10, 0), (10, 4), (0, 4)])
    g_cu = _wrap_gerber([_gerber_rect(0, 0, 4.97, 4), _gerber_rect(5.03, 0, 10, 4)])
    g_layer = engine.gerber.parse_layer(g_cu, 'top.gtl')
    outline = engine.gerber.read_outline(g_edge)
    imp = copper.import_copper([g_layer], outline, pixel_mm=0.1)
    p_gerb = imp.to_problem(thickness_mm=1.6)
    naive = copper.CopperSource.of(p_gerb).raster(0)[::-1] >= 128
    naive_lbl, _ = ndimage.label(naive, ndimage.generate_binary_structure(2, 1))
    assert naive_lbl[20, 10] == naive_lbl[20, 80], 'Fixture did not trigger naive raster bridging'
    topo_gerb = Topology(p_gerb, dict(gerber_layers=[g_layer], board_box_mm=imp.box_mm), dict(pixel_mm=0.1))
    assert topo_gerb.spurious_connections_removed > 0
    _expect_raises(lambda: topo_gerb.select([
        dict(layer=1, x_mm=2.0, y_mm=2.0, w_mm=0.4, h_mm=0.4),
        dict(layer=1, x_mm=8.0, y_mm=2.0, w_mm=0.4, h_mm=0.4),
    ]), '未导通')

    # (d) Raw uint8 mask (no Gerber vectors) with ambiguous val=160 gray bridge between two 255 islands.
    raw = np.zeros((20, 40), dtype=np.uint8)
    raw[:, :19] = 255
    raw[:, 21:] = 255
    raw[10, 19:21] = 160
    imp_raw = model.ImportedCopper(
        0.2, True,
        [dict(name='Top', role='top', index=0, mask=copper.pack_coverage(raw), thickness_um=35.0)],
        'faces',
    )
    p_raw = model.Problem(board=model.Board(width=8e-3, height=4e-3, layers=1, thickness=1.6e-3,
                                            copper_thickness=[35e-6]), imported=imp_raw)
    topo_raw = Topology(p_raw, {}, dict(pixel_mm=0.2))
    assert any(c['kind'] == 'gray_bridge' for c in topo_raw.conflicts)
    _expect_raises(lambda: topo_raw.select([
        dict(layer=1, x_mm=1.5, y_mm=2.0, w_mm=0.4, h_mm=0.4),
        dict(layer=1, x_mm=6.5, y_mm=2.0, w_mm=0.4, h_mm=0.4),
    ]), '未导通')
    raw_ports = [
        dict(name='IN', layer=1, x_mm=1.0, y_mm=2.0, w_mm=0.4, h_mm=0.4),
        dict(name='OUT', layer=1, x_mm=2.6, y_mm=2.0, w_mm=0.4, h_mm=0.4),
    ]
    _expect_raises(lambda: Circuit(topo_raw, dict(pixel_mm=0.2, cell_mm=0.2, action='dc', current_A=10.0, ports=raw_ports)), '阻断')
    c_raw_weak = Circuit(topo_raw, dict(pixel_mm=0.2, cell_mm=0.2, action='dc', current_A=0.05, ports=raw_ports))
    assert c_raw_weak.topology_warnings

    # (e) Diagonal corner contacts (on-grid and off-grid).
    for cx, cy in ((5.0, 5.0), (5.03, 5.03)):
        p_d = model.Problem.new(10.0, 10.0, 1)
        cfg_d = dict(
            pixel_mm=0.2,
            rects=[
                dict(layer=1, x_mm=cx / 2, y_mm=cy / 2, w_mm=cx, h_mm=cy),
                dict(layer=1, x_mm=(cx + 10.0) / 2, y_mm=(cy + 10.0) / 2, w_mm=10.0 - cx, h_mm=10.0 - cy),
            ],
        )
        _expect_raises(lambda: Topology(p_d, {}, cfg_d).select([
            dict(layer=1, x_mm=2.0, y_mm=2.0, w_mm=0.4, h_mm=0.4),
            dict(layer=1, x_mm=8.0, y_mm=8.0, w_mm=0.4, h_mm=0.4),
        ]), '未导通')

    report('2.2.3', gap_removed=topo_g.spurious_connections_removed,
           gerber_removed=topo_gerb.spurious_connections_removed,
           raw_conflicts=len(topo_raw.conflicts),
           c_slot_mOhm=r_c, flat_mOhm=r_flat)


def test_2_2_4_electrothermal_topology_consistency():
    # 24x16 mm 2-layer board with:
    # - 3 parallel busbars on L1 separated by 0.08 mm FR-4 gaps (x=2..6, 6.08..10.08, 10.16..14.16, y=3..13)
    # - 1 air-slot-isolated island on L1 & L2 (x=18..24, slot at x=16.0 with width 0.12 mm)
    # - 1 diagonal-touch island on L1 touching upper-right corner of busbar 2 at (14.16, 13.0)
    # - 2 plated vias connecting busbar 0 (L1) <-> matching L2 pad (x=2..6, y=3..13)
    outer = np.array([[0.0, 0.0], [24e-3, 0.0], [24e-3, 16e-3], [0.0, 16e-3]])
    slot = np.array([[15.94e-3, -0.5e-3], [15.94e-3, 16.5e-3], [16.06e-3, 16.5e-3], [16.06e-3, -0.5e-3]])
    board = model.Board(
        width=24e-3, height=16e-3, layers=2, thickness=1.6e-3,
        copper_thickness=[35e-6, 35e-6], outline=outer, mesh_rings=(outer, slot),
        h_top=12.0, h_bottom=10.0, h_side=2.0,
    )
    rects = [
        dict(layer=1, x_mm=4.0, y_mm=8.0, w_mm=4.0, h_mm=10.0),     # Island A (L1)
        dict(layer=1, x_mm=8.08, y_mm=8.0, w_mm=4.0, h_mm=10.0),    # Island B (L1, 0.08 mm FR-4 gap to A)
        dict(layer=1, x_mm=12.16, y_mm=8.0, w_mm=4.0, h_mm=10.0),   # Island C (L1, 0.08 mm FR-4 gap to B)
        dict(layer=1, x_mm=14.66, y_mm=13.5, w_mm=1.0, h_mm=1.0),   # Island D (L1, diagonal corner touch with C)
        dict(layer=1, x_mm=20.5, y_mm=8.0, w_mm=5.0, h_mm=10.0),    # Island E (L1, across air slot)
        dict(layer=2, x_mm=4.0, y_mm=8.0, w_mm=4.0, h_mm=10.0),     # Island A (L2, linked by vias)
    ]
    p = model.Problem(board=board)
    for r in rects:
        x, y, w, h = r['x_mm'], r['y_mm'], r['w_mm'], r['h_mm']
        p.add_zone(r['layer'], rect=(x - w / 2, y - h / 2, x + w / 2, y + h / 2))
    p.add_via(4.0, 6.0, 0.4)
    p.add_via(4.0, 10.0, 0.4)
    p.add_heater(1, 0.5, rect=(3.0, 7.0, 5.0, 9.0))

    topo = Topology(p, {}, dict(pixel_mm=0.1, rects=rects))
    net = adaptive_assembly.Network(p, cell_mm=2.0, max_level=2)
    sym_err, n_comp_full, _ = _check_matrix_symmetry_and_ground(net.K, net.g, net.C.ravel() > 0)
    assert n_comp_full == 2, f'Expected 2 full thermal components (air slot), got {n_comp_full}'

    # Build thermal copper-only connectivity graph from foil_copper > 0 + copper via links.
    m = net.mesh
    n_leaves = len(m.size)
    n_nodes = net.C.size
    fi, fj, _ = m.faces.T
    rows_cu, cols_cu = [], []
    for layer in range(board.layers):
        live = net.links.foil_copper[layer] > 0.0
        if np.any(live):
            base = layer * n_leaves
            rows_cu.append(base + fi[live])
            cols_cu.append(base + fj[live])
    via_i, via_j, via_g = net.links.vias
    live_via = via_g > 0.0
    if np.any(live_via):
        rows_cu.append(via_i[live_via])
        cols_cu.append(via_j[live_via])
    r_cu = np.concatenate(rows_cu)
    c_cu = np.concatenate(cols_cu)
    cu_adj = sp.csr_matrix((np.ones(len(r_cu), dtype=np.int8), (r_cu, c_cu)), shape=(n_nodes, n_nodes))
    _, th_labels = connected_components(cu_adj, directed=False)

    # Probe points spanning every copper island & layer.
    probes = [
        (1, 4.0, 8.0),    # A L1
        (2, 4.0, 8.0),    # A L2 (same electrical & thermal-Cu component as A L1!)
        (1, 8.08, 8.0),   # B L1
        (1, 12.16, 8.0),  # C L1
        (1, 14.66, 13.5), # D L1 (diagonal corner)
        (1, 20.5, 8.0),   # E L1 (across air slot)
    ]

    def th_node(layer_1b, x_mm, y_mm):
        k = layer_1b - 1
        xm, ym = x_mm * 1e-3, y_mm * 1e-3
        lo = m.origin * m.pitch
        hi = lo + m.size[:, None] * m.pitch
        hit = np.flatnonzero((lo[:, 0] <= xm) & (xm < hi[:, 0]) & (lo[:, 1] <= ym) & (ym < hi[:, 1]) & m.copper[k])
        assert hit.size == 1, f'Probe {(layer_1b, x_mm, y_mm)} hit {hit.size} copper leaves'
        return int(k * n_leaves + hit[0])

    el_nets = [topo.contact(dict(layer=l, x_mm=x, y_mm=y, w_mm=0.2, h_mm=0.2))[0] for l, x, y in probes]
    th_nets = [int(th_labels[th_node(l, x, y)]) for l, x, y in probes]

    for a in range(len(probes)):
        for b in range(a + 1, len(probes)):
            same_el = (el_nets[a] == el_nets[b])
            same_th = (th_nets[a] == th_nets[b])
            assert same_el == same_th, (
                f'Topology mismatch for probes {probes[a]} vs {probes[b]}: '
                f'electrical={same_el}, thermal_copper={same_th}'
            )
    # Specifically assert A L1 == A L2 and all other pairs differ.
    assert el_nets[0] == el_nets[1]
    assert len(set(el_nets)) == 5

    # Verify FR-4 series coupling is strictly positive across x=6.04 and x=10.12 while foil_copper is strictly 0.0.
    for gx in (6.04e-3, 10.12e-3):
        cx = m.centers[:, 0]
        cy = m.centers[:, 1]
        g_faces = np.flatnonzero(
            (np.minimum(cx[fi], cx[fj]) < gx) & (np.maximum(cx[fi], cx[fj]) > gx) &
            (cy[fi] > 4e-3) & (cy[fi] < 12e-3)
        )
        assert g_faces.size > 0
        assert np.all(net.links.foil_copper[0, g_faces] == 0.0)
        assert np.all(net.links.foil[0, g_faces] > 0.0)

    report('2.2.4', probes=len(probes), distinct_islands=len(set(el_nets)),
           full_thermal_components=n_comp_full, sym_err=sym_err, extra_level=m.extra_level)


if __name__ == '__main__':
    test_2_1_1_irregular_balance_and_unique_faces()
    test_2_2_1_narrow_gap_local_dive()
    test_2_2_2_zero_cross_gap_shared_and_hanging()
    test_2_2_3_electrical_tiered_interception()
    test_2_2_4_electrothermal_topology_consistency()
    print('PASS STAGE2')
