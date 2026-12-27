"""Commit 2A adversarial verification: shared raster topology and local refinement."""
import json
import math

import numpy as np
import scipy.sparse as sp
from scipy.sparse.csgraph import connected_components
from shapely import Polygon

import engine
import submodel
from adaptive import assembly, quadtree
from adaptive.coupled import CoupledNetwork
from electrical.dc import Circuit
from electrical.topology import Topology
from pcbthermal import copper, geometry, model
from pcbthermal.raster_topology import RasterTopology
from verify_submodel import _gerber_rect, _wrap_gerber, _make_outline_gerber


def report(name, **values):
    print(name, json.dumps(values, ensure_ascii=False, allow_nan=False), flush=True)


def _raw_problem(raw, pix_mm=0.2, layers=None):
    raw = np.asarray(raw, dtype=np.uint8)
    layers_arr = [raw] if layers is None else [np.asarray(r, dtype=np.uint8) for r in layers]
    n = len(layers_arr)
    h, w = layers_arr[0].shape
    entries = [
        dict(name=f'L{k + 1}', role='top' if k == 0 else ('bottom' if k == n - 1 else 'inner'),
             index=k, mask=copper.pack_coverage(arr), thickness_um=35.0)
        for k, arr in enumerate(layers_arr)
    ]
    imported = model.ImportedCopper(float(pix_mm), True, entries, 'faces')
    board = model.Board(width=w * pix_mm * 1e-3, height=h * pix_mm * 1e-3, layers=n,
                        thickness=1.6e-3, copper_thickness=[35e-6] * n,
                        h_top=12.0, h_bottom=10.0, h_side=0.0)
    return model.Problem(board=board, imported=imported)


def _gerber_problem(cu_blocks, outline_mm, pixel_mm=0.1, name='top.gtl'):
    folder = _wrap_gerber(cu_blocks)
    edge = _make_outline_gerber(outline_mm)
    layer = engine.gerber.parse_layer(folder, name)
    outline = engine.gerber.read_outline(edge)
    imported = copper.import_copper([layer], outline, pixel_mm=pixel_mm)
    problem = imported.to_problem(thickness_mm=1.6)
    artwork = dict(gerber_layers=[layer], board_box_mm=imported.box_mm)
    return problem, artwork, layer, outline, imported


def _ports(width, height, layer=1):
    return [
        dict(name='IN', layer=layer, x_mm=1.0, y_mm=height / 2.0, w_mm=0.4, h_mm=0.4),
        dict(name='OUT', layer=layer, x_mm=width - 1.0, y_mm=height / 2.0, w_mm=0.4, h_mm=0.4),
    ]


def _vertical_faces(mesh, x_mm, y0_mm, y1_mm, tol_mm=None):
    i, j, axis = mesh.faces.T
    xi = mesh.centers[i, 0] * 1000.0
    xj = mesh.centers[j, 0] * 1000.0
    cy = 0.5 * (mesh.centers[i, 1] + mesh.centers[j, 1]) * 1000.0
    return np.flatnonzero((axis == 0) &
                          (np.minimum(xi, xj) < x_mm) & (np.maximum(xi, xj) > x_mm) &
                          (cy > y0_mm) & (cy < y1_mm))


def _thermal_copper_components(net, layer=0):
    mesh = net.mesh
    n = len(mesh.size)
    i, j, _ = mesh.faces.T
    live = net.links.foil_copper[layer] > 0.0
    rows, cols = i[live], j[live]
    adj = sp.csr_matrix((np.ones(len(rows), dtype=np.int8), (rows, cols)), shape=(n, n))
    _, labels = connected_components(adj, directed=False)
    return labels


def _leaf_at(mesh, x_mm, y_mm, layer=0):
    lo = mesh.origin * mesh.pitch
    hi = lo + mesh.size[:, None] * mesh.pitch
    x, y = x_mm * 1e-3, y_mm * 1e-3
    hit = np.flatnonzero((lo[:, 0] <= x) & (x < hi[:, 0]) &
                         (lo[:, 1] <= y) & (y < hi[:, 1]) & mesh.copper[layer])
    assert hit.size == 1, (x_mm, y_mm, hit)
    return int(hit[0])


def _expect_raises(fn, text):
    try:
        fn()
    except ValueError as exc:
        assert text in str(exc), (text, str(exc))
        return str(exc)
    raise AssertionError('expected ValueError: ' + text)


def _gray_bridge_raw(value):
    raw = np.zeros((20, 40), dtype=np.uint8)
    raw[:, :19] = 255
    raw[:, 21:] = 255
    raw[10, 19:21] = value
    return raw


def test_a1_gray_bridges_are_shared_by_electrical_and_thermal():
    summary = {}
    for value in (128, 140, 160, 220):
        p = _raw_problem(_gray_bridge_raw(value))
        topo = Topology(p, {}, dict(pixel_mm=0.2))
        assert any(c['kind'] == 'gray_bridge' for c in topo.conflicts), value
        ports = [dict(layer=1, x_mm=1.5, y_mm=1.9, w_mm=0.4, h_mm=0.4),
                 dict(layer=1, x_mm=6.5, y_mm=1.9, w_mm=0.4, h_mm=0.4)]
        _expect_raises(lambda: topo.select(ports), '未导通')
        net = assembly.Network(p, cell_mm=0.8, max_level=2)
        cnet = CoupledNetwork(p, net.mesh, False, net.mesh.shape)
        mesh = net.mesh
        assert mesh.raster_topology is not None
        bridge = _vertical_faces(mesh, 4.0, 1.65, 2.15)
        assert bridge.size > 0, value
        for links in (net.links, cnet.links):
            assert np.all(links.foil_copper[0, bridge] == 0.0), value
        labels = _thermal_copper_components(net)
        left = _leaf_at(mesh, 1.0, 2.0)
        right = _leaf_at(mesh, 7.0, 2.0)
        assert labels[left] != labels[right], value
        summary[str(value)] = dict(bridge_faces=int(bridge.size), unresolved=len(topo.conflicts))
    report('A1', **summary)


def test_a2_all_gray_is_unverified_not_green():
    raw = np.full((20, 40), 180, dtype=np.uint8)
    raw[10, 19:21] = 160
    p = _raw_problem(raw)
    topo = Topology(p, {}, dict(pixel_mm=0.2))
    assert any(c['kind'] == 'unverified_all_gray' for c in topo.conflicts)
    assert not any(c['kind'] == 'gray_bridge' for c in topo.conflicts)
    assert int(topo._conflict_mask.sum()) > 0
    ports = [dict(name='IN', layer=1, x_mm=1.0, y_mm=2.0, w_mm=0.4, h_mm=0.4),
             dict(name='OUT', layer=1, x_mm=7.0, y_mm=2.0, w_mm=0.4, h_mm=0.4)]
    cfg = dict(pixel_mm=0.2, cell_mm=0.2, action='dc', current_A=10.0, ports=ports)
    _expect_raises(lambda: Circuit(topo, cfg), '阻断')
    weak = Circuit(topo, dict(cfg, current_A=0.05))
    assert weak.topology_warnings
    weak.report(0.05, 25.0, False)
    net = assembly.Network(p, cell_mm=0.8, max_level=2)
    labels = _thermal_copper_components(net)
    assert labels[_leaf_at(net.mesh, 1.0, 2.0)] == labels[_leaf_at(net.mesh, 7.0, 2.0)]
    # The convention is explicit: all-gray keeps the val>=128 morphology but
    # is flagged unresolved, never reported as a green topology.
    assert int(net.mesh.raster_topology.unresolved_mask.sum()) == raw.size
    report('A2', conflicts=len(topo.conflicts), unresolved_pixels=int(topo._conflict_mask.sum()),
           weak_warnings=len(weak.topology_warnings))


def test_a3_real_fine_vector_neck_survives_4x():
    # A 0.06 mm copper neck centered on one native pixel row: the coarse mask
    # gives 128/255 (gray), exactly the ambiguous case that must not be cut.
    problem, art, layer, outline, imp = _gerber_problem(
        [_gerber_rect(0, 1.5, 4, 2.5), _gerber_rect(4, 2.02, 6, 2.08),
         _gerber_rect(6, 1.5, 10, 2.5)],
        [(0, 0), (10, 0), (10, 4), (0, 4)], pixel_mm=0.1,
    )
    topo = Topology(problem, art, dict(pixel_mm=0.1))
    assert not any(c['kind'] == 'gerber_subresolution' for c in topo.conflicts)
    ports = [dict(layer=1, x_mm=1.0, y_mm=2.0, w_mm=0.4, h_mm=0.4),
             dict(layer=1, x_mm=9.0, y_mm=2.0, w_mm=0.4, h_mm=0.4)]
    mask, _, _ = topo.select(ports)
    assert mask.sum() > 0
    net = assembly.Network(problem, cell_mm=0.8, max_level=2, artwork=art)
    mesh = net.mesh
    neck = _vertical_faces(mesh, 5.0, 1.85, 2.2, tol_mm=0.25)
    assert neck.size > 0 and np.any(net.links.copper_width[0, neck] > 0.0)
    assert np.any(net.links.foil_copper[0, neck] > 0.0)
    report('A3', neck_faces=int(neck.size), max_cw_mm=float(net.links.copper_width[0, neck].max() * 1e3))


def test_a4_subpixel_gaps_resolved_and_unresolved():
    outline = [(0, 0), (10, 0), (10, 4), (0, 4)]
    ports = [dict(layer=1, x_mm=2.0, y_mm=2.0, w_mm=0.4, h_mm=0.4),
             dict(layer=1, x_mm=8.0, y_mm=2.0, w_mm=0.4, h_mm=0.4)]
    p6, a6, _, _, _ = _gerber_problem(
        [_gerber_rect(0, 0, 4.97, 4), _gerber_rect(5.03, 0, 10, 4)], outline, 0.1)
    topo6 = Topology(p6, a6, dict(pixel_mm=0.1))
    assert not any(c['kind'] == 'gerber_subresolution' for c in topo6.conflicts)
    assert topo6.spurious_connections_removed > 0
    _expect_raises(lambda: topo6.select(ports), '未导通')
    net = assembly.Network(p6, cell_mm=1.6, max_level=2, artwork=a6)
    gap6 = _vertical_faces(net.mesh, 5.0, 0.5, 3.5, tol_mm=0.02)
    assert gap6.size > 0 and np.all(net.links.foil_copper[0, gap6] == 0.0)

    p2, a2, _, _, _ = _gerber_problem(
        [_gerber_rect(0, 0, 4.99, 4), _gerber_rect(5.01, 0, 10, 4)], outline, 0.1)
    topo2 = Topology(p2, a2, dict(pixel_mm=0.1))
    assert any(c['kind'] == 'gerber_subresolution' for c in topo2.conflicts)
    cfg = dict(pixel_mm=0.1, cell_mm=0.2, action='dc', current_A=10.0, ports=ports)
    _expect_raises(lambda: Circuit(topo2, cfg), '阻断')
    weak = Circuit(topo2, dict(cfg, current_A=0.05))
    assert weak.topology_warnings
    report('A4', gap6_faces=int(gap6.size),
           gap2_conflicts=len(topo2.conflicts), gap2_warnings=len(weak.topology_warnings))


def test_a5_v_notches_trigger_two_levels_and_zero_crossing():
    # Board-outline V notch: 1 mm opening, 6.5 mm deep.
    outer = np.array([[0, 0], [20, 0], [20, 10], [10.5, 10],
                      [10, 3.5], [9.5, 10], [0, 10]], dtype=float) * 1e-3
    b = model.Board(width=20e-3, height=10e-3, layers=1, thickness=1.6e-3,
                    copper_thickness=[35e-6], outline=outer, mesh_rings=(outer,),
                    h_top=12.0, h_bottom=10.0, h_side=0.0)
    pb = model.Problem(board=b)
    pb.add_heater(1, 1.0, rect=(2.0, 2.0, 5.0, 5.0))
    mb = quadtree.build(pb, cell_mm=4.0, max_level=2)
    assert mb.extra_level == 2
    tip = np.flatnonzero((np.abs(mb.centers[:, 0] - 10e-3) < 0.6e-3) &
                         (mb.centers[:, 1] > 3.4e-3) & (mb.centers[:, 1] < 4.3e-3))
    assert tip.size > 0 and np.any(mb.size[tip] == 1)

    # Copper V gap: tip at (5,1), opening to 1 mm at y=8.
    pc = model.Problem.new(10.0, 8.0, 1, h_top=12.0, h_bottom=10.0, h_side=0.0)
    pc.add_zone(1, polygon=[(0, 0), (5, 0), (5, 1), (4.5, 8), (0, 8)])
    pc.add_zone(1, polygon=[(10, 0), (5, 0), (5, 1), (5.5, 8), (10, 8)])
    pc.add_heater(1, 0.1, rect=(1.0, 2.0, 3.0, 6.0))
    mc = quadtree.build(pc, cell_mm=4.0, max_level=2)
    assert mc.extra_level == 2
    net = assembly.Network(pc, mesh=mc)
    cross = _vertical_faces(mc, 5.0, 1.2, 7.5, tol_mm=0.5)
    assert cross.size > 0 and np.all(net.links.foil_copper[0, cross] == 0.0)
    report('A5', board_tip_leaves=int(np.sum(mb.size[tip] == 1)),
           copper_cross_faces=int(cross.size), copper_extra=mc.extra_level)


def test_a6_thin_solid_copper_and_cut_cells_refine():
    p1, p2 = np.array([2.0, 2.0]), np.array([12.0, 8.0])
    vec = p2 - p1
    normal = np.array([-vec[1], vec[0]]) / np.linalg.norm(vec) * 0.075
    poly = [(p1 + normal).tolist(), (p2 + normal).tolist(),
            (p2 - normal).tolist(), (p1 - normal).tolist()]
    p = model.Problem.new(16.0, 12.0, 2, h_top=12.0, h_bottom=10.0, h_side=0.0)
    p.add_zone(1, polygon=poly)
    p.add_heater(1, 0.1, rect=(3.0, 2.5, 5.0, 4.0))
    net = assembly.Network(p, cell_mm=4.0, max_level=2)
    m = net.mesh
    assert m.extra_level >= 1
    cut = np.asarray(m.cut_copper.get(0, ()), dtype=np.intp)
    assert cut.size > 0
    assert np.all(m.size[cut] <= 2), np.unique(m.size[cut], return_counts=True)
    cu_area = Polygon(np.asarray(poly)).area * 1e-6
    board_area = p.board.width * p.board.height
    mat = p.board.materials
    tcu = p.board.copper_thickness[0]
    cap_ref = (board_area * p.board.thickness * mat.rho_fr4 * mat.cp_fr4
               + cu_area * tcu * (mat.rho_copper * mat.cp_copper - mat.rho_fr4 * mat.cp_fr4))
    cap_err = abs(net.C.sum() - cap_ref) / cap_ref
    assert cap_err <= 1e-10, cap_err
    report('A6', extra_level=int(m.extra_level), cut_leaves=int(cut.size),
           max_cut_size=int(m.size[cut].max()), capacity_err=cap_err)


def test_a7_single_island_u_slot_detours_and_disconnects_foil():
    u = [(0, 0), (12, 0), (12, 8), (6.04, 8), (6.04, 2),
         (5.96, 2), (5.96, 8), (0, 8)]
    p = model.Problem.new(12.0, 8.0, 1, h_top=12.0, h_bottom=10.0, h_side=0.0)
    p.add_zone(1, polygon=u)
    ports = [dict(name='IN', layer=1, x_mm=2.0, y_mm=5.0, w_mm=1.0, h_mm=1.0),
             dict(name='OUT', layer=1, x_mm=10.0, y_mm=5.0, w_mm=1.0, h_mm=1.0)]
    cfg = dict(pixel_mm=0.1, cell_mm=0.2, alpha_per_K=0.0, ports=ports)
    r_u = Circuit(Topology(p, {}, cfg), cfg).report(1.0, 25.0, False)['effective_mOhm']
    flat = model.Problem.new(12.0, 8.0, 1, h_top=12.0, h_bottom=10.0, h_side=0.0)
    r_flat = Circuit(Topology(flat, {}, cfg), cfg).report(1.0, 25.0, False)['effective_mOhm']
    assert r_u > r_flat * 1.5, (r_u, r_flat)
    net = assembly.Network(p, cell_mm=4.0, max_level=2)
    cross = _vertical_faces(net.mesh, 6.0, 2.2, 7.5, tol_mm=0.3)
    assert cross.size > 0 and np.all(net.links.foil_copper[0, cross] == 0.0)
    report('A7', r_u_mOhm=r_u, r_flat_mOhm=r_flat, ratio=r_u / r_flat,
           cross_faces=int(cross.size), extra_level=int(net.mesh.extra_level))


def test_a8_submodel_inherits_main_topology_cuts():
    raw = _gray_bridge_raw(160)
    p_main = _raw_problem(raw)
    main_topology = RasterTopology(p_main, {})
    assert np.any(main_topology.cut_blocked_x)
    layer = engine.gerber.parse_layer(_wrap_gerber([_gerber_rect(0, 0, 8, 4)]), 'top.gtl')
    outline = engine.gerber.read_outline(_make_outline_gerber([(0, 0), (8, 0), (8, 4), (0, 4)]))
    imported = copper.import_copper([layer], outline, pixel_mm=0.2)
    win = dict(sub_x0=3.2, sub_y0=1.2, sub_w=1.6, sub_h=1.4, sub_y1=2.6)
    local, pix, _ = submodel._build_submodel_gerber_copper(
        [layer], outline, imported.box_mm, win, 0.2, [], main_topology=main_topology)
    assert local is not None
    arr = copper.unpack_coverage(local.layers[0]['mask'])
    rows, cols = arr.shape
    xs = win['sub_x0'] + (np.arange(cols) + 0.5) * pix
    ys = win['sub_y0'] + rows * pix - (np.arange(rows) + 0.5) * pix
    near = ((np.abs(ys - 1.9) < 0.15)[:, None] & (np.abs(xs - 4.0) < 0.35)[None, :])
    far = ((np.abs(ys - 1.9) < 0.15)[:, None] & (np.abs(xs - 3.4) < 0.10)[None, :])
    zero_frac = float((arr[near] == 0).mean())
    far_frac = float((arr[far] > 128).mean())
    assert zero_frac > 0.5 and far_frac > 0.9, (zero_frac, far_frac)
    report('A8', local_pix_mm=float(pix), zero_fraction=zero_frac, far_copper_fraction=far_frac)


def test_a9_residual_multi_island_and_power_tier():
    p = _raw_problem(_gray_bridge_raw(160))
    coarse = quadtree.build(p, cell_mm=3.2, max_level=2, max_extra_level=0,
                            allow_coarse_raster=True)
    assert coarse.residual_multi_island > 0
    _expect_raises(lambda: quadtree.residual_tier_check(coarse, 'power'), '阻断')
    passive_msg = quadtree.residual_tier_check(coarse, 'passive')
    assert passive_msg and '警告' in passive_msg
    refined = quadtree.build(p, cell_mm=3.2, max_level=2, max_extra_level=2,
                             allow_coarse_raster=True)
    assert refined.residual_multi_island == 0
    i, j, axis = refined.faces.T
    hanging = np.flatnonzero(refined.size[i] > refined.size[j])
    assert hanging.size > 0
    net = assembly.Network(p, mesh=refined)
    w = refined.pitch[1 - axis[hanging]] * refined.size[j[hanging]]
    cw = net.links.copper_width[0, hanging]
    assert np.all(cw >= 0.0) and np.all(cw <= w + 1e-12)
    assert cw.max() > 0.0 and cw.min() == 0.0
    report('A9', coarse_residual=int(coarse.residual_multi_island),
           refined_residual=int(refined.residual_multi_island),
           coarse_leaves=len(coarse.size), refined_leaves=len(refined.size),
           hanging_faces=int(hanging.size), hanging_zero=int(np.sum(cw == 0.0)))


def test_a10_resolution_lock_and_capacity_of_imported_gray():
    p = _raw_problem(_gray_bridge_raw(160))
    locked = quadtree.build(p, cell_mm=3.2, max_level=2, max_extra_level=0)
    coarse = quadtree.build(p, cell_mm=3.2, max_level=2, max_extra_level=0,
                            allow_coarse_raster=True)
    assert locked.pitch.min() <= p.imported.pix_mm * 1e-3 + 1e-12
    assert coarse.pitch.min() > locked.pitch.min() * 1.5
    net = assembly.Network(p, cell_mm=0.8, max_level=2)
    source = copper.CopperSource.of(p)
    cu_ref = float(source.raster(0)[::-1].sum()) / 255.0 * (source.pix ** 2)
    board_area = p.board.width * p.board.height
    mat = p.board.materials
    tcu = p.board.copper_thickness[0]
    cap_ref = (board_area * p.board.thickness * mat.rho_fr4 * mat.cp_fr4
               + cu_ref * tcu * (mat.rho_copper * mat.cp_copper - mat.rho_fr4 * mat.cp_fr4))
    cap_err = abs(net.C.sum() - cap_ref) / cap_ref
    assert cap_err <= 1e-10, cap_err
    report('A10', locked_pitch_mm=float(locked.pitch.min() * 1e3),
           coarse_pitch_mm=float(coarse.pitch.min() * 1e3), capacity_err=cap_err,
           cu_ref_m2=cu_ref)


def main():
    test_a1_gray_bridges_are_shared_by_electrical_and_thermal()
    test_a2_all_gray_is_unverified_not_green()
    test_a3_real_fine_vector_neck_survives_4x()
    test_a4_subpixel_gaps_resolved_and_unresolved()
    test_a5_v_notches_trigger_two_levels_and_zero_crossing()
    test_a6_thin_solid_copper_and_cut_cells_refine()
    test_a7_single_island_u_slot_detours_and_disconnects_foil()
    test_a8_submodel_inherits_main_topology_cuts()
    test_a9_residual_multi_island_and_power_tier()
    test_a10_resolution_lock_and_capacity_of_imported_gray()
    print('PASS STAGE2A')


if __name__ == '__main__':
    main()
