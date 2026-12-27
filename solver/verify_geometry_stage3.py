"""Stage 3 acceptance suite: mixed-cell area/C, 1D shared copper width, zero Shapely in k(T), SPD."""
import json
import math
from unittest.mock import patch

import numpy as np
from scipy.linalg import cholesky, eigvalsh
from scipy.sparse.csgraph import connected_components
import shapely
from shapely import Polygon
from shapely.ops import unary_union

import engine
from adaptive import assembly as adaptive_assembly, coupled, materials, projection, quadtree
from pcbthermal import geometry, model
from verify_adaptive import coupled_payload, solve
from verify_submodel import _make_outline_gerber


def report(name, **values):
    print(name, json.dumps(values, ensure_ascii=False, allow_nan=False), flush=True)


def rel_err(actual, ref):
    d = abs(float(actual) - float(ref))
    return d / abs(float(ref)) if ref else d


def test_3_1_mixed_cell_area_and_capacity():
    outer_mm = [(0.0, 0.0), (20.0, 0.0), (20.0, 14.0), (0.0, 14.0)]
    outline = engine.gerber.read_outline(_make_outline_gerber(outer_mm))
    drill = engine.gerber.read_drill(
        "M48\nMETRIC,TZ\n;TYPE=NON_PLATED\nT1C2.000\n%\nT1\nX6.137Y7.273\nM30\n", "NPTH.drl"
    )
    rings = engine._mesh_rings(outline, [drill], outline.bbox)
    domain = geometry.board_region(rings)
    circle_err = rel_err(Polygon(rings[1]).area, math.pi * (1.0e-3) ** 2)

    board = model.Board(
        width=20e-3, height=14e-3, layers=2, thickness=1.6e-3,
        copper_thickness=[35e-6, 35e-6], outline=rings[0], mesh_rings=rings,
        h_top=12.0, h_bottom=10.0, h_side=2.0,
    )
    p = model.Problem(board=board)
    # Overlapping rects + 45° slanted bar + triangle intersecting mixed cells & hole edge.
    rects = [(1.0, 2.0, 9.0, 10.0), (5.0, 4.0, 12.0, 12.0)]
    poly_slant = [(11.0, 2.0), (13.0, 2.0), (18.0, 9.0), (16.0, 9.0)]
    poly_tri = [(13.0, 10.0), (18.5, 10.5), (14.5, 13.3)]
    for r in rects:
        p.add_zone(1, rect=r)
    p.add_zone(1, polygon=poly_slant)
    p.add_zone(1, polygon=poly_tri)
    p.add_heater(1, 0.5, rect=(2.0, 3.0, 4.0, 5.0))

    cu_geom = unary_union([
        shapely.box(r[0] * 1e-3, r[1] * 1e-3, r[2] * 1e-3, r[3] * 1e-3) for r in rects
    ] + [Polygon(np.array(poly_slant) * 1e-3), Polygon(np.array(poly_tri) * 1e-3)]).intersection(domain)
    cu_ref = cu_geom.area

    net = adaptive_assembly.Network(p, cell_mm=4.0, max_level=3)
    cu_arr = projection.copper_area(p, net.mesh)
    area_err = rel_err(net.mesh.area.sum(), domain.area)
    cu_err = rel_err(cu_arr[0].sum(), cu_ref)
    mat = board.materials
    t_cu = board.copper_thickness[0]
    cap_ref = (domain.area * board.thickness - cu_ref * t_cu) * mat.rho_fr4 * mat.cp_fr4 + cu_ref * t_cu * mat.rho_copper * mat.cp_copper
    cap_err = rel_err(net.C.sum(), cap_ref)
    assert area_err <= 1e-10 and cu_err <= 1e-10 and cap_err <= 1e-10, (area_err, cu_err, cap_err)

    # Per-leaf exact area, copper area, and heat capacity checks.
    lo = net.mesh.origin * net.mesh.pitch
    hi = lo + net.mesh.size[:, None] * net.mesh.pitch
    full_leaf_area = (net.mesh.size.astype(float) ** 2) * float(np.prod(net.mesh.pitch))
    leaf_boxes = shapely.box(lo[:, 0], lo[:, 1], hi[:, 0], hi[:, 1])
    ref_a = shapely.area(shapely.intersection(leaf_boxes, domain))
    ref_cu = shapely.area(shapely.intersection(leaf_boxes, cu_geom))
    ref_cap = (ref_a * board.thickness - ref_cu * t_cu) * mat.rho_fr4 * mat.cp_fr4 + ref_cu * t_cu * mat.rho_copper * mat.cp_copper
    full_leaf_cap = full_leaf_area * board.thickness * mat.rho_fr4 * mat.cp_fr4
    max_leaf_area_err = float(np.max(np.abs(net.mesh.area - ref_a) / full_leaf_area))
    max_leaf_cu_err = float(np.max(np.abs(cu_arr[0] - ref_cu) / full_leaf_area))
    max_leaf_cap_err = float(np.max(np.abs(net.C.sum(axis=0) - ref_cap) / full_leaf_cap))
    assert max_leaf_area_err <= 1e-10, max_leaf_area_err
    assert max_leaf_cu_err <= 1e-10, max_leaf_cu_err
    assert max_leaf_cap_err <= 1e-10, max_leaf_cap_err

    # Production CoupledNetwork (metal_area / thick-gap laminate subdivision path).
    cnet = coupled.CoupledNetwork(p, net.mesh, False, net.mesh.shape)
    coupled_cap_err = rel_err(cnet.C.sum(), cap_ref)
    max_coupled_leaf_cap_err = float(np.max(np.abs(cnet.C.sum(axis=0) - ref_cap) / full_leaf_cap))
    assert coupled_cap_err <= 1e-10 and max_coupled_leaf_cap_err <= 1e-10, (coupled_cap_err, max_coupled_leaf_cap_err)

    report('3.1', area_err=area_err, cu_err=cu_err, cap_err=cap_err,
           max_leaf_area_err=max_leaf_area_err, max_leaf_cu_err=max_leaf_cu_err,
           max_leaf_cap_err=max_leaf_cap_err, coupled_cap_err=coupled_cap_err,
           max_coupled_leaf_cap_err=max_coupled_leaf_cap_err, circle_approx_err=circle_err)


def test_3_2_shared_edge_1d_copper_width():
    # (a) Off-grid strip y in [0.13, 1.50] mm across both equal and 2:1 hanging faces.
    p = model.Problem.new(8.0, 4.0, 2, h_top=12.0, h_bottom=10.0, h_side=0.0)
    p.add_zone(1, rect=(0.0, 0.13, 8.0, 1.50))
    origins = [(0, 0), (0, 2), (2, 0), (2, 2)]
    sizes = [2, 2, 2, 2]
    for ry in range(4):
        for rx in range(4, 8):
            origins.append((rx, ry))
            sizes.append(1)
    leaves = {(x, y, s): np.array([y < 2, False], dtype=bool) for (x, y), s in zip(origins, sizes)}
    leaves, faces = quadtree._balance(leaves, 2, None, nx=8, ny=4)
    cells = np.asarray(list(leaves), dtype=np.intp)
    cut_ids = np.flatnonzero(cells[:, 1] < 2)
    mesh = quadtree.Mesh(
        shape=(4, 8), pitch=np.array([1e-3, 1e-3]), origin=cells[:, :2], size=cells[:, 2],
        copper=np.stack(list(leaves.values()), axis=1), faces=faces,
        cut_copper={0: cut_ids}, extra_level=0, base_size=1, root_size=2,
    )
    net = adaptive_assembly.Network(p, mesh=mesh)
    fi, fj, fax = mesh.faces.T
    cx, cy = mesh.centers[:, 0], mesh.centers[:, 1]
    h_faces = np.flatnonzero((fax == 0) & (np.minimum(cx[fi], cx[fj]) < 4e-3) & (np.maximum(cx[fi], cx[fj]) > 4e-3))
    assert h_faces.size == 4
    w_sum = float(net.links.copper_width[0, h_faces].sum())
    expected_w = (1.50 - 0.13) * 1e-3
    w_err = rel_err(w_sum, expected_w)
    assert w_err <= 1e-12, (w_sum, expected_w, w_err)
    # Verify exact analytical conductance on the hanging face holding y in [0.13, 1.00] mm.
    f0 = int(h_faces[np.argmin(cy[fj[h_faces]])])
    w0 = (1.00 - 0.13) * 1e-3
    assert rel_err(net.links.copper_width[0, f0], w0) <= 1e-12
    t_cu = p.board.copper_thickness[0]
    k_cu = p.board.materials.k_copper
    k_fr4 = p.board.layer_laminate()[0][0]
    g_exp = t_cu * (w0 * k_cu + (1e-3 - w0) * k_fr4) / 1.5e-3
    assert rel_err(net.links.foil[0, f0], g_exp) <= 1e-12

    # (b) Single-sided tangent stopping at x=4.0 mm, and (c) different islands abutting at x=4.0 mm.
    p_tan = model.Problem.new(8.0, 4.0, 1, h_top=12.0, h_bottom=10.0, h_side=0.0)
    p_tan.add_zone(1, rect=(0.0, 0.5, 4.0, 3.5))
    net_tan = adaptive_assembly.Network(p_tan, cell_mm=2.0, max_level=1)
    mt = net_tan.mesh
    ti, tj, tax = mt.faces.T
    tcx = mt.centers[:, 0]
    seam_t = np.flatnonzero((tax == 0) & (np.minimum(tcx[ti], tcx[tj]) < 4e-3) & (np.maximum(tcx[ti], tcx[tj]) > 4e-3))
    assert seam_t.size > 0
    assert np.all(net_tan.links.copper_width[0, seam_t] == 0.0)
    assert np.all(net_tan.links.foil_copper[0, seam_t] == 0.0)

    p_kiss = model.Problem.new(8.0, 4.0, 1, h_top=12.0, h_bottom=10.0, h_side=0.0)
    p_kiss.add_zone(1, rect=(0.0, 0.5, 3.99, 3.5))
    p_kiss.add_zone(1, rect=(4.01, 0.5, 8.0, 3.5))
    net_kiss = adaptive_assembly.Network(p_kiss, cell_mm=2.0, max_level=1)
    mk = net_kiss.mesh
    ki, kj, kax = mk.faces.T
    kcx = mk.centers[:, 0]
    seam_k = np.flatnonzero((kax == 0) & (np.minimum(kcx[ki], kcx[kj]) < 4e-3) & (np.maximum(kcx[ki], kcx[kj]) > 4e-3))
    assert seam_k.size > 0
    assert np.all(net_kiss.links.copper_width[0, seam_k] == 0.0)
    assert np.all(net_kiss.links.foil_copper[0, seam_k] == 0.0)
    report('3.2', hanging_width_rel_err=w_err, tangent_zero=True, kiss_zero=True)


def test_3_3_zero_shapely_in_kT_iterations():
    p = model.Problem.new(16.0, 12.0, 2, h_top=12.0, h_bottom=10.0, h_side=0.0)
    p.add_zone(1, rect=(1.0, 1.13, 7.94, 10.5))
    p.add_zone(1, rect=(8.06, 1.13, 15.0, 10.5))
    p.add_heater(1, 0.5, rect=(2.0, 4.0, 5.0, 8.0))
    net = adaptive_assembly.Network(p, cell_mm=4.0, max_level=2)
    net.problem = p
    net.board_size = net.mesh.copper.size
    law = materials.CopperLaw(net, dict(
        level=2, kRef=float(p.board.materials.k_copper), aK=-0.13, tRef=float(p.board.ambient)
    ))

    # Zero dK at reference temperature.
    dK0, _ = law.update(np.zeros(net.C.size))
    assert float(np.max(np.abs(dK0.data))) == 0.0 if dK0.nnz else True

    calls = [0]
    def trip(*_a, **_kw):
        calls[0] += 1
        raise AssertionError('Shapely called during k_Cu(T) iteration!')

    with patch.object(shapely, 'intersection', trip), \
         patch.object(shapely, 'area', trip), \
         patch.object(shapely, 'length', trip), \
         patch.object(shapely, 'STRtree', trip), \
         patch.object(shapely, 'box', trip), \
         patch.object(shapely, 'Polygon', trip), \
         patch.object(shapely.ops, 'unary_union', trip):
        for t_max in (40.0, 90.0, 160.0):
            law.update(np.linspace(0.0, t_max, net.C.size))
    assert calls[0] == 0

    # Also verify full nonlinear k_Cu(T) engine.solve_prepared invokes zero Shapely across Picard loop.
    d, _ = coupled_payload(True, 'steady')
    d['nonlinear'] = dict(enabled=True, tolT=0.002, tolP=0.0001, maxIter=30,
                          copperK=dict(enabled=True, level=2, kRef=398.0, aK=-0.13, tRef=25.0))
    orig_solve_prepared = engine.solve_prepared
    def guarded_solve_prepared(*args, **kwargs):
        with patch.object(shapely, 'intersection', trip), \
             patch.object(shapely, 'area', trip), \
             patch.object(shapely, 'length', trip), \
             patch.object(shapely, 'STRtree', trip), \
             patch.object(shapely, 'box', trip), \
             patch.object(shapely, 'Polygon', trip), \
             patch.object(shapely, 'LineString', trip), \
             patch.object(shapely, 'Point', trip), \
             patch.object(shapely.ops, 'unary_union', trip), \
             patch.object(shapely.ops, 'nearest_points', trip):
            return orig_solve_prepared(*args, **kwargs)
    with patch.object(engine, 'solve_prepared', guarded_solve_prepared):
        res, _, _, _ = solve(d)
    assert res['electrical']['resolved'] and calls[0] == 0
    report('3.3', shapely_calls_in_kT=calls[0], zero_dK_at_tref=True)


def test_3_4_kT_symmetry_mmatrix_and_true_spd():
    outer = np.array([[0.0, 0.0], [16e-3, 0.0], [16e-3, 10e-3], [0.0, 10e-3]])
    slot = np.array([[7.94e-3, -0.5e-3], [7.94e-3, 10.5e-3], [8.06e-3, 10.5e-3], [8.06e-3, -0.5e-3]])
    board = model.Board(
        width=16e-3, height=10e-3, layers=2, thickness=1.6e-3,
        copper_thickness=[35e-6, 35e-6], outline=outer, mesh_rings=(outer, slot),
        h_top=12.0, h_bottom=10.0, h_side=2.0,
    )
    p = model.Problem(board=board)
    p.add_zone(1, rect=(1.0, 1.3, 7.0, 8.7))
    p.add_zone(1, rect=(9.0, 1.3, 15.0, 8.7))
    p.add_heater(1, 1.0, rect=(2.0, 3.0, 5.0, 7.0))
    net = adaptive_assembly.Network(p, cell_mm=4.0, max_level=2)
    net.problem = p
    net.board_size = net.mesh.copper.size
    law = materials.CopperLaw(net, dict(
        level=2, kRef=float(p.board.materials.k_copper), aK=-0.13, tRef=float(p.board.ambient)
    ))
    rise = np.linspace(0.0, 195.0, net.C.size)
    dK, _ = law.update(rise)
    phys = net.C.ravel() > 0.0
    K_hot = (net.K + dK).tocsr()[phys][:, phys]
    g_hot = net.g.ravel()[phys]

    row_norm = float(np.asarray(abs(K_hot).sum(axis=1)).max())
    skew_norm = float(np.asarray(abs(K_hot - K_hot.T).sum(axis=1)).max())
    sym_err = skew_norm / row_norm if row_norm else skew_norm
    assert sym_err <= 1e-12, sym_err

    dense = K_hot.toarray()
    diag = np.diag(dense)
    off = dense - np.diag(diag)
    assert np.all(diag > 0.0) and np.all(off <= 0.0), (diag.min(), off.max())
    n_comp, labels = connected_components(K_hot, directed=False)
    anchors = np.bincount(labels, weights=g_hot, minlength=n_comp)
    assert n_comp == 2 and np.all(anchors > 0.0)
    # Unmodified Cholesky proves true SPD without any artificial damping.
    cholesky(dense)
    min_eig = float(eigvalsh(dense).min())
    assert min_eig > 0.0, min_eig
    report('3.4', n=int(dense.shape[0]), sym_err=sym_err, max_offdiag=float(off.max()),
           min_eig=min_eig, components=int(n_comp))


if __name__ == '__main__':
    test_3_1_mixed_cell_area_and_capacity()
    test_3_2_shared_edge_1d_copper_width()
    test_3_3_zero_shapely_in_kT_iterations()
    test_3_4_kT_symmetry_mmatrix_and_true_spd()
    print('PASS STAGE3')
