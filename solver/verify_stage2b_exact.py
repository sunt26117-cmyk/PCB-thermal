"""Commit 2B verification: exact face intervals, mixed-area coupling and cache invalidation."""
import json

import numpy as np
import scipy.sparse as sp
from scipy.sparse.csgraph import connected_components
from shapely import Polygon

from adaptive import assembly, interfaces as adaptive_interfaces, projection, quadtree
from adaptive.coupled import CoupledNetwork, raster_fine_cells
from pcbthermal import copper, model
import engine
import verify_electrical
import verify_submodel as vs


def report(name, **values):
    print(name, json.dumps(values, ensure_ascii=False, allow_nan=False), flush=True)


def _diagonal_problem():
    normal = np.array([-1.0, 1.0]) / np.sqrt(2.0) * 0.025
    poly = [(normal[0], normal[1]), (4 + normal[0], 4 + normal[1]),
            (4 - normal[0], 4 - normal[1]), (-normal[0], -normal[1])]
    p = model.Problem.new(4.0, 4.0, 1, h_top=12.0, h_bottom=10.0, h_side=0.0)
    p.add_zone(1, polygon=poly)
    p.add_heater(1, 0.1, rect=(0.5, 0.5, 1.5, 1.5))
    return p


def test_b1_diagonal_copper_has_positive_foil_conductance():
    p = _diagonal_problem()
    net = assembly.Network(p, cell_mm=4.0, max_level=2)
    m = net.mesh
    i, j, axis = m.faces.T
    xi, xj = m.centers[i, 0] * 1000.0, m.centers[j, 0] * 1000.0
    ymid = 0.5 * (m.centers[i, 1] + m.centers[j, 1]) * 1000.0
    faces = np.flatnonzero((axis == 0) & (np.minimum(xi, xj) < 2.0) &
                           (np.maximum(xi, xj) > 2.0) & (np.abs(ymid - 2.0) < 0.4))
    assert faces.size > 0
    assert np.any(net.links.copper_width[0, faces] > 0.0)
    assert np.any(net.links.foil_copper[0, faces] > 0.0)
    assert float(np.max(abs((net.K - net.K.T).data))) == 0.0 if (net.K - net.K.T).nnz else True
    report('B1', faces=int(faces.size),
           max_copper_width_mm=float(net.links.copper_width[0, faces].max() * 1e3),
           max_foil_copper_W_K=float(net.links.foil_copper[0, faces].max()))


def test_b2_exact_area_into_sheet_via_and_faces():
    p = model.Problem.new(8.0, 8.0, 2, h_top=12.0, h_bottom=10.0, h_side=0.0)
    p.add_zone(1, rect=(0.0, 0.0, 4.5, 4.5))
    p.add_zone(2, rect=(0.0, 0.0, 4.5, 4.5))
    p.add_via(2.0, 2.0, 0.4)
    p.add_heater(1, 0.1, rect=(1.0, 1.0, 2.0, 2.0))
    networks = []
    mesh = quadtree.build(p, cell_mm=4.0, max_level=1)
    networks.append(assembly.Network(p, mesh=mesh))
    networks.append(CoupledNetwork(p, mesh, False, mesh.shape))
    fill_ref = None
    via_counts = []
    for net in networks:
        m = net.mesh
        cu = projection.copper_area(p, m)
        fill = np.clip(cu / m.area, 0.0, 1.0)
        fill_ref = fill if fill_ref is None else fill_ref
        np.testing.assert_allclose(net.links.fill[:p.board.layers], fill, rtol=0.0, atol=1e-12)
        board = p.board
        mat = board.materials
        slab = net.links.slab[:board.layers]
        k = board.layer_laminate()[0]
        tcu = np.asarray(board.copper_thickness)
        expected_sheet = (tcu[:, None] * fill * mat.k_copper +
                          (slab[:, None] - tcu[:, None] * fill) * k[:, None])
        np.testing.assert_allclose(net.links.sheet[:board.layers], expected_sheet,
                                   rtol=0.0, atol=1e-12)
        expected_top = board.face_film_h(board.h_top, 0, fill[0]) * m.area
        expected_bottom = board.face_film_h(board.h_bottom, board.layers - 1, fill[-1]) * m.area
        np.testing.assert_allclose(net.g[0], expected_top, rtol=0.0, atol=1e-15)
        np.testing.assert_allclose(net.g[board.layers - 1], expected_bottom, rtol=0.0, atol=1e-15)
        via_g = net.links.vias[2]
        assert via_g.size > 0 and np.all(via_g > 0.0)
        via_counts.append(int(via_g.size))
    assert np.any((fill_ref > 0.0) & (fill_ref < 1.0)), 'fixture must contain mixed leaves'
    report('B2', mixed_leaves=int(np.sum((fill_ref > 0.0) & (fill_ref < 1.0))),
           max_fill_err=float(np.max(abs(networks[0].links.fill[:2] - fill_ref))),
           via_links=via_counts)


def test_b3_zone_cache_invalidation_uses_content():
    p = model.Problem.new(8.0, 8.0, 1, h_top=12.0, h_bottom=10.0, h_side=0.0)
    p.add_zone(1, rect=(0.0, 0.0, 4.0, 8.0))
    p.add_heater(1, 0.1, rect=(1.0, 1.0, 2.0, 2.0))
    m = quadtree.build(p, cell_mm=4.0, max_level=1)
    a0 = float(projection.copper_area(p, m).sum())
    isl0 = projection.layer_islands(p, m)
    w0, _ = adaptive_interfaces.shared_copper_width(p, m)
    p.zones[0].polygon = np.array([[-0.0, 0.0], [4.1e-3, 0.0],
                                    [4.1e-3, 8.0e-3], [0.0, 8.0e-3]])
    a1 = float(projection.copper_area(p, m).sum())
    isl1 = projection.layer_islands(p, m)
    w1, _ = adaptive_interfaces.shared_copper_width(p, m)
    assert a1 > a0 + 1e-9, (a0, a1)
    assert isl1 is not isl0
    assert np.any(w1[0] != w0[0])
    report('B3_zone', area_before_m2=a0, area_after_m2=a1,
           width_faces_changed=int(np.sum(w1[0] != w0[0])))


def test_b3_imported_mask_cache_invalidation():
    raw = np.zeros((20, 40), dtype=np.uint8)
    raw[:, :19] = 255
    raw[:, 21:] = 255
    raw[10, 19:21] = 160
    imported = model.ImportedCopper(
        0.2, True,
        [dict(name='L1', role='top', index=0, mask=copper.pack_coverage(raw), thickness_um=35.0)],
        'faces',
    )
    p = model.Problem(board=model.Board(width=8e-3, height=4e-3, layers=1,
                                        thickness=1.6e-3, copper_thickness=[35e-6]),
                      imported=imported)
    m = quadtree.build(p, cell_mm=0.8, max_level=2)
    a0 = float(projection.copper_area(p, m).sum())
    raw2 = raw.copy()
    raw2[5, 5] = 0
    p.imported.layers[0]['mask'] = copper.pack_coverage(raw2)
    a1 = float(projection.copper_area(p, m).sum())
    pix = p.imported.pix_mm * 1e-3
    expected_delta = (255 - raw2[5, 5]) / 255.0 * pix * pix
    assert abs((a0 - a1) - expected_delta) <= 1e-12, (a0, a1, expected_delta)
    report('B3_import', area_before_m2=a0, area_after_m2=a1,
           expected_delta_m2=expected_delta)


def test_b4_fingerprint_tracks_geometry():
    p = model.Problem.new(4.0, 4.0, 1)
    p.add_zone(1, rect=(0.0, 0.0, 2.0, 2.0))
    f0 = projection.problem_fingerprint(p)
    p.add_zone(1, rect=(1.0, 0.0, 3.0, 2.0))
    f1 = projection.problem_fingerprint(p)
    p.zones[0].polygon = p.zones[0].polygon + np.array([0.1e-3, 0.0])
    f2 = projection.problem_fingerprint(p)
    assert f0 != f1 and f1 != f2
    report('B4', fingerprint_changed=True)


def test_b5_production_raster_base_is_bounded():
    raw = np.zeros((20, 40), dtype=np.uint8)
    raw[:, :19] = 255
    raw[:, 21:] = 255
    raw[10, 19:21] = 160
    p = model.Problem(board=model.Board(width=8e-3, height=4e-3, layers=1,
                                        thickness=1.6e-3, copper_thickness=[35e-6]),
                      imported=model.ImportedCopper(
                          0.2, True,
                          [dict(name='L1', role='top', index=0,
                                mask=copper.pack_coverage(raw), thickness_um=35.0)],
                          'faces'))
    adaptive, reference = raster_fine_cells(p, 1.6, 2, 2, coarse=True)
    assert reference == 0.2
    assert adaptive == min(0.4, 0.2 * (1 << 2))
    assert raster_fine_cells(p, 1.6, 2, 0, coarse=True) == (0.2, 0.2)
    assert raster_fine_cells(p, 1.6, 2, 2, coarse=False) == (0.2, 0.2)
    report('B5', adaptive_base_mm=adaptive, reference_mm=reference,
           source_pix_mm=0.2, max_extra_level=2)


def test_b6_production_imported_adaptive_uses_coarser_base():
    d, e = verify_electrical.fixture()
    e.pop('rects', None)
    d.update(
        edge=dict(name='edge.gko', text=vs._make_outline_gerber([(0, 0), (20, 0), (20, 10), (0, 10)])),
        files=[
            dict(name='t.gtl', text=vs._wrap_gerber([vs._gerber_rect(0, 4, 9.8, 6),
                                                    vs._gerber_rect(10.2, 4, 20, 6)])),
            dict(name='b.gbl', text=vs._wrap_gerber([vs._gerber_rect(0, 4, 20, 6)])),
        ],
        drill=dict(name='d.drl', text=vs._make_excellon([(4, 5), (16, 5)])),
        pth=True,
    )
    e.update(action='coupled', current_A=5.0, cell_mm=.5, pixel_mm=.1, maps=False,
             adaptive_mesh=dict(enabled=True, max_level=2))
    d.update(runMode='steady', sources=[['Q', 1, 10, 5, 2, 2, 0.1]],
             probes=[['P', 1, 10, 5, 1, 1]])
    result = engine.run(d)
    electrical = result['electrical']
    assert electrical['resolved'] and electrical['thermal_mesh'] == 'quadtree'
    meta = electrical['adaptive_mesh']
    assert meta['base_fine_cell_mm'] > meta['fine_cell_mm']
    assert meta['dof_ratio'] < 0.5
    report('B6', base_fine_cell_mm=meta['base_fine_cell_mm'],
           reference_fine_cell_mm=meta['fine_cell_mm'],
           min_pitch_mm=meta['minimum_pitch_mm'], dof_ratio=meta['dof_ratio'])


def main():
    test_b1_diagonal_copper_has_positive_foil_conductance()
    test_b2_exact_area_into_sheet_via_and_faces()
    test_b3_zone_cache_invalidation_uses_content()
    test_b3_imported_mask_cache_invalidation()
    test_b4_fingerprint_tracks_geometry()
    test_b5_production_raster_base_is_bounded()
    test_b6_production_imported_adaptive_uses_coarser_base()
    print('PASS STAGE2B')


if __name__ == '__main__':
    main()
