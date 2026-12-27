"""Commit 3 hardening: canonical board union, complete quadtree faces,
selected-net power tiering, and desktop memory guards."""
import copy
import json
from unittest.mock import patch

import numpy as np
from shapely import LineString

import engine
import verify_electrical
from electrical.topology import Topology
from adaptive import quadtree
from pcbthermal import geometry, memory, model
from verify_submodel import _base_payload


def report(name, **values):
    print(name, json.dumps(values, ensure_ascii=False, allow_nan=False), flush=True)


def _ring(points):
    return np.asarray(points, dtype=float) * 1e-3


def _exact_apertures(region, nx, ny, dx, dy, cover=None):
    ax = np.zeros((ny, nx - 1), dtype=float)
    ay = np.zeros((ny - 1, nx), dtype=float)
    for r in range(ny):
        y0, y1 = r * dy, (r + 1) * dy
        for c in range(nx - 1):
            if cover is not None and (cover[r, c] <= 0.0 or cover[r, c + 1] <= 0.0):
                continue
            x = (c + 1) * dx
            seg = LineString([(x, y0), (x, y1)])
            ax[r, c] = seg.intersection(region).length / dy
    for r in range(ny - 1):
        y = (r + 1) * dy
        for c in range(nx):
            if cover is not None and (cover[r, c] <= 0.0 or cover[r + 1, c] <= 0.0):
                continue
            x0, x1 = c * dx, (c + 1) * dx
            seg = LineString([(x0, y), (x1, y)])
            ay[r, c] = seg.intersection(region).length / dx
    return ax, ay


def test_canonical_union_holes_cutouts_and_split():
    outer = _ring([(0, 0), (20, 0), (20, 10), (0, 10)])
    h1 = _ring([(2, 2), (6, 2), (6, 8), (2, 8)])
    h2 = _ring([(4, 2), (8, 2), (8, 8), (4, 8)])
    rings = (outer, h1, h2)
    nx, ny = 40, 20
    dx = dy = 0.5e-3
    active = np.ones((ny, nx), dtype=bool)
    region = geometry.board_region(rings)
    assert abs(region.area - 164e-6) < 1e-12
    edge = geometry.rings_edge_lengths(rings, nx, ny, dx, dy, active)
    assert abs(edge.sum() - region.boundary.length) < 1e-9
    cover = geometry.rings_coverage(rings, nx, ny, dx, dy)
    ax, ay = geometry.rings_face_apertures(rings, nx, ny, dx, dy, cover=cover)
    ax_ref, ay_ref = _exact_apertures(region, nx, ny, dx, dy)
    max_face_err = float(max(np.max(np.abs(ax - ax_ref)), np.max(np.abs(ay - ay_ref))))
    assert max_face_err < 2e-9, max_face_err

    # A cutout that crosses the original outline and a full-height slot that
    # splits the board must be clipped/intersected as one physical union.
    cut = _ring([(18, 4), (22, 4), (22, 6), (18, 6)])
    cut_region = geometry.board_region((outer, cut))
    cut_edge = geometry.rings_edge_lengths(
        (outer, cut), nx, ny, dx, dy, np.ones((ny, nx), dtype=bool))
    assert abs(cut_region.area - 196e-6) < 1e-12
    assert abs(cut_edge.sum() - cut_region.boundary.length) < 1e-9
    slot = _ring([(9, -1), (11, -1), (11, 11), (9, 11)])
    split_region = geometry.board_region((outer, slot))
    split_edge = geometry.rings_edge_lengths(
        (outer, slot), nx, ny, dx, dy, np.ones((ny, nx), dtype=bool))
    assert split_region.geom_type == 'MultiPolygon' and len(split_region.geoms) == 2
    assert abs(split_region.area - 180e-6) < 1e-12
    assert abs(split_edge.sum() - split_region.boundary.length) < 1e-9
    split_cover = geometry.rings_coverage((outer, slot), nx, ny, dx, dy)
    sax, say = geometry.rings_face_apertures(
        (outer, slot), nx, ny, dx, dy, cover=split_cover)
    sax_ref, say_ref = _exact_apertures(
        split_region, nx, ny, dx, dy, cover=split_cover)
    split_err = float(max(np.max(np.abs(sax - sax_ref)), np.max(np.abs(say - say_ref))))
    assert split_err < 2e-9, split_err
    report('C3.1', overlap_area_mm2=region.area * 1e6,
           overlap_boundary_mm=region.boundary.length * 1e3,
           max_face_err=max_face_err, cut_boundary_mm=cut_region.boundary.length * 1e3,
           split_components=len(split_region.geoms), split_face_err=split_err)


def _face_segment(mesh, fi, fj, axis):
    normal = max(mesh.origin[fi, axis], mesh.origin[fj, axis]) * mesh.pitch[axis]
    tangent = 1 - axis
    lo = mesh.origin[fj, tangent] * mesh.pitch[tangent]
    hi = (mesh.origin[fj, tangent] + mesh.size[fj]) * mesh.pitch[tangent]
    if axis == 0:
        return LineString([(normal, lo), (normal, hi)])
    return LineString([(lo, normal), (hi, normal)])


def test_quadtree_canonical_faces_and_completeness():
    outer = _ring([(0, 0), (20, 0), (20, 10), (0, 10)])
    h1 = _ring([(2, 2), (6, 2), (6, 8), (2, 8)])
    h2 = _ring([(4, 2), (8, 2), (8, 8), (4, 8)])
    b = model.Board(
        width=20e-3, height=10e-3, layers=1, thickness=1.6e-3,
        copper_thickness=[35e-6], outline=outer, mesh_rings=(outer, h1, h2),
        h_top=12.0, h_bottom=10.0, h_side=0.0,
    )
    p = model.Problem(board=b)
    p.add_heater(1, 1.0, rect=(1.0, 1.0, 3.0, 3.0))
    mesh = quadtree.build(p, cell_mm=2.0, max_level=2)
    quadtree.validate_mesh_topology(mesh)
    region = geometry.board_region((outer, h1, h2))
    errs = []
    for k, (fi, fj, axis) in enumerate(mesh.faces):
        seg = _face_segment(mesh, int(fi), int(fj), int(axis))
        exact = seg.intersection(region).length / seg.length
        errs.append(abs(exact - float(mesh.face_aperture[k])))
    max_err = float(max(errs, default=0.0))
    assert max_err < 2e-8, max_err
    assert mesh.omitted_faces is not None and len(mesh.omitted_faces) == 0

    # Removing an open face must be caught by the independent adjacency set.
    broken = copy.copy(mesh)
    broken.faces = mesh.faces[1:]
    broken.face_aperture = mesh.face_aperture[1:]
    try:
        quadtree.validate_mesh_topology(broken)
    except ValueError as exc:
        assert 'completeness' in str(exc).lower(), exc
    else:
        raise AssertionError('missing face was not rejected')

    # A full-height 0.06 mm air slot splits the physical board even though it
    # is far below the 2 mm base pitch.  No face may bridge the two components.
    slot = _ring([(4.97, -1), (5.03, -1), (5.03, 7), (4.97, 7)])
    sb = model.Board(
        width=10e-3, height=6e-3, layers=1, thickness=1.6e-3,
        copper_thickness=[35e-6], outline=_ring([(0, 0), (10, 0), (10, 6), (0, 6)]),
        mesh_rings=(_ring([(0, 0), (10, 0), (10, 6), (0, 6)]), slot),
        h_top=12.0, h_bottom=10.0, h_side=0.0,
    )
    sp = model.Problem(board=sb)
    sp.add_heater(1, 1.0, rect=(1.0, 1.0, 3.0, 3.0))
    split = quadtree.build(sp, cell_mm=2.0, max_level=2)
    quadtree.validate_mesh_topology(split)
    split_region = geometry.board_region(sb.mesh_rings)
    assert split_region.geom_type == 'MultiPolygon' and len(split_region.geoms) == 2
    bridging = 0
    for fi, fj, axis in split.faces:
        xa = (split.origin[fi, 0] + 0.5 * split.size[fi]) * split.pitch[0]
        xb = (split.origin[fj, 0] + 0.5 * split.size[fj]) * split.pitch[0]
        if axis == 0 and (xa < 5e-3 < xb or xb < 5e-3 < xa):
            bridging += 1
    omitted_bridging = 0
    for fi, fj, axis in split.omitted_faces:
        xa = (split.origin[fi, 0] + 0.5 * split.size[fi]) * split.pitch[0]
        xb = (split.origin[fj, 0] + 0.5 * split.size[fj]) * split.pitch[0]
        if axis == 0 and (xa < 5e-3 < xb or xb < 5e-3 < xa):
            omitted_bridging += 1
    assert bridging == 0 and omitted_bridging > 0
    report('C3.2', overlap_faces=len(mesh.faces), overlap_max_err=max_err,
           missing_face_rejected=True, split_omitted=len(split.omitted_faces),
           split_bridging=bridging, split_omitted_bridging=omitted_bridging)


def test_selected_net_power_tiering():
    p = model.Problem.new(10.0, 4.0, 2)
    cfg = dict(
        pixel_mm=0.2, cell_mm=0.2,
        rects=[
            dict(layer=1, x_mm=2.455, y_mm=2.0, w_mm=4.91, h_mm=4.0),
            dict(layer=1, x_mm=7.485, y_mm=2.0, w_mm=5.03, h_mm=4.0),
        ],
    )
    topo = Topology(p, {}, cfg)
    assert topo.conflicts and any(c['unresolved'] for c in topo.conflicts)
    mask, contacts, _ = topo.select([
        dict(name='IN', layer=1, x_mm=1.0, y_mm=2.0, w_mm=0.4, h_mm=0.4),
    ])
    far_tier, _, far_warnings = topo.check_net_conflicts(
        mask, contacts, cfg, action='coupled', current_A=0.0,
        sources=[['Q_FAR', 1, 8.0, 2.0, 1.0, 1.0, 1.0]],
    )
    assert far_tier == 'passive' and far_warnings
    try:
        topo.check_net_conflicts(
            mask, contacts, cfg, action='coupled', current_A=0.0,
            sources=[['Q_NEAR', 1, 2.0, 2.0, 1.0, 1.0, 1.0]],
        )
    except ValueError as exc:
        assert '高功耗' in str(exc), exc
    else:
        raise AssertionError('overlapping 1 W source did not raise the power tier')
    report('C3.3', unrelated_source_tier=far_tier,
           overlapping_source_blocked=True, conflict_count=len(topo.conflicts))


def test_memory_guards_and_peak_rss():
    original = memory.check_desktop_budget
    stages = []

    def reject(stage, required, **kwargs):
        stages.append((stage, float(required)))
        if stage == 'pre_circuit':
            return False, dict(stage=stage)
        return original(stage, required, **kwargs)

    data, _ = verify_electrical.fixture()
    with patch.object(memory, 'check_desktop_budget', side_effect=reject):
        try:
            engine.run(data)
        except ValueError as exc:
            assert '内存预算' in str(exc), exc
        else:
            raise AssertionError('pre_circuit guard was not enforced')
    pre_circuit = [req for stage, req in stages if stage == 'pre_circuit']
    assert pre_circuit and pre_circuit[0] > 0.0

    stages.clear()

    def reject_pack(stage, required, **kwargs):
        stages.append((stage, float(required)))
        if stage == 'pre_result_pack':
            return False, dict(stage=stage)
        return original(stage, required, **kwargs)

    payload = _base_payload(
        width=20.0, height=10.0, cu=[35, 35], cell=1.0,
        run_mode='steady', heat=1.0, cool=1.0, steps=2,
    )
    payload['sources'] = [['Q', 1, 10.0, 5.0, 2.0, 2.0, 1.0]]
    with patch.object(memory, 'check_desktop_budget', side_effect=reject_pack):
        try:
            engine.run(payload)
        except ValueError as exc:
            assert '结果打包' in str(exc), exc
        else:
            raise AssertionError('pre_result_pack guard was not enforced')
    packs = [req for stage, req in stages if stage == 'pre_result_pack']
    assert packs and packs[0] > 0.0

    current = memory.process_rss_bytes()
    scratch = np.empty(2 * 1024 * 1024, dtype=np.uint8)
    scratch[:] = 1
    peak = memory.peak_rss_bytes()
    del scratch
    assert peak is not None and np.isfinite(peak)
    assert peak >= current * 0.98, (peak, current)
    assert peak > 16 * 1024 * 1024
    report('C3.4', pre_circuit_stage=True, pre_result_pack_stage=True,
           peak_rss_MiB=round(peak / 1024 ** 2, 2),
           current_rss_MiB=round(current / 1024 ** 2, 2))


def main():
    test_canonical_union_holes_cutouts_and_split()
    test_quadtree_canonical_faces_and_completeness()
    test_selected_net_power_tiering()
    test_memory_guards_and_peak_rss()
    print('PASS STAGE3_HARDENING')


if __name__ == '__main__':
    main()
