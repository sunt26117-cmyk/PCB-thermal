"""Offline Q3 thermal sensitivity diagnostic. No whole-board certification.

The fixture contains original 25 um raster coverage and a thin rim from the
archived 10 A, 0.25 mm steady field. There are no vias in this window. The
four copper layers are pinned only along their outermost ring of cell centres.
Do not interpret the interior temperatures as a new coupled board solution.
"""
import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from scipy.ndimage import binary_dilation, map_coordinates

import engine
from adaptive import assembly, quadtree, recovery
from adaptive.coupled import CoupledNetwork
from pcbthermal import copper, fvm, geometry
from pcbthermal.raster_topology import RasterTopology
from verify_v24_accuracy import BOARD, SteadyReference, fingerprint, payload, require

FIXTURE = BOARD.with_name('v24-q3.npz')
TRACE_HASH = '3c31f126a17c1a0c0f32c04f3b384707e9a9a82a90696c7255679f7e2dd15b10'
FIELD_HASH = '7ced7a0fecbc8045b7711ccf9898fb4c64d70b4622e10ad183a7299d4af57e80'
X0, Y0 = 40.5, 46.5


def check_source(field_path):
    """Independently re-import the original Gerber and check the archived rim."""
    require(hashlib.sha256(field_path.read_bytes()).hexdigest() == FIELD_HASH, 'Different 10 A reference')
    field = np.load(field_path, allow_pickle=False)
    rim = field[:, 185:211, 161:187].copy()
    rim[:, 4:-4, 4:-4] = 0.
    p, _ = engine.board(payload('full', 'fine', 150.))
    for v in p.vias:
        r = 500*v.diameter
        require(abs(1000*v.x-X0-3) > 3+r or abs(1000*v.y-Y0-3) > 3+r, 'Unexpected via in Q3 window')
    src = copper.CopperSource.of(p)
    masks = np.stack([src.raster(k)[::-1][1860:2100, 1620:1860][::-1] for k in range(4)])
    require(fingerprint(masks, rim) == TRACE_HASH, 'Q3 fixture does not match original inputs')


def problem():
    with np.load(FIXTURE, allow_pickle=False) as data:
        masks, rim = data['masks'], data['trace']
    require(fingerprint(masks, rim) == TRACE_HASH, 'Q3 inputs changed')
    d = payload('full', 'fine', 150.)
    name, layer, x, y, w, h, power = next(row for row in d['sources'] if row[0] == 'Q3')
    p, _ = engine.board(dict(d, files=[], electrical={}, width=6., height=6., side=0.))
    p.zones.clear()
    p.imported = copper.imported_from_rasters(masks, .025)
    p.add_heater(layer, power, rect=(x-X0-w/2, y-Y0-h/2, x-X0+w/2, y-Y0+h/2), name=name)
    return p, rim


def run_grid(p, rim, step, tree=False, *, source_edge_detail=False,
             transfer=None, raster_topology=None):
    start = perf_counter()
    if tree:
        mesh = quadtree.build(p, 8*step, 3, 2, allow_coarse_raster=True, raster_topology=raster_topology,
                              source_edge_detail=source_edge_detail)
        net = CoupledNetwork(p, mesh, False, (240, 240))
        i, j, _ = mesh.faces.T
        require(not mesh.residual_multi_island and np.all((mesh.size[i] <= 2*mesh.size[j])
                & (mesh.size[j] <= 2*mesh.size[i])),
                'Invalid local refinement')
        x, y = mesh.centers.T*1000
        edge = np.unique(net.links.sides[:, 0])
    else:
        n = round(6/step)
        net = fvm.Network(p, n, n)
        row, col = np.indices((n, n)).reshape(2, -1)
        x, y = (col+.5)*step, (row+.5)*step
        edge = np.flatnonzero((col == 0) | (row == 0) | (col == n-1) | (row == n-1))
    power_error = float(abs(net.Q.sum()-1.))
    require(power_error <= 1.e-12, 'Lost source power')
    rise = np.zeros_like(net.C).reshape(len(net.C), -1)
    pins = np.zeros_like(rise, dtype=bool)
    pins[:4, edge] = True
    load = net.Q.ravel()
    if transfer is None:
        for layer in range(4):
            rise[layer, edge] = map_coordinates(rim[layer], [y[edge]*4+.5, x[edge]*4+.5], order=1)
    else:
        # A parent-board transfer provides native-cell temperatures and
        # projected Joule heat. Do not interpolate the legacy 0.25 mm trace.
        rise[:4, edge], joule = transfer(mesh if tree else None, edge)
        load = load + joule.ravel()
    require(rise[pins].min() > 0., 'Invalid boundary interpolation')
    u = rise.ravel()
    free = np.flatnonzero(~pins.ravel())
    matrix = net.K.tocsr()[free][:, free].tocsr()
    rhs = (load-net.K @ u)[free]
    if len(free) >= 100000:
        ref = SteadyReference({})
        def solve(load):
            scale = np.linalg.norm(load)
            if scale == 0:
                return np.zeros_like(load)
            return scale*ref.solve(matrix, load[:, None]/scale, np.zeros((len(free), 1)))[:, 0]
    else:
        solve = fvm.lu_factor(matrix).solve
    u[free] = solve(rhs)
    # Recompute the nonorthogonal flux from the current state including the
    # prescribed ring. Only free nodes may receive a temperature correction.
    for it in range(101):
        defect = rhs - matrix @ u[free]
        if tree:
            defect -= net.divergence(net.correction_flux(u))[free]
        residual = float(np.max(abs(defect)))
        if residual < 1e-11:
            break
        require(it < (100 if tree else 3), 'Local solve did not converge')
        u[free] += (.8 if tree else 1.)*solve(defect)
    if tree:
        values = recovery.resample(mesh, rise[:4], (240, 240))
    else:
        values = rise[:4].reshape(4, n, n)
    # The 12 x 12 comparison cells span 0.5 mm. Retain native peaks as well.
    factor = values.shape[-1]//12
    cells = values.reshape(4, 12, factor, 12, factor).mean(axis=(2, 4))
    result = dict(base_mm=step, rows=int(net.C.size), capacity_J_K=float(net.C.sum()),
                  peak_C=float(values.max()+25), target_C=float(cells[0, 7, 8]+25),
                  residual_W=residual, source_error_W=power_error, corrections=it, seconds=perf_counter()-start)
    if transfer is not None:
        # Net export into the cut is the reaction at the imposed temperature
        # DOFs, including deposition and deferred flux on those DOFs.
        reaction = load - net.K @ u
        if tree:
            reaction -= net.divergence(net.correction_flux(u))
        export = float(reaction[pins.ravel()].sum())
        ambient = float(net.g_amb.ravel() @ u)
        balance = abs(float(load.sum()) - ambient - export)
        require(balance <= 1.e-8, 'Window energy imbalance')
        result.update(rim_export_W=export, ambient_W=ambient, balance_W=balance,
                      load_W=float(load.sum()), joule_W=float(joule.sum()))
    if tree:
        result.update(leaves=len(mesh.size), hanging_faces=len(net.hanging),
                      min_mm=float(mesh.pitch.min()*mesh.size.min()*1000),
                      contact_stripes=sum(len(entry[1]) for entry in net.links.raster_contacts))
        if source_edge_detail:
            result.update(detail=mesh.source_edge_detail,
                          mesh_signature=fingerprint(mesh.origin, mesh.size, mesh.faces),
                          channel_signature=fingerprint(net.links.foil_copper, net.links.copper_width))
    return result, cells, values


def check_rectangles():
    """A 30 by 20 um pad straddles a 1 mm grid line between sample centres."""
    poly = np.array([[.99, .49], [1.02, .49], [1.02, .51], [.99, .51]])*.001
    mesh = SimpleNamespace(origin=np.array([[0, 0], [1, 0]]), pitch=np.full(2, .001),
                           size=np.ones(2), cover=None)
    for points in (poly, poly[::-1], np.roll(poly, 1, axis=0)):
        heat = SimpleNamespace(polygon=points, layer=0, average_power=lambda: 3.)
        out = assembly._sources(SimpleNamespace(heaters=[heat]), mesh, (1, 2))
        weights = geometry.part_weights(points, None, 2, 1, .001, .001)
        np.testing.assert_allclose(weights, [[.0002, .0004]], rtol=1e-12, atol=0.)
        np.testing.assert_allclose(out, [[1., 2.]], rtol=1e-12, atol=0.)
    require(not geometry.axis_aligned_rectangle(poly[:3]), 'Triangle treated as rectangle')
    require(not geometry.axis_aligned_rectangle(poly[[0, 2, 1, 3]]), 'Self-crossing pad')


def pixel_metrics(field, reference, origin=(X0, Y0)):
    delta = field-reference
    k, j, i = np.unravel_index(abs(delta).argmax(), delta.shape)
    at = dict(layer=int(k)+1, x_mm=float(origin[0]+.025*(i+.5)), y_mm=float(origin[1]+.025*(j+.5)))
    return dict(pixel_max_K=float(abs(delta[k, j, i])), pixel_worst_at=at,
                pixel_p95_K=float(np.percentile(abs(delta), 95)),
                max_250um_K=float(abs(delta.reshape(4, 24, 10, 24, 10).mean((2, 4))).max()))


def edge_trial(p, rim):
    """Additional Q3-only trial. Include boundaries aligned with the 100 um lattice."""
    original = RasterTopology.refinement_targets

    def edge_targets(rt, *args, **kwargs):
        target = original(rt, *args, **kwargs)
        require(target.shape == (60, 60) and rt.foil.shape == (4, 240, 240), 'Q3 lattice changed')
        edge = np.zeros(rt.foil.shape[1:], bool)
        dx = np.any(rt.foil[:, :, 1:] != rt.foil[:, :, :-1], axis=0)
        dy = np.any(rt.foil[:, 1:] != rt.foil[:, :-1], axis=0)
        edge[:, 1:] |= dx
        edge[:, :-1] |= dx
        edge[1:] |= dy
        edge[:-1] |= dy
        halo = binary_dilation(edge, np.ones((3, 3), bool), iterations=2)
        target[halo.reshape(60, 4, 60, 4).any((1, 3))] = 2
        return target

    with patch.object(RasterTopology, 'refinement_targets', edge_targets):
        return run_grid(p, rim, .1, True)


def study():
    check_rectangles()
    p, rim = problem()
    ref, cells, values = run_grid(p, rim, .025)
    rows = {'uniform_025um': ref}
    for name, step in [('uniform_500um', .5), ('uniform_250um', .25), ('uniform_125um', .125),
                       ('uniform_100um', .1), ('uniform_050um', .05), ('previous', .1),
                       ('adaptive', .1), ('edge_trial', .1), ('detail_grid', .1), ('detail', .1)]:
        if name == 'previous':
            # Isolate the face law. The exact same tree and heat load remain.
            with patch('adaptive.interfaces._raster_contacts', return_value=()):
                row, grid, field = run_grid(p, rim, step, True)
        elif name == 'edge_trial':
            row, grid, field = edge_trial(p, rim)
            edge_field = field
        elif name == 'detail_grid':
            with patch('adaptive.interfaces._gray_corners', return_value=()):
                row, grid, field = run_grid(p, rim, step, True, source_edge_detail=True)
        elif name == 'detail':
            row, grid, field = run_grid(p, rim, step, True, source_edge_detail=True)
        else:
            row, grid, field = run_grid(p, rim, step, name == 'adaptive')
        delta = abs(grid-cells)
        row.update(target_delta_K=float(delta[0, 7, 8]), full_max_K=float(delta.max()),
                   core_max_K=float(delta[:, 2:-2, 2:-2].max()), p95_K=float(np.percentile(delta, 95)),
                   native_peak_delta_K=abs(row['peak_C']-ref['peak_C']),
                   capacity_relative=abs(row['capacity_J_K']/ref['capacity_J_K']-1))
        if field.shape == values.shape:
            row.update(pixel_metrics(field, values))
        require(row['capacity_relative'] < 1e-10, 'Capacity mismatch')
        rows[name] = row
    old, new = rows['previous'], rows['adaptive']
    require(old['rows'] == new['rows'] and old['hanging_faces'] == new['hanging_faces']
            and new['contact_stripes'] > 0, 'Invalid comparison mesh')
    require(new['full_max_K'] < min(1., old['full_max_K']) and new['native_peak_delta_K'] < 1.
            and new['pixel_max_K'] < old['pixel_max_K'], 'Q3 contact regression')

    plain, detail = rows['detail_grid'], rows['detail']
    require(plain['mesh_signature'] == detail['mesh_signature']
            and plain['channel_signature'] == detail['channel_signature'],
            'Corner contact changed copper channels or mesh')
    require(detail['detail']['corner_pixels'] > 0 and detail['detail']['isolated_cells'] == 1
            and detail['pixel_max_K'] < min(1., plain['pixel_max_K'])
            and detail['max_250um_K'] < 1., 'Q3 native detail regression')

    # Hold the boundary and both grids fixed. Changing coverage to 0/255
    # changes capacity too, so keep this separate from the conservation test.
    with np.load(FIXTURE, allow_pickle=False) as data:
        masks = (data['masks'] >= 128).astype(np.uint8)*255
    p.imported = copper.imported_from_rasters(masks, .025)
    binary_ref, _, binary_values = run_grid(p, rim, .025)
    binary_tree, _, binary_field = edge_trial(p, rim)
    require(binary_tree['rows'] == rows['edge_trial']['rows'], 'Binary tree changed size')
    require(abs(binary_tree['capacity_J_K']/binary_ref['capacity_J_K']-1) < 1e-10, 'Binary capacity')
    binary = dict(uniform=binary_ref, edge_trial=binary_tree,
                  uniform_vs_original=pixel_metrics(binary_values, values),
                  edge_vs_original_edge=pixel_metrics(binary_field, edge_field),
                  edge_vs_binary_uniform=pixel_metrics(binary_field, binary_values))
    return dict(formal_pass=False, status='diagnostic_only', bounds_mm=[X0, Y0, X0+6, Y0+6],
                comparison_mm=.5, core_margin_mm=1., target_mm=[44.75, 50.25],
                cases=rows, binary_control=binary)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--report', type=Path)
    parser.add_argument('--check-source', type=Path, help='Original fine_v2.npy from the 10 A diagnostic')
    args = parser.parse_args()
    if args.check_source:
        check_source(args.check_source)
    report = study()
    text = json.dumps(report, indent=2, allow_nan=False)
    print(text)
    if args.report:
        with args.report.open('x', encoding='utf-8') as stream:
            stream.write(text+'\n')
