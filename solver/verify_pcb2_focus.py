"""Private PCB2 audit. Keep reports with worst-point coordinates and temperatures private.

Run with --board BOARD.zip [--compare BASE.json BALANCED.json] [--report REPORT.json].
Use --compare-protection BASE.json PROTECTED.json for high-loss refinement.
This rebuilds both cold meshes independently. There is no thermal solve.
Comparison requires the two measured verify_pcb2_large reports and their
.fields.npz companions, in baseline then modified order.
"""
import argparse
from dataclasses import replace
from hashlib import sha256
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from scipy.ndimage import distance_transform_edt
import shapely

from adaptive import load_focus
from benchmark_bldc_pulse import mesh_fingerprint
from electrical.coupling import probe_solver
from electrical.dc import Circuit
from pcbthermal.geometry import board_region
from pcbthermal.viawell import rim_sampling
from stage_archive import fingerprint
from verify_pcb2_large import LARGE_ROWS, check_backend, conditions, payload, require


def _owner(mesh):
    result = np.full(mesh.shape, -1, np.int32)
    for side in np.unique(mesh.size):
        ids = np.flatnonzero(mesh.size == side)
        x, y = mesh.origin[ids].T // side
        h, w = np.array(mesh.shape)//side
        block = result[:h*side, :w*side].reshape(h, side, w, side)
        block[y, :, x, :] = ids[:, None, None]
    require(np.count_nonzero(result >= 0) == np.sum(mesh.size**2), 'Overlapping or truncated leaves')
    return result


def check_high_loss_cover(mesh, high):
    """Audit actual leaf sizes in every touched cell and its eight neighbours."""
    rt, unit = mesh.raster_topology, int(mesh.base_size)
    pitch = mesh.pitch*unit*1000.
    require(np.all(pitch >= rt.pitch) and abs(rt.y_origin) < 1.e-9
            and not any(n % unit for n in mesh.shape), 'Expected a registered PCB2 base lattice')
    ny, nx = (n//unit for n in mesh.shape)
    y, x = np.nonzero(high)
    marked = np.zeros((ny, nx), bool)
    # A pixel smaller than a base cell can cross at most one line per axis.
    # Include both corners, excluding edge-only contact with a neighbour.
    for i in (np.floor(x*rt.pitch/pitch[0]+1.e-9), np.ceil((x+1)*rt.pitch/pitch[0]-1.e-9)-1):
        for j in (np.floor(y*rt.pitch/pitch[1]+1.e-9), np.ceil((y+1)*rt.pitch/pitch[1]-1.e-9)-1):
            marked[j.astype(int), i.astype(int)] = True
    padded = np.pad(marked, 1)
    halo = np.logical_or.reduce([padded[j:j+ny, i:i+nx] for i in range(3) for j in range(3)])
    owner = _owner(mesh)
    coarse = (owner >= 0) & (mesh.size[owner] > unit)
    require(not coarse.reshape(ny, unit, nx, unit).any(axis=(1, 3))[halo].any(),
            'Coarse leaves overlap the high-loss mask or its halo')
    return dict(power_pixels=len(x), base_cells=int(marked.sum()), protected_cells=int(halo.sum()))


def _pairs(faces, ids, n):
    a, b, axis = faces.T
    i, j = ids[a], ids[b]
    return 2*(np.minimum(i, j)*n + np.maximum(i, j)) + axis


def geometry(old, net, audit):
    """Reconstruct coverage and compare the contracted four-neighbour face graph."""
    new = net.mesh
    n = len(new.size)
    require(new.shape == old.shape and np.array_equal(new.pitch, old.pitch), 'XY lattice changed')
    a, b = _owner(old), _owner(new)
    parent = b[old.origin[:, 1], old.origin[:, 0]].astype(np.int64)
    require(np.array_equal(a < 0, b < 0) and (parent >= 0).all()
            and np.array_equal(parent[a[a >= 0]], b[b >= 0]), 'Changed board coverage or split leaf')
    count = np.bincount(parent, minlength=n)
    merged = count == 4
    require(np.all(merged | (count == 1)) and merged.any() and
            np.all(old.size[merged[parent]] == old.base_size) and
            np.all(new.size[merged] == 2*old.base_size), 'Expected complete base siblings')
    np.testing.assert_allclose(np.bincount(parent, old.area), new.area, rtol=1.e-12, atol=0)
    for field in ('cover', 'edge_length'):
        np.testing.assert_array_equal(getattr(old, field), getattr(new, field)[parent])
    ids = np.arange(n, dtype=np.int64)
    np.testing.assert_array_equal(np.sort(_pairs(old.omitted_faces, parent, n)),
                                  np.sort(_pairs(new.omitted_faces, ids, n)))
    i, j, _ = new.faces.T
    require(np.all((new.size[i] >= new.size[j]) & (new.size[i] <= 2*new.size[j])),
            'Unbalanced or reversed face')
    source = _pairs(old.faces, parent, n)
    target = _pairs(new.faces, ids, n)
    i, j, _ = old.faces.T
    outer = parent[i] != parent[j]
    np.testing.assert_array_equal(np.unique(source[outer]), np.sort(target))
    for mesh, keys in ((old, source), (new, target)):
        cut = mesh.face_aperture != 1.
        order = np.argsort(keys[cut])
        current = (keys[cut][order], mesh.face_aperture[cut][order])
        if mesh is old:
            original = current
        else:
            for x, y in zip(original, current):
                np.testing.assert_array_equal(x, y)
    # Only incident faces can change. Reintegrate the original half-faces
    # and compare every layer against the production thermal assembly.
    src = outer & (merged[parent[i]] | merged[parent[j]])
    dst = merged[new.faces[:, :2]].any(axis=1)
    require((old.face_aperture[src] == 1).all(), 'Merged across a cut face')
    keys, inverse = np.unique(source[src], return_inverse=True)
    np.testing.assert_array_equal(keys, np.sort(target[dst]))
    widths = old.raster_topology.face_crossing_widths(replace(old, faces=old.faces[src]))
    expected = np.array([np.bincount(inverse, layer) for layer in widths])
    error = np.max(abs(expected-net.links.copper_width[:, dst][:, np.argsort(target[dst])]), axis=1)
    require((error < 1.e-14).all(), 'Copper crossing width changed')
    audit.update(changed_area_pct=float(100*new.area[merged].sum()/new.area.sum()),
                 merged_groups=int(merged.sum()), max_width_error_m=error.tolist(),
                 cut_cells=int(((new.cover != 1.) | (new.edge_length != 0.)).sum()),
                 omitted_faces=len(new.omitted_faces), partial_faces=int((new.face_aperture != 1.).sum()))
    return parent, merged


def protected(args, net, merged, audit):
    """Independently check complete physical extents and actual projection support."""
    rt, _, problem, fine, circuit, contacts, hot, _, power, data, _ = args
    mesh = net.mesh
    require(rt is circuit.topology.raster_topology is mesh.raster_topology, 'Raster mismatch')
    lo = mesh.origin[merged]*mesh.pitch*1000.
    hi = lo + mesh.size[merged, None]*mesh.pitch*1000.
    shape = board_region(problem.board.rings())
    require(shapely.contains_properly(shape, shapely.box(*((lo-2*fine)*.001).T,
                                                         *((hi+2*fine)*.001).T)).all(), 'Board wall')
    def disk(center, radius):
        require((np.linalg.norm(np.clip(center, lo, hi)-center, axis=1) > radius).all(), 'Disk overlap')

    def box(low, high, pad):
        require(((lo > high+pad) | (hi < low-pad)).any(axis=1).all(), 'Footprint overlap')

    for point in np.asarray(hot)*1000.:
        disk(point, 4*fine)
    reach = max(2*fine, rt.pitch*rim_sampling(rt.pitch*.001)[1])
    for v in problem.vias:
        disk(np.array([v.x, v.y])*1000., v.diameter*500.+reach)
    for low, high in contacts:
        box(low*1000., high*1000., 4*fine)
    for port in data['electrical']['ports']:
        center = np.array([port['x_mm'], port['y_mm']])
        half = .5*np.array([port['w_mm'], port['h_mm']])
        box(center-half, center+half, 0.)
    for _, _, x, y, w, h in data['probes']:
        box(np.array([x-w/2, y-h/2]), np.array([x+w/2, y+h/2]), 2*fine)
    # Independent box-to-box clearance in the same square metric as the
    # thermal source guard. Retain only aggregated distances in reports.
    centers = mesh.centers*1000.
    half = mesh.size[:, None]*mesh.pitch*500.
    clearance = np.full(len(merged), np.inf)
    peak = max(power/(w*h) for _, _, _, _, w, h, power in data['sources'])
    for _, _, x, y, w, h, watts in data['sources']:
        weight = np.sqrt(watts/(w*h)/peak) if peak > 0 else 0.
        gap = np.maximum(0., (abs(centers-[x, y])-half-[w/2, h/2]).max(axis=1))
        require((gap[merged] > max(w, h, (4+4*weight)*fine)).all(), 'Heater halo overlap')
        np.minimum(clearance, gap, out=clearance)
    audit['minimum_merged_source_gap_mm'] = float(clearance[merged].min())

    unsafe = (rt.cut_pixels | rt.unresolved_mask).any(0)
    high = np.zeros_like(unsafe)
    for member, density in power:
        plane = np.zeros(member.mask.shape)
        plane[member.mask] = density[member.pixel_node]
        total = plane.sum(0)
        high |= total >= np.percentile(total[total > 0], 90)
    if data['electrical']['adaptive_mesh'].get('protect_high_loss'):
        audit['high_loss_cover'] = check_high_loss_cover(mesh, high)
    for seeds, radius in ((circuit.mask.any(0), 2*fine), (high, 8*fine)):
        unsafe |= distance_transform_edt(~seeds) <= radius/rt.pitch + np.sqrt(2.)
    # Include both halo pixels and any blocked edge with just one end in the halo.
    for (x, y), (u, v) in zip(np.floor(lo/rt.pitch+1.e-10).astype(int)-2,
                              np.ceil(hi/rt.pitch-1.e-10).astype(int)+2):
        raw = rt.raw[:, y:v, x:u]
        labels = rt.labels[:, y:v, x:u]
        require(not (unsafe[y:v, x:u].any() or rt.blocked_x[:, y:v, x-1:u].any()
                     or rt.blocked_y[:, y-1:v, x:u].any()), 'Protected raster overlap')
        require((raw == raw[:, :1, :1]).all() and (labels == labels[:, :1, :1]).all()
                and (((raw == 0) & (labels == 0)) | ((raw == 255) & (labels > 0))).all(),
                'Mixed copper, gray coverage or multiple islands')
    require(not circuit.mapping.getnnz(axis=1).reshape(-1, len(merged))[:, merged].any()
            and not net.Q[:, merged].any(), 'Merged a powered leaf')
    for (ids, _, _), *_ in net.links.via_records.values():
        require(not merged[ids].any(), 'Merged a via connection')
    require(len(net.links.via_records) == len(problem.vias), 'Missing via footprint')
    audit.update(via_records=len(net.links.via_records), capacity_J_K=float(net.C.sum()),
                 protected_merges=0, residual_islands=mesh.residual_multi_island)
    return clearance


def preflight(data, *, include_clearance=False):
    """Read-only capture of the two meshes in one production mesh build."""
    snapshot, audit = {}, {}
    plan, merge, mapping = load_focus.plan, load_focus.merge_balanced, Circuit.map_to_heat

    def requested(*args, **kwargs):
        snapshot['args'] = args
        return plan(*args, **kwargs)

    def grouped(mesh, *args):
        snapshot['original'] = mesh
        return merge(mesh, *args)

    def mapped(circuit, net):
        mapping(circuit, net)
        require('original' in snapshot and hasattr(net, 'mesh'), 'Balanced mesh unavailable')
        old = snapshot['original']
        parent, merged = geometry(old, net, audit)
        snapshot['clearance'] = protected(snapshot['args'], net, merged, audit)
        snapshot['parent'] = parent
        layers = len(net.C)
        base = SimpleNamespace(mesh=old, ny=net.ny, nx=net.nx,
                               C=SimpleNamespace(shape=(layers, len(old.size))))
        audit['meshes'] = [dict(topology_sha256=mesh_fingerprint(view), leaves=len(view.mesh.size),
                                faces=len(view.mesh.faces), nodes=layers*len(view.mesh.size))
                           for view in (base, net)]

    with (patch.object(load_focus, 'plan', requested), patch.object(load_focus, 'merge_balanced', grouped),
          patch.object(Circuit, 'map_to_heat', mapped)):
        probe = probe_solver(data)
    require(probe['load_focus']['active'] and probe['mesh'] == 'quadtree', 'Unexpected mesh fallback')
    audit.update(load_focus=probe['load_focus'], nnz=probe['nnz'], cold_loss_W=probe['cold_loss_W'])
    if data['electrical']['adaptive_mesh'].get('protect_high_loss'):
        loss = audit['protect_high_loss'] = probe.get('protect_high_loss') or {}
        require(loss.get('active') is True and loss['power_pixels'] == probe['load_focus']['power_pixels']
                and all(loss[k] == v for k, v in audit['high_loss_cover'].items()),
                loss.get('reason') or 'Missing or inconsistent high-loss protection')
    if include_clearance:
        return audit, snapshot['parent'], snapshot['clearance']
    return audit, snapshot['parent']


def _delta(a, b):
    require(a.shape == b.shape and a.size, 'Missing or mismatched field')
    diff = abs(np.subtract(a, b, dtype=np.float64))
    require(np.isfinite(diff).all(), 'Non-finite field')
    return dict(max_K=float(diff.max()), p95_K=float(np.percentile(diff, 95)),
                hotspot_K=abs(float(a.max())-float(b.max())))


def _position_groups(full, focused, parent, clearance=None):
    """Count XY sites once across all thermal layers, before any display averaging."""
    merged = np.bincount(parent) == 4
    changed = merged[parent]
    ids = np.flatnonzero(changed)
    children = ids[np.argsort(parent[ids])].reshape(-1, 4)
    # All four children of a contracted group are full squares of equal
    # volume within a layer. Their mean separates representation error
    # from the difference at the common parent scale.
    values = full[:, children]
    diff = abs(full-focused[:, parent])
    layer, leaf = np.unravel_index(diff.argmax(), diff.shape)
    result = dict(merged_max_K=float(diff[:, changed].max()),
                  unmerged_max_K=float(diff[:, ~changed].max()),
                  parent_mean_max_K=float(abs(values.mean(axis=2)-focused[:, merged]).max()),
                  original_span_max_K=float(np.ptp(values, axis=2).max()),
                  worst_layer=int(layer+1), worst_merged=bool(changed[leaf]), above=[])
    if clearance is not None:
        result['worst_source_gap_mm'] = float(clearance[parent[leaf]])
    for tol in (.1, .2, .5, 1., 2.):
        over = diff > tol
        xy = over.any(axis=0)
        groups = np.unique(parent[xy & changed])
        count = dict(threshold_K=tol, thermal_rows=int(over.sum()), xy_leaves=int(xy.sum()),
                     merged_xy_leaves=int((xy & changed).sum()), merged_groups=len(groups))
        if clearance is not None and len(groups):
            count['merged_source_gap_mm'] = [float(clearance[groups].min()), float(clearance[groups].max())]
        result['above'].append(count)
    return result


def _fields(path, report, mesh, expected):
    layout = report['field_layouts'][0]
    shape = tuple(layout['layout'][k] for k in ('moments', 'cases', 'layers', 'ny', 'nx'))
    require(shape[0] == len(layout['times_s']) > 1 and shape[1:3] == (1, 4)
            and layout['times_s'][0] is None and report['metrics']['sample_s'] == expected['heat_s']
            and report['metrics']['thermal_mesh'] == 'quadtree',
            'Invalid pulse or display time')
    companion = path.with_suffix('.fields.npz')
    require(report['field_data']['file'] == companion.name
            and report['field_data']['sha256'] == fingerprint(companion), 'Companion field mismatch')
    with np.load(companion, allow_pickle=False) as archive:
        values = {key: archive[key+'_0'] for key in ('powered', 'display', 'accepted', 'time', 'probes')}
    steps = values['accepted']
    require(values['powered'].shape == (mesh['nodes'],) and values['powered'].dtype == np.float64
            and values['display'].shape == shape
            and values['display'].dtype == layout['layout']['dtype']
            and steps.ndim == 2 and steps.shape[1] == 4 and len(steps) and np.isfinite(steps).all(),
            'Field dimensions or time steps do not match')
    values['powered'] = values['powered'].reshape(-1, mesh['leaves'])
    return values


def compare(paths, checksum, expected, audit, parent, *, clearance=None):
    """Expand the focused field onto the unmodified leaves, never by ordinal position."""
    reports, fields = [], []
    for index, (path, mesh) in enumerate(zip(paths, audit['meshes'], strict=True)):
        report = json.loads(path.read_bytes())
        require(report['status'] == 'measured' and report['large'] and report['metrics']['resolved']
                and report['board_sha256'] == checksum, 'Wrong board or invalid measurement')
        require(len(report['meshes']) == len(report['runs']) == len(report['field_layouts']) == 1,
                'Expected one mesh pass per report')
        trials = report['runs'][0]['trials']
        require(report['route'] in ('serial', 'multicore', 'fast')
                and not check_backend(report['route'], 'pulse', trials), 'Unverified CPU execution')
        mode = report['refinement']['load_focus']
        if expected['mesh_request'].get('protect_high_loss'):
            require(report['refinement'].get('protect_high_loss') == audit['protect_high_loss'],
                    'Different or missing high-loss protection')
        require(mode['active'] is bool(index) and (not index or mode['method'] == 'balanced_siblings'),
                'Expected baseline then active balanced mesh')
        request = report['conditions']['mesh_request'].copy()
        require(request.pop('balanced_focus', False) is bool(index)
                and dict(report['conditions'], mesh_request=request) == expected,
                'Physical conditions, timing or mesh options differ')
        measured = report['meshes'][0]
        require(mesh['nodes'] >= LARGE_ROWS and measured['solver'] == 'cg'
                and measured['extra_level'] == 2 and all(measured[k] == v for k, v in mesh.items()),
                'Mesh fingerprint or layout differs from preflight')
        values = _fields(path, report, mesh, expected)
        fields.append(values)
        reports.append(report)
    a, b = reports
    require(a['route'] == b['route'] and a.get('history_requested', False) == b.get('history_requested', False)
            and a['field_layouts'] == b['field_layouts'], 'Different CPU policies or display layouts')
    x, y = fields
    full, expanded = x['powered'], y['powered'][:, parent]
    metrics = ('peak_C', 'board_peak_C', 'max_drop_mV', 'copper_W', 'projected_W',
               'kcl_error_A', 'power_error_W', 'balance_W')
    result = dict(route=a['route'], powered_all=_delta(full, expanded),
                  powered_copper=_delta(full[:4], expanded[:4]),
                  position_groups=_position_groups(full, y['powered'], parent, clearance),
                  display=_delta(x['display'], y['display']), pulse=_delta(x['display'][1:], y['display'][1:]),
                  wall_s=[r['wall_s'] for r in reports], accepted_steps=[len(z['accepted']) for z in fields],
                  same_accepted_steps=np.array_equal(x['accepted'], y['accepted']),
                  absolute_delta={k: abs(a['metrics'][k]-b['metrics'][k]) for k in metrics},
                  exceeded=[r['metrics']['exceeded'] for r in reports],
                  first_exceeded=[r['metrics']['first_exceeded'] for r in reports])
    if np.array_equal(x['time'], y['time']):
        result['probes'] = _delta(x['probes'], y['probes'])
    return result


def _protection_mesh(data, enabled):
    """Retain leaf geometry, not the full first solve context, across two probes."""
    from adaptive.quadtree import validate_mesh_topology

    captured = {}
    targets, mapping = load_focus.high_loss_targets, Circuit.map_to_heat

    def observe(rt, board, shape, power, status):
        mask = targets(rt, board, shape, power, status)
        high = np.zeros((rt.ny, rt.nx), bool)
        for member, density in power:
            planes = np.zeros(member.mask.shape)
            planes[member.mask] = density[member.pixel_node]
            total = planes.sum(axis=0)
            high |= total >= np.percentile(total[total > 0], 90)
        captured['high'] = high
        return mask

    def mapped(circuit, net):
        mapping(circuit, net)
        require(hasattr(net, 'mesh') and 'mesh' not in captured, 'Expected one production mesh')
        mesh = net.mesh
        require(mesh.raster_topology is circuit.topology.raster_topology
                and mesh.residual_multi_island == 0, 'Raster mismatch or residual island')
        if enabled:
            captured['cover'] = check_high_loss_cover(mesh, captured.pop('high'))
        captured['mesh'] = replace(mesh, raster_topology=None)
        captured['identity'] = dict(leaves=len(mesh.size), faces=len(mesh.faces), nodes=net.K.shape[0],
                                    nnz=net.K.nnz, topology_sha256=mesh_fingerprint(net),
                                    extra_level=mesh.extra_level)
        captured['layout'] = (len(net.C), net.ny, net.nx)

    with patch.object(load_focus, 'high_loss_targets', observe), patch.object(Circuit, 'map_to_heat', mapped):
        probe = probe_solver(data)
    require(probe['mesh'] == 'quadtree' and not (probe.get('load_focus') or {}).get('active')
            and probe['nnz'] == captured['identity']['nnz'], 'Unexpected cold mesh, load focus or operator')
    loss = probe.get('protect_high_loss') or {}
    require(loss.get('active', False) is enabled, 'Unexpected high-loss protection state')
    if enabled:
        require(loss['quantile'] == .9 and loss['halo'] == 1 and loss['networks'] == 1
                and all(loss[k] == v for k, v in captured['cover'].items()), 'Protection mismatch')
    mesh = captured['mesh']
    validate_mesh_topology(mesh)
    i, j = mesh.faces[:, :2].T
    captured.update(protection=loss, cold_loss_W=probe['cold_loss_W'],
                    max_face_ratio=float((mesh.size[i]/mesh.size[j]).max()))
    return captured


def _refinement_map(base, fine):
    """Require identical support and conserve the actual cut-cell area of every old leaf."""
    require(base.shape == fine.shape and base.base_size == fine.base_size
            and np.array_equal(base.pitch, fine.pitch), 'Different base or native XY lattice')
    a, b = _owner(base), _owner(fine)
    parent = a[fine.origin[:, 1], fine.origin[:, 0]]
    inside = b >= 0
    require((parent >= 0).all() and np.array_equal(a >= 0, inside)
            and np.array_equal(a[inside], parent[b[inside]]), 'Different support or non-nested leaves')
    count = np.bincount(parent, minlength=len(base.size))
    changed = count > 1
    areas = np.bincount(parent, fine.area, minlength=len(base.size))
    require(changed.any() and (count > 0).all() and np.all(fine.size[changed[parent]] >= fine.base_size)
            and np.allclose(areas, base.area, rtol=1.e-12, atol=0), 'Not a conservative base refinement')
    return parent, dict(split_parents=int(changed.sum()), children=int(count[changed].sum()),
                        changed_area_pct=float(100*base.area[changed].sum()/base.area.sum()),
                        max_parent_area_error_mm2=float(1.e6*np.max(abs(areas-base.area))))


def _protected_delta(base, fine, parent, x, y, ambient):
    """Prolong the baseline piecewise-constant state to the protected leaves."""
    expanded = x[:, parent]
    diff = abs(y-expanded)
    layer, child = np.unravel_index(diff.argmax(), diff.shape)
    split = fine.size != base.size[parent]
    common = np.array([np.bincount(parent, plane*fine.area)/base.area for plane in y])
    result = _delta(expanded, y)
    result.update(peak_C=[float(ambient+field.max()) for field in (x, y)],
                  thermal_rows=int(y.size), split_max_K=float(diff[:, split].max()),
                  unchanged_max_K=float(diff[:, ~split].max(initial=0.)),
                  area_mean_on_base=_delta(x, common),
                  worst_layer=int(layer+1), worst_xy_mm=(fine.centers[child]*1000.).tolist(),
                  worst_split=bool(split[child]), worst_signed_K=float(y[layer, child]-expanded[layer, child]),
                  per_layer=[_delta(a, b) for a, b in zip(expanded, y, strict=True)])
    return result


def _protection_fields(path, report, expected, capture):
    mesh = capture['identity']
    layers, ny, nx = capture['layout']
    measured = report['meshes'][0]
    require(mesh['nodes'] == layers*mesh['leaves'] >= LARGE_ROWS and measured['solver'] == 'cg'
            and measured['copper_scale'] is False and all(measured[k] == v for k, v in mesh.items())
            and report['runs'][0]['thermal_nodes'] == mesh['nodes'],
            'Measured topology fingerprint, operator or layer layout differs from the production probe')
    require((report['refinement'].get('protect_high_loss') or {}) == capture['protection'],
            'High-loss protection differs from the production probe')
    values = _fields(path, report, mesh, expected)
    layout = report['field_layouts'][0]
    heat, end = expected['heat_s'], expected['heat_s']+expected['cool_s']
    frames = np.asarray(layout['times_s'][1:])
    require(values['display'].shape[-2:] == (ny, nx) and values['display'].dtype == np.float32
            and frames[0] == 0 and frames[-1] == end and np.all(np.diff(frames) > 0)
            and heat in frames and all(np.isfinite(v).all() for v in values.values()),
            'Invalid snapshots, field values or grid dimensions')
    require(values['powered'][:4].max()+expected['ambient_C'] <= report['metrics']['board_peak_C']+1.e-8,
            'Powered copper field exceeds reported board peak')
    steps, time = values['accepted'], values['time']
    start, dt, scale, weight = steps.T
    stop = start+dt
    require(len(steps) == report['metrics']['substeps_accepted'] == report['runs'][0]['trials'][0]['accepted_steps']
            and start[0] == 0 and (dt > 0).all() and np.isin(weight, (.5, 1.)).all()
            and np.allclose(stop, np.r_[start[1:], end], rtol=0, atol=1.e-10)
            and np.array_equal(scale, (start < heat).astype(float))
            and np.isclose(stop[scale > 0][-1], heat, rtol=0, atol=1.e-10)
            and time.shape == (report['auto_time_step']['steps']+1,)
            and time[0] == 0 and np.all(np.diff(time) > 0) and time[-1] == end
            and values['probes'].shape == (len(time), 1, 6), 'Wrong accepted steps or load interval')
    return values


def compare_protection(board, paths, checksum):
    """Compare measured pulses against separately regenerated production meshes."""
    from adaptive_time import ThermalClock

    reports = [json.loads(path.read_bytes()) for path in paths]
    a, b = reports
    route = a['route']
    target = a['auto_time_step']['target_K']
    history = a.get('history_requested', False)
    solver = a['conditions']['mesh_request']['solver']
    quick = route == 'fast' and target == ThermalClock({}, fast=True, estimate=True).target
    require(route in ('serial', 'multicore', 'fast') and a['field_layouts'] == b['field_layouts']
            and target == ThermalClock({}, fast=route == 'fast', estimate=quick).target,
            'Unsupported CPU route, target or snapshot layout')
    inputs = []
    for enabled, report in zip((False, True), reports):
        require(report['status'] == 'measured' and report['large'] is True and report['metrics']['resolved'] is True
                and report['board_sha256'] == checksum and report['route'] == route
                and report.get('history_requested', False) is history and report['auto_time_step']['target_K'] == target
                and np.isfinite(report['wall_s']) and report['wall_s'] > 0,
                'Different board, CPU route, auto-step precision or invalid measurement')
        require(len(report['meshes']) == len(report['runs']) == len(report['field_layouts']) == 1
                and report['refinement']['load_focus']['active'] is False,
                'Expected one mesh pass without coarsening')
        trials = report['runs'][0]['trials']
        require(len(trials) == 1 and not check_backend(route, 'pulse', trials), 'Unverified CPU execution')
        data = payload(board, route=route, history=history, solver=solver, protect_high_loss=enabled,
                       quick_estimate=quick)
        require(conditions(data) == report['conditions']
                and trials[0]['current_A'] == data['electrical']['current_A'],
                'Expected the same default pulse with only high-loss protection changed')
        inputs.append(data)

    captures, fields = [], []
    for path, report, data, enabled in zip(paths, reports, inputs, (False, True), strict=True):
        capture = _protection_mesh(data, enabled)
        fields.append(_protection_fields(path, report, conditions(data), capture))
        captures.append(capture)
    left, right = captures
    require(left['layout'] == right['layout'] and np.isclose(left['cold_loss_W'], right['cold_loss_W'],
            rtol=1.e-10, atol=1.e-12), 'Thermal layers or cold electrical load changed')
    base, fine = left['mesh'], right['mesh']
    parent, geometry = _refinement_map(base, fine)
    geometry.update(max_face_ratio=[c['max_face_ratio'] for c in captures],
                    thermal_layers=left['layout'][0], cold_loss_W=[c['cold_loss_W'] for c in captures])
    x, y = fields
    keys = ('peak_C', 'board_peak_C', 'balance_W', 'max_step_balance_W', 'max_drop_mV',
            'copper_W', 'projected_W', 'kcl_error_A', 'power_error_W')
    metrics = {key: [r['metrics'][key] for r in reports] for key in keys}
    require(np.isfinite(list(metrics.values())).all() and min(metrics['max_drop_mV']+metrics['copper_W']) > 0,
            'Invalid thermal or electrical metrics')
    delta = {key: abs(v-u) for key, (u, v) in metrics.items()}
    result = dict(route=route, target_K=target, history_requested=history, wall_s=[r['wall_s'] for r in reports],
                  wall_delta_s=b['wall_s']-a['wall_s'],
                  accepted_steps=[len(v['accepted']) for v in fields],
                  same_accepted_steps=np.array_equal(x['accepted'], y['accepted']),
                  powered_all=_protected_delta(base, fine, parent, x['powered'], y['powered'],
                                               a['conditions']['ambient_C']),
                  powered_copper=_delta(x['powered'][:4, parent], y['powered'][:4]),
                  display=_delta(x['display'], y['display']), pulse=_delta(x['display'][1:], y['display'][1:]),
                  pulse_frames=[dict(time_s=t, **_delta(u, v)) for t, u, v in zip(
                      a['field_layouts'][0]['times_s'][1:], x['display'][1:], y['display'][1:], strict=True)],
                  metrics=metrics, absolute_delta=delta,
                  relative_delta={k: delta[k]/abs(metrics[k][0]) for k in ('max_drop_mV', 'copper_W')},
                  exceeded=[r['metrics']['exceeded'] for r in reports],
                  first_exceeded=[r['metrics']['first_exceeded'] for r in reports])
    if np.array_equal(x['time'], y['time']):
        result['probes'] = _delta(x['probes'], y['probes'])
    return dict(status='compared', board_sha256=checksum, conditions=a['conditions'],
                field_sha256=[r['field_data']['sha256'] for r in reports],
                meshes=[c['identity'] for c in captures], geometry=geometry, protect_high_loss=right['protection'],
                comparison=result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--board', type=Path, required=True)
    comparison = parser.add_mutually_exclusive_group()
    comparison.add_argument('--compare', nargs=2, type=Path, metavar=('BASE', 'BALANCED'))
    comparison.add_argument('--compare-protection', nargs=2, type=Path, metavar=('BASE', 'PROTECTED'))
    parser.add_argument('--report', type=Path)
    parser.add_argument('--protect-high-loss', action='store_true', help='Require protection on both meshes')
    args = parser.parse_args()
    if args.report and args.report.exists():
        parser.error('Choose an unused output file')
    checksum = sha256(args.board.read_bytes()).hexdigest()
    if args.compare_protection:
        if args.protect_high_loss:
            parser.error('--compare-protection requires an unprotected baseline')
        audit = compare_protection(args.board, args.compare_protection, checksum)
    else:
        data = payload(args.board, balanced_focus=True, protect_high_loss=args.protect_high_loss)
        expected = conditions(data)
        expected['mesh_request'] = expected['mesh_request'].copy()
        del expected['mesh_request']['balanced_focus']
        audit, parent, clearance = preflight(data, include_clearance=True)
        audit.update(status='audited', board_sha256=checksum)
        if args.compare:
            audit.update(status='compared', comparison=compare(args.compare, audit['board_sha256'],
                                                               expected, audit, parent, clearance=clearance))
    summary = json.dumps(audit, indent=2, allow_nan=False, ensure_ascii=False)
    if args.report:
        with args.report.open('x', encoding='utf-8') as f:
            print(summary, file=f)
    print(summary)


if __name__ == '__main__':
    main()
