"""Offline audit of a private PCB2 ZIP. Never export the board, maps or temperatures.

Run with --board BOARD.zip [--compare BASE.json BALANCED.json] [--report REPORT.json].
One production preflight supplies both XY meshes. There is no thermal solve.
Comparison requires the two measured verify_pcb2_large reports and their
.fields.npz companions, in baseline then balanced order.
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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--board', type=Path, required=True)
    parser.add_argument('--compare', nargs=2, type=Path, metavar=('BASE', 'BALANCED'))
    parser.add_argument('--report', type=Path)
    parser.add_argument('--protect-high-loss', action='store_true', help='Require protection on both meshes')
    args = parser.parse_args()
    if args.report and args.report.exists():
        parser.error('Choose an unused output file')
    checksum = sha256(args.board.read_bytes()).hexdigest()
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
