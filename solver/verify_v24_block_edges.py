"""Offline V24 thermal sensitivity near two high-gradient, no-via cutouts.

The same 25 um grey image supplies every grid. A 12.5 um thermal cell
subdivides its physical area without inventing more precise copper artwork.
The two frozen cuts do not establish whole-board convergence or ampacity.
"""
import argparse
import json
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace as NS

import numpy as np
from scipy.ndimage import binary_dilation, map_coordinates

from adaptive.assembly import _edge_arrays, _stack_matrix
from pcbthermal import memory
from verify_v24_accuracy import fingerprint, require
from verify_v24_block_faces import conductance
from verify_v24_block_windows import solve_pinned, window
from verify_v24_blocks import laminate_stack, deferred_flux
from verify_v24_patch import run_grid
from verify_v24_windows import DIGEST

# Centres of the worst 50 um cells from the 6 x 6 mm dense block-pair study.
SITES = {'Q3': (42.025, 51.275), 'Q5': (29.375, 89.075)}
PITCH = .0125  # mm per integer coordinate, one half of an artwork pixel
SIDE = 20  # 50 um cells per side of the 1 mm diagnostic square


def jumps(values):
    """Mark both sides of four-neighbour jumps, including aligned interfaces."""
    changed = np.zeros(values.shape[-2:], dtype=bool)
    dx = np.any(values[:, :, 1:] != values[:, :, :-1], axis=0)
    dy = np.any(values[:, 1:, :] != values[:, :-1, :], axis=0)
    changed[:, :-1] |= dx
    changed[:, 1:] |= dx
    changed[:-1] |= dy
    changed[1:] |= dy
    return changed


def patch(name):
    case = window(name)
    # The parent window retains the archived outer rim, 1 W source and all
    # vias. No DC power is re-applied inside either diagnostic window.
    row, _, snapshot = run_grid(case.problem, case.rim, .1)
    site = np.array(SITES[name])-case.origin_mm
    origin = np.rint((site-.5)*10).astype(int)*4
    lo, hi = origin*.025, (origin+2*SIDE)*.025
    require(np.all(lo >= .05) and np.all(hi <= 5.95), 'Trace outside parent window')
    for v in case.problem.vias:
        xy = np.array((v.x, v.y))*1e3
        require(np.linalg.norm(np.maximum(0., np.maximum(lo-xy, xy-hi))) > 500*v.diameter,
                'Via intersects local cut')
    x, y = origin
    raw = np.stack([case.src.raster(k)[::-1][y:y+2*SIDE, x:x+2*SIDE] for k in range(4)])
    _, _, cx, cy, w, h, _ = case.sources[0]
    x, y = (np.arange(SIDE*4)+.5)*PITCH + lo[:, None]
    # Exact rectangular area overlap. Retain only the intercepted power.
    dx = np.clip(np.minimum(x+PITCH/2, cx+w/2)-np.maximum(x-PITCH/2, cx-w/2), 0., PITCH)
    dy = np.clip(np.minimum(y+PITCH/2, cy+h/2)-np.maximum(y-PITCH/2, cy-h/2), 0., PITCH)
    watts = np.outer(dy, dx)/(w*h)
    overlap = np.maximum(0., np.minimum(hi, [cx+w/2, cy+h/2])-np.maximum(lo, [cx-w/2, cy-h/2])).prod()
    require(0 < watts.sum() < 1. and abs(watts.sum()-overlap/(w*h)) < 1.e-13, 'Lost heater power')

    change = jumps(raw) | ((raw != 0) & (raw != 255)).any(0)
    copper = change.reshape(SIDE, 2, SIDE, 2).any((1, 3))
    power = watts.reshape(SIDE, 4, SIDE, 4).sum((1, 3))*w*h/.05**2
    # Include both sides when the heater ends exactly on a 50 um edge.
    active, full = power > 1.e-10, power > 1.-1.e-10
    edge = active & ~full
    edge |= jumps(active[None]) & jumps(full[None])

    board = case.problem.board
    metal = raw.mean((1, 2))/255 * np.asarray(board.copper_thickness)
    resin = board.slab_thicknesses()-metal
    heat_capacity = board.materials.rho_copper * board.materials.cp_copper
    capacity = float((metal*heat_capacity+resin*board.layer_laminate()[1]).sum()*1.e-6)
    return NS(case=case, raw=raw, watts=watts, copper=copper, edge=edge, snapshot=snapshot,
              local=lo, origin=lo+case.origin_mm, capacity=capacity, parent_peak_C=row['peak_C'])


def lattice(size):
    """Enumerate square leaves on a half-pixel lattice and their shared faces."""
    y, x = np.indices(size.shape)
    keys, inverse = np.unique(x//size*size + size.shape[1]*(y//size*size), return_inverse=True)
    owner = inverse.reshape(size.shape).astype(np.int32)
    first = np.column_stack((x.ravel()[keys], y.ravel()[keys]))
    side = size.ravel()[keys]
    delta = np.repeat(side[:, None], 2, axis=1)
    require(np.array_equal(np.bincount(owner.ravel()), side**2), 'Uncovered or overlapping cell')
    bounds = np.column_stack((first, first+delta))
    exposed = (first == 0).astype(int)+(first+delta == size.shape[::-1]).astype(int)
    edges = []
    for axis, grid in enumerate((owner, owner.T)):
        a, b = grid[:, :-1], grid[:, 1:]
        split = a != b
        split[1:] &= (a[1:] != a[:-1]) | (b[1:] != b[:-1])
        edges.append(np.column_stack((a[split], b[split], np.full(np.sum(split), axis))))
    faces = np.vstack(edges).astype(np.int32)
    i, j, axis = faces.T
    lo = np.maximum(bounds[i, 1-axis], bounds[j, 1-axis])
    hi = np.minimum(bounds[i, 3-axis], bounds[j, 3-axis])
    require(np.all(hi > lo) and np.all(np.maximum(side[i], side[j]) <= 2*np.minimum(side[i], side[j])),
            'Invalid 2:1 subdivision')
    width = hi-lo
    total = np.bincount(np.r_[i, j], np.tile(width, 2)) + (exposed*delta[:, ::-1]).sum(1)
    require(np.array_equal(total, side*4), 'Broken edge partition')
    area = (side*.001*PITCH)**2
    require(abs(area.sum()-1.e-6) < 1.e-18, 'Incorrect cutout area')
    return NS(n=len(side), owner=owner, delta=delta, area=area, bounds=bounds, exposed=exposed,
              centers=first+.5*delta, faces=faces, width=width, tangent_center=.5*(lo+hi))


def solve(local, size):
    start = perf_counter()
    mesh = lattice(size)
    # The four equal subareas integrate each original byte exactly once.
    fill = np.array([np.bincount(mesh.owner.ravel(), weights=raw.repeat(2, 0).repeat(2, 1).ravel())
                     for raw in local.raw])/(255*mesh.delta.prod(1))
    require(local.case.problem.board.h_side == 0., 'Do not add convection on an internal cut')
    stack = laminate_stack(local.case.problem, mesh, fill, pitch_m=PITCH*1.e-3)
    stack.foil = np.empty((len(stack.capacity), len(mesh.faces)))
    stack.substrate = 0.
    stack.vias = tuple(np.empty(0, dtype=t) for t in (np.int32, np.int32, float))
    i, j, axis = mesh.faces.T
    for k, sheet in enumerate(stack.sheet):
        if k < 4:
            bare = sheet-stack.added[k]*fill[k]
            require(np.ptp(bare) < 1.e-15, 'Inconsistent retained laminate')
            bare.fill(bare.mean())
            # No re-rasterisation. Bounds are already in half-pixel units.
            stack.foil[k] = conductance(local.raw[k, ::-1], mesh.bounds, mesh.faces, bare, stack.added[k])
        else:
            stack.foil[k] = 2.*mesh.width/(mesh.delta[i, axis]/sheet[i]+mesh.delta[j, axis]/sheet[j])
    K = _stack_matrix(*_edge_arrays(stack, mesh.faces), stack.ground, stack)
    net = NS(K=K, ground=stack.ground.ravel(), correction=deferred_flux(mesh, stack.foil))
    q = np.zeros(K.shape[0])
    q[:mesh.n] = np.bincount(mesh.owner.ravel(), weights=local.watts.ravel())
    edge = mesh.exposed.any(1)
    pin = np.zeros_like(stack.capacity, dtype=bool)
    pin[:4] = edge
    xy = local.local+PITCH*mesh.centers[edge]
    u = np.zeros_like(pin, dtype=float)
    for k, a in enumerate(local.snapshot):
        u[k, edge] = map_coordinates(a, (xy*10-.5).T[::-1], order=1)
    require(u[pin].min() > 0., 'Invalid local trace')
    error = abs(float(stack.capacity.sum())/local.capacity-1)
    require(error < 1.e-10 and abs(float(q.sum())-local.watts.sum()) < 1.e-12, 'Mass or load mismatch')
    report = dict(rows=len(q), leaves=mesh.n, capacity_relative=error, power_W=float(q.sum()))
    solve_pinned(net, q, pin, u, report)
    report.update(seconds=perf_counter()-start, peak_C=float(25+u[:4].max()))
    return NS(mesh=mesh, field=u[:4, mesh.owner], report=report)


def metrics(local, coarse, fine, *, nested):
    mesh = coarse.mesh
    diff = coarse.field-fine.field
    error = np.array([np.bincount(mesh.owner.ravel(), weights=layer.ravel())
                      for layer in diff])/mesh.delta.prod(1)
    if nested:
        x, y = fine.mesh.bounds[:, :2].T
        parent = mesh.owner[y, x]
        require(np.array_equal(parent[fine.mesh.owner], mesh.owner) and np.all(np.bincount(parent) == 4),
                'Every coarse cell must have four independent fine children')
    # Also audit a fixed inset and the original 50 um control volume.
    core = (mesh.bounds[:, :2] >= 12).all(1) & (mesh.bounds[:, 2:] <= 4*SIDE-12).all(1)
    k, j = np.unravel_index(np.abs(error).argmax(), error.shape)
    x, y = np.floor((np.array(SITES[local.case.name])-local.origin)/.05).astype(int)*4
    target = diff[0, y:y+4, x:x+4]
    return dict(maximum_K=float(abs(error[k, j])), p95_K=float(np.percentile(abs(error), 95)),
                peak_delta_K=abs(coarse.report['peak_C']-fine.report['peak_C']),
                max_core_K=float(abs(error[:, core]).max()), worst_layer=int(k+1),
                worst_mm=(mesh.centers[j]*PITCH+local.origin).tolist(), target_K=float(abs(target.mean())),
                max_50um_K=float(abs(diff.reshape(4, SIDE, 4, SIDE, 4).mean((2, 4))).max()),
                piecewise_constant_max_K=float(abs(diff).max()))


def study(name):
    local = patch(name)
    summary = dict(origin_mm=local.origin.tolist(), site_mm=SITES[name], parent_peak_C=local.parent_peak_C,
                   frozen_field_sha256=fingerprint(local.snapshot), mask_sha256=fingerprint(local.raw),
                   capacity_J_K=local.capacity, copper_cells=int(local.copper.sum()),
                   heater_edge_cells=int(local.edge.sum()), cases={})
    seed = local.edge | local.copper
    uniform = np.full((4*SIDE, 4*SIDE), 4, dtype=np.int32)
    full = solve(local, uniform//4)
    middle = solve(local, uniform//2)
    for method in ('uniform', 'halo1', 'halo2', 'uniform_refined'):
        if method == 'uniform':
            a, b = solve(local, uniform), middle
        elif method == 'uniform_refined':
            a, b = middle, full
        else:
            mask = binary_dilation(seed, np.ones((3, 3), bool), iterations=int(method[-1]))
            size = np.where(mask.repeat(4, 0).repeat(4, 1), 2, 4)
            a, b = solve(local, size), solve(local, size//2)
        summary['cases'][method] = dict(coarse=a.report, fine=b.report,
                                       nested=metrics(local, a, b, nested=True),
                                       coarse_vs_uniform=metrics(local, a, full, nested=False),
                                       fine_vs_uniform=metrics(local, b, full, nested=False))
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--window', choices=SITES, required=True)
    parser.add_argument('--report', type=Path, required=True)
    args = parser.parse_args()
    if args.report.exists():
        parser.error('Choose a new report path')
    result = study(args.window)
    result.update(status='diagnostic_only', formal_pass=False, name=args.window,
                  reference_pitch_um=12.5, input_pixel_um=25, fixture_sha256=DIGEST,
                  peak_rss_bytes=memory.peak_rss_bytes())
    with args.report.open('x', encoding='utf-8') as out:
        json.dump(result, out, indent=2, allow_nan=False)
    for method, row in result['cases'].items():
        print(method, row['nested']['maximum_K'], row['coarse_vs_uniform']['maximum_K'])
    require(result['cases']['uniform']['nested']['maximum_K'] > 1., 'Expected unresolved baseline')
    for method in ('halo1', 'halo2'):
        row = result['cases'][method]
        require(max(row[key]['maximum_K'] for key in ('nested', 'coarse_vs_uniform', 'fine_vs_uniform')) < 1.,
                'Local control volumes not converged')


if __name__ == '__main__':
    main()
