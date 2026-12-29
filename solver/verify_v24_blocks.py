"""Research-only full-board nested rectangular FVM pair. Never certifies V24.

Use the audited --formal --rated-only --checkpoints directory as --pilot.
Pilot temperatures only select regions. Each nested grid solves from ambient
using the full-board electrical network and all thermal layers. The subcell
pair and the original 0.5 mm sampling both appear in the report.
"""
import argparse
from contextlib import closing
import gc
import json
from pathlib import Path
import sys
import time
from types import SimpleNamespace as NS

import numpy as np
from scipy import ndimage, sparse

import engine
from adaptive.assembly import _edge_arrays, _stack_matrix
from adaptive.recovery import gradient_operators
from electrical.barrel import BarrelModel
from electrical.multinet import build_circuit
from electrical.topology import Topology
from nonlinear_step import solve_steady_picard
from pcbthermal import copper, laminate, memory, viawell
import verify_v24_accuracy as v24
from verify_v24_accuracy import require, GATES
from verify_v24_ampacity import request

UM = 25.e-6
STEPS = {'coarse': 20, 'fine': 10}
REGIONS = {'A+': 10, 'A': 5, 'B': 3, 'C': 2, 'outer': 1}


def marks(coarse, fine, *, high=2., low=.8, joule=.001, density=False):
    """Fixed 0.5 mm physical regions shared by the two independent runs."""
    shape = coarse['rise_K'].shape
    restrict = v24.restrict_uniform
    error = abs(coarse['rise_K'] - restrict(fine['rise_K'], shape)).max(axis=0)
    power = restrict(fine['joule_W'], shape, extensive=True).sum(axis=0)
    device = (coarse['mos_W'] > 0).any(axis=0)

    def ring(m):
        return ndimage.binary_dilation(m, np.ones((3, 3), bool))

    a = ring(device | (error > high) | (power > joule))
    b = ring(a) & ~a
    c = (ring(b) | ring(error > low)) & ~(a | b)
    inner = ((device | (error > high)) & ndimage.binary_erosion(a, np.ones((3, 3), bool))) if density else np.zeros_like(a)
    labels = np.select([inner, a, b, c], [10, 5, 3, 2], default=1).astype(np.int32)
    regions = {}
    for name, count in REGIONS.items():
        ids = labels == count
        regions[name] = dict(macros=int(ids.sum()), baseline_max_K=float(error[ids].max(initial=0)),
                             outside_gate=int((ids & (error > GATES['maximum_K'])).sum()),
                             joule_W=float(power[ids].sum()))
    info = dict(threshold_K=[high, low], threshold_W=joule, density=density,
                regions=regions, mask_sha256=v24.fingerprint(labels))
    return labels, info



def refine_regions(labels, fields, *, threshold=.8, halo=2, existing=None):
    """Select 50 um volumes by native coarse vs four-child temperature error.

    The previous pair is an indicator only. Both new trials are independent
    cold solves. All cells, including the selected ones, have four children.
    """
    delta, _, _, _ = nested_delta(fields['coarse'], fields['fine'])
    require(np.isfinite(threshold) and threshold > 0 and isinstance(halo, int) and halo >= 0
            and (existing is not None or labels.max() <= 5), 'Expected the first A/B/C pair')
    error = abs(delta).max(axis=0)
    hit = error > threshold
    parent = fields['coarse']['parent']
    selected = hit & (labels.ravel()[parent] >= 5)
    if existing is not None:
        # A severe discrepancy on the second grid receives the full local
        # refinement regardless of its previous distance from a heat source.
        selected |= error > GATES['maximum_K']
    boxes = fields['coarse']['bounds'][selected]
    # Sparse union of selected 50 um volumes, never a 12.5 um board raster.
    ny, nx = np.asarray(labels.shape)*10
    cells = set() if existing is None else set(map(tuple, existing))
    for x0, y0, x1, y1 in boxes:
        for y in range(max(0, y0//2-halo), min(ny, (y1+1)//2+halo)):
            cells.update((x, y) for x in range(max(0, x0//2-halo), min(nx, (x1+1)//2+halo)))
    split = np.array(sorted(cells), dtype=np.int32).reshape(-1, 2)
    levels = labels.copy()
    levels.ravel()[parent[hit]] = np.maximum(levels.ravel()[parent[hit]], 5)
    if existing is not None:
        # Move the graded interface off the high-error strip and close
        # single-cell notches that can move errors to the next coarse face.
        incident = np.zeros_like(labels, dtype=bool)
        incident.ravel()[parent[hit]] = True
        grown = ndimage.maximum_filter(incident, size=3, mode='constant')
        collar = ndimage.maximum_filter(grown | (levels >= 5), size=3, mode='constant')
        filled = ndimage.minimum_filter(collar, size=3, mode='constant', cval=1)
        levels[filled] = np.maximum(levels[filled], 5)
    # One ring of unsplit 50 um neighbours precedes the coarser A/B/C collars.
    for dx, dy in np.ndindex((3, 3)):
        x, y = (split+[dx-1, dy-1]).T
        good = (x >= 0) & (x < nx) & (y >= 0) & (y < ny)
        levels[y[good]//10, x[good]//10] = 10
    for high, low in ((10, 5), (5, 3), (3, 2)):
        ring = ndimage.binary_dilation(levels >= high, np.ones((3, 3), bool))
        levels[ring] = np.maximum(levels[ring], low)
    # Retain the old physical samples only for an independent comparison
    # after both solutions. They never enter an initial condition.
    layer, sample = np.where(abs(delta) > threshold)
    targets = (layer, fields['coarse']['bounds'][sample], delta[layer, sample])
    return levels, split, targets, dict(
        threshold_K=threshold, halo_50um=halo, previous_maximum_K=float(error.max()),
        hit_xy=int(hit.sum()), hit_A_xy=int((hit & (labels.ravel()[parent] >= 5)).sum()), split_50um=len(split),
        split_sha256=v24.fingerprint(split.ravel()), mask_sha256=v24.fingerprint(levels),
        regions={name: int((levels == code).sum()) for name, code in REGIONS.items()})


def shared_intervals(bounds, extent):
    """Sweep common sides without allocating a 2x2 expanded owner lattice."""
    out = []
    for axis in (0, 1):
        def edges(side):
            coord = bounds[:, axis+side]
            ids = np.flatnonzero((coord > 0) & (coord < extent[axis])).astype(np.int32)
            key = coord[ids]*(extent[1-axis]+1)+bounds[ids, 1-axis]
            order = np.argsort(key)
            return key[order], ids[order]
        a, i = edges(2)
        b, j = edges(0)
        cuts = np.union1d(a, b)
        left = i[np.searchsorted(a, cuts, side='right')-1]
        right = j[np.searchsorted(b, cuts, side='right')-1]
        out.append(np.column_stack((left, right, np.full_like(left, axis))))
    return np.vstack(out)


def rectangle_grid(labels, kind, split=None):
    """Tile by integer pixels or half pixels. Keep the raw 25 um owner map."""
    require(labels.ndim == 2 and labels.size > 0 and np.isin(labels, list(REGIONS.values())).all(),
            'Expected a rectangular array of block levels')
    h = STEPS[kind]
    r = 20 // h
    layout = labels.repeat(r, axis=0).repeat(r, axis=1)
    ny, nx = layout.shape
    n = int((layout**2).sum())
    # A single shared int32 owner table on the source lattice for all planes.
    owner = np.empty((ny, h, nx, h), dtype=np.int32)
    bounds = np.empty((n, 4), dtype=np.int32)
    parent = np.empty(n, dtype=np.int32)
    offset = 0
    for w in ([h], [h//2]*2, [3*h//10, 4*h//10, 3*h//10], [h//5]*5, [h//10]*10):
        iy, ix = np.nonzero(layout == len(w))
        # The outer 6-8-6 transition divides into 3-3-4 and 4-3-3.
        # This nests every subcell, including across the 0.25 mm boundary.
        transition = len(w) == 3 and h == 10
        for py, px in np.ndindex((2, 2) if transition else (1, 1)):
            sel = ((iy % 2 == py) & (ix % 2 == px)) if transition else slice(None)
            y, x = iy[sel], ix[sel]
            if not len(x):
                continue
            wx, wy = (([4, 3, 3] if phase else [3, 3, 4]) for phase in (px, py)) if transition else (w, w)
            x0, y0 = np.r_[0, np.cumsum(wx)], np.r_[0, np.cumsum(wy)]
            count = len(w)**2
            indices = np.arange(offset, offset+count*len(x), dtype=np.int32).reshape(-1, count)
            parent[offset:offset+indices.size] = np.repeat(y*nx+x, count)
            selected = bounds[offset:offset+indices.size].reshape(-1, count, 4)
            for idx, (jy, jx) in enumerate(np.ndindex(len(w), len(w))):
                selected[:, idx, 0] = x*h+x0[jx]
                selected[:, idx, 1] = y*h+y0[jy]
                selected[:, idx, 2:] = selected[:, idx, :2]+[wx[jx], wy[jy]]
                owner[y, y0[jy]:y0[jy+1], x, x0[jx]:x0[jx+1]] = indices[:, idx, None, None]
            offset += indices.size
    require(offset == n, 'Invalid block label')
    owner = owner.reshape(ny*h, nx*h)

    # Selected 50 um control volumes split into four 25 um volumes in
    # the coarse run. The four fine cells split at the same physical
    # boundaries one half raster pixel apart. Only keep one raw-pixel map.
    scale = 1
    quartered = None
    if split is not None and len(split):
        require(split.ndim == 2 and split.shape[1] == 2 and split.dtype.kind in 'iu'
                and np.all(split >= 0) and np.all(split < np.asarray(owner.shape[::-1])//2),
                'Invalid 50 um cell coordinates')
        if kind == 'fine':
            scale = 2
        x, y = (split*2).T
        ids = (owner[y, x] if scale == 1 else np.concatenate(
            [owner[y+dy, x+dx] for dy, dx in np.ndindex((2, 2))]))
        bounds *= scale
        sub = bounds[ids]
        require(len(np.unique(ids)) == len(ids) and np.all(sub[:, 2:]-sub[:, :2] == 2),
                'Edge split outside the A+ band')
        children = np.empty((4, len(ids), 4), dtype=np.int32)
        for pos, corner in enumerate(np.ndindex((2, 2))):
            children[pos, :, :2] = sub[:, :2]+corner
            children[pos, :, 2:] = children[pos, :, :2]+1
        bounds[ids] = children[0]
        bounds = np.vstack((bounds, children[1:].reshape(-1, 4)))
        parent = np.r_[parent, np.tile(parent[ids], 3)]
        child_ids = np.vstack((ids, np.arange(n, len(bounds), dtype=np.int32).reshape(3, -1)))
        if scale == 1:
            for pos, (dx, dy) in enumerate(np.ndindex((2, 2))):
                owner[y+dy, x+dx] = child_ids[pos]
        else:
            quartered = child_ids
        n = len(parent)
    extent = np.array(owner.shape[::-1])*scale
    delta = bounds[:, 2:]-bounds[:, :2]
    sizes = np.prod(delta, axis=1)
    require(sizes.sum() == owner.size*scale**2 and int(sizes.min()) > 0, 'Incomplete area')
    if scale == 2:
        faces = shared_intervals(bounds, extent)
    else:
        faces = []
        for axis, cells in enumerate((owner, owner.T)):
            left, right = cells[:, :-1], cells[:, 1:]
            for start in range(0, len(left), 256):
                a, b = left[start:start+256], right[start:start+256]
                changed = a != b
                j = max(start, 1)
                changed[j-start:] &= ((a[j-start:] != left[j-1:start+len(a)-1]) |
                                       (b[j-start:] != right[j-1:start+len(a)-1]))
                i, j = a[changed], b[changed]
                faces.append(np.column_stack((i, j, np.full_like(i, axis))))
        faces = np.vstack(faces)
    i, j, axis = faces.T
    tangent = 1-axis
    require((bounds[i, axis+2] == bounds[j, axis]).all(), 'Non-adjacent face')
    lo = np.maximum(bounds[i, tangent], bounds[j, tangent])
    hi = np.minimum(bounds[i, tangent+2], bounds[j, tangent+2])
    require((hi > lo).all(), 'Empty face')
    ratio = np.maximum(delta[i], delta[j]) / np.minimum(delta[i], delta[j])
    require(float(ratio.max()) <= 2., 'Unbalanced rectangular blocks')
    exposed = ((bounds[:, :2] == 0).astype(int)+(bounds[:, 2:] == extent).astype(int))
    closed = np.bincount(np.r_[i, j], np.tile(hi-lo, 2), minlength=n)
    require(np.array_equal(closed+(exposed*delta[:, ::-1]).sum(axis=1), 2*delta.sum(axis=1)), 'Face gap')
    return NS(owner=owner, parent=parent, bounds=bounds, area=sizes*(UM/scale)**2,
              scale=scale, quartered=quartered, pitch=UM/scale, delta=delta,
              centers=(bounds[:, :2]+bounds[:, 2:])*.5, faces=faces, width=hi-lo, exposed=exposed,
              tangent_center=.5*(hi+lo), shape=layout.shape, n=n, h=h, max_ratio=float(ratio.max()))


def copper_fill(mesh, src, layers):
    n = mesh.n
    coverage = np.zeros((layers, n))
    for k in range(layers):
        mask = src.raster(k)[::-1]
        require(mask.shape == mesh.owner.shape, 'Copper extent differs from block domain')
        for j in range(0, len(mask), 128):
            ids = mesh.owner[j:j+128].ravel()
            coverage[k] += np.bincount(ids, weights=mask[j:j+128].ravel(), minlength=n)
        require(coverage[k].sum() == mask.sum(dtype=np.uint64), 'Lost copper area')
    if mesh.quartered is not None:
        # Each quarter has its parent pixel's coverage; all other volumes
        # contribute four equal quarters per raw pixel.
        coverage *= 4.
        coverage[:, mesh.quartered] = coverage[:, mesh.quartered[0, None]]*.25
        require(np.all(coverage <= 255*mesh.delta.prod(axis=1)), 'Invalid area-weighted copper')
    return coverage / (255*mesh.delta.prod(axis=1))


def laminate_stack(problem, mesh, fill, *, pitch_m=UM):
    """Use the original laminate model, splitting each thick gap in every column."""
    b = problem.board
    k, rho = b.layer_laminate()
    slab = b.slab_thicknesses()
    tc = np.asarray(b.copper_thickness)
    g = b.gap_thicknesses()
    kz = b.gap_properties()[0]
    a = mesh.area[None, :]
    metal = fill*tc[:, None]
    dielectric = slab[:, None]-metal
    s = metal*b.materials.k_copper + dielectric*k[:, None]
    cap = (metal*b.materials.rho_copper*b.materials.cp_copper+dielectric*rho[:, None])*a
    reference = float(cap.sum())
    gz = (kz/g)[:, None, None]*a
    active = np.ones_like(a, dtype=bool)
    plans = [laminate.GapPlan(j, d, laminate.n_for_gap(d, *laminate.parameters()), active)
             for j, d in enumerate(g)]
    for plan in plans:
        if plan.n == 1:
            plan.flagged = np.zeros_like(active)
    z = np.zeros((b.layers, 1, mesh.n))
    res = laminate.build(b, fill[:, None], a, np.ones_like(a), active, np.ones_like(a),
                         s[:, None], cap[:, None], gz, z, b.h_side*slab[:, None, None]*np.ones_like(a), plans)
    def stack(attr):
        return np.vstack([getattr(res, attr)[:, 0]]+[new[attr] for new in res.layers])
    sheet = stack('S')
    capacity = stack('C')
    require(np.all(capacity > 0) and abs(capacity.sum()/reference-1) < 1.e-12, 'Invalid heat capacity')
    film = stack('g_side')
    ground = np.zeros_like(capacity)
    for axis in range(2):
        for sign in range(2):
            side = np.flatnonzero(mesh.bounds[:, axis+sign*2] == sign*mesh.owner.shape[1-axis]*getattr(mesh, 'scale', 1))
            dist = .5*mesh.delta[side, axis]*pitch_m
            ground[:, side] += (film[:, side]*(mesh.delta[side, 1-axis]*pitch_m) /
                                (1+dist*film[:, side]/sheet[:, side]))
    ground[0] += b.face_film_h(b.h_top, 0, fill[0])*mesh.area
    ground[b.layers-1] += b.face_film_h(b.h_bottom, b.layers-1, fill[-1])*mesh.area
    links = res.links + [(k, k+1, term) for k, term in enumerate(res.gz) if term.any()]
    return NS(sheet=sheet, full=s, capacity=capacity, ground=ground,
              layer_pairs=np.asarray([(u, v) for u, v, _ in links], dtype=np.int32),
              vertical=np.vstack([w for _, _, w in links]), added=tc*(b.materials.k_copper-k))


class WellTable:
    """Supply the existing FVM barrel reduction with the true pixel lattice."""
    def __init__(self, mesh, sheet):
        self.shape = mesh.owner.shape
        self.owner = mesh.owner
        self.sheet = sheet

    def __getitem__(self, key):
        if len(key) == 2:
            return 1.
        layer, i, j = key
        return self.sheet[layer, self.owner[i, j]]


def well_footprints(problem, mesh, sheet):
    """Keep one normalized spatial footprint and one reduced layer matrix per hole."""
    grid = WellTable(mesh, sheet)
    records = {}
    parts, _ = viawell.build(problem, problem.board.gap_thicknesses(), grid, grid, UM, UM,
                             *grid.shape[::-1], 0., point_map=False, records=records)
    require(len(parts) == len(records) == len(problem.vias), 'A via footprint missed the board')
    blocks = []
    if mesh.quartered is not None:
        child = np.full(mesh.n, -1, dtype=np.int32)
        child[mesh.quartered[0]] = np.arange(mesh.quartered.shape[1])
    for key, (r, c, weights, G) in zip(records, parts):
        ids, inverse = np.unique(mesh.owner[r, c], return_inverse=True)
        weights = np.bincount(inverse, weights)
        if mesh.quartered is not None:
            divided = child[ids] >= 0
            weights[divided] *= .25
            weights = np.r_[weights, np.tile(weights[divided], 3)]
            ids = np.r_[ids, mesh.quartered[1:, child[ids[divided]]].ravel()]
        require(abs(weights.sum()-1.) < 1.e-12, 'Via footprint transfer failed')
        blocks.append((ids, np.zeros_like(ids), weights, G))
        records[key] = ((ids, None, weights), *records[key][1:])
    return blocks, records


def wells(problem, mesh, stack):
    blocks, records = well_footprints(problem, mesh, stack.full)
    # Same rank-one footprint energy as pcbthermal.fvm.Network._assemble.
    # Each layer pair contributes four dense footprint products. Bound the
    # temporary triplets and CSR conversion before expanding those products.
    terms = sum(4*len(ids)**2*int(np.count_nonzero(np.triu(G, 1) > 0))
                for ids, _, _, G in blocks)
    v24.check_room('v24_block_wells', 64*terms + 16*stack.capacity.size)
    idx = np.arange(stack.capacity.size, dtype=np.int32).reshape(-1, mesh.n, 1)
    rows, cols, values = viawell.matrix_entries(blocks, idx)
    shape = (idx.size, idx.size)
    via = sparse.csr_matrix((np.concatenate(values), (np.concatenate(rows), np.concatenate(cols))),
                            shape=shape) if rows else sparse.csr_matrix(shape)
    return via, records


def lateral_links(mesh, stack, fill, src, report):
    from verify_v24_block_faces import conductance
    layers = len(fill)
    n = len(mesh.faces)
    stack.foil = np.empty((len(stack.capacity), n))
    stack.substrate = 0.
    i, j, axis = mesh.faces.T
    report['faces_by_layer'] = details = []
    for k, sheet in enumerate(stack.sheet):
        if k < layers:
            bare = sheet - stack.added[k]*fill[k]
            require(np.ptp(bare) < 1.e-15, 'Unexpected variable retained laminate thickness')
            bare.fill(bare.mean())
            details.append({})
            stack.foil[k] = conductance(src.raster(k), mesh.bounds*(2//mesh.scale), mesh.faces,
                                        bare, stack.added[k], report=details[-1])
        else:
            stack.foil[k] = 2.*mesh.width / (mesh.delta[i, axis]/sheet[i] + mesh.delta[j, axis]/sheet[j])
    report.update(n_faces=n, minimum_W_K=float(stack.foil.min()), maximum_W_K=float(stack.foil.max()))


def deferred_flux(mesh, conductance):
    """One flux per nonorthogonal face, added to its two owners with opposite signs."""
    i, j, axis = mesh.faces.T
    da = mesh.tangent_center-mesh.centers[i, 1-axis]
    db = mesh.tangent_center-mesh.centers[j, 1-axis]
    take = np.flatnonzero((da != 0) | (db != 0))
    i, j, axis = i[take], j[take], axis[take]
    if not len(i):
        return lambda state: np.zeros_like(state)
    G = conductance[:, take].copy()
    op = sparse.csr_matrix((len(i), mesh.n))
    for cell, delta in ((i, da[take]), (j, -db[take])):
        for direction, gradient in enumerate(gradient_operators(mesh, rows=cell)):
            op += sparse.diags(delta*(axis != direction)) @ gradient
    require(abs(op @ np.ones(mesh.n)).max() < 1.e-12, 'Tangential correction changes constants')
    n = mesh.n
    incidence = sparse.csr_matrix((np.r_[-np.ones(len(i)), np.ones(len(i))],
                                     (np.r_[i, j], np.tile(np.arange(len(i)), 2))), shape=(n, len(i)))

    def correction(state):
        field = state.reshape(-1, n)
        jumps = op @ field.T
        return (incidence @ (G.T*jumps)).T.ravel()

    return correction


def assemble(problem, mesh, src, report):
    fill = copper_fill(mesh, src, problem.board.layers)
    area = fill @ mesh.area
    expected = np.array([src.raster(k).sum(dtype=np.uint64) for k in range(len(fill))])*UM**2/255
    area_error = float(np.max(abs(area-expected))/mesh.area.sum())
    require(area_error <= 1.e-12, 'Copper area differs from the 25 um source image')
    stack = laminate_stack(problem, mesh, fill, pitch_m=mesh.pitch)
    via, records = wells(problem, mesh, stack)
    lateral_links(mesh, stack, fill, src, report)
    correction = deferred_flux(mesh, stack.foil)
    # Keep the full FVM rank-one footprint, adding it after the sparse XY and Z graph.
    stack.vias = tuple(np.empty(0, dtype=t) for t in (np.int32, np.int32, float))
    edge_arrays = _edge_arrays(stack, mesh.faces)
    matrix = _stack_matrix(*edge_arrays, stack.ground, stack)
    del edge_arrays
    matrix = matrix + via
    del via
    matrix.sort_indices()
    report.update(capacity_J_K=float(stack.capacity.sum()), n_vias=len(records),
                  copper_area_mm2=(area*1.e6).tolist(), copper_area_error_fraction=area_error,
                  rows=int(matrix.shape[0]), nnz=int(matrix.nnz))
    # The XY/Z graph is SPD by the assembly anchor check. Each extra barrel
    # term g uu^T is positive semidefinite and has zero net flux.
    ratio = float(abs(matrix-matrix.T).max()/matrix.diagonal().max())
    ground = stack.ground.ravel()
    defect = float(abs(matrix@np.ones_like(ground)-ground).max())
    require(ratio < 1.e-12 and defect < 1.e-12 and matrix.diagonal().min() > 0,
            'Invalid symmetry, row sums or diagonal')
    report.update(symmetry=ratio, constant_defect_W=defect)
    return NS(K=matrix, ground=ground, correction=correction, records=records,
              nl=len(stack.capacity), n_board=problem.board.layers)


def map_electrical(circuit, problem, mesh, net, report):
    """Scatter each DC pixel equally over its four original thermal pixels."""
    t = circuit.topology
    require(not circuit.slot_walls and circuit.mask.shape[1:] == (mesh.owner.shape[0]//2, mesh.owner.shape[1]//2)
            and np.allclose(t.x, (np.arange(t.nx)+.5)*.05, atol=1.e-9, rtol=0.)
            and np.allclose(t.y, (np.arange(t.ny)+.5)*.05, atol=1.e-9, rtol=0.), 'Misaligned DC lattice')
    pieces = []
    cursor = 0
    counts = np.bincount(circuit.pixel_node)
    require(np.all(counts > 0), 'Unmapped foil node')
    for layer, plane in enumerate(circuit.mask):
        # Limit the working COO triplets to a single plane.
        y, x = np.nonzero(plane)
        col = circuit.pixel_node[cursor:cursor+len(y)]
        cursor += len(y)
        block = sparse.csr_matrix((mesh.n, circuit.size))
        for dy, dx in np.ndindex(2, 2):
            ids = mesh.owner[2*y+dy, 2*x+dx]
            block += sparse.csr_matrix((.25/counts[col], (ids, col)), shape=block.shape)
        if mesh.quartered is not None:
            # Deliver one quarter of the pixel share to each child.
            a = mesh.quartered
            owner = np.arange(mesh.n, dtype=np.int32)
            owner[a[1:]] = a[0]
            weights = np.ones((mesh.n, 1))
            weights[a] = .25
            block = block[owner].multiply(weights).tocsr()
        pieces.append(block)
    require(cursor == len(circuit.pixel_node), 'DC occupancy mismatch')
    if net.nl > net.n_board:
        pieces.append(sparse.csr_matrix(((net.nl-net.n_board)*mesh.n, circuit.size)))
    matrix = sparse.vstack(pieces, format='csr')
    if circuit.barrels:
        rows, cols = [], []
        for _, via, ids in circuit.barrels:
            cell = mesh.owner[int(via.y/UM), int(via.x/UM)]
            rows.extend(cell+mesh.n*np.arange(len(ids)))
            cols.extend(ids)
        matrix += sparse.csr_matrix((np.ones(len(rows)), (rows, cols)), shape=matrix.shape)
    circuit.mapping = matrix
    if circuit.barrels:
        mapped = NS(mesh=NS(size=mesh.area), links=NS(via_records=net.records), problem=problem)
        circuit.wall = BarrelModel(circuit, mapped)
    matrix = circuit.mapping
    err = float(abs(np.asarray(matrix.sum(axis=0)).ravel()-1).max())
    require(err < 1.e-12 and matrix.data.min() >= 0, 'Nonconservative DC projection')
    report.update(mapping_nnz=int(matrix.nnz), mapping_error=err)


def ports(mesh, net, rows):
    entries = []
    low, high = mesh.bounds[:, :2]*mesh.pitch*1000, mesh.bounds[:, 2:]*mesh.pitch*1000
    for name, layer, x, y, w, h, *_ in rows:
        length = np.minimum(high, [x+w/2, y+h/2])-np.maximum(low, [x-w/2, y-h/2])
        ids = np.flatnonzero(length.min(axis=1) > 1.e-12)
        overlap = length[ids].prod(axis=1)
        require(abs(overlap.sum()-w*h) < 1.e-9, f'Incomplete rectangle {name}')
        # A single sparse column needs two pointers, independent of the number of board nodes.
        entries.append(sparse.csc_matrix((overlap/overlap.sum(), (ids+(layer-1)*mesh.n, np.zeros_like(ids))),
                                         shape=(net.K.shape[0], 1)))
    result = sparse.hstack(entries, format='csc')
    require(abs(np.asarray(result.sum(axis=0))-1).max() <= 1.e-12, 'Unnormalized sources or probes')
    return result


def board_and_circuit(d, report):
    study = v24.Audit(d, report, iterative=True)
    thermal = dict(d, cell=d['electrical']['fine_cell_mm'])
    cfg = d['electrical']
    dc_artwork, artwork = {}, {}
    dc, _ = engine.board(study.dc_input(thermal), artwork=dc_artwork)
    circuit = build_circuit(Topology(dc, dc_artwork, cfg), dict(cfg, _sources=d['sources']))
    p, _ = engine.board(thermal, artwork=artwork)
    study.before_mesh(thermal, circuit, thermal_board=(p, artwork), topology_only=True)
    src = copper.CopperSource.of(p)
    require(abs(src.pix-UM) < 1.e-14 and not p.board.mesh_rings and not p.board.plated_slots
            and not d['copperOnly'] and not p.heatsinks, 'Unsupported thermal fixture')
    report.update(thermal_sha256=v24.fingerprint(*(src.raster(k) for k in range(p.board.layers))),
                  thermal_pixel_mm=.025, conditions=v24.conditions(d), sources_W=sum(r[-1] for r in d['sources']))
    return p, src, circuit


def block_parent(mesh, net, labels, report):
    """Compact adjacent cells for PCG only. Never coarsen the solved equation."""
    # No second owner raster. A key consists of one 0.5 mm macro, one
    # local cell, and, on the fine strip, one of its four quarter locations.
    report['parent_budget'] = v24.check_room('block_search_parents', mesh.n*144+32*1024**2)
    fine = mesh.h == STEPS['fine']
    width = 20*mesh.scale
    x, y = (mesh.bounds[:, :2]//width).T
    macro = y*labels.shape[1]+x
    level = labels.ravel()[macro]
    # Cell centres identify the local coarse cell. For B the centres
    # 1.5,4.5 / 8,12 / 15.5,18.5 lie in the correct 6 / 8 / 6 bins.
    ox, oy = ((mesh.centers % width)*level[:, None]/width).astype(np.int32).T
    if not fine:
        # Pair neighbours in both axes. A+ keeps one aggregate per
        # original 50 um volume, with all four quarters if it was split.
        divisor = np.where(level == 10, 1, 2).astype(np.int32)
        ox, oy = ox//divisor, oy//divisor
    key = (macro*100+oy*10+ox)*4
    if fine and mesh.scale == 2:
        # A 25 um coarse cell has four 12.5 um children. Keep their
        # quarters distinct from the next coarse cell in the 50 um box.
        selected = mesh.bounds[:, 2]-mesh.bounds[:, 0] == 1
        dx, dy = ((mesh.bounds[selected, :2]//2)%2).T
        key[selected] += 2*dy+dx
    unique, inverse = np.unique(key, return_inverse=True)
    groups = len(unique)
    parent = inverse.astype(np.int32, copy=False)
    del key, inverse, unique, macro, level, ox, oy, x, y
    occupancy = np.bincount(parent)
    require(occupancy.min() >= 1 and occupancy.max() <= 4, 'Invalid geometric aggregate')
    if fine:
        require(4*groups == mesh.n, 'Expected four equal children per full-volume aggregate')
        # Each group must span exactly two child widths in both axes.
        # The source tiling already excludes overlaps and gaps.
        for axis in (0, 1):
            low = np.full(groups, mesh.bounds[:, axis+2].max(), dtype=np.int32)
            high = np.zeros(groups, dtype=np.int32)
            np.minimum.at(low, parent, mesh.bounds[:, axis])
            np.maximum.at(high, parent, mesh.bounds[:, axis+2])
            require(np.array_equal((high-low)[parent], 2*(mesh.bounds[:, axis+2]-mesh.bounds[:, axis])),
                    'Invalid 2x2 parent-child match')
    report.update(aggregation='four_children' if fine else 'local_pairs',
                  groups_per_layer=groups, max_group_size=int(occupancy.max()))
    return (np.arange(net.nl, dtype=np.int32)[:, None]*groups+parent).ravel()


def fixed_inputs(d, mesh, net, *, labels=None, report=None):
    powers = np.array([row[-1] for row in d['sources']])
    source = ports(mesh, net, d['sources']) @ powers
    probes = ports(mesh, net, d['probes'])
    require(abs(source.sum()-powers.sum()) < GATES['projection_W'], 'Incorrect MOS input')
    if labels is None:
        owner = (np.arange(net.nl, dtype=np.int32)[:, None]*int(np.prod(mesh.shape)) + mesh.parent).ravel()
    else:
        owner = block_parent(mesh, net, labels, report)
    return NS(powers=powers, source=source, probes=probes, owner=owner)


def cold_trial(d, circuit, mesh, net, report, fixed, solver, current, *, endpoint=None):
    """Cold-start Picard on the entire board, with guarded correction and load feedback."""
    ambient = d['ambient']
    cfg = d['nonlinear']
    powers, source, probes = fixed.powers, fixed.source, fixed.probes
    report.update(max_projection_error_W=0., projections=0, max_unbalanced_flux_W=0.)
    gs = net.ground

    def heat(state, *, accepted=False):
        if accepted and endpoint is not None:
            endpoint.capture(state, None, {}, powered=True)
            q, watts = endpoint.heat, endpoint.last_power
        else:
            q, watts = circuit.load(current, state, ambient)
        error = abs(float(q.sum()-watts))
        require(error <= GATES['projection_W'], 'Joule heat projection failed')
        report['max_projection_error_W'] = max(error, report['max_projection_error_W'])
        report['projections'] += 1
        return q, float(watts)

    def iterate(state, iteration):
        q, watts = heat(state)
        flux = net.correction(state)
        err = abs(float(flux.sum()))
        require(err <= GATES['projection_W'], 'Unbalanced hanging-face correction')
        report['max_unbalanced_flux_W'] = max(err, report['max_unbalanced_flux_W'])
        rhs = source+q+flux
        candidate = solver.solve(rhs, state)
        residual = float(np.linalg.norm(net.K @ candidate-rhs))
        require(residual <= 1.e-10*(1.+np.linalg.norm(rhs)), 'Invalid linear trial')
        if mesh.n > 50000:
            print(f"  {iteration}: {watts:.9f} W, peak {candidate.max()+ambient:.6f} C, "
                  f"max change {abs(state-candidate).max():.3g} K, CG {solver.report['iterations']}", flush=True)
        return dict(theta_new=candidate, powers=np.r_[powers, watts], deferred=flux)

    def converged(state, power, dt, dp, info):
        if dt > cfg['tolT'] or dp > cfg['tolP']:
            return False
        return (abs(gs @ state-power.sum()) <= GATES['balance_W'] and
                abs(net.correction(state)-info['deferred']).max() <= GATES['balance_W'])

    result = solve_steady_picard(np.zeros_like(gs), np.r_[powers, 0.], cfg, ambient, iterate, converged)
    require(result['converged'], f"Picard did not converge: {result['status']}")
    theta = result['theta']
    q, watts = heat(theta, accepted=True)
    final_flux = net.correction(theta)
    delta = abs(final_flux-result['info']['deferred']).max()
    residual = abs(net.K @ theta-source-q-final_flux).max()
    balance = abs(gs @ theta-powers.sum()-watts)
    require(max(balance, residual, delta) <= GATES['balance_W'], 'Final heat balance or deferred residual failed')
    raw = theta.reshape(net.nl, -1)[:net.n_board]
    layer, cell = np.unravel_index(raw.argmax(), raw.shape)
    location = mesh.centers[cell]*mesh.pitch*1000
    report.update(iterations=result['iterations'], max_dT_K=result['max_dT_K'], rel_dP=result['rel_dP'],
                  current_A=current, status=result['status'], limit_C=cfg['tLimitC'], peak_C=float(raw.max()+ambient),
                  hot=dict(layer=int(layer+1), x_mm=float(location[0]), y_mm=float(location[1])),
                  probes_K=(probes.T @ theta).tolist(), copper_W=watts, drop_mV=float(circuit.drop_mv(current)),
                  balance_W=float(balance), residual_W=float(residual), deferred_change_W=float(delta),
                  layers=[dict(index=k+1, mos_W=float(a.sum()), joule_W=float(b.sum()), ambient_W=float(c.sum()))
                          for k, (a, b, c) in enumerate(zip(*(u.reshape(net.nl, -1) for u in (source, q, gs*theta))))])
    return theta, q


def solve_trial(d, circuit, mesh, net, report, labels=None):
    from verify_v24_block_cg import BlockCG
    fixed = fixed_inputs(d, mesh, net, labels=labels, report=report)
    cg = report['linear'] = {}
    gc.collect()
    report['rss_before_cg_bytes'] = memory.process_rss_bytes()
    with closing(BlockCG(net.K, fixed.owner, report=cg)) as solver:
        state, watts = cold_trial(d, circuit, mesh, net, report, fixed, solver, d['electrical']['current_A'])
    return tuple(a.reshape(net.nl, -1)[:net.n_board].copy() for a in (state, watts))


def pilot(directory, tiny=False, **thresholds):
    """Read independently audited uniform 10 A fields only to place block boundaries."""
    from verify_v24_reference import read_case, identity
    from verify_v24_ampacity import check_summary
    rows, fields = {}, {}
    for k in STEPS:
        path = directory / (k+'.npz')
        d = request(k, rated=True, tiny=tiny)
        # An earlier uniform solver may provide indicators for refinement.
        # Its digest is kept in the report. No response enters either solve.
        with np.load(path, allow_pickle=False) as file:
            digest = json.loads(file['metadata'].tobytes())['identity']['solver_sha256']
        expected = identity(k, d, digest)
        rows[k], fields[k] = read_case(path, expected, d, check_summary)
    require(rows['coarse']['identity']['solver_sha256'] == rows['fine']['identity']['solver_sha256'],
            'Pilot pair came from different solvers')
    labels, meta = marks(fields['coarse'], fields['fine'], **thresholds)
    meta.update(pilot_solver_sha256=digest,
                comparison=v24.compare(rows['coarse'], rows['fine'], fields['coarse']['rise_K'], fields['fine']['rise_K']))
    return labels, rows, meta


def grid_size(labels, kind, split=None):
    added = 3*len(split) if split is not None else 0
    count = (int((labels**2).sum())+added)*(20//STEPS[kind])**2
    return count, (2 if kind == 'fine' and added else 1)


def prepare_level(labels, baseline, kind, tiny=False, split=None, *, search=False):
    d = request(kind, rated=not search, tiny=tiny)
    if search:
        # Only the requested operation may differ from the physical pilot.
        rated = request(kind, rated=True, tiny=tiny)
        control = dict(d, electrical=dict(d['electrical'], action='coupled'))
        require(v24.conditions(rated) == baseline['conditions'] and v24.request_digest(control) == v24.request_digest(rated),
                'The search and rated fixtures differ')
        baseline = dict(baseline, conditions=v24.conditions(d))
    start = time.perf_counter()
    report = dict(level=kind, macro_mm=STEPS[kind]*.025, requested_mesh=kind,
                  cell_mm=[STEPS[kind]*.025]*2)
    p, src, circuit = board_and_circuit(d, report)
    for key in ('conditions', 'dc_sha256', 'thermal_sha256', 'thermal_topology', 'sources_W'):
        require(report[key] == baseline[key], f'Changed input {key}')
    report['import_s'] = time.perf_counter()-start
    count, scale = grid_size(labels, kind, split)
    report['assembly_budget'] = v24.check_room('v24_block_assembly', count*7*850+128*1024**2)
    mesh = rectangle_grid(labels, kind, split)
    require(mesh.n == count and mesh.scale == scale, 'Unexpected block count or units')
    report.update(control_volumes=mesh.n, max_neighbor_ratio=mesh.max_ratio,
                  bounds_unit_mm=.025/scale, minimum_spacing_mm=float(mesh.delta.min()*.025/scale))
    print(kind, 'import', round(report['import_s'], 2), 's, assembling', mesh.n, 'cells', flush=True)
    net = assemble(p, mesh, src, report)
    require(abs(report['capacity_J_K']/baseline['capacity_J_K']-1.) < GATES['capacity_relative'],
            'Heat capacity changed relative to uniform calibration')
    map_electrical(circuit, p, mesh, net, report)
    del src, p, mesh.owner, mesh.faces, mesh.tangent_center, mesh.width, mesh.delta, mesh.exposed
    report['assembly_s'] = time.perf_counter()-start-report['import_s']
    print(kind, report['rows'], 'rows,', report['nnz'], 'nnz', flush=True)
    return d, circuit, mesh, net, report


def one_level(labels, baseline, kind, tiny=False, split=None, *, local_groups=False):
    start = time.perf_counter()
    d, circuit, mesh, net, report = prepare_level(labels, baseline, kind, tiny, split)
    state, watts = solve_trial(d, circuit, mesh, net, report, labels if local_groups else None)
    report.update(seconds=time.perf_counter()-start, peak_rss_bytes=memory.peak_rss_bytes())
    return dict(bounds=mesh.bounds, parent=mesh.parent, rise_K=state, joule_W=watts), report


def aligned(values, shape):
    """Area-average a block field onto its original macro grid."""
    bounds = values['bounds']
    weight = (bounds[:, 2:]-bounds[:, :2]).prod(axis=1)
    owner = values['parent']
    areas = np.bincount(owner, weights=weight)
    require(len(areas) == np.prod(shape) and np.all(areas == areas[0]) and areas[0] > 0,
            'Incomplete macro area')
    return np.stack([(np.bincount(owner, weights=plane*weight)/areas).reshape(shape)
                     for plane in values['rise_K']])


def nested_delta(coarse, fine):
    # Check nesting by matching the four expected child rectangles, including B.
    a, b = coarse['bounds'], fine['bounds']
    scale = 2 if b[:, 2].max() == 2*a[:, 2].max() else 1
    if scale == 2:
        a = a*2
    require(np.all((a[:, 2:]-a[:, :2])%2 == 0), 'Mismatched coarse/fine length units')
    middle = (a[:, :2]+a[:, 2:])//2
    expected = np.empty((4, len(a), 4), dtype=np.int32)
    for i, corner in enumerate(np.ndindex((2, 2))):
        expected[i, :, :2] = np.where(corner, middle, a[:, :2])
        expected[i, :, 2:] = np.where(corner, a[:, 2:], middle)
    expected = expected.reshape(-1, 4)
    order1 = np.lexsort(expected[:, :2].T)
    order2 = np.lexsort(b[:, :2].T)
    require(np.array_equal(expected[order1], b[order2]), 'Fine partition does not nest')
    ids = np.empty_like(order1)
    ids[order1] = order2
    field = coarse['rise_K']
    delta = field-fine['rise_K'][:, ids].reshape(len(field), 4, len(a)).mean(axis=1)
    return delta, middle, (a[:, 2:]-a[:, :2]), .025/scale


def nested_metrics(labels, coarse, fine):
    delta, middle, widths, unit_mm = nested_delta(coarse, fine)
    magnitude = abs(delta)
    k, cell = np.unravel_index(magnitude.argmax(), magnitude.shape)
    weights = np.tile(widths.prod(axis=1), len(delta))
    order = magnitude.ravel().argsort()
    idx = np.searchsorted(weights[order].cumsum(), .95*weights.sum())
    report = dict(samples=magnitude.size, maximum_K=float(magnitude.max()), signed_K=float(delta[k, cell]),
                  worst_at=dict(layer=int(k+1), x_mm=float(middle[cell, 0]*unit_mm),
                                y_mm=float(middle[cell, 1]*unit_mm), size_mm=(widths[cell]*unit_mm).tolist()),
                  outside_gate=int((magnitude > GATES['maximum_K']).sum()),
                  outside_gate_xy=int((magnitude.max(axis=0) > GATES['maximum_K']).sum()),
                  area_p95_K=float(magnitude.ravel()[order[idx]]), regions={})
    for name, code in REGIONS.items():
        local = magnitude[:, labels.ravel()[coarse['parent']] == code]
        report['regions'][name] = dict(samples=local.size, maximum_K=float(local.max(initial=0)),
                                       outside_gate=int((local > GATES['maximum_K']).sum()))
    if unit_mm < .025:
        subpixel = np.all(widths == 2, axis=1)
        local = magnitude[:, subpixel]
        report['split_25um'] = dict(samples=local.size, maximum_K=float(local.max(initial=0)),
                                     outside_gate=int((local > GATES['maximum_K']).sum()))
    return report


def follow_up(targets, values, shape):
    """Re-integrate both new fields over each earlier high-error physical area."""
    layer, boxes, old = targets
    if not len(old):
        return dict(samples=0)
    owner = boxes[:, 0]//20+(boxes[:, 1]//20)*shape[1]
    temperatures = []
    for kind in STEPS:
        fields = values[kind]
        bounds = fields['bounds']
        scale = 2 if bounds[:, 2].max() == 40*shape[1] else 1
        extent = 20*scale
        group = bounds[:, 0]//extent+(bounds[:, 1]//extent)*shape[1]
        order = group.argsort()
        offset = np.r_[0, np.bincount(group).cumsum()]
        means = np.empty(len(layer))
        for n, (plane, box, macro) in enumerate(zip(layer, boxes*scale, owner)):
            ids = order[offset[macro]:offset[macro+1]]
            volume = bounds[ids]
            width = np.minimum(box[2:], volume[:, 2:])-np.maximum(box[:2], volume[:, :2])
            area = np.maximum(width, 0).prod(axis=1)
            require(area.sum() == (box[2:]-box[:2]).prod(), 'Incomplete previous control volume')
            means[n] = fields['rise_K'][plane, ids] @ area/area.sum()
        temperatures.append(means)
    new = temperatures[0]-temperatures[1]
    i = int(abs(old).argmax())
    center = (boxes[i, :2]+boxes[i, 2:])*.0125
    return dict(samples=len(old), maximum_K=float(abs(new).max()), p95_K=float(np.percentile(abs(new), 95)),
                previous_outside_gate=int((abs(old) > GATES['maximum_K']).sum()),
                outside_gate=int((abs(new) > GATES['maximum_K']).sum()),
                previous_worst=dict(layer=int(layer[i]+1), x_mm=float(center[0]), y_mm=float(center[1]),
                                    old_signed_K=float(old[i]), new_signed_K=float(new[i])))


def compare(labels, cases, values):
    coarse, fine = values['coarse'], values['fine']
    shape = labels.shape
    macro = v24.compare(cases['coarse'], cases['fine'], aligned(coarse, shape),
                        aligned(fine, (shape[0]*2, shape[1]*2)))
    # v24.compare's optional spatial helper treats every sample as a native cell.
    # On a block grid the exact peak and hotspot are reported in each case.
    macro['spatial']['macro_hotspot'] = macro['spatial'].pop('native_hotspot')
    macro['spatial']['displacement'] = 'Macro cell centres only. See level hot for native peaks.'
    nested = nested_metrics(labels, coarse, fine)
    return dict(macro=macro, nested=nested,
                within_thresholds=all(macro[k] <= GATES[k] for k in ('maximum_K', 'native_peak_K', 'capacity_relative'))
                and nested['maximum_K'] <= GATES['maximum_K'])


def checked_stage(path, labels, expected, d, split=None):
    with np.load(path, allow_pickle=False) as data:
        fields = {k: data[k] for k in ('rise_K', 'joule_W', 'bounds', 'parent')}
        metadata = data['metadata']
        row = json.loads(metadata.tobytes())
        require(v24.fingerprint(metadata, *(fields[k] for k in sorted(fields))) == data['digest'].item(),
                'Damaged block checkpoint')
    kind = expected['kind']
    count, scale = grid_size(labels, kind, split)
    require(row['identity'] == expected and row['level'] == kind and row['status'] == 'converged'
            and row['conditions'] == v24.conditions(d) and row['current_A'] == 10.
            and row['limit_C'] == d['nonlinear']['tLimitC'] and row['peak_C'] < row['limit_C'],
            'Stale or failed nested-block trial')
    require(fields['bounds'].shape == (count, 4) and fields['parent'].shape == (count,)
            and fields['bounds'].dtype == fields['parent'].dtype == np.int32
            and row['control_volumes'] == count and row.get('bounds_unit_mm', .025) == .025/scale
            and fields['parent'].min() == 0 and fields['parent'].max()+1 == labels.size*(20//STEPS[kind])**2
            and np.all(fields['bounds'][:, :2] >= 0) and np.all(fields['bounds'][:, 2:] > fields['bounds'][:, :2])
            and np.array_equal(fields['bounds'][:, 2:].max(axis=0), np.array(labels.shape[::-1])*20*scale)
            and all(fields[k].shape == (len(d['cu']), count) and fields[k].dtype == np.float64
                    and np.isfinite(fields[k]).all() for k in ('rise_K', 'joule_W'))
            and row['peak_C'] == float(fields['rise_K'].max()+d['ambient'])
            and abs(float(fields['joule_W'].sum())-row['copper_W']) <= GATES['projection_W'],
            'Incorrect block trial fields')
    require(row['mapping_error'] <= 1.e-12 and row['symmetry'] <= 1.e-12
            and row['max_neighbor_ratio'] <= 2. and row['max_projection_error_W'] <= GATES['projection_W']
            and max(row[k] for k in ('balance_W', 'residual_W', 'deferred_change_W')) <= GATES['balance_W']
            and row['max_dT_K'] <= d['nonlinear']['tolT'] and row['rel_dP'] <= d['nonlinear']['tolP']
            and row['linear']['solves'] == row['iterations'] == len(row['linear']['history']) and all(
                item['status'] == 0 and item['residual_W'] <= item['limit_W'] for item in row['linear']['history']),
            'Block energy or convergence audit failed')
    return fields, row


def check_fixture(row, base):
    require(all(row[key] == base[key] for key in
                ('thermal_sha256', 'thermal_topology', 'dc_sha256', 'dc_topology', 'sources_W'))
            and abs(row['capacity_J_K']/base['capacity_J_K']-1.) <= GATES['capacity_relative'],
            'Checkpoint geometry, loads or heat capacity differ from the uniform pilot')


def refine_once(directory, labels, baseline, info, tiny, threshold, split, previous):
    """Read two previous complete 10 A solves solely to define geometry."""
    from verify_v24_reference import identity
    digests = set()
    fields = {}
    for kind in STEPS:
        path = directory / ('blocks-'+kind+'.npz')
        d = request(kind, tiny=tiny, rated=True)
        with np.load(path, allow_pickle=False) as file:
            digest = json.loads(file['metadata'].tobytes())['identity']['solver_sha256']
        digests.add(digest)
        expected = dict(identity(kind, d, digest), mask_sha256=info['mask_sha256'],
                        pilot_solver_sha256=info['pilot_solver_sha256'])
        if previous is not None:
            expected.update(mask_sha256=previous['mask_sha256'], refinement=previous)
        fields[kind], row = checked_stage(path, labels, expected, d, split)
        check_fixture(row, baseline[kind])
    require(len(digests) == 1, 'Previous block pair came from different solvers')
    levels, split, targets, detail = refine_regions(labels, fields, threshold=threshold, existing=split)
    if previous is None:
        detail.update(first_solver_sha256=digest, first_mask_sha256=info['mask_sha256'])
    else:
        detail.update(previous=previous, previous_solver_sha256=digest, close_gaps=True,
                      extra_collar=1, split_all_above_K=GATES['maximum_K'])
        require(detail['mask_sha256'] != previous['mask_sha256']
                or detail['split_sha256'] != previous['split_sha256'],
                'No changed control volumes at the available resolution')
    return levels, split, targets, detail


def prior_paths(directory):
    return list(directory) if isinstance(directory, (tuple, list)) else [directory]


def refinement(directory, labels, baseline, info, tiny, threshold):
    """Reconstruct previous markings sequentially, keeping prior refinements."""
    split = previous = None
    sources = prior_paths(directory)
    require(len(set(path.resolve() for path in sources)) == len(sources) > 0, 'Invalid refinement sequence')
    for path in sources:
        labels, split, targets, previous = refine_once(
            path, labels, baseline, info, tiny, threshold, split, previous)
    return labels, split, targets, previous


def study(folder, uniform, report, *, grid=None, tiny=False, refine_from=None, threshold=.8, **thresholds):
    from verify_v24_reference import identity, write_case
    import tempfile
    digest = v24.solver_digest()
    labels, baseline, info = pilot(uniform, tiny=tiny, **thresholds)
    report.update(status='unverified', formal_pass=False, solver_sha256=digest, pilot=info,
                  method='Nested rectangular blocks. Research-only 10 A diagnostic.', levels={})
    split = None
    geometry = dict(mask_sha256=info['mask_sha256'], pilot_solver_sha256=info['pilot_solver_sha256'])
    if refine_from is not None:
        require(not info['density'] and all(folder.resolve() != path.resolve() for path in prior_paths(refine_from)),
                'Refinement needs an A/B/C first pair and a separate output directory')
        labels, split, targets, detail = refinement(refine_from, labels, baseline, info, tiny, threshold)
        report['refinement'] = detail
        geometry.update(mask_sha256=detail['mask_sha256'], refinement=detail)
    folder.mkdir(parents=True, exist_ok=True)
    values = {}
    for kind in ((grid,) if grid else STEPS):
        report['stage'] = kind
        path = folder / ('blocks-'+kind+'.npz')
        d = request(kind, tiny=tiny, rated=True)
        expected = dict(identity(kind, d, digest), **geometry)
        existing = path.is_file()
        if not existing:
            with tempfile.TemporaryDirectory(dir=folder) as tmp:
                candidate = Path(tmp) / path.name
                local = refine_from is not None and len(prior_paths(refine_from)) >= 2
                fields, row = one_level(labels, baseline[kind], kind, tiny, split, local_groups=local)
                require(v24.solver_digest() == digest, 'Solver changed during trial')
                row.update(identity=expected)
                write_case(candidate, row, fields)
                del fields
                checked_stage(candidate, labels, expected, d, split)
                require(not path.exists(), 'Checkpoint appeared during trial')
                candidate.rename(path)
        values[kind], row = checked_stage(path, labels, expected, d, split)
        check_fixture(row, baseline[kind])
        report['levels'][kind] = dict(row, resumed=existing)
        gc.collect()
    if not grid:
        report['comparison'] = compare(labels, report['levels'], values)
        if refine_from is not None:
            name = 'previous_pass_cells' if 'previous' in detail else 'first_pass_cells'
            report['comparison'][name] = follow_up(targets, values, labels.shape)
    require(v24.solver_digest() == digest, 'Solver changed during block study')
    report.update(status='diagnostic_only', stage='complete')


def check_flux():
    """Exact affine patch test across every allowed transition in both axes."""
    from pcbthermal import fvm
    widths = np.array([1, 2, 3, 5, 10, 10, 5, 3, 2, 1], dtype=np.int32)
    labels = np.minimum(widths[:, None], widths[None, :])
    cases = {}
    split = np.array([[45, 46], [42, 42]], dtype=np.int32)
    for kind in STEPS:
        # Includes 25 um coarse and 12.5 um fine control volumes.
        mesh = rectangle_grid(labels, kind, split)
        cases[kind] = dict(bounds=mesh.bounds, parent=mesh.parent, rise_K=np.zeros((1, mesh.n)))
        group = block_parent(mesh, NS(nl=1), labels, {})
        if kind == 'coarse':
            coarse_owner = mesh.owner
        else:
            # Compare the compact aggregate keys to a second, independent
            # full raster on this small fixture.
            x, y = (mesh.bounds[:, :2]//mesh.scale).T
            grouped = coarse_owner[y, x][group.argsort()].reshape(-1, 4)
            require(np.all(np.ptp(grouped, axis=1) == 0)
                    and len(np.unique(grouped)) == len(grouped), 'Wrong four-child aggregation')
        i, j, axis = mesh.faces.T
        g = 2.*mesh.width/(mesh.delta[i, axis]+mesh.delta[j, axis])
        correction = deferred_flux(mesh, g[None, :])
        K = sparse.csr_matrix((np.r_[g, g, -g, -g], (np.r_[i, j, i, j], np.r_[i, j, j, i])),
                              shape=(mesh.n, mesh.n))
        for a in range(2):
            field = mesh.centers[:, a]
            positive = mesh.bounds[:, a+2] == mesh.owner.shape[1-a]*mesh.scale
            negative = mesh.bounds[:, a] == 0
            expected = mesh.delta[:, 1-a]*(positive.astype(int)-negative.astype(int))
            np.testing.assert_allclose(K @ field-correction(field), expected, atol=1.e-11, rtol=0.)
        # With no transitions and no barrels, the original two-layer strip
        # and the block method retain the same laminate and face resistances.
        d = request(kind, rated=True, tiny=True)
        problem, _ = engine.board(d, artwork={})
        problem.vias = []
        uniform = rectangle_grid(np.ones((8, 16), dtype=np.int32), kind)
        original = fvm.Network(problem, *uniform.shape[::-1])
        report = {}
        block = assemble(problem, uniform, copper.CopperSource.of(problem), report)
        require(abs(original.K-block.K).max() <= 1.e-8*abs(original.K).max(),
                'Regular no-via assembly changed')
        np.testing.assert_allclose(original.g_amb.ravel(), block.ground, rtol=1.e-12, atol=1.e-15)
        np.testing.assert_allclose(original.C.sum(), report['capacity_J_K'], rtol=1.e-12, atol=0.)
    # Simulate a newly failed B cell. The next pass must preserve the
    # original 25 um split and also resolve this new area.
    previous = cases['coarse']
    cell = np.flatnonzero(labels.ravel()[previous['parent']] == 3)[0]
    previous['rise_K'][0, cell] = 1.2
    new, divided, _, _ = refine_regions(labels, cases, existing=split)
    require(np.all(new >= labels) and len(divided) > len(split) and
            set(map(tuple, split)).issubset(set(map(tuple, divided))), 'Lost previous local refinement')
    rectangle_grid(new, 'fine', divided)


def check_split():
    """A two-via strip with exactly four selected 50 um volumes at one barrel."""
    d = request('fine', rated=True, tiny=True)
    row = {}
    problem, src, circuit = board_and_circuit(d, row)
    labels = np.full((8, 16), 5, dtype=np.int32)
    labels[3:5, 3:5] = 10
    split = np.array(list(np.ndindex((2, 2))), dtype=np.int32)+39
    fields = {}
    for k in STEPS:
        mesh = rectangle_grid(labels, k, split)
        fields[k] = dict(bounds=mesh.bounds, parent=mesh.parent,
                         rise_K=(mesh.centers*mesh.pitch).T)
    # An affine sampling discrepancy here would indicate mismatched units
    # or ordering of the four fine cells.
    np.testing.assert_allclose(nested_delta(**fields)[0], 0., atol=1.e-17)
    require(mesh.scale == 2 and mesh.quartered.shape == (4, 16), 'Expected all selected quarters')
    fill = copper_fill(mesh, src, problem.board.layers)
    mask = src.raster(0)
    np.testing.assert_allclose(fill[0] @ mesh.area, mask.sum()/255.*UM**2, rtol=1.e-13)
    stack = laminate_stack(problem, mesh, fill, pitch_m=mesh.pitch)
    _, records = wells(problem, mesh, stack)
    net = NS(records=records, nl=len(stack.capacity), n_board=problem.board.layers)
    map_electrical(circuit, problem, mesh, net, row)
    delivered = circuit.mapping @ np.ones(circuit.size)
    local = delivered[:mesh.n][mesh.quartered]
    require(local.max() > 0 and np.allclose(local, local[0], rtol=0., atol=1.e-15) and row['mapping_error'] < 1.e-12,
            'Barrel or foil power did not split equally between quarters')
    require(abs(delivered.sum()-circuit.size) <= 1.e-10, 'Lost DC input on the refined strip')


def self_test():
    import tempfile
    from verify_v24_ampacity import solve
    from verify_v24_reference import identity, write_case
    check_flux()
    check_split()
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        for kind in STEPS:
            d = request(kind, rated=True, tiny=True)
            row = dict(identity=identity(kind, d, v24.solver_digest()))
            values = {}
            values['rise_K'] = solve(d, kind, row, components=values)
            row['status'] = 'complete'
            write_case(root / (kind+'.npz'), row, values)
        out = {}
        study(root, root, out, tiny=True)
        fine, coarse = out['levels']['fine'], out['levels']['coarse']
        require(fine['n_vias'] == coarse['n_vias'] == 2 and coarse['iterations'] > 1
                and coarse['control_volumes']*4 == fine['control_volumes']
                and out['status'] == 'diagnostic_only' and not out['formal_pass']
                and out['comparison']['macro']['maximum_K'] < out['pilot']['comparison']['maximum_K']
                and out['comparison']['macro']['native_peak_K'] < out['pilot']['comparison']['native_peak_K'],
                'No measured benefit on the two-via board')
        study(root, root, out, tiny=True)
        require(all(row['resumed'] for row in out['levels'].values()), 'No stage reuse')
        try:
            study(root, root, {}, tiny=True, density=True)
        except v24.Unverified as exc:
            require('Stale' in str(exc), 'Unexpected checkpoint failure')
        else:
            raise AssertionError('Changed block map accepted old trial')
        # The small board lacks the full-board thermal gradients. Scale only
        # the marking threshold so the worst A cell exercises the second pair.
        threshold = .999*out['comparison']['nested']['regions']['A']['maximum_K']
        new = {}
        study(root/'refined', root, new, tiny=True, refine_from=root, threshold=threshold)
        require(new['refinement']['split_50um'] > 0 and new['comparison']['first_pass_cells']['samples'] > 0
                and new['levels']['fine']['minimum_spacing_mm'] == .0125
                and new['levels']['coarse']['minimum_spacing_mm'] == .025
                and new['levels']['coarse']['control_volumes']*4 == new['levels']['fine']['control_volumes']
                and new['comparison']['macro']['capacity_relative'] <= GATES['capacity_relative']
                and not new['formal_pass'], 'Invalid second pair on the two-via strip')
        study(root/'refined', root, new, tiny=True, refine_from=root, threshold=threshold)
        require(all(row['resumed'] for row in new['levels'].values()), 'No refined stage reuse')
        try:
            study(root/'refined', root, {}, tiny=True, refine_from=root, threshold=threshold*.9)
        except v24.Unverified as exc:
            require('Stale' in str(exc), 'Unexpected refinement checkpoint failure')
        else:
            raise AssertionError('Changed refinement criterion accepted old trial')
        print('Tiny coupled nested-block pair and stage protection passed', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--pilot', type=Path, help='Audited uniform 10 A checkpoints from verify_v24_ampacity.py')
    parser.add_argument('--stages', type=Path, help='Store or reuse audited block trials in this directory')
    parser.add_argument('--grid', choices=STEPS)
    options = parser.add_mutually_exclusive_group()
    options.add_argument('--density', action='store_true', help='Extra split on selected source and high-error blocks')
    options.add_argument('--refine-from', type=Path, nargs='+', help='Complete block pairs, oldest first')
    parser.add_argument('--report', type=Path)
    parser.add_argument('--self-test', action='store_true')
    args = parser.parse_args()
    if args.self_test or len(sys.argv) == 1:
        self_test()
    else:
        if not (args.pilot and args.stages and args.report):
            parser.error('--pilot, --stages and --report are required')
        out = {}
        with args.report.open('x', encoding='utf-8') as stream:
            try:
                study(args.stages, args.pilot, out, grid=args.grid, density=args.density, refine_from=args.refine_from)
            except (v24.Unverified, memory.MemoryGuardError, MemoryError) as exc:
                out.update(status='unverified', formal_pass=False,
                           budget_refused=isinstance(exc, (memory.MemoryGuardError, MemoryError)),
                           reason=str(exc) or type(exc).__name__)
                print(out['reason'], file=sys.stderr)
                sys.exit(2)
            except Exception as exc:
                out.update(status='unverified', formal_pass=False, reason=str(exc))
                raise
            finally:
                json.dump(out, stream, indent=2, allow_nan=False, ensure_ascii=False)
