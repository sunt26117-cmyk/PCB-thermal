"""Opt-in Gerber resampling for a shared, fully coupled thermal forest.

Keep DC at its original resolution. Store coverage and connectivity on a
registered integer lattice, never a board-sized floating point thermal field.
"""
import copy
import hashlib
import math

import numpy as np
from scipy.ndimage import binary_dilation

from pcbthermal import copper, memory
from pcbthermal.gerber.raster import Window, rasterize
from pcbthermal.raster_topology import RasterTopology
from electrical.thermal_registration import check_connectivity
from .quadtree import Mesh, _split_pyramid, _raster_faces, _raster_leaves, validate_mesh_topology


class PatchUnavailable(ValueError):
    pass


def _require(ok, reason):
    if not ok:
        raise PatchUnavailable(reason)


def windows(sources, nx, ny, pitch, halo, scale=4, thickness_mm=0.):
    """Aligned half-open boxes, padded by a coarse cell plus the halo."""
    result = set()
    margin = max((halo+1)*4, math.ceil(.75*thickness_mm/pitch))
    for _, _, x, y, w, h, power in sources:
        if power <= 0:
            continue
        lo = np.floor((np.array([x, y])-.5*np.array([w, h]))/pitch).astype(int)-margin
        hi = np.ceil((np.array([x, y])+.5*np.array([w, h]))/pitch).astype(int)+margin
        x0, y0 = np.maximum(lo, 0)
        x1, y1 = np.minimum(hi, [nx, ny])
        if x1 > x0 and y1 > y0:
            result.add(tuple(int(i)*scale for i in (x0, y0, x1, y1)))
    return sorted(result)


def sample(parent, artwork, boxes, scale=4):
    """Rasterize with a guard band. Only write disjoint physical pixels once."""
    pitch = parent.pitch/scale
    left, _, _, top = artwork['board_box_mm']
    ny, nx = parent.ny*scale, parent.nx*scale
    raw = parent.raw.repeat(scale, axis=1).repeat(scale, axis=2)
    sampled = np.zeros((ny, nx), bool)
    for x0, y0, x1, y1 in boxes:
        guard = 32
        win = Window(x_left=left+(x0-guard)*pitch, y_top=top-(ny-y1-guard)*pitch,
                     width=(x1-x0+2*guard)*pitch, height=(y1-y0+2*guard)*pitch)
        overlap = sampled[y0:y1, x0:x1]
        for k, layer in enumerate(artwork['gerber_layers']):
            block = rasterize(layer, win, pitch, supersample=4)[::-1, :]
            block = block[guard:-guard, guard:-guard]
            dest = raw[k, y0:y1, x0:x1]
            _require(block.shape == dest.shape, 'Gerber patch shape mismatch')
            _require(np.array_equal(dest[overlap], block[overlap]), 'Inconsistent overlapping samples')
            dest[~overlap] = block[~overlap]
        overlap[:] = True
    return raw, sampled


def _background(mesh, shape, scale):
    """Transfer the previous size constraints in physical space."""
    ny, nx = shape
    sy, sx = mesh.shape
    # Nearest dyadic level in the new lattice. For non-divisible outlines
    # take the minimum over every overlapping old pixel, not a point sample.
    ratio = min(ny/sy, nx/sx)
    old = np.empty(mesh.shape, dtype=np.uint8)
    for size in np.unique(mesh.size):
        x, y = mesh.origin[mesh.size == size].T
        for dy in range(size):
            for dx in range(size):
                old[y+dy, x+dx] = 1 << min(7, max(0, math.floor(math.log2(ratio*size)+1.e-12)))
    if (ny, nx) == (sy*scale, sx*scale):
        return old.repeat(scale, 0).repeat(scale, 1)
    _require(ratio >= 1., 'Cannot preserve previous mesh size')
    for axis, n in enumerate((ny, nx)):
        length = old.shape[axis]
        low = np.arange(n)*length
        old = np.minimum(np.take(old, low//n, axis=axis),
                         np.take(old, (low+length-1)//n, axis=axis))
    return old


def targets(mesh, topology, sampled, boxes, dense, halo, scale, sources):
    target = _background(mesh, sampled.shape, scale)
    target[sampled] = np.minimum(target[sampled], max(1, scale//2) if dense else scale)
    for x0, y0, x1, y1 in boxes:
        # Compare both sides of a transition including the mosaic seam.
        a, b = max(x0-1, 0), max(y0-1, 0)
        c, d = min(x1+1, topology.nx), min(y1+1, topology.ny)
        local = topology.labels[:, b:d, a:c]
        edge = np.zeros(local.shape, bool)
        for axis in (0, 1):
            diff = np.diff(local, axis=1+axis) != 0
            blocked = (topology.blocked_y[:, b:d-1, a:c] if axis == 0
                       else topology.blocked_x[:, b:d, a:c-1])
            diff |= blocked
            view = np.moveaxis(edge, axis+1, 0)
            diff = np.moveaxis(diff, axis+1, 0)
            view[:-1] |= diff
            view[1:] |= diff
        # Refine all layers at least once around material transitions.
        # Reserve finest splits for the heated layers, through-board cuts
        # and multi-island features. Combine overlapping demands by minimum.
        region = target[b:d, a:c]
        transition = edge.any(0)
        # A covered face can be metal on just one side. Keep the nearest
        # substrate neighbours as well, so a coarse FR-4 leaf cannot average
        # away the temperature gradient immediately beside the trace.
        band = binary_dilation(transition, iterations=scale) if halo > 1 else transition
        region[band] = np.minimum(region[band], max(1, scale//2))
        hot = np.zeros_like(transition)
        for _, layer, x, y, w, h, power in sources:
            if power <= 0:
                continue
            # A single-ring request protects the immediate contact. The
            # second ring follows copper edges into the spreading region.
            pad = (halo+1)*scale*(4 if halo > 1 else 1)
            lo = np.floor((np.array([x, y])-[w/2, h/2])/topology.pitch).astype(int)-pad
            hi = np.ceil((np.array([x, y])+[w/2, h/2])/topology.pitch).astype(int)+pad
            ax, ay = np.maximum([a, b], lo)
            cx, cy = np.minimum([c, d], hi)
            if ax < cx and ay < cy:
                roi = np.s_[ay-b:cy-b, ax-a:cx-a]
                k = int(layer)-1
                heated_edge = edge[k][roi]
                hot[roi] |= heated_edge
                # Heat on dielectric has no foil to spread laterally.
                # Protect one more input pixel on the insulating side,
                # including where an edge runs past the heater footprint.
                if halo > 1 and heated_edge.any():
                    hot[roi] |= (local[k][roi] == 0) & binary_dilation(heated_edge, iterations=scale)
                # A small contact entirely in uniform copper still needs
                # multiple cells across its width to resolve heat spreading.
                if min(w, h) < 4*scale*topology.pitch:
                    shrink = pad-(halo+1)*scale
                    fx, fy = np.maximum([ax, ay], lo+shrink)
                    ex, ey = np.minimum([cx, cy], hi-shrink)
                    if fx < ex and fy < ey:
                        hot[fy-b:ey-b, fx-a:ex-a] = True
        # A blocked face or a narrow one-pixel notch cannot be coarsened
        # into one conducting leaf even when it is on an unheated layer.
        for axis in (0, 1):
            plane = np.moveaxis(local, axis+1, 1)
            gap = ((plane[:, :-2] > 0) & (plane[:, 1:-1] == 0) & (plane[:, 2:] > 0)).any(0)
            np.moveaxis(hot, axis, 0)[1:-1] |= gap
        # Unheated layers may carry the return path through the laminate.
        # Resolve both sides of each such face, but no deep halo there.
        if halo > 1:
            region[binary_dilation(transition)] = 1
        hot |= topology.cut_pixels[:, b:d, a:c].any(0)
        hot[:-1] |= topology.blocked_y[:, b:d-1, a:c].any(0)
        hot[:, :-1] |= topology.blocked_x[:, b:d, a:c-1].any(0)
        region[binary_dilation(hot, iterations=halo+(1 if dense else 0))] = 1
    return target


def _compact(rt):
    """Keep exact labels. Empty cut planes can share a read-only scalar."""
    largest = int(rt.labels.max())
    if largest < np.iinfo(np.uint16).max:
        # residual_multi_island reserves the largest label as a sentinel.
        rt.labels = rt.labels.astype(np.uint8 if largest < 255 else np.uint16)
    count = rt.labels.nbytes + rt.raw.nbytes + rt.foil.nbytes
    for key in ('blocked_x', 'blocked_y', 'cut_blocked_x', 'cut_blocked_y',
                'unresolved_mask', 'cut_pixels'):
        array = getattr(rt, key)
        if array.any():
            count += array.nbytes
        else:
            setattr(rt, key, np.broadcast_to(False, array.shape))
    return count


def upgrade(problem, d, mesh, circuit, artwork, max_leaves, status, patch_hot=()):
    cfg = d['adaptive_mesh']
    p = mesh.raster_topology
    board = problem.board
    halo = cfg.get('halo', 2)
    _require(d['runMode'] == 'steady' and not d.get('ecu') and not d.get('heatsinkBlocks')
             and (d.get('environment') or {}).get('mode', 'bare') == 'bare'
             and not hasattr(circuit, 'members')
             and not d['electrical'].get('save_stage_data'),
             '仅支持单网裸板稳态，请关闭阶段归档')
    _require(p is not None and p.has_vector and artwork.get('gerber_layers') and
             not board.mesh_rings and not board.plated_slots and not artwork.get('non_plated')
             and mesh.cover is None and not mesh.cut_copper and len(p.source_layers) == board.layers,
             '需要完整矩形 Gerber，暂不支持裁切板和槽')
    _require(abs(p.y_origin) < 1e-9 and abs(p.nx*p.pitch-p.width) < 1e-9
             and p is circuit.topology.raster_topology, '需要边界对齐的共用铜图')
    models = (d.get('nonlinear') or {}).get('powerModels') or {}
    active = [r for r in d['sources'] if r[-1] > 0]
    for row in d['sources']:
        model = models.get(row[0])
        if row[-1] == 0 and model and model.get('enabled', True):
            # Potentially active in a later iteration, never replace d's power.
            active.append((*row[:-1], 1.))
    status.update(device_sources=len(active), joule_regions=len(patch_hot))
    # A distributed hot net may touch thousands of bins. Never build a
    # quadratic set of overlapping windows in this case.
    _require(len(patch_hot) <= 128, '电流热点分布过密，保留原工况网格')
    active.extend(patch_hot)
    _require(active, '没有正功耗器件或局部电流热点')
    # Thickness controls lateral spread, while small contacts or narrow
    # traces demand at least four samples across the smallest feature.
    features = [min(w, h) for _, _, _, _, w, h, _ in active]
    features += [v.diameter*1000 for v in problem.vias if v.diameter > 0]
    features += [t for layer in artwork['gerber_layers'] if (t := layer.thinnest_feature_mm())]
    thickness = board.total_thickness()*1000
    desired = min(min(features)/4, thickness/48)
    status.update(target_mm=desired, skipped=[])
    for scale in (4, 2):
        if scale == 4 and p.pitch/2 <= desired:
            continue
        plane = p.nx*p.ny*scale**2
        reserve = (18*board.layers+96)*plane
        if plane <= 2**24 and memory.check_desktop_budget(
                'source_patch', memory.process_rss_bytes()+reserve)[0]:
            break
        status['skipped'].append(dict(scale=scale, reason='topology_budget'))
    else:
        raise PatchUnavailable('局部细化预处理预算不足')
    boxes = windows(active, p.nx, p.ny, p.pitch, halo, scale, thickness)
    _require(boxes, '无有效热源窗口')
    raw, sampled = sample(p, artwork, boxes, scale)
    status.update(artwork_sha256=hashlib.sha256(raw).hexdigest(),
                  windows=len(boxes), scale=scale, sampled_mm2=float(sampled.sum()*(p.pitch/scale)**2))
    upgraded = copy.copy(problem)
    upgraded.imported = copper.imported_from_rasters(raw[:, ::-1], p.pitch/scale,
                                                      mapping=problem.imported.mapping)
    del raw
    rt = RasterTopology(upgraded, artwork, inherited=(p, sampled))
    status['registration'] = check_connectivity(circuit, rt, _require, scales=(scale,))
    dense = cfg.get('source_patch_dense') is True
    root = min(128, int(mesh.root_size)*scale)
    shape = sampled.shape
    status['dense'] = dense
    # Reserve the additional resident array storage before selecting any leaves.
    # Include packed and unpacked artwork as well as the immutable topology.
    extra = _compact(rt) + plane*(board.layers+2)
    extra += sum(len(entry['mask']['data']) for entry in upgraded.imported.layers)
    leaf_budget = max_leaves(extra)
    status.update(max_leaves=leaf_budget, extra_bytes=extra)
    _require(leaf_budget > 0, '精细热铜图占用超过可用预算')
    for rings in range(halo, 0, -1):
        target = targets(mesh, rt, sampled, boxes, dense, rings, scale, active)
        levels, count = _split_pyramid(target, root, None)
        del target
        if count <= leaf_budget:
            break
        status['skipped'].append(dict(halo=rings, leaves=int(count), reason='mesh_budget'))
        del levels
    else:
        raise PatchUnavailable('热源窗口平衡加密超出内存预算')
    status['halo'] = rings
    pitch = np.full(2, rt.pitch*1.e-3)
    masks = {k: rt.foil[k, ::-1] for k in rt.source_layers}
    cells, cu = _raster_leaves(shape, levels, count, pitch, board, rt.source, masks)
    del levels
    cells, cu, faces = _raster_faces(shape, root, cells, cu)
    result = Mesh(shape, pitch, cells[:, :2], cells[:, 2], cu, faces, {},
                  extra_level=mesh.extra_level+int(math.log2(scale)), base_size=mesh.base_size*scale,
                  root_size=root, raster_topology=rt)
    validate_mesh_topology(result, full_rectangle=True)
    result.residual_multi_island = rt.residual_multi_island(result)
    _require(not result.residual_multi_island, '局部细化后仍有多铜岛混叠')
    result.source_edge_mask = sampled[::scale, ::scale].copy()
    result.patch_scale = scale
    result.patch_status = status
    # Preserve the original contact law outside the resampled tiles. Only
    # wholly exterior stencils may read the former, coarse anti-alias bytes.
    result.contact_parent = p
    result.parent_edge_mask = getattr(mesh, 'source_edge_mask', None)
    if hasattr(mesh, 'source_edge_detail'):
        result.source_edge_detail = mesh.source_edge_detail
    status.update(active=True, native_mm=rt.pitch, coarse_mm=p.pitch, leaves=int(count),
                  original_leaves=len(mesh.size), extra_bytes=extra)
    return upgraded, result, extra
