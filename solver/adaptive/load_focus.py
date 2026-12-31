"""Optional two-level thermal allocation. No change to the electrical graph.

Relax only outside loaded copper and heat paths. The balanced route
merges complete base siblings after construction. Each layer over a
candidate block must be uniformly bare or solid copper
throughout the original raster and agree with its corrected island label.
"""
import math

import numpy as np
from scipy.ndimage import distance_transform_edt, maximum_filter
from scipy.spatial import cKDTree

from pcbthermal import memory


def focus_ratio(fine, pitch):
    """Classify pitch limits consistently after the mm -> m -> mm round trip.

    The result is only for selecting the refinement policy. Pixel overlaps,
    shape alignment and halo distances always use the original dimensions.
    """
    ratio = float(fine)/float(pitch)
    for edge in (2.5, 3., 4.01):
        if abs(ratio - edge) <= 4*math.ulp(edge):
            return edge
    return ratio


def _indices(idx, count, span, start, pitch, length):
    # Include even partial pixels. Raster row zero may start below the PCB.
    lo = np.floor((idx*(span/count)-start)/pitch + 1e-10).astype(np.intp)
    hi = np.ceil(((idx+1)*(span/count)-start)/pitch - 1e-10).astype(np.intp)-1
    if (hi < lo).any() or (hi-lo).max() > 9:
        raise ValueError('热格与原始铜图比例超出保护范围')
    return np.clip(np.minimum(lo[:, None]+np.arange(int((hi-lo).max())+1), hi[:, None]), 0, length-1)


def _include_disk_halo(blocked, seeds, radius):
    """Exact Euclidean dilation. Only seeds within radius can affect a strip."""
    pad = int(np.ceil(radius))
    ny, nx = seeds.shape
    rows = max(pad, 1_000_000 // nx)
    for start in range(0, ny, rows):
        end = min(start + rows, ny)
        lo = max(0, start - pad)
        band = seeds[lo:end + pad]
        if band.any():
            distances = distance_transform_edt(~band)
            blocked[start:end] |= distances[start-lo:end-lo] <= radius
            del distances


def _add_density(member, density, total):
    # pixel_node has the C-order of mask[mask]. Sum planes in that same
    # order without allocating a floating-point (layers, ny, nx) volume.
    pos = 0
    for layer in member.mask:
        count = np.count_nonzero(layer)
        if count:
            total[layer] += density[member.pixel_node[pos:pos+count]]
            pos += count
    if pos != len(member.pixel_node):
        raise ValueError('电网像素与功率映射数量不一致')


def _hot_fraction(member, density, high):
    # Independent per-net P90 for protect_high_loss and net_coarsen.
    total = np.zeros_like(high, dtype=float)
    _add_density(member, density, total)
    positive = total[total > 0]
    if positive.size:
        high |= total >= np.quantile(positive, .9, overwrite_input=True)


def _loaded_core(power, selected, status):
    """Use one threshold for the summed XY loss density, in W/mm²."""
    total = np.zeros_like(selected, dtype=float)
    currents = []
    for member, density in power:
        # The cold solve already includes return shares and branch resistance.
        # Profiles were validated before meshing. Use the envelope of each
        # drive so a delayed pulse is protected even if off at t=0.
        cfg = getattr(member, 'cfg', {})
        amps = float(cfg.get('current_A', 0.)) * max(
            (point['scale'] for point in cfg.get('current_profile', [])), default=1.)
        if not math.isfinite(amps) or amps <= 0.:
            status.update(loss_ranking='all_selected', loss_warning='缺少有效电流，扩大保护至全部所选网络')
            return selected
        currents.append(amps)
        _add_density(member, density * amps**2, total)
    positive = total[total > 0.]
    if not positive.size or not np.isfinite(total).all():
        status.update(loss_ranking='all_selected', loss_warning='无有效冷态铜耗，扩大保护至全部所选网络')
        return selected
    cutoff = float(np.quantile(positive, .9, overwrite_input=True))
    status.update(loss_ranking='board_p90', peak_currents_A=currents, loss_p90_W_mm2=cutoff)
    return total >= cutoff


def high_loss_targets(rt, board, shape, power, status):
    """Limit hot copper and one base-cell ring to the base pitch or finer."""
    if (rt is None or shape is None or not power
            or abs(board.width*1000.-rt.width) > 1.e-9
            or abs(board.height*1000.-rt.height) > 1.e-9
            or any(getattr(getattr(member, 'topology', None), 'raster_topology', None) is not rt
                   or member.mask.shape != rt.foil.shape for member, _ in power)):
        raise ValueError('高铜耗区保护要求电热共用同一板域和原始铜图')
    ny, nx = shape
    # One XY projection per net, then a single summed-area table. Bound
    # temporary gathers on both dense copper and long, thin boards.
    extra = 16*2**20 + 32*rt.ny*rt.nx + 4*nx*ny + 64*(nx+ny)
    if not memory.check_desktop_budget('protect_high_loss', memory.process_rss_bytes()+extra)[0]:
        raise ValueError('高铜耗区投影超出内存预算')
    high = np.zeros((rt.ny, rt.nx), bool)
    for member, density in power:
        if not np.isfinite(density).all():
            raise ValueError('冷态铜耗密度无效')
        _hot_fraction(member, density, high)
    status.update(networks=len(power), power_pixels=int(high.sum()), quantile=.90, halo=1)
    if not status['power_pixels']:
        raise ValueError('没有正的冷态铜耗')

    def spans(n, length, origin, count):
        # Use actual fitted base edges, including the top-anchored raster's
        # fractional bottom row. Ignore exact edge contact, retain slivers.
        edges = (np.arange(n+1)*(length/n)-origin)/rt.pitch
        rounded = np.rint(edges)
        edges = np.where(np.abs(edges-rounded) <= 16*np.finfo(float).eps*count, rounded, edges)
        np.clip(edges, 0, count, out=edges)
        return np.floor(edges[:-1]).astype(np.intp), np.ceil(edges[1:]).astype(np.intp)

    x, u = spans(nx, rt.width, 0., rt.nx)
    y, v = spans(ny, rt.height, rt.y_origin, rt.ny)
    area = np.zeros((rt.ny+1, rt.nx+1), np.int64)
    np.cumsum(high, axis=1, out=area[1:, 1:])
    np.cumsum(area, axis=0, out=area)
    marked = np.empty(shape, bool)
    rows = max(1, (1 << 18)//nx)
    for start in range(0, ny, rows):
        band = slice(start, start+rows)
        bottom, top = y[band, None], v[band, None]
        marked[band] = area[top, u]-area[bottom, u] > area[top, x]-area[bottom, x]
    protected = maximum_filter(marked, size=3, mode='constant')
    status.update(base_cells=int(marked.sum()), protected_cells=int(protected.sum()))
    return protected


def _blocked(rt, net, fine, power, status, *, network_pad=0., power_pad=0., rank_by_load=False):
    blocked = (rt.cut_pixels | rt.unresolved_mask).any(axis=0)
    bx, by = rt.blocked_x.any(axis=0), rt.blocked_y.any(axis=0)
    blocked[:, :-1] |= bx
    blocked[:, 1:] |= bx
    blocked[:-1] |= by
    blocked[1:] |= by
    # All selected branches count, even when cold current rounds to zero.
    # This also covers both sides of every electrical contact.
    # Circular physical buffers, enlarged by both pixel half-diagonals.
    selected = net.any(axis=0)
    _include_disk_halo(blocked, selected, max(network_pad, 2*fine)/rt.pitch + np.sqrt(2.))
    status['network_pixels'] = int(selected.sum())
    if rank_by_load:
        high = _loaded_core(power, selected, status)
    else:
        high = np.zeros_like(blocked)
        for member, density in power:
            _hot_fraction(member, density, high)
    del selected
    if high.any():
        _include_disk_halo(blocked, high, max(power_pad, 8*fine)/rt.pitch + np.sqrt(2.))
    status.update(power_pixels=int(high.sum()), protected_pixels=int(blocked.sum()))
    return blocked


def _protect(problem, contacts, hot, fine, data, *, via_pad=0., protect_span=False):
    groups = {}
    for via in problem.vias:
        radius = max(fine, via.diameter*500. + max(.5*fine, via_pad))
        groups.setdefault(radius, []).append((via.x*1000., via.y*1000.))
    if len(hot):
        groups.setdefault(4*fine, []).extend(np.asarray(hot)*1000.)
    points = [(radius, cKDTree(coords)) for radius, coords in groups.items()]
    boxes = [(np.asarray(lo)*1000.-4*fine, np.asarray(hi)*1000.+4*fine) for lo, hi in contacts]
    # The engine assembles unit power columns. Actual device W are in
    # sources, not h.power. Retain each footprint even at zero initial W.
    flux = {name: watt/(w*h) for name, _, _, _, w, h, watt in data.get('sources', [])}
    maximum = max(flux.values(), default=0.)
    for h in problem.heaters:
        weight = np.sqrt(flux.get(h.name, 0.)/maximum) if maximum > 0. else 0.
        pad = (4 + 4*weight)*fine
        low, high = h.polygon.min(axis=0)*1000., h.polygon.max(axis=0)*1000.
        if protect_span:
            # Even uniformly bare cells can have steep gradients beside a
            # large pad. Preserve at least its full long side in every
            # direction, including contact at the limit after mm rounding.
            pad = max(pad, float((high-low).max())) + 1.e-9
        boxes.append((low-pad, high+pad))
    for _, _, x, y, w, h in data.get('probes', []):
        half = .5*np.array([w, h])+2*fine
        boxes.append((np.array([x, y])-half, np.array([x, y])+half))
    return points, boxes


def _uniform(rt, blocked, y, x, ny, nx, *, pad=0):
    rows = _indices(y, ny, rt.height, rt.y_origin, rt.pitch, rt.ny)[:, :, None]
    cols = _indices(x, nx, rt.width, 0., rt.pitch, rt.nx)[:, None, :]
    if pad:
        # Check material on both sides of the parent boundary. Include the
        # same number of native pixels even on a fractional-pixel alignment.
        offsets = np.arange(1, pad+1)
        rows = np.concatenate((rows[:, :1]-offsets[:, None], rows, rows[:, -1:]+offsets[:, None]), 1)
        cols = np.concatenate((cols[:, :, :1]-offsets, cols, cols[:, :, -1:]+offsets), 2)
    ok = ~blocked[rows, cols].any((1, 2))
    for k in range(rt.layers):
        raw, labels = rt.raw[k][rows, cols], rt.labels[k][rows, cols]
        label = labels[:, 0, 0]
        bare = (raw == 0).all((1, 2)) & (label == 0)
        copper = (raw == 255).all((1, 2)) & (label > 0)
        ok &= (bare | copper) & (labels == label[:, None, None]).all((1, 2))
    return ok


def plan(rt, targets, problem, fine, circuit, contacts, hot, status, power, data, max_level,
         *, keep_native=None, balanced=False):
    """Return quadrant targets, or a base-parent eligibility mask for post-balance merging."""
    if (rt is None or not hasattr(circuit, 'mask') or circuit.mask.shape != rt.foil.shape
            or not np.any(circuit.mask)
            or getattr(circuit.topology, 'raster_topology', None) is not rt):
        raise ValueError('仅支持共用原始铜图的双级电热细化')
    ratio = focus_ratio(fine, rt.pitch)
    if balanced:
        ny, nx = targets.shape
        if max_level != 2:
            raise ValueError('平衡后合并要求普通细化等级 max_level=2')
        if not 2.5 <= ratio < 3.:
            raise ValueError(f'基础热格与铜图像素边长比为 {ratio}，平衡后合并要求 2.5 ≤ 比值 < 3')
        if (abs(rt.y_origin) > 1.e-9
                or abs(rt.nx*rt.pitch-rt.width) > 1.e-9
                or abs(problem.board.height*1000.-rt.height) > 1.e-9
                or abs(problem.board.width*1000.-rt.width) > 1.e-9
                or abs(ny*fine-rt.height) > 1.e-9 or abs(nx*fine-rt.width) > 1.e-9):
            raise ValueError('平衡后合并要求铜图和基础热格均与板面对齐')
    elif not 3. <= ratio <= 4.01:
        raise ValueError(f'基础热格与铜图像素边长比为 {ratio}，普通工况分区要求 3 至 4.01，保留原智能网格')
    if not np.any(targets == 2):
        raise ValueError('没有二级铜图细化')
    extra = 64*2**20 + rt.foil.size*16 + rt.nx*rt.ny*64 + targets.size*24
    if not memory.check_desktop_budget('load_focus', memory.process_rss_bytes()+extra)[0]:
        raise ValueError('工况分区内存不足')
    blocked = _blocked(rt, circuit.mask, fine, power, status, rank_by_load=True)
    if balanced:
        from pcbthermal.viawell import rim_sampling
        # Protect at least two base pitches beyond each drill and the entire
        # copper continuity ray used for its thermal connection.
        via_pad = max(2*fine, rt.pitch*rim_sampling(rt.pitch*.001)[1])
        status['via_halo_mm'] = via_pad
        points, boxes = _protect(problem, contacts, hot, fine, data, via_pad=via_pad, protect_span=True)
    else:
        points, boxes = _protect(problem, contacts, hot, fine, data)
    # The outer board, routed openings and manual polygons keep the original
    # criterion. Only the post-balance route can preserve cut cells exactly.
    guarded = None
    rings = problem.board.rings()
    if rings:
        from pcbthermal.geometry import board_region
        import shapely
        shape = board_region(rings)
        if balanced:
            outer = shapely.Polygon(rings[0])
            slots = problem.board.plated_slots
            if (not shape.is_valid or not outer.equals(outer.convex_hull)
                    or len(rings) != 1+len(slots)
                    or any(len(slot.path) != 2 or not np.array_equal(slot.ring, ring)
                           for slot, ring in zip(slots, rings[1:]))):
                raise ValueError('平衡后合并仅支持凸板框及已核对的直镀槽')
            guarded = shape
            shapely.prepare(guarded)
        elif not shape.equals(shapely.box(0., 0., problem.board.width, problem.board.height)):
            raise ValueError('异形板或开槽板沿用原网格')
    # The old forest also splits nominally unmarked neighbours of each
    # fully refined parent for 2:1 balance. Protect those induced splits
    # by exactly the same rules as explicit level-one requests.
    targets = targets.copy()
    fine_cells = targets == 2
    adjacent = np.zeros_like(fine_cells)
    adjacent[1:] |= fine_cells[:-1]
    adjacent[:-1] |= fine_cells[1:]
    adjacent[:, 1:] |= fine_cells[:, :-1]
    adjacent[:, :-1] |= fine_cells[:, 1:]
    targets[adjacent & (targets == 0)] = 1
    level1 = (targets > 0).astype(np.int8)
    level1[targets == 0] = -1
    for level in (0, 1, 2):
        chosen = targets == level
        if level == 0:
            # Only complete two-by-two groups of unrequested base cells.
            nr, nc = np.array(targets.shape)//2
            chosen = chosen[:2*nr, :2*nc].reshape(nr, 2, nc, 2).all((1, 3))
            result = np.full_like(chosen, -1, dtype=np.int8)
        elif level == 1:
            result = level1
        else:
            result = level1.repeat(2, 0).repeat(2, 1)
            chosen = chosen.repeat(2, 0).repeat(2, 1)
            result[chosen] = 2
        ny, nx = result.shape
        if level == 0:
            # Last row / column need not form complete parent groups.
            ny, nx = targets.shape[0]/2, targets.shape[1]/2
        dy, dx = rt.height/ny, rt.width/nx
        all_y, all_x = np.nonzero(chosen)
        for start in range(0, len(all_y), 4096):
            y, x = all_y[start:start+4096], all_x[start:start+4096]
            coords = np.column_stack(((x+.5)*dx, (y+.5)*dy))
            ok = (x > 0) & (x < nx-1) & (y > 0) & (y < ny-1)
            # Keep all four quadrants at the native pitch, including the
            # uniform halo on either side of a protected copper edge.
            if level == 2 and keep_native is not None:
                ok &= ~keep_native[y//2, x//2]
            for radius, tree in points:
                # Test the full rectangular leaf against the protected disk.
                # If multiple centres are close, keep it unconditionally.
                dist, ids = tree.query(coords, k=2)
                gap = np.maximum(0., np.abs(coords-tree.data[ids[:, 0]])-[dx/2, dy/2])
                ok &= ((gap*gap).sum(1) > radius**2) & (dist[:, 1] > radius + .5*np.hypot(dx, dy))
            for low, high in boxes:
                ok &= ((coords < low-[dx/2, dy/2]) | (coords > high+[dx/2, dy/2])).any(axis=1)
            if balanced:
                # A partial last group may be just one base cell wide.
                ok &= (x < int(nx)-1) & (y < int(ny)-1)
            if guarded is not None:
                # Entire parent plus two base pitches must clear every wall.
                half = np.array([dx, dy])/2 + 2*fine
                rects = shapely.box(*((coords-half)*.001).T, *((coords+half)*.001).T)
                ok &= shapely.contains_properly(guarded, rects)
            if ok.any():
                ok[ok] = _uniform(rt, blocked, y[ok], x[ok], ny, nx, pad=2 if balanced else 0)
            result[y[ok], x[ok]] -= 1
        if balanced:
            # Only unrequested 2x2 base groups. Keep all R1-R4 and induced
            # fine splits intact, including any uniform quadrants around them.
            status.update(method='balanced_siblings', source_guard='long_side',
                          network_halo_mm=2*fine, power_halo_mm=8*fine,
                          edge_halo_mm=2*rt.pitch, boundary_halo_mm=2*fine, merged_pitch_mm=2*fine,
                          networks=len(power), sources=len(problem.heaters), probes=len(data.get('probes', [])),
                          hotspots=len(hot), vias=len(problem.vias), plated_slots=len(problem.board.plated_slots))
            return result == -2
        if level == 0:
            level1[:2*nr, :2*nc][result.repeat(2,0).repeat(2,1) == -2] = -2
        status['relaxed_level_'+str(level)] = int((result[chosen] == (-2 if level == 0 else level-1)).sum())
    # A former level-one leaf can also have required its neighbour to
    # stay at the base pitch. Do not silently merge that neighbour.
    induced = maximum_filter(targets > 0, footprint=np.array([[0,1,0],[1,1,1],[0,1,0]]))
    if max_level > 1:
        result[result == -2] = -1
        status['relaxed_level_0'] = 0
    result[(result == -1) & induced.repeat(2,0).repeat(2,1)] = 0
    active = any(status[f'relaxed_level_{level}'] for level in (0, 1, 2))
    status.update(active=active, network_halo_mm=2*fine, power_halo_mm=8*fine,
                  networks=len(power), sources=len(problem.heaters), probes=len(data.get('probes', [])))
    if not active:
        status['reason'] = '没有满足保护条件的均匀区域可放松，沿用原网格'
        return None
    return result


def merge_balanced(mesh, eligible, status):
    """Contract only four complete base siblings on the already balanced mesh.

    No neighbour is split or regrouped to enable a merge. All affected faces
    must be open, so duplicate half-faces become one full face. The cut-cell
    and slot-wall records outside these groups keep their original values.
    """
    side = mesh.base_size
    n = len(mesh.size)
    h, w = eligible.shape
    ids = np.flatnonzero(mesh.size == side)
    x, y = mesh.origin[ids].T // side
    take = (x < 2*w) & (y < 2*h)
    lookup = np.full((2*h, 2*w), -1, np.intp)
    lookup[y[take], x[take]] = ids[take]
    groups = lookup.reshape(h, 2, w, 2).transpose(0, 2, 1, 3)[eligible].reshape(-1, 4)
    groups = groups[(groups >= 0).all(axis=1)]
    status.update(before_leaves=n, eligible_groups=len(groups))

    # Faces put the larger leaf first. A smaller neighbour anywhere on a
    # parent's four sides would violate 2:1 after contraction.
    i, j, _ = mesh.faces.T
    blocked = np.zeros(n, bool)
    blocked[i[mesh.size[i] > mesh.size[j]]] = True
    if mesh.cover is not None:
        blocked |= (mesh.cover != 1.) | (mesh.edge_length != 0.)
        blocked[mesh.faces[mesh.face_aperture != 1., :2]] = True
        blocked[mesh.omitted_faces[:, :2]] = True
    groups = groups[~blocked[groups].any(axis=1)]
    if not len(groups):
        raise ValueError('无满足材料、保护区及相邻网格 2:1 要求的完整基础格组')
    leaders = groups[:, 0]
    if not (mesh.copper[:, groups] == mesh.copper[:, leaders, None]).all():
        raise ValueError('候选格材料不一致')
    result, _ = contract_siblings(mesh, groups)
    status.update(after_leaves=len(result.size), relaxed_level_0=len(groups), relaxed_level_1=0, relaxed_level_2=0)
    return result


def contract_siblings(mesh, groups):
    """Contract disjoint, pre-checked groups with the SW child first.

    All changed faces must be fully open. The caller supplies the material
    rule for each resulting parent and validates the final topology.
    """
    from dataclasses import replace

    n = len(mesh.size)
    i, j, _ = mesh.faces.T
    leaders = groups[:, 0]
    size = mesh.size.copy()
    size[leaders] *= 2
    keep = np.ones(n, bool)
    keep[groups[:, 1:]] = False
    index = np.cumsum(keep)-1
    index[groups] = index[leaders, None]
    size = size[keep]

    # Retain the orientation and order of untouched faces. Canonicalize and
    # deduplicate only those touching a changed leaf.
    touched = np.zeros(n, bool)
    touched[groups] = True
    changed = touched[i] | touched[j]
    other = mesh.faces[~changed].copy()
    other[:, :2] = index[other[:, :2]]
    a, b = index[i[changed]], index[j[changed]]
    axis = mesh.faces[changed, 2]
    swap = (size[a] < size[b]) | ((size[a] == size[b]) & (a > b))
    local = np.column_stack((np.where(swap, b, a), np.where(swap, a, b), axis))
    local = np.unique(local[a != b], axis=0)
    cut = {}
    if mesh.cover is not None:
        omitted = mesh.omitted_faces.copy()
        omitted[:, :2] = index[omitted[:, :2]]
        cut.update(cover=mesh.cover[keep], edge_length=mesh.edge_length[keep], omitted_faces=omitted,
                   face_aperture=np.r_[mesh.face_aperture[~changed], np.ones(len(local))])
    result = replace(mesh, origin=mesh.origin[keep], size=size, copper=mesh.copper[:, keep],
                     faces=np.vstack((other, local)), **cut)
    if not np.isclose(result.area.sum(), mesh.area.sum(), rtol=1.e-12, atol=0.):
        raise ValueError('合并后板材面积不守恒')
    return result, index[leaders]
