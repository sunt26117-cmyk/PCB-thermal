"""Optional two-level thermal allocation. No change to the electrical graph.

Only relax extra raster splits outside loaded copper and heat paths. A
block can be relaxed only if each layer is uniformly bare or solid copper
throughout the original raster and agrees with its corrected island label.
"""
import numpy as np
from scipy.ndimage import distance_transform_edt, maximum_filter
from scipy.spatial import cKDTree

from pcbthermal import memory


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


def _hot_fraction(member, density, high):
    # pixel_node has the C-order of mask[mask]. Sum planes in that same
    # order without allocating a floating-point (layers, ny, nx) volume.
    total = np.zeros_like(high, dtype=float)
    pos = 0
    for layer in member.mask:
        count = np.count_nonzero(layer)
        if count:
            total[layer] += density[member.pixel_node[pos:pos+count]]
            pos += count
    if pos != len(member.pixel_node):
        raise ValueError('电网像素与功率映射数量不一致')
    positive = total[total > 0]
    if positive.size:
        high |= total >= np.quantile(positive, .9, overwrite_input=True)


def _blocked(rt, net, fine, power):
    blocked = (rt.cut_pixels | rt.unresolved_mask).any(axis=0)
    bx, by = rt.blocked_x.any(axis=0), rt.blocked_y.any(axis=0)
    blocked[:, :-1] |= bx
    blocked[:, 1:] |= bx
    blocked[:-1] |= by
    blocked[1:] |= by
    # All selected branches count, even when cold current rounds to zero.
    # This also covers both sides of every electrical contact.
    # Circular physical buffers, enlarged by both pixel half-diagonals.
    _include_disk_halo(blocked, net.any(axis=0), 2*fine/rt.pitch + np.sqrt(2.))
    high = np.zeros_like(blocked)
    for member, density in power:
        # Scatter the pre-existing 1 A solve back to its original pixels.
        # Within each net ranking is independent of its absolute drive.
        _hot_fraction(member, density, high)
    if high.any():
        _include_disk_halo(blocked, high, 8*fine/rt.pitch + np.sqrt(2.))
    return blocked


def _protect(problem, contacts, hot, fine, data):
    groups = {}
    for via in problem.vias:
        radius = max(fine, via.diameter*500. + .5*fine)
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
        boxes.append((h.polygon.min(axis=0)*1000.-pad, h.polygon.max(axis=0)*1000.+pad))
    for _, _, x, y, w, h in data.get('probes', []):
        half = .5*np.array([w, h])+2*fine
        boxes.append((np.array([x, y])-half, np.array([x, y])+half))
    return points, boxes


def _uniform(rt, blocked, y, x, ny, nx):
    rows = _indices(y, ny, rt.height, rt.y_origin, rt.pitch, rt.ny)[:, :, None]
    cols = _indices(x, nx, rt.width, 0., rt.pitch, rt.nx)[:, None, :]
    ok = ~blocked[rows, cols].any((1, 2))
    for k in range(rt.layers):
        raw, labels = rt.raw[k][rows, cols], rt.labels[k][rows, cols]
        label = labels[:, 0, 0]
        bare = (raw == 0).all((1, 2)) & (label == 0)
        copper = (raw == 255).all((1, 2)) & (label > 0)
        ok &= (bare | copper) & (labels == label[:, None, None]).all((1, 2))
    return ok


def plan(rt, targets, problem, fine, circuit, contacts, hot, status, power, data, max_level,
         *, keep_native=None):
    """Return per-quadrant targets (negative = untouched), or keep baseline."""
    if (rt is None or not hasattr(circuit, 'mask') or circuit.mask.shape != rt.foil.shape
            or not 3. <= fine/rt.pitch <= 4.01 or not np.any(circuit.mask)
            or getattr(circuit.topology, 'raster_topology', None) is not rt):
        raise ValueError('仅支持共用原始铜图的双级电热细化')
    if not np.any(targets == 2):
        raise ValueError('没有二级铜图细化')
    extra = 64*2**20 + rt.foil.size*16 + rt.nx*rt.ny*64 + targets.size*24
    if not memory.check_desktop_budget('load_focus', memory.process_rss_bytes()+extra)[0]:
        raise ValueError('工况分区内存不足')
    blocked = _blocked(rt, circuit.mask, fine, power)
    points, boxes = _protect(problem, contacts, hot, fine, data)
    # The outer board, routed openings and manual polygons keep the original
    # criterion. Initially restrict to rectangular imported boards.
    rings = problem.board.rings()
    if rings:
        from pcbthermal.geometry import board_region
        import shapely
        shape = board_region(rings)
        if not shape.equals(shapely.box(0., 0., problem.board.width, problem.board.height)):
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
            if ok.any():
                ok[ok] = _uniform(rt, blocked, y[ok], x[ok], ny, nx)
            result[y[ok], x[ok]] -= 1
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
