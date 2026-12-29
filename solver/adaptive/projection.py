"""Area projection from electrical squares and component footprints to leaves."""
import hashlib
import struct
import numpy as np
import scipy.sparse as sp
import shapely
from shapely import STRtree
from shapely.ops import unary_union
from pcbthermal import copper, geometry


def problem_fingerprint(problem):
    """Content key for geometry/copper caches (never an object id)."""
    h = hashlib.blake2b(digest_size=16)
    b = problem.board
    h.update(np.asarray([b.width, b.height, b.layers, b.thickness], dtype=np.float64).tobytes())
    for ring in b.rings():
        arr = np.ascontiguousarray(ring, dtype=np.float64)
        h.update(struct.pack('<Q', arr.shape[0]))
        h.update(arr.tobytes())
    for z in problem.zones:
        h.update(struct.pack('<id', int(z.layer), float(z.fill)))
        arr = np.ascontiguousarray(z.polygon, dtype=np.float64)
        h.update(struct.pack('<Q', arr.shape[0]))
        h.update(arr.tobytes())
    imported = getattr(problem, 'imported', None)
    if imported is not None:
        h.update(struct.pack('<d', float(imported.pix_mm)))
        h.update(str(getattr(imported, 'mapping', '')).encode())
        for entry in getattr(imported, 'layers', ()):
            h.update(struct.pack('<i', int(entry.get('index', -1))))
            mask = entry.get('mask') or {}
            h.update(str(mask.get('kind', '')).encode())
            h.update(str(mask.get('data', '')).encode())
            h.update(np.asarray(mask.get('shape', ()), dtype=np.int64).tobytes())
    return h.hexdigest()


def _squares(circuit):
    # tile() only merges full squares. The first occupied pixel is their
    # lower-left corner, including the offset of the top-aligned raster.
    t = circuit.topology
    first = np.full(circuit.foil_count, circuit.mask.size, dtype=np.intp)
    cursor = 0
    for layer, plane in enumerate(circuit.mask):
        for row in range(0, t.ny, 64):
            occupied = np.flatnonzero(plane[row:row+64])
            nodes = circuit.pixel_node[cursor:cursor+len(occupied)]
            np.minimum.at(first, nodes, occupied + (layer*t.ny+row)*t.nx)
            cursor += len(occupied)
    layer, row, col = np.unravel_index(first, circuit.mask.shape)
    lower = np.column_stack((t.x[col], t.y[row])) - t.pitch/2
    upper = np.minimum(lower + circuit.side[:, None], [t.width, t.height])
    return layer, np.maximum(lower, 0.), upper


def _overlap(mesh, low, high):
    """Yield rectangle indices, leaf indices and intersection areas in pixel units."""
    stride = int(mesh.shape[1])
    # 64-bit keys also on wasm32. Only active leaves have entries.
    levels = []
    for size in np.unique(mesh.size):
        ids = np.flatnonzero(mesh.size == size)
        x, y = mesh.origin[ids].astype(np.int64).T
        keys = y*stride+x
        order = keys.argsort()
        levels.append((int(size), keys[order], ids[order]))
    for start in range(0, len(low), 16384):
        cols = np.arange(start, min(start+16384, len(low)))
        # A rectangle can touch several cells at each level. Bound temporary
        # allocations even for a very coarse electrical mesh.
        for size, keys, ids in levels:
            lo = np.floor(low[cols]/size).astype(np.intp)
            span = np.ceil(high[cols]/size).astype(np.intp)-lo
            for offset in range(int(span.max(axis=0).prod())):
                sel = np.flatnonzero(span[:, 0]*span[:, 1] > offset)
                if not sel.size:
                    break
                y, x = np.divmod(offset, span[sel, 0])
                key = (lo[sel, 1].astype(np.int64)+y)*size*stride + (lo[sel, 0]+x)*size
                pos = np.searchsorted(keys, key).clip(max=len(keys)-1)
                match = keys[pos] == key
                if not match.any():
                    continue
                leaf = ids[pos[match]]
                col = cols[sel[match]]
                origin = mesh.origin[leaf]
                lengths = np.minimum(high[col], origin+size) - np.maximum(low[col], origin)
                area = np.maximum(lengths, 0.).prod(axis=1)
                keep = area > 0
                yield col[keep], leaf[keep], area[keep]


def mapping(circuit, net):
    """M_ij = area(E_j intersect leaf_i) / active area(E_j).
    q = M @ heat, T_e = ambient + M.T @ theta. Barrel nodes are points.
    """
    mesh = net.mesh
    n = len(mesh.size)
    layer, low, high = _squares(circuit)
    scale = mesh.pitch * 1000
    pieces = []
    for cols, leaves, area in _overlap(mesh, low/scale, high/scale):
        if mesh.cover is not None:
            area = area * mesh.cover[leaves]
        keep = area > 0
        if np.any(keep):
            pieces.append((layer[cols[keep]]*n+leaves[keep], cols[keep], area[keep]))
    if circuit.barrels:
        index = {(int(x), int(y)): i for i, (x, y) in enumerate(mesh.origin) if mesh.size[i] == 1}
        coarse_lookup = None
        for _, via, ids in circuit.barrels:
            xy = np.minimum(np.floor([via.x, via.y]/mesh.pitch).astype(np.intp), np.array(mesh.shape[::-1])-1)
            cell = index.get((int(xy[0]), int(xy[1])))
            if cell is None:
                if coarse_lookup is None:
                    coarse_lookup = ({(int(x), int(y), int(s)): i
                                      for i, ((x, y), s) in enumerate(zip(mesh.origin, mesh.size))},
                                     np.unique(mesh.size))
                tbl, sizes = coarse_lookup
                for s in sizes:
                    if s == 1:
                        continue
                    key = (int(xy[0]) // int(s) * int(s), int(xy[1]) // int(s) * int(s), int(s))
                    cell = tbl.get(key)
                    if cell is not None:
                        break
            if cell is None:
                raise ValueError('过孔中心未落入有效细网格')
            pieces.append((np.arange(len(ids))*n+cell, ids, np.ones(len(ids))))
    if getattr(circuit, 'slot_walls', ()):
        from electrical.slots import projection
        pieces.extend(projection(circuit.slot_walls, net))
    if not pieces:
        raise ValueError('电网络未与有效热网格相交')
    rows, cols, weights = (np.concatenate(v) for v in zip(*pieces))
    sums = np.bincount(cols, weights, minlength=circuit.size)
    missing = np.flatnonzero(sums <= 0)
    if missing.size:
        # Rare sub-1% sliver electrical square along a curved edge: snap to nearest active leaf within 1.5 finest cells.
        foil_missing = missing[missing < circuit.foil_count]
        if foil_missing.size != missing.size:
            raise ValueError('电单元未与有效热网格相交，请细化热网格')
        from scipy.spatial import cKDTree
        centers = mesh.centers
        tree = cKDTree(centers)
        sq_centers = 0.5 * (low[foil_missing] + high[foil_missing]) * 1e-3
        dist, nearest = tree.query(sq_centers)
        max_snap = 1.5 * float(np.hypot(*mesh.pitch))
        if np.any(dist > max_snap):
            raise ValueError('电单元未与有效热网格相交，请细化热网格')
        rows = np.concatenate((rows, layer[foil_missing]*n + nearest))
        cols = np.concatenate((cols, foil_missing))
        weights = np.concatenate((weights, np.ones(foil_missing.size)))
        sums = np.bincount(cols, weights, minlength=circuit.size)
    matrix = sp.csr_matrix((weights/sums[cols], (rows, cols)), shape=(net.K.shape[0], circuit.size))
    if not np.allclose(matrix.sum(axis=0), 1., atol=1e-12, rtol=0):
        raise ValueError('四叉树电热投影未归一化')
    return matrix


def rectangle_area(mesh, x, y, w, h):
    """Intersection with a rectangular port specified in mm, returned in m²."""
    low = mesh.origin * mesh.pitch
    high = low + mesh.size[:, None] * mesh.pitch
    center = np.array([x, y])*1e-3
    half = np.array([w, h])*5e-4
    area = np.maximum(0., np.minimum(high, center+half) - np.maximum(low, center-half)).prod(axis=1)
    return area if mesh.cover is None else area * mesh.cover


def _union_area(rectangles):
    """Exact union of clipped axis-aligned drawn copper rectangles."""
    if not rectangles:
        return 0.
    xs = sorted({x for a, _, b, _ in rectangles for x in (a, b)})
    total = 0.
    for left, right in zip(xs, xs[1:]):
        top = -np.inf
        for y, end in sorted((y, d) for a, y, b, d in rectangles if a < right and b > left):
            total += (right-left)*max(0., end-max(top, y))
            top = max(top, end)
    return total


def _extract_polygons(geom):
    """Return disjoint positive-area Polygon parts from a Shapely geometry."""
    out = []
    if geom is None or geom.is_empty:
        return out
    if geom.geom_type == 'Polygon':
        if geom.area > 0.0:
            out.append(geom)
    elif hasattr(geom, 'geoms'):
        for sub in geom.geoms:
            out.extend(_extract_polygons(sub))
    return out


def layer_islands(problem, mesh):
    """Preprocess and cache per-layer disjoint copper polygons and STRtrees on mesh."""
    key = (problem_fingerprint(problem),)
    cache = getattr(mesh, '_island_cache', None)
    if cache is not None and cache[0] == key:
        return cache[1]
    source = copper.CopperSource.of(problem)
    skip = set(source.layers) if source is not None else set()
    by_layer = {}
    for z in problem.zones:
        if z.fill and z.layer not in skip:
            by_layer.setdefault(z.layer, []).append(shapely.Polygon(z.polygon))
    result = {}
    if by_layer:
        rings = problem.board.rings()
        domain = geometry.board_region(rings) if rings else None
        for layer, polys in by_layer.items():
            merged = unary_union(polys)
            if domain is not None:
                merged = merged.intersection(domain)
            islands = _extract_polygons(merged)
            if islands:
                arr = np.asarray(islands, dtype=object)
                if hasattr(shapely, 'prepare'):
                    shapely.prepare(arr)
                result[layer] = (arr, STRtree(arr))
            else:
                result[layer] = (np.empty(0, dtype=object), None)
    mesh._island_cache = (key, result)
    return result


def _raster_overlap(mask, low, high, height, p, out):
    """Integrate unaligned gray pixels in batches bounded by pixel count."""
    x, y = low[:, 0], height - high[:, 1]
    u, v = high[:, 0], height - low[:, 1]
    rows, cols = mask.shape
    a = np.clip(np.floor(x/p), 0, cols).astype(np.intp)
    b = np.clip(np.floor(y/p), 0, rows).astype(np.intp)
    w = np.clip(np.ceil(u/p), 0, cols).astype(np.intp) - a
    h = np.clip(np.ceil(v/p), 0, rows).astype(np.intp) - b
    out.fill(0.)
    # Equal-size leaves may straddle different numbers of pixels.
    key = h * (cols + 1) + w
    order = np.argsort(key, kind='stable')
    for group in np.split(order, np.flatnonzero(np.diff(key[order])) + 1):
        if not group.size:
            continue
        nx, ny = w[group[0]], h[group[0]]
        if not nx or not ny:
            continue
        batch = max(1, 65536 // (nx * ny))
        for start in range(0, group.size, batch):
            ids = group[start:start+batch]
            for i in range(0, nx, 65536):
                ix = a[ids, None] + np.arange(i, min(i+65536, nx))
                xs = ix*p
                dx = np.maximum(0., np.minimum(xs+p, u[ids, None])-np.maximum(xs, x[ids, None]))
                block = 65536 // ix.shape[1]
                for j in range(0, ny, block):
                    iy = b[ids, None] + np.arange(j, min(j+block, ny))
                    ys = iy*p
                    dy = np.maximum(0., np.minimum(ys+p, v[ids, None])-np.maximum(ys, y[ids, None]))
                    tile = mask[iy[:, :, None], ix[:, None, :]]
                    out[ids] += ((dy[:, None, :] @ tile) @ dx[:, :, None])[:, 0, 0] / 255.


def copper_area(problem, mesh):
    """Integrate coverage independently of the binary conduction channels."""
    key = (problem_fingerprint(problem),)
    cached = getattr(mesh, '_copper_area_cache', None)
    if cached is not None and cached[0] == key:
        return cached[1].copy()
    area = (mesh.copper * mesh.area).astype(float, copy=True)
    low = mesh.origin * mesh.pitch
    high = low + mesh.size[:, None] * mesh.pitch
    islands_map = layer_islands(problem, mesh)
    partial_board = np.flatnonzero(mesh.cover < 1.0) if mesh.cover is not None else np.empty(0, dtype=np.intp)
    for layer, (islands_arr, tree) in islands_map.items():
        cut = np.asarray(mesh.cut_copper.get(layer, ()), dtype=np.intp)
        if partial_board.size and cut.size:
            cand = np.union1d(cut, partial_board)
        elif partial_board.size:
            cand = partial_board
        else:
            cand = cut
        if not cand.size:
            continue
        if tree is None or not len(islands_arr):
            area[layer, cand] = 0.0
            continue
        cell_boxes = shapely.box(low[cand, 0], low[cand, 1], high[cand, 0], high[cand, 1])
        qi, qj = tree.query(cell_boxes, predicate='intersects')
        sums = np.zeros(len(cand), dtype=float)
        if qi.size:
            vals = shapely.area(shapely.intersection(cell_boxes[qi], islands_arr[qj]))
            sums = np.bincount(qi, weights=vals, minlength=len(cand))
        area[layer, cand] = sums
    source = copper.resolve(None, problem)
    if source is not None:
        # Each leaf reads its pixel window only. Raster row zero is the top.
        p = source.pix
        for layer in source.layers:
            mask = source.raster(layer)
            if (np.allclose(mesh.pitch, p, rtol=1e-12, atol=0.) and
                    mask.shape[0] >= mesh.shape[0] and mask.shape[1] >= mesh.shape[1]):
                # Exact aligned block sums in bounded batches, including gray pixels.
                for size in np.unique(mesh.size):
                    ids = np.flatnonzero(mesh.size == size)
                    batch = max(1, 65536//int(size)**2)
                    delta = np.arange(size)
                    for start in range(0, len(ids), batch):
                        idx = ids[start:start+batch]
                        x, y = mesh.origin[idx].T
                        rows = mesh.shape[0]-1-y[:, None]-delta
                        cols = x[:, None]+delta
                        values = mask[rows[:, :, None], cols[:, None, :]]
                        area[layer, idx] = values.sum(axis=(1, 2), dtype=float)*(p*p/255.)
                continue
            _raster_overlap(mask, low, high, problem.board.height, p, area[layer])
    clipped = area.clip(0.0, mesh.area)
    mesh._copper_area_cache = (key, clipped)
    return clipped.copy()
