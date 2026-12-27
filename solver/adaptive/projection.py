"""Area projection from electrical squares and component footprints to leaves."""
import numpy as np
import scipy.sparse as sp
from pcbthermal import copper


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
        pieces.append((layer[cols]*n+leaves, cols, area))
    if circuit.barrels:
        index = {(int(x), int(y)): i for i, (x, y) in enumerate(mesh.origin) if mesh.size[i] == 1}
        for _, via, ids in circuit.barrels:
            xy = np.floor([via.x, via.y]/mesh.pitch).astype(np.intp)
            cell = index.get(tuple(np.minimum(xy, np.array(mesh.shape[::-1])-1)))
            if cell is None:
                raise ValueError('过孔中心未落入有效细网格')
            pieces.append((np.arange(len(ids))*n+cell, ids, np.ones(len(ids))))
    if not pieces:
        raise ValueError('电网络未与有效热网格相交')
    rows, cols, weights = (np.concatenate(v) for v in zip(*pieces))
    sums = np.bincount(cols, weights, minlength=circuit.size)
    if np.any(sums <= 0):
        raise ValueError('电单元未与有效热网格相交，请细化热网格')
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
    return np.maximum(0., np.minimum(high, center+half) - np.maximum(low, center-half)).prod(axis=1)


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


def copper_area(problem, mesh):
    """Integrate coverage independently of the binary conduction channels."""
    area = mesh.copper * mesh.area
    low = mesh.origin * mesh.pitch
    high = low + mesh.size[:, None]*mesh.pitch
    for layer, cells in mesh.cut_copper.items():
        boxes = [(z.polygon.min(axis=0), z.polygon.max(axis=0))
                 for z in problem.zones if z.layer == layer and z.fill]
        for i in cells:
            clipped = []
            for a, b in boxes:
                lo, hi = np.maximum(low[i], a), np.minimum(high[i], b)
                if np.all(hi > lo):
                    clipped.append((*lo, *hi))
            area[layer, i] = _union_area(clipped)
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
            for i, ((x, y), (u, v)) in enumerate(zip(low, high)):
                y, v = problem.board.height-v, problem.board.height-y
                a, b = max(0, int(x/p)), max(0, int(y/p))
                tile = mask[b:int(np.ceil(v/p)), a:int(np.ceil(u/p))]
                xs = (a+np.arange(tile.shape[1]))*p
                ys = (b+np.arange(tile.shape[0]))*p
                dx = np.maximum(0., np.minimum(xs+p, u)-np.maximum(xs, x))
                dy = np.maximum(0., np.minimum(ys+p, v)-np.maximum(ys, y))
                area[layer, i] = dy @ tile @ dx / 255.
    return area.clip(0, mesh.area)
