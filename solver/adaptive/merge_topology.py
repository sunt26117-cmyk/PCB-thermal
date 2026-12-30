"""Conservative local checks before contracting thermal siblings."""

import numpy as np
import shapely as s


def _single_strip(foil):
    """Each occupied row is one run, connected by a face to the next row.

    For m occupied rows there are at least m runs and at most m-1
    neighbouring row pairs sharing copper. Equality in both bounds proves
    local four-connectivity, even if the global island wraps around a gap.
    """
    runs = foil[:, :, 0].sum(axis=1)
    runs += np.count_nonzero(foil[:, :, 1:] & ~foil[:, :, :-1], axis=(1, 2))
    joins = (foil[:, 1:] & foil[:, :-1]).any(axis=2).sum(axis=1)
    return runs == joins + 1


def _batch(rt, x, y, w, h):
    rows = y[:, None, None] + np.arange(h)[:, None]
    cols = x[:, None, None] + np.arange(w)
    # Protect both endpoints of a blocked edge, including edges straddling
    # the parent boundary. At the board edge repeat the last valid index.
    if rt.nx > 1:
        bx = np.clip(x[:, None, None] + np.arange(-1, w), 0, rt.nx-2)
    if rt.ny > 1:
        by = np.clip(y[:, None, None] + np.arange(-1, h)[:, None], 0, rt.ny-2)
    ok = np.ones(len(x), bool)
    mixed = np.zeros(len(x), bool)
    axes = (1, 2)
    for k in range(rt.layers):
        raw = rt.raw[k, rows, cols]
        mixed |= (raw > 0).any(axes) & (raw < 255).any(axes)
        ok &= ~(rt.cut_pixels[k, rows, cols] | rt.unresolved_mask[k, rows, cols]).any(axes)
        if rt.nx > 1:
            ok &= ~rt.blocked_x[k, rows, bx].any(axes)
        if rt.ny > 1:
            ok &= ~rt.blocked_y[k, by, cols].any(axes)

        labels = rt.labels[k, rows, cols]
        foil = rt.foil[k, rows, cols]
        # Keep corrected-away raw copper at its current resolution.
        ok &= ((labels > 0) == foil).all(axes) & ((raw >= 128) == foil).all(axes)
        ok &= (~foil | (labels == labels.max(axes, keepdims=True))).all(axes)
        edges = ok & foil.any(axes) & ~foil.all(axes)
        if edges.any():
            # Check both axes so even a U whose bend lies INSIDE the
            # parent cannot be shorted across its mouth by one node.
            patch = foil[edges]
            ok[edges] = _single_strip(patch) & _single_strip(patch.transpose(0, 2, 1))
    return ok, mixed


def screen(rt, low_mm, high_mm):
    """Return (eligible, mixed) boolean arrays for in-board XY rectangles.

    Mixed means partial raw copper on any one layer, including gray pixels.
    Eligibility uses corrected four-neighbour copper independently per layer.
    """
    low, high = np.asarray(low_mm, float), np.asarray(high_mm, float)
    if low.ndim != 2 or low.shape[1] != 2 or high.shape != low.shape:
        raise ValueError('合并候选框须包含成对的 XY 坐标')
    extent = np.array([rt.nx, rt.ny])

    # Only snap roundoff at exact contacts. A pixel centre need not be
    # inside the parent for a sliver of that pixel to matter.
    def pixels(points):
        pos = (points - [0., rt.y_origin]) / rt.pitch
        nearest = np.rint(pos)
        return np.where(np.abs(pos-nearest) <= 16*np.finfo(float).eps*extent, nearest, pos)

    lo, hi = pixels(low), pixels(high)
    if not ((0 <= lo) & (lo < hi) & (hi <= extent)).all():
        raise ValueError('合并候选框超出原始铜图或面积无效')
    first = np.floor(lo).astype(np.intp)
    x, y = first.T
    w, h = (np.ceil(hi).astype(np.intp) - first).T
    ok = np.zeros(len(low), bool)
    mixed = np.zeros_like(ok)
    # Group actual overlap footprints and bound temporary pixel gathers.
    keys = h*(rt.nx+1) + w
    for key in np.unique(keys):
        ids = np.flatnonzero(keys == key)
        height, width = divmod(int(key), rt.nx+1)
        batch = (1 << 18) // (height*width)
        if not batch:
            raise ValueError('合并候选框超过局部拓扑检查预算')
        for start in range(0, len(ids), batch):
            ii = ids[start:start+batch]
            ok[ii], mixed[ii] = _batch(rt, x[ii], y[ii], width, height)
    return ok, mixed


def _local_splits(shapes, boxes, part):
    """Clip large pours once per spatial tile before testing individual parents."""
    # A single global island can enter a box in two disconnected branches.
    # Sort by island and tile so we never need a board-sized overlay per box.
    split = np.zeros(len(boxes), bool)
    tile = np.floor(s.bounds(boxes)[:, :2] / 4.)
    order = np.lexsort((tile[:, 1], tile[:, 0], part))
    changes = (np.diff(part[order]) != 0) | (np.diff(tile[order], axis=0) != 0).any(1)
    for cells in np.split(order, np.flatnonzero(changes)+1):
        piece = shapes[part[cells[0]]]
        if s.get_num_coordinates(piece) > 256:
            # A positive margin preserves contacts on the tile rim.
            bounds = s.total_bounds(boxes[cells]) + [-.01, -.01, .01, .01]
            piece = s.clip_by_rect(piece, *bounds)
            # GEOS fast rectangular clips are not guaranteed valid.
            if not piece.is_valid:
                split[cells] = True
                continue
        batch = max(1, (1 << 17) // max(1, int(s.get_num_coordinates(piece))))
        for start in range(0, len(cells), batch):
            ii = cells[start:start+batch]
            patch = s.intersection(piece, boxes[ii])
            # Only a single, hole-free piece is safe. Also keep concave
            # bends (including both arms of a U inside one parent) fine.
            split[ii] = ((s.get_type_id(patch) != s.GeometryType.POLYGON)
                         | s.is_empty(patch) | ~s.equals(patch, s.convex_hull(patch)))
    return split


def _vector_layer(tree, names, low, high, multiple, different, split):
    shapes = tree.geometries
    if not len(shapes):
        return
    if len(shapes) > (1 << 18):
        raise ValueError('单层铜岛数超过矢量核对预算')
    s.prepare(shapes)
    # Only ids of verified names enter the min/max test. Unnamed islands
    # remain in the geometric hit count even when all names are absent.
    codes = {name: i for i, name in enumerate(dict.fromkeys(names)) if name}
    nets = np.array([codes.get(name, -1) for name in names])
    # Bound even the worst-case Cartesian result of STRtree.query.
    batch = min(8192, (1 << 18) // len(shapes))
    island = np.full(len(low), -1, np.intp)
    for start in range(0, len(low), batch):
        band = slice(start, start+batch)
        boxes = s.box(*low[band].T, *high[band].T)
        i, j = tree.query(boxes)
        hit = s.intersects(shapes[j], boxes[i])
        i, j = i[hit], j[hit]
        many = np.bincount(i, minlength=len(boxes)) > 1
        multiple[band] |= many
        net = nets[j]
        known = many[i] & (net >= 0)
        if known.any():
            lo = np.full(len(boxes), len(names))
            hi = np.full(len(boxes), -1)
            np.minimum.at(lo, i[known], net[known])
            np.maximum.at(hi, i[known], net[known])
            different[band] |= hi > lo
        single = ~multiple[band][i] & ~split[band][i]
        i, j = i[single], j[single]
        partial = ~s.covers(shapes[j], boxes[i])
        island[start + i[partial]] = j[partial]
    s.destroy_prepared(shapes)
    boundary = np.flatnonzero(island >= 0)
    for start in range(0, len(boundary), 8192):
        ids = boundary[start:start+8192]
        boxes = s.box(*low[ids].T, *high[ids].T)
        split[ids] |= _local_splits(shapes, boxes, island[ids])


def vector_screen(data, rt, low_mm, high_mm, status, *, board_box_mm=None):
    """Veto multi-island parents using the Gerber datum of the raster import."""
    from signal_integrity import geometry

    box = np.asarray(board_box_mm, float)
    low, high = np.asarray(low_mm, float), np.asarray(high_mm, float)
    if box.shape != (4,) or not np.isfinite(box).all():
        raise ValueError('缺少原始铜图的 Gerber 板框坐标')
    if (low.ndim != 2 or low.shape[1] != 2 or high.shape != low.shape
            or not ((low >= -1.e-9) & (low < high) & (high <= np.array([rt.width, rt.height])+1.e-9)).all()):
        raise ValueError('矢量核对候选框超出板域或面积无效')
    board = geometry.build(data)
    origin = np.asarray(board['origin_mm'])
    size = np.array([board['width_mm'], board['height_mm']])
    if (len(board['_indexes']) != rt.layers
            or tuple(rt.source_layers) != tuple(range(rt.layers))
            or board['layers'] != [rt.source.entries[k]['name'] for k in rt.source_layers]
            or not np.allclose(np.r_[origin, origin+size], box, atol=1.e-9, rtol=0.)
            or not np.allclose(size, [rt.width, rt.height], atol=1.e-9, rtol=0.)):
        raise ValueError('矢量铜层与原始铜图层序、板框原点或长宽不匹配')
    low, high = low+origin, high+origin
    multiple = np.zeros(len(low), bool)
    different = np.zeros_like(multiple)
    split = np.zeros_like(multiple)
    try:
        for tree, names in board['_indexes']:
            _vector_layer(tree, names, low, high, multiple, different, split)
    except s.errors.GEOSException as exc:
        raise ValueError('候选父格矢量铜面核对失败') from exc
    blocked = multiple | split
    status.update(verified_nets=len(board['nets']), vector_blocked=int(blocked.sum()),
                  different_nets=int(different.sum()), vector_multi_island=int(multiple.sum()),
                  vector_complex=int((split & ~multiple).sum()))
    return ~blocked
