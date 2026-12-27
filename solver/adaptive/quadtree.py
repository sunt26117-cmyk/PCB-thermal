"""Shared XY forest. All integer coordinates count finest pixels from the lower left."""
from dataclasses import dataclass

import numpy as np
from scipy.ndimage import binary_dilation
from pcbthermal import copper, geometry


@dataclass
class Mesh:
    shape: tuple
    pitch: np.ndarray
    origin: np.ndarray
    size: np.ndarray
    copper: np.ndarray
    faces: np.ndarray  # coarse first, then fine (or equal), normal axis
    cut_copper: dict   # drawn layer -> indices of cells intersecting polygon edges

    @property
    def centers(self):
        return (self.origin + self.size[:, None] / 2) * self.pitch

    @property
    def area(self):
        return self.size.astype(float)**2 * np.prod(self.pitch)


def _neighbors(leaves, root):
    # The smaller leaf finds a same-size or larger neighbour by ancestor lookup.
    lookup = {cell: i for i, cell in enumerate(leaves)}
    for i, (x, y, size) in enumerate(leaves):
        for axis, (u, v) in enumerate(((x, y), (y, x))):
            for edge in (u - 1, u + size):
                side = size
                while side <= root:
                    a, b = edge // side * side, v // side * side
                    key = (a, b, side) if axis == 0 else (b, a, side)
                    j = lookup.get(key)
                    if j is not None:
                        if side > size or j < i:
                            yield j, i, axis
                        break
                    side *= 2


def _children(x, y, size):
    half = size // 2
    for j in (y, y + half):
        for i in (x, x + half):
            yield i, j, half


def _balance(leaves, root, max_leaves):
    while True:
        faces = list(_neighbors(leaves, root))
        sizes = [cell[2] for cell in leaves]
        split = {j for j, i, _ in faces if sizes[j] > 2 * sizes[i]}
        if not split:
            return leaves, np.asarray(faces, dtype=np.intp).reshape(-1, 3)
        if max_leaves and len(leaves)+3*len(split) > max_leaves:
            raise ValueError('四叉树平衡加密超出内存预算')
        updated = {}
        for index, (cell, material) in enumerate(leaves.items()):
            if index in split:
                updated.update(dict.fromkeys(_children(*cell), material))
            else:
                updated[cell] = material
        leaves = updated


def build(problem, cell_mm, max_level=3, halo=2, refine=(), *, max_leaves=None, refine_radius=0., contact_boxes=()):
    """cell_mm is the maximum root pitch. refine contains extra (x,y) seeds in metres.

    Resolve imported copper at least at native pixel resolution. An input coverage
    byte >=128 means copper per the project's binary mask convention. Drawn
    polygons and board outlines are rasterised at finest pixel centres.
    """
    if not isinstance(max_level, int) or not 0 <= max_level <= 10 or halo not in (1, 2):
        raise ValueError('Expected levels 0..10 and one or two halo rings')
    if not np.isfinite(cell_mm) or cell_mm <= 0:
        raise ValueError('Invalid cell_mm')
    board = problem.board
    root = 1 << max_level
    step = cell_mm * 1e-3 / root
    source = copper.resolve(None, problem)
    masks = {}
    if source is not None:
        step = min(step, source.pix)
        masks = {k: source.raster(k) for k in source.layers}
    extent = np.array([board.width, board.height])
    counts = np.ceil(extent / step - 1e-10).clip(min=1)
    if not np.isfinite(counts).all() or counts.max() > 2**30:
        raise ValueError('Mesh exceeds index range')
    nx, ny = map(int, counts)
    pitch = extent / counts
    outline = board.mesh_polygon()
    zones = [z for z in problem.zones if z.layer not in masks and z.fill]
    if any(z.fill != 1 for z in zones):
        raise ValueError('Fractional drawn copper requires a resolved mask')
    boxes = [(h.polygon.min(axis=0), h.polygon.max(axis=0)) for h in problem.heaters]
    boxes.extend(contact_boxes)
    for via in problem.vias:
        center = np.array([via.x, via.y])
        boxes.append((center - via.diameter / 2, center + via.diameter / 2))
    boxes.extend((np.asarray(p)-refine_radius, np.asarray(p)+refine_radius) for p in refine)
    bounds = np.asarray(boxes).reshape(-1, 2, 2)
    block = max(64, root)
    leaves = {}
    cuts = {z.layer: set() for z in zones}

    def tile(x0, y0):
        # Include one extra pixel beyond the halo for edge detection across roots.
        pad = halo + 1
        left, bottom = max(0, x0-pad), max(0, y0-pad)
        x, y = np.meshgrid((np.arange(left, min(nx, x0+block+pad)) + .5) * pitch[0],
                           (np.arange(bottom, min(ny, y0+block+pad)) + .5) * pitch[1])
        active = np.ones_like(x, bool) if outline is None else geometry.points_in_polygon(x, y, outline)
        cu = np.zeros((board.layers, *x.shape), bool)
        for k, mask in masks.items():
            row = ((board.height-y) / source.pix).astype(np.intp)
            col = (x / source.pix).astype(np.intp)
            ok = (row < mask.shape[0]) & (col < mask.shape[1])
            cu[k, ok] = mask[row[ok], col[ok]] >= 128
        seed = np.zeros_like(active)
        offset = np.array([left, bottom]) * pitch
        upper = offset + pitch * x.shape[::-1]
        for z in zones:
            if (z.polygon.min(axis=0) >= upper).any() or (z.polygon.max(axis=0) <= offset).any():
                continue
            cu[z.layer] |= geometry.points_in_polygon(x, y, z.polygon)
            # A narrow gap can fall between two occupied pixel centres.
            # Force these cells and their halo to the finest level even then.
            fraction = geometry.exact_coverage(z.polygon-offset, *x.shape[::-1], *pitch)
            partial = (fraction > 0) & (fraction < 1)
            seed |= partial
            for row, col in zip(*np.nonzero(partial & active)):
                cuts[z.layer].add((left+col, bottom+row, 1))
        for field in (active, *cu):
            dy, dx = field[1:] != field[:-1], field[:, 1:] != field[:, :-1]
            seed[1:] |= dy
            seed[:-1] |= dy
            seed[:, 1:] |= dx
            seed[:, :-1] |= dx
        nearby = ((bounds[:, 0] <= upper) & (bounds[:, 1] >= offset)).all(axis=1)
        for lo, hi in bounds[nearby]:
            start, end = (np.asarray(lo)-pitch/2), (np.asarray(hi)+pitch/2)
            seed |= (x >= start[0]) & (x <= end[0]) & (y >= start[1]) & (y <= end[1])
        fine = binary_dilation(seed, np.ones((3, 3), bool), iterations=halo)

        def visit(i, j, size):
            if i >= nx or j >= ny:
                return
            a, b = j-bottom, i-left
            if size > 1 and (i+size > nx or j+size > ny or fine[a:a+size, b:b+size].any()):
                for child in _children(i, j, size):
                    visit(*child)
            elif active[a, b]:
                leaves[i, j, size] = cu[:, a, b].copy()

        for j in range(y0, min(ny, y0+block), root):
            for i in range(x0, min(nx, x0+block), root):
                visit(i, j, root)

    for y in range(0, ny, block):
        for x in range(0, nx, block):
            tile(x, y)
            if max_leaves and len(leaves) > max_leaves:
                raise ValueError('四叉树加密超出内存预算')
    if not leaves:
        raise ValueError('Empty board at selected resolution')
    leaves, faces = _balance(leaves, root, max_leaves)
    cells = np.asarray(list(leaves), dtype=np.intp)
    cut_copper = {}
    if any(cuts.values()):
        index = {cell: i for i, cell in enumerate(leaves)}
        for layer, keys in cuts.items():
            if keys:
                cut_copper[layer] = np.array(sorted(index[cell] for cell in keys), dtype=np.intp)
    return Mesh((ny, nx), pitch, cells[:, :2], cells[:, 2],
                np.stack(list(leaves.values()), axis=1), faces, cut_copper)
