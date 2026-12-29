"""Face-only diagnostic for rectangular blocks on a raw Gerber coverage image.

Each face is a centre-to-centre strip bounded by the tangential overlap.
As in pcbthermal.copper._window_flux, strip ends are isothermal and sides
are insulated. The conductance does not include a tangential correction.
"""
from time import perf_counter

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import spsolve

from pcbthermal.copper import _window_flux, WINDOW_BATCH_PIXELS


def _segments(phase, length, split=None):
    # Integer quarter pixels: even a half-pixel cell has an exact centre.
    cuts = np.arange(4 - phase, length, 4)
    if split is not None and (phase + split) % 4:
        cuts = np.insert(cuts, np.searchsorted(cuts, split), split)
    x = np.r_[0, cuts, length]
    return (phase + x[:-1]) // 4, np.diff(x) * .25


def _partial_flux(sheet, dx, dy):
    """Finite volumes on the clipped raw pixels. Never shift mask samples."""
    count, rows, cols = sheet.shape
    inv = 1. / sheet
    dx = dx[None, None, :]
    dy = dy[None, :, None]
    rx, ry = dx * inv, dy * inv
    gx = 2. * dy / (rx[:, :, :-1] + rx[:, :, 1:])
    gy = 2. * dx / (ry[:, :-1, :] + ry[:, 1:, :])
    left, right = 2. * dy / rx[:, :, :1], 2. * dy / rx[:, :, -1:]
    q = np.zeros_like(sheet)
    q[:, :, :1] = left
    diag = q.copy()
    diag[:, :, -1:] += right
    diag[:, :, :-1] += gx
    diag[:, :, 1:] += gx
    diag[:, :-1, :] += gy
    diag[:, 1:, :] += gy
    # Positive sheets and the two isothermal ends anchor each block.
    ids = np.arange(count * rows * cols, dtype=np.int32).reshape(sheet.shape)
    a = np.r_[ids[:, :, :-1].ravel(), ids[:, :-1, :].ravel()]
    b = np.r_[ids[:, :, 1:].ravel(), ids[:, 1:, :].ravel()]
    g = -np.r_[gx.ravel(), gy.ravel()]
    matrix = sp.csc_matrix((np.r_[diag.ravel(), g, g],
                            (np.r_[ids.ravel(), a, b], np.r_[ids.ravel(), b, a])),
                           shape=(ids.size, ids.size))
    u = spsolve(matrix, q.ravel()).reshape(sheet.shape)
    return (right * u[:, :, -1:]).sum(axis=(1, 2))


def _mixed(block, dx, dy, width_left, left, right, per_byte, counters):
    """Batch identical patterns only if their two sheet baselines also match."""
    inverse = None
    if len(block) > 1 and np.all(left == left[0]) and np.all(right == right[0]):
        data = np.ascontiguousarray(block).reshape(len(block), -1)
        keys = data.view(np.dtype((np.void, data.shape[1]))).ravel()
        _, unique, inverse = np.unique(keys, return_index=True, return_inverse=True)
        block = block[unique]
        left, right = left[unique], right[unique]
    n = max(1, WINDOW_BATCH_PIXELS // (len(dx) * len(dy)))
    flux = np.empty(len(block))
    full = np.all(dx == 1) and np.all(dy == 1)
    counters['whole_windows' if full else 'partial_windows'] += len(block)
    low = np.cumsum(dx) <= width_left
    for begin in range(0, len(block), n):
        batch = slice(begin, begin+n)
        sheet = block[batch] * per_byte
        sheet += np.where(low, left[batch, None, None], right[batch, None, None])
        flux[batch] = _window_flux(sheet) if full else _partial_flux(sheet, dx, dy)
    return flux if inverse is None else flux[inverse]


def _axis(image, boxes, edges, indices, axis, base, per_byte, result, counters):
    # 'image' has already been rotated to normal X and increasing tangent Y.
    tangent = 1-axis
    i, j = edges[indices, :2].T
    swap = boxes[i, axis] > boxes[j, axis]
    i, j = np.where(swap, j, i), np.where(swap, i, j)
    plane = boxes[i, axis+2]
    t0 = 2 * np.maximum(boxes[i, tangent], boxes[j, tangent])
    span = 2 * np.minimum(boxes[i, tangent+2], boxes[j, tangent+2]) - t0
    if np.any(plane != boxes[j, axis]) or np.any(span <= 0):
        raise ValueError('Expected positive common edge on the named axis')

    # Widths of the two half cells, and the two starts, in quarter pixels.
    wl = plane - boxes[i, axis]
    wr = boxes[j, axis+2] - plane
    n0 = 2 * plane - wl
    # Split inside a pixel only when the film coefficient actually changes there.
    split = ((plane & 1) != 0) & (base[i] != base[j])
    keys = (wl, wr, span, n0 % 4, t0 % 4, split)
    order = np.lexsort(keys)
    change = np.zeros(len(order)-1, dtype=bool)
    for key in keys:
        k = key[order]
        change |= k[1:] != k[:-1]
    starts = np.r_[0, np.flatnonzero(change)+1, len(order)]
    counters['shapes'] += len(starts)-1
    for start, stop in zip(starts[:-1], starts[1:]):
        a, b, height, xphase, yphase, extra = [k[order[start]] for k in keys]
        cols, dx = _segments(xphase, a+b, a if extra else None)
        rows, dy = _segments(yphase, height)
        # Gather at most 1 MiB of uint8 mask values at once. Sparse solves
        # inside _mixed use the smaller production window budget.
        batch = max(1, (1 << 20) // (len(cols) * len(rows)))
        for begin in range(start, stop, batch):
            subset = order[begin:min(begin+batch, stop)]
            x = n0[subset, None] // 4 + cols
            y = t0[subset, None] // 4 + rows
            block = image[y[:, :, None], x[:, None, :]]
            left, right = base[i[subset]], base[j[subset]]
            lo = block.min(axis=(1, 2))
            same = lo == block.max(axis=(1, 2))
            counters['uniform'] += int(same.sum())
            output = indices[subset]
            sheet = per_byte * lo[same]
            result[output[same]] = height / (a / (left[same]+sheet) + b / (right[same]+sheet))
            mixed = ~same
            if mixed.any():
                result[output[mixed]] = _mixed(block[mixed], dx, dy, a*.25,
                                                left[mixed], right[mixed], per_byte, counters)


def conductance(mask, bounds, faces, base, added, *, report=None):
    """Return G in W/K for unordered (i, j, axis) pairs, 0=X and 1=Y.

    bounds: (x0, y0, x1, y1), half-pixel integers with Y positive upwards.
    mask: top-down uint8 coverage. base: bare sheet per cell, in W/K.
    added: increase in sheet conductance under full copper, in W/K.
    """
    start = perf_counter()
    mask, bounds, faces = map(np.asarray, (mask, bounds, faces))
    base, added = np.asarray(base, dtype=np.float64), float(added)
    if mask.ndim != 2 or mask.dtype != np.uint8:
        raise ValueError('Expected a 2D uint8 mask')
    if (bounds.ndim != 2 or bounds.shape[1] != 4 or bounds.dtype.kind not in 'iu'
            or np.any(bounds[:, :2] >= bounds[:, 2:]) or np.any(bounds < 0)
            or np.any(bounds[:, 2] > 2*mask.shape[1]) or np.any(bounds[:, 3] > 2*mask.shape[0])):
        raise ValueError('Invalid control volumes in half-pixel coordinates')
    if (faces.ndim != 2 or faces.shape[1] != 3 or faces.dtype.kind not in 'iu'
            or np.any(faces < 0) or np.any(faces[:, :2] >= len(bounds)) or np.any(faces[:, 2] > 1)):
        raise ValueError('Invalid face indices or axis')
    if (not np.isfinite(added) or added < 0 or base.shape != (len(bounds),)
            or not np.isfinite(base).all() or np.any(base <= 0)):
        raise ValueError('Expected positive bare sheets and nonnegative copper increment')
    boxes = bounds.astype(np.int32, copy=False)
    counters = dict(faces=len(faces), shapes=0, uniform=0, whole_windows=0, partial_windows=0)
    result = np.empty(len(faces))
    for axis, image in enumerate((mask[::-1], mask[::-1].T)):
        indices, = np.nonzero(faces[:, 2] == axis)
        if len(indices):
            _axis(image, boxes, faces, indices, axis, base, added/255., result, counters)
    if not np.isfinite(result).all() or np.any(result <= 0):
        raise ValueError('Nonphysical face conductance')
    if report is not None:
        report.update(counters, seconds=perf_counter()-start)
    return result
