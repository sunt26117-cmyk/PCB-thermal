"""Check raster targets and residual islands against the original pixel rules.

Run with --benchmark to compare CPU time and NumPy scratch allocations on a
small synthetic raster. The tests need no Gerber fixture or native extension.
"""
import argparse
import math
from time import process_time
import tracemalloc
from types import SimpleNamespace

import numpy as np

from pcbthermal.raster_topology import RasterTopology


def reference_targets(topo, step, width, height, levels):
    """Original dense bin-count and unique (base cell, island) oracle."""
    nx = max(1, math.ceil(width / step - 1e-10))
    ny = max(1, math.ceil(height / step - 1e-10))
    out = np.zeros(ny * nx, np.uint8)
    c = np.clip((topo.x / step).astype(np.intp), 0, nx - 1)
    r = np.clip((topo.y / step).astype(np.intp), 0, ny - 1)
    cells = r[:, None] * nx + c[None, :]
    total = np.bincount(cells.ravel(), minlength=out.size)
    mult = int(topo.labels.max(initial=0)) + 1
    for k, foil in enumerate(topo.foil):
        if not foil.any():
            continue
        y, x = np.nonzero(foil)
        ids = r[y] * nx + c[x]
        counts = np.bincount(ids, minlength=out.size)
        mixed = (counts > 0) & (counts < total)
        out[mixed] = np.maximum(out[mixed], 1)
        pairs = ids.astype(np.int64) * mult + topo.labels[k, y, x].astype(np.int64)
        unique = np.unique(pairs) // mult
        out[np.bincount(unique, minlength=out.size) > 1] = 2
        out[cells[topo.unresolved_mask[k]]] = 2
        for mask, dx, dy in ((topo.blocked_x[k], 1, 0), (topo.blocked_y[k], 0, 1)):
            y, x = np.nonzero(mask)
            out[cells[y, x]] = out[cells[y + dy, x + dx]] = 2
    return np.clip(out.reshape(ny, nx), 0, max(levels, 0))


def reference_residual(topo, mesh):
    """One slice per leaf, positive labels only, no cross-layer mixing."""
    selected = []
    pixel = topo.pitch * 1e-3
    offset = topo.y_origin * 1e-3
    px, py = mesh.pitch
    for (x, y), side in zip(mesh.origin, mesh.size):
        c0 = max(0, math.ceil(x * px / pixel - 1e-9))
        c1 = min(topo.nx, math.floor((x + side) * px / pixel + 1e-9))
        r0 = max(0, math.ceil((y * py - offset) / pixel - 1e-9))
        r1 = min(topo.ny, math.floor(((y + side) * py - offset) / pixel + 1e-9))
        multi = False
        if c0 < c1 and r0 < r1:
            for block in topo.labels[:, r0:r1, c0:c1]:
                if np.unique(block[block > 0]).size > 1:
                    multi = True
                    break
        selected.append(multi)
    return np.asarray(selected, dtype=bool)


def raster(labels, pitch=.025, offset=0.):
    # Build only the post-adjudication fields consumed by these methods.
    t = RasterTopology.__new__(RasterTopology)
    t.labels = np.asarray(labels, dtype=np.int32)
    layers, t.ny, t.nx = t.labels.shape
    t.pitch, t.y_origin = pitch, offset
    t.x = (np.arange(t.nx) + .5) * pitch
    t.y = (np.arange(t.ny) + .5) * pitch + offset
    t.foil = t.labels > 0
    t.blocked_x = np.zeros((layers, t.ny, t.nx - 1), bool)
    t.blocked_y = np.zeros((layers, t.ny - 1, t.nx), bool)
    t.unresolved_mask = np.zeros_like(t.foil)
    return t


def check_random():
    rng = np.random.default_rng(842734)
    for trial in range(180):
        ny, nx = rng.integers(1, 33, size=2)
        shape = (rng.integers(1, 5), ny, nx)
        p = float(rng.choice([.025, .1, .33, .5, 1.]))
        offset = p * rng.choice([0., -.75, -.5, -.001, .25, -1e-9, 1e-9, 2e-9])
        labels = rng.integers(1, 4, size=shape, dtype=np.int32)
        labels[rng.random(shape) < rng.choice([0., .12, .5, .95, 1.])] = 0
        if trial % 5 == 0:
            labels[labels > 0] = np.iinfo(np.int32).max
        t = raster(labels, p, offset)
        if trial % 3:
            for mask in (t.blocked_x, t.blocked_y, t.unresolved_mask):
                mask[:] = rng.random(mask.shape) < rng.choice([.01, .05, .25])
        if trial % 7 == 0:
            t.foil[0] = False
        for mask in (t.foil, t.labels, t.unresolved_mask, t.blocked_x, t.blocked_y):
            mask.flags.writeable = False
        step = p * rng.choice([.25, .8, 1., 1.5, 2., 3.71, 4., 32.])
        width, height = p * (np.array([nx, ny]) + rng.uniform(-.95, 1.5, size=2))
        for levels in (0, 1, 2):
            args = step, width, height, levels
            actual = t.refinement_targets(*args)
            assert actual.dtype == np.uint8
            np.testing.assert_array_equal(actual, reference_targets(t, *args))
        pitch = p * 1e-3 * rng.choice([.25, .5, 1., 1.01, 2., 2.5], 2)
        mesh = SimpleNamespace(origin=rng.integers(-3, max(nx, ny) + 2, (47, 2), dtype=np.int32),
                               size=2 ** rng.integers(0, 6, 47, dtype=np.int32), pitch=pitch)
        expected = reference_residual(t, mesh)
        assert t.residual_multi_island(mesh) == expected.sum()
        # Check both subgroups independently to rule out cancelling count errors.
        for flag in (False, True):
            keep = expected == flag
            sub = SimpleNamespace(origin=mesh.origin[keep], size=mesh.size[keep], pitch=pitch)
            assert t.residual_multi_island(sub) == int(keep.sum()) * flag
    print('PASS 540 raster targets and 8460 clipped leaves, randomized across layers and pitches')


def check_boundaries():
    # An empty layer must not promote even unresolved cells. The other layer
    # sees a blocked edge spanning a stripe seam and two distinct island IDs.
    t = raster(np.zeros((2, 517, 1024), np.int32), pitch=1.)
    t.unresolved_mask[0] = True
    t.labels[1, :2, :3] = [[1, 1, 3], [2, 1, 3]]
    t.foil[1] = t.labels[1] > 0
    t.blocked_y[1, 511, 8] = True
    t.blocked_x[1, 513, 13] = True
    t.unresolved_mask[1, 516, 1023] = True
    for step in (.5, 1., 2., 3.1, 2048.):
        targets = t.refinement_targets(step, 1024., 517.)
        np.testing.assert_array_equal(targets, reference_targets(t, step, 1024., 517., 2))
    mesh = SimpleNamespace(origin=np.array([[0, 0]]), size=np.array([1024]), pitch=np.full(2, .001))
    assert t.residual_multi_island(mesh) == 1
    t.labels[1] = np.minimum(t.labels[1], 1)
    assert t.residual_multi_island(mesh) == 0
    # Cross-layer IDs alone do not qualify. Exercise the 65,536-leaf split.
    t.labels[0] = 3
    t.labels[1, 0, 3] = 2
    mesh.origin = np.tile([0, 0], (65537, 1))
    mesh.origin[-1] = [2, 0]
    mesh.size = np.full(len(mesh.origin), 2)
    assert t.residual_multi_island(mesh) == 1
    print('PASS R2 stripe endpoints, skipped empty layers, oversized and batched leaves')


def benchmark():
    def compare(name, reference, optimized):
        times, peaks, results = [], [], []
        for solve in (reference, optimized):
            start = process_time()
            results.append(solve())
            times.append(process_time() - start)
            tracemalloc.start()
            solve()
            peaks.append(tracemalloc.get_traced_memory()[1] / 2**20)
            tracemalloc.stop()
        np.testing.assert_array_equal(*results)
        print(f'{name} CPU {times[0]:.4f} -> {times[1]:.4f} s, '
              f'traced scratch peak {peaks[0]:.2f} -> {peaks[1]:.2f} MiB')

    rng = np.random.default_rng(34)
    labels = rng.integers(0, 15, (2, 96, 96), dtype=np.int32)
    t = raster(np.repeat(np.repeat(labels, 8, axis=1), 8, axis=2))
    t.blocked_x[:, ::40, ::49] = True
    args = (.25, 19.2, 19.2, 2)
    compare('768² × 2 targets', lambda: reference_targets(t, *args), lambda: t.refinement_targets(*args))
    y, x = np.indices((96, 96))
    mesh = SimpleNamespace(origin=np.stack([x.ravel(), y.ravel()], axis=1) * 8,
                           size=np.full(x.size, 8), pitch=np.full(2, .025e-3))
    compare('9216 leaf checks', lambda: reference_residual(t, mesh).sum(), lambda: t.residual_multi_island(mesh))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--benchmark', action='store_true')
    options = parser.parse_args()
    check_random()
    check_boundaries()
    if options.benchmark:
        benchmark()
