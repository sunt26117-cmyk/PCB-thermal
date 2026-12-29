"""Bitwise checks for integer, partial and blocked raster copper faces.

Run with --benchmark for a single-thread process CPU comparison against
the scalar overlap integral on multi-pixel faces. No native library needed.
"""
import argparse
import math
from time import process_time
from types import SimpleNamespace

import numpy as np

from verify_raster_targets import raster


def scalar(topology, mesh):
    """Integrate each original raster interval in order, on each layer."""
    p = topology.pitch * .001
    tol = 1e-7 * p
    out = np.zeros((topology.layers, len(mesh.faces)))
    i, j, axis = mesh.faces.T
    normal = np.maximum(mesh.origin[i, axis], mesh.origin[j, axis]) * mesh.pitch[axis]
    lo = mesh.origin[j, 1-axis] * mesh.pitch[1-axis]
    width = mesh.size[j] * mesh.pitch[1-axis]
    normal[axis == 1] -= topology.y_origin * .001
    lo[axis == 0] -= topology.y_origin * .001
    for k in range(topology.layers):
        labels = topology.labels[k]
        for f, a in enumerate(axis):
            u = normal[f] / p
            hi = (lo[f] + width[f]) / p
            start = lo[f] / p
            aligned = abs(u - round(u)) * p <= tol
            right = round(u) if aligned else math.floor(u)
            left = right - int(aligned)
            lab = labels if a == 0 else labels.T
            blocked = topology.blocked_x[k] if a == 0 else topology.blocked_y[k].T
            if left < 0 or right >= lab.shape[1]:
                continue
            if aligned and abs(start-round(start))*p <= tol and abs(width[f]-p) <= tol:
                t = round(start)
                if (0 <= t < lab.shape[0] and lab[t, left] > 0
                        and lab[t, left] == lab[t, right] and not blocked[t, left]):
                    out[k, f] = width[f]
                continue
            total = 0.
            for t in range(max(math.floor(start+1e-12), 0), min(math.ceil(hi-1e-12), lab.shape[0])):
                if lab[t, left] <= 0 or lab[t, left] != lab[t, right] or (aligned and blocked[t, left]):
                    continue
                overlap = min(hi, t+1.) - max(start, float(t))
                if overlap > 0:
                    total += overlap
            out[k, f] = total * p
    return out


def mesh_for(axis, normal, start, widths, pitch):
    """Each pair represents one face. Alternate same-level and hanging faces."""
    n = len(axis)
    origin = np.zeros((2*n, 2), dtype=np.intp)
    size = np.repeat(widths, 2)
    i = np.arange(0, 2*n, 2)
    j = i + 1
    size[i[::2]] *= 2
    origin[i, axis] = normal-size[i]
    origin[j, axis] = normal
    origin[i, 1-axis] = start
    origin[j, 1-axis] = start
    return SimpleNamespace(origin=origin, size=size, pitch=np.asarray(pitch),
                           faces=np.column_stack((i, j, axis)))


def check(topology, mesh):
    expected = scalar(topology, mesh)
    got = topology.face_crossing_widths(mesh)
    np.testing.assert_array_equal(got.view(np.uint64), expected.view(np.uint64))
    return got


def check_random():
    rng = np.random.default_rng(245781)
    count = 0
    for ny, nx in ((1, 8), (9, 1), (81, 128), (57, 43), (3, 10000)):
        t = raster(rng.integers(0, 4, (3, ny, nx)))
        t.labels[1] = 5
        for edges in (t.blocked_x, t.blocked_y):
            edges[:] = rng.random(edges.shape) < .2
        for shift in (0., -.7, -1., 1e-9):
            t.y_origin = shift*t.pitch
            for spacing in ((1, 1), (2, 4), (1.125, .75), (1.+1e-10, 1.)):
                pitch = np.asarray(spacing)*t.pitch*.001
                n = 400
                axis = rng.integers(0, 2, n)
                normal = rng.integers(-2, np.where(axis, ny, nx)+3)
                start = rng.integers(-15, np.where(axis, nx, ny)+3)
                widths = rng.choice([1, 2, 3, 4, 8, 16, 64], n)
                check(t, mesh_for(axis, normal, start, widths, pitch))
                count += n
    print('PASS bitwise raster widths on', count, 'faces with clipped bounds, offsets and unequal pitches')


def check_blocks():
    t = raster(np.ones((3, 8, 8), np.int32), pitch=1.)
    t.labels[1, :, 4:] = 2
    t.labels[2] = 0
    t.blocked_x[0, (1, 6), 3] = True
    t.blocked_y[0, 3, (0, 1, 7)] = True
    mesh = mesh_for(np.repeat([0, 1], 3), np.full(6, 4), np.tile([0, 0, 4], 2),
                    np.tile([8, 4, 4], 2), [.001, .001])
    expected = check(t, mesh)
    np.testing.assert_allclose(expected*1000, [[6, 3, 3, 5, 2, 3], [0, 0, 0, 8, 4, 4], [0]*6])
    assert t.face_crossing_widths(SimpleNamespace(faces=np.empty((0, 3), int))).shape == (3, 0)
    # Check both the face batch and the pixel batch boundaries.
    n = 32770
    repeated = SimpleNamespace(**vars(mesh))
    repeated.faces = np.tile(mesh.faces[0], (n, 1))
    repeated.faces[[-2, -1]] = mesh.faces[1:3]
    np.testing.assert_array_equal(t.face_crossing_widths(repeated), expected[:, [0]*(n-2)+[1, 2]])
    big = raster(np.ones((1, 131073, 2), np.int32))
    big.blocked_x[0, -1, 0] = True
    check(big, mesh_for(np.array([0]), np.array([1]), np.array([0]), np.array([big.ny]), [25e-6]*2))

    def unavailable(*args):
        raise OSError('unavailable')

    mesh.raster_kernels = SimpleNamespace(widths=lambda *_: expected, log={})
    assert t.face_crossing_widths(mesh) is expected
    mesh.raster_kernels.widths = unavailable
    check(t, mesh)
    assert mesh.raster_kernels.log == {'widths_fallback': 'OSError'}
    print('PASS blocked intervals, islands, split sums, batch seams and native priority/fallback')


def benchmark():
    rng = np.random.default_rng(7935)
    n = 32768
    t = raster(np.ones((4, 768, 768), np.int32))
    t.labels[rng.random(t.labels.shape) < .15] = 0
    for edges in (t.blocked_x, t.blocked_y):
        edges[:] = rng.random(edges.shape) < .05
    mesh = mesh_for(rng.integers(0, 2, n), rng.integers(32, 768, n), rng.integers(0, 752, n),
                    rng.choice([2, 4, 8, 16], n), [25e-6]*2)
    start = process_time()
    expected = scalar(t, mesh)
    baseline = process_time() - start
    timings = []
    for _ in range(5):
        start = process_time()
        got = t.face_crossing_widths(mesh)
        timings.append(process_time()-start)
        np.testing.assert_array_equal(got.view(np.uint64), expected.view(np.uint64))
    elapsed = float(np.median(timings))
    print(f'4 layers x {n} multi-pixel faces, CPU scalar {baseline:.5f}s vs batched median {elapsed:.5f}s')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--benchmark', action='store_true')
    args = parser.parse_args()
    check_random()
    check_blocks()
    if args.benchmark:
        benchmark()
