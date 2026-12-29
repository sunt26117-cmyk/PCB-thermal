"""Check lattice effective radii against pair sums. --benchmark times a 25 µm grid."""
import argparse
import json
import math
from statistics import median
from time import perf_counter
import tracemalloc
from unittest.mock import patch

import numpy as np

from pcbthermal import memory, viawell

DX = 25e-6


def pair_radius(weights, dx):
    """Original expression, sliced only above 1024 points to limit test RAM."""
    keys = np.array(list(weights), dtype=int)
    w = np.array(list(weights.values()), dtype=float)
    if len(w) <= 1024:
        d = keys[:, None, :] - keys[None, :, :]
        energy = float(w @ viawell.lattice_kernel(d[..., 0], d[..., 1]) @ w)
    else:
        terms = []
        for start in range(0, len(w), 32):
            rows = slice(start, start + 32)
            d = keys[rows, None, :] - keys[None, :, :]
            terms.append(float(w[rows] @ viawell.lattice_kernel(d[..., 0], d[..., 1]) @ w))
        energy = math.fsum(terms)
    return dx * math.exp(math.pi / 2.0 * (energy - viawell.KAPPA))


def check():
    rng = np.random.default_rng(450)
    cases = []
    for n in (1, 55, 256, 257, 313, 613):
        points = [(i // 23 - 13, i % 23 + 49) for i in rng.permutation(n)]
        values = rng.random(n)
        cases.append(dict(zip(points, values / values.sum())))
    for step in (1, 100000):
        for axis in (0, 1):
            cases.append({(i*step*axis, -i*step*(1-axis)): 1/311 for i in range(311)})
    for r, aspect in ((10., 1.), (15.25, .97), (20., 1.11)):
        disc = viawell.disc_weights(7.23*DX, 19.88*DX, r*DX, DX, dy=aspect*DX)
        cases.extend((disc, viawell.restrict_to_board(disc, rng.random((40, 35)))))
    # Memory estimation uses a 50 x 50 grid. Include its full support and an
    # offset, clipped distribution with no assumed axial symmetry.
    cases.append({(y-11, x+28): 1/2500 for y in range(50) for x in range(50)})
    errors = []
    for weights in cases:
        expected = pair_radius(weights, DX)
        actual = viawell.effective_radius(weights, DX)
        relative = abs(actual/expected - 1.)
        if not relative < 1.e-12 or (len(weights) <= 256 and actual != expected):
            raise AssertionError((len(weights), actual, expected, relative))
        errors.append(relative)
    # Exercise the enlargement threshold and final support, including a
    # nonuniform board boundary that forces bisection.
    args = (2.4*DX, 17.2*DX, 10*DX, DX, 0., np.ones((36, 36)))
    with patch.object(viawell, 'effective_radius', pair_radius):
        expected = viawell.footprint(*args)
    actual = viawell.footprint(*args)
    if (len(actual[0]) <= 256 or actual[0] != expected[0] or actual[2] != expected[2]
            or not abs(actual[1]/expected[1] - 1.) < 1.e-12):
        raise AssertionError('Enlarged via footprint changed')
    print('PASS', len(errors), 'lattice radii, maximum relative error', max(errors),
          'and identical enlarged footprint with', len(actual[0]), 'cells')


def benchmark():
    weights = viawell.disc_weights(25.25*DX, 25.5*DX, .4e-3, DX)
    result = dict(cells=len(weights), pitch_um=25, diameter_mm=.8, repeats=3)
    for name, radius in (('before', pair_radius), ('after', viawell.effective_radius)):
        timings, counts = [], []
        radius(weights, DX)
        tracemalloc.start()
        try:
            radius(weights, DX)
            peak = tracemalloc.get_traced_memory()[1]
        finally:
            tracemalloc.stop()
        with patch.object(viawell, 'effective_radius', radius):
            for _ in range(result['repeats']):
                with patch.dict(memory._FOOTPRINT_CACHE, clear=True):
                    start = perf_counter()
                    counts.append(memory._footprint_mean(.8e-3, DX, DX))
                    timings.append(perf_counter()-start)
        result[name] = dict(footprint_mean_cells=counts[0], median_s=median(timings),
                            radius_traced_peak_bytes=peak)
        if not all(value == result['before']['footprint_mean_cells'] for value in counts):
            raise AssertionError('Footprint count changed')
    print(json.dumps(result))


def check_large_drill():
    """Cross-check every bisection call on the clipped 50 x 50 budget plane."""
    radius = viawell.effective_radius
    errors = []

    def compare(weights, dx):
        expected = pair_radius(weights, dx)
        errors.append(abs(radius(weights, dx)/expected - 1.))
        return expected

    with patch.dict(memory._FOOTPRINT_CACHE, clear=True):
        start = perf_counter()
        actual = memory._footprint_mean(1.3e-3, DX, DX)
        elapsed = perf_counter()-start
    with patch.dict(memory._FOOTPRINT_CACHE, clear=True), patch.object(viawell, 'effective_radius', compare):
        reference = memory._footprint_mean(1.3e-3, DX, DX)
    if actual != reference or not max(errors) < 1.e-12:
        raise AssertionError((actual, reference, max(errors)))
    print(json.dumps(dict(diameter_mm=1.3, pitch_um=25, footprint_mean_cells=actual,
                          reference_calls=len(errors), max_relative_error=max(errors), optimized_s=elapsed)))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--benchmark', action='store_true')
    parser.add_argument('--large', action='store_true', help='Check all six 1.3 mm drill positions against pair sums')
    args = parser.parse_args()
    if args.benchmark:
        benchmark()
    check()
    if args.large:
        check_large_drill()
