"""Check the shared pre/post-drill labeller against the original sparse graph."""
import argparse
import time

import numpy as np
from scipy import sparse
from scipy.sparse.csgraph import connected_components

from pcbthermal.raster_topology import label_foil


def sparse_reference(foil, blocked_x, blocked_y):
    result = np.zeros_like(foil, dtype=np.int32)
    total = 0
    for layer, bx, by, labels in zip(foil, blocked_x, blocked_y, result, strict=True):
        n = np.count_nonzero(layer)
        if not n:
            continue
        index = np.zeros(layer.shape, dtype=np.int32)
        index[layer] = np.arange(n, dtype=np.int32)
        x = layer[:, :-1] & layer[:, 1:] & ~bx
        y = layer[:-1] & layer[1:] & ~by
        rows = np.r_[index[:, :-1][x], index[:-1][y]]
        cols = np.r_[index[:, 1:][x], index[1:][y]]
        graph = sparse.csr_matrix((np.ones_like(rows, dtype=np.int8), (rows, cols)), shape=(n,n))
        count, ids = connected_components(graph, directed=False)
        labels[layer] = ids + 1 + total
        total += count
    return result, total


def check(data):
    expected, count = sparse_reference(*data)
    result, actual = label_foil(*data)
    assert actual == count and result.dtype == np.int32
    np.testing.assert_array_equal(result, expected)


def verify():
    rng = np.random.default_rng(5713)
    cases = 0
    for h, w in [(1,1), (1,15), (15,1), (3,3), (6,17), (57,30)]:
        for fill in (0., .2, .51, .97, 1.):
            for cuts in (0., .01, .4, 1.):
                data = (rng.random((4,h,w)) < fill, rng.random((4,h,w-1)) < cuts,
                        rng.random((4,h-1,w)) < cuts)
                check(data)
                cases += 1
    print('Exact four-neighbour labels across layers, cuts and isolated pixels:', cases)


def benchmark():
    rng = np.random.default_rng(5713)
    foil = rng.random((2,1024,1024)) < .86
    bx = np.zeros((2,1024,1023), bool)
    by = np.zeros((2,1023,1024), bool)
    bx[1,:,500] = True
    by[1,250,:] = True
    check((foil,bx,by))
    for method in (sparse_reference, label_foil):
        elapsed = []
        for _ in range(3):
            start = time.process_time()
            result, count = method(foil,bx,by)
            elapsed.append(time.process_time()-start)
        print(method.__name__, count, 'islands, median CPU seconds', float(np.median(elapsed)))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--benchmark', action='store_true')
    verify()
    if parser.parse_args().benchmark:
        benchmark()
