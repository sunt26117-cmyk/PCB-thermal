"""Independent local checks for verify_v24_block_faces. No Gerber input."""
import numpy as np
from pcbthermal.copper import face_conductances
from verify_v24_block_faces import conductance

BASE, ADD = 3.25e-5, .014


def _regular(nx, ny, n):
    y, x = np.indices((ny, nx)).reshape(2, -1)
    cells = 2*n*np.stack([x, y, x+1, y+1], axis=1)
    ids = np.arange(nx*ny).reshape(ny, nx)
    edges = []
    for k, a in enumerate((ids, ids.T)):
        left, right = a[:, :-1], a[:, 1:]
        if k:
            left, right = left.T, right.T
        edges.append(np.stack([left.ravel(), right.ravel(), np.full(left.size, k)], axis=1))
    return cells, np.vstack(edges)


def _exact(mask, bounds, pair, base, added):
    """Dense independent construction by summing each link's 2x2 stamp."""
    i, j, axis = pair
    if axis:
        bounds = bounds[:, [1, 0, 3, 2]]
        mask = mask.T
    if bounds[i, 0] > bounds[j, 0]:
        i, j = j, i
    a, b = bounds[i]/2, bounds[j]/2
    x0, x1 = (a[0]+a[2])/2, (b[0]+b[2])/2
    y0, y1 = max(a[1], b[1]), min(a[3], b[3])
    xs = sorted({x0, x1, *range(int(x0)+1, int(np.ceil(x1)))})
    if base[i] != base[j]:
        xs = sorted(set(xs) | {a[2]})
    ys = sorted({y0, y1, *range(int(y0)+1, int(np.ceil(y1)))})
    m, n = len(ys)-1, len(xs)-1
    matrix, q, sink = np.zeros((m*n, m*n)), np.zeros(m*n), np.zeros(m*n)
    dx, dy = np.diff(xs), np.diff(ys)
    rx, ry = np.zeros(m*n), np.zeros(m*n)
    for r, c in np.ndindex(m, n):
        idx = r*n+c
        x, y = (xs[c]+xs[c+1])/2, (ys[r]+ys[r+1])/2
        sheet = base[i if x < a[2] else j]+added*float(mask[int(y), int(x)])/255
        rx[idx], ry[idx] = dx[c]/(2*dy[r]*sheet), dy[r]/(2*dx[c]*sheet)
        if c == 0:
            q[idx] = 1/rx[idx]
        if c == n-1:
            sink[idx] = 1/rx[idx]
        matrix[idx, idx] += q[idx]+sink[idx]
        for neighbor, half, valid in ((idx-1, rx, c), (idx-n, ry, r)):
            if valid:
                g = 1/(half[idx]+half[neighbor])
                matrix[idx, idx] += g
                matrix[neighbor, neighbor] += g
                matrix[neighbor, idx] -= g
                matrix[idx, neighbor] -= g
    u = np.linalg.solve(matrix, q)
    flow = float(sink @ u)
    np.testing.assert_allclose(flow, q @ (1-u), atol=2e-14, rtol=0.)
    return flow

def test_diagonal():
    # All lengths in this test are half pixels. Verify both mask axes.
    err = 0.
    count = 0
    for n in (2, 4, 6, 8, 10, 20):
        nx, ny = 8, 7
        y, x = np.indices((ny*n, nx*n))
        mask = np.clip(128+100*(x*.71-y+.2), 0, 255).astype('u1')
        mask[2*n:4*n, 5*n] = 0
        cells, edges = _regular(nx, ny, n)
        base = np.full(len(cells), BASE)
        test = conductance(mask[::-1], cells, edges, base, ADD)
        expected = np.concatenate([v.ravel() for v in face_conductances(BASE+mask*(ADD/255.), n)])
        np.testing.assert_allclose(test, expected, rtol=1.e-9, atol=2.e-13)
        err = max(err, float(np.max(abs(test-expected))))
        count += len(edges)
    print('PASS aligned raw-pixel diagonal, production face count', count, 'max W/K', err)


def test_gap():
    # True one-raw-pixel insulating slit. Even numbers use the original
    # window solver, including its tiny diagonal regularisation.
    worst = 0.
    for n in (2, 3, 4, 5, 6, 8, 10, 20):
        cells, edges = _regular(2, 1, n)
        mask = np.full((n, n*2), 255, dtype='u1')
        base = np.full(2, BASE)
        assert abs(conductance(mask, cells, edges, base, ADD)[0]-(BASE+ADD)) <= 1.e-16
        mask[:, n] = 0
        actual = conductance(mask, cells, edges, base, ADD)[0]
        exact = n/(1./BASE+(n-1)/(BASE+ADD))
        worst = max(worst, abs(actual/exact-1))
        np.testing.assert_allclose(actual, exact, atol=0., rtol=1.e-8)
    print('PASS slit, 8 normal widths, maximum series relative error', worst)


def test_partial():
    # Unaligned quarter-pixel centres, split coarse faces and random grey
    # coverage, unequal base sheet on opposite sides and orientation reversal.
    rng = np.random.default_rng(17)
    mask = rng.integers(0, 256, size=(20, 20), dtype='u1')
    cells, edges = [], []
    for _ in range(120):
        axis, flip = rng.integers(0, 2, size=2)
        x, y = rng.integers(1, 18, size=2)
        a, b = rng.integers(1, 10, size=2)
        l, r = rng.integers(0, 5, size=2)
        j = len(cells)
        pair = np.array([[x, y, x+a, y+10], [x+a, y+l, x+a+b, y+10-r]])
        cells.extend(pair[:, [1, 0, 3, 2]] if axis else pair)
        edges.append([j+flip, j+1-flip, axis])
    cells, edges = map(np.asarray, (cells, edges))
    peak = 0.
    for varying in (False, True):
        base = np.full(len(cells), BASE)
        if varying:
            base *= rng.uniform(.8, 2., size=len(cells))
        for field in (mask, np.full_like(mask, 137)):
            expected = np.array([_exact(field, cells, p, base, ADD) for p in edges])
            actual = conductance(field[::-1], cells, edges, base, ADD)
            peak = max(peak, float(np.max(abs(actual-expected))))
            np.testing.assert_allclose(actual, expected, atol=1e-13, rtol=1e-9)
            flipped = conductance(field[::-1], cells, edges[:, [1, 0, 2]], base, ADD)
            np.testing.assert_equal(actual, flipped)
    print('PASS fractional/grey/unordered dense reference, 480 comparisons, max W/K', peak)


def test_spd():
    cells = np.array([[0,0,8,8], [8,0,12,4], [8,4,12,8]])
    faces = np.array([[0,1,0],[0,2,0],[2,1,1]])
    g = conductance(np.ones((4,6), 'u1'), cells, faces, np.full(3, BASE), 0.)
    np.testing.assert_allclose(g / BASE, [2/3, 2/3, 1.], rtol=1.e-15)
    mat = np.zeros((3, 3))
    for (i, j, _), v in zip(faces, g):
        mat[i, i] += v
        mat[j, j] += v
        mat[i, j] -= v
        mat[j, i] -= v
    np.testing.assert_allclose(mat @ np.ones(3), 0., atol=1e-18)
    np.testing.assert_equal(mat, mat.T)
    mat[0, 0] += BASE
    np.linalg.cholesky(mat)
    try:
        conductance(np.ones((4,6), 'u1'), cells, np.array([[1,2,0]]), np.full(3, BASE), ADD)
    except ValueError:
        pass
    else:
        raise AssertionError('invalid face accepted')
    print('PASS split face, conservative matrix, SPD when anchored, invalid face rejected')


if __name__ == '__main__':
    test_diagonal()
    test_gap()
    test_partial()
    test_spd()
