"""Small physical-coordinate checks for top-anchored imported copper."""
from types import SimpleNamespace

import numpy as np

from adaptive.interfaces import apply_exact_width, shared_copper_width
from pcbthermal.raster_topology import RasterTopology, inherited_cut_mask
from verify_stage2a_topology import _raw_problem


def _band(height, row):
    raw = np.zeros((4, 4), dtype=np.uint8)
    raw[row] = 255
    problem = _raw_problem(raw, pix_mm=1.0)
    problem.board.height = height * 1e-3
    return RasterTopology(problem)


def _mesh(origin, size, faces):
    # Finest units of 0.25 mm, all coordinates measured from board bottom.
    return SimpleNamespace(origin=np.array(origin), size=np.array(size),
                           faces=np.array(faces), pitch=np.full(2, 0.25e-3),
                           copper=np.ones((1, len(size)), bool), face_aperture=None)


def test_widths():
    for height in (4.0, 3.75):
        topo = _band(height, 1)
        # Copper extends from H-2 to H-1. Face at x=2 spans y=[1,3].
        mesh = _mesh([(0, 4), (8, 4), (8, 4), (8, 8)], [8, 8, 4, 4],
                     [(0, 1, 0), (0, 2, 0), (0, 3, 0)])
        widths = topo.face_crossing_widths(mesh)[0] * 1000
        np.testing.assert_allclose(widths, [1, 4-height, height-3], atol=1e-12)
        np.testing.assert_allclose(widths[0], widths[1:].sum())

        # Horizontal faces exactly on both band edges and inside the band.
        b = int(4 * (height - 2))
        for y, expected in ((b, 0), (b+2, 1), (b+4, 0)):
            mesh = _mesh([(0, y-4), (0, y)], [4, 4], [(0, 1, 1)])
            np.testing.assert_allclose(topo.face_crossing_widths(mesh)*1000,
                                       [[expected]], atol=1e-12)


def _temperatures(height, row):
    # Compare mirrored bands within the top three full rows. The bottom
    # partial row cannot itself be mirrored by a whole-pixel band.
    topo = _band(height, row)
    y = int(4 * (height - 3))
    mesh = _mesh([(0, y), (6, y), (0, y+6), (6, y+6)], [6]*4,
                 [(0, 1, 0), (2, 3, 0), (0, 2, 1), (1, 3, 1)])
    _, entries = shared_copper_width(topo.problem, mesh, topo)
    g = np.zeros((1, 4))
    apply_exact_width(mesh, entries, g, None, [35e-6], [0.3], np.full((1, 4), 390.0))
    # Four nodes with identical ambient sinks and equal heat on the left.
    i, j, _ = mesh.faces.T
    incidence = np.eye(4)[i] - np.eye(4)[j]
    matrix = np.eye(4)*0.001 + incidence.T @ (g.T*incidence)
    return np.linalg.solve(matrix, [0.01, 0, 0.01, 0]).reshape(2, 2)


def test_mirror():
    for height in (4.0, 3.75):
        upper = _temperatures(height, 0)
        lower = _temperatures(height, 2)
        assert upper[1, 0] < upper[0, 0]
        np.testing.assert_allclose(upper, lower[::-1], atol=1e-11, rtol=0)


def test_refinement_and_cuts():
    topo = _band(3.75, 1)
    topo.unresolved_mask[0, 2, 0] = True  # centre at y=2.25
    assert topo.topology_seed(1.2, 4, 3.75)[:, 0].tolist() == [False, True, False, False]
    assert topo.refinement_targets(1.2, 4, 3.75)[1, 0] == 2
    topo.cut_blocked_y[0, 1, 0] = True  # edge at y=1.75
    cov = np.full((15, 1), 255, np.uint8)
    inherited_cut_mask(topo, cov, 0, 0, 0.25, 0)
    np.testing.assert_array_equal(np.flatnonzero(cov[:, 0] == 0), [6, 7, 8, 9])


if __name__ == '__main__':
    test_widths()
    test_mirror()
    test_refinement_and_cuts()
    print('Raster alignment checks passed')
