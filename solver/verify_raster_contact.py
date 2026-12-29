"""Small independent checks of adaptive raster Cu/resin contact conductance.

Run python3 -B solver/verify_raster_contact.py. No external Gerber required.
"""
import numpy as np

from adaptive.coupled import CoupledNetwork
from adaptive.interfaces import _raster_contacts
from adaptive.materials import CopperLaw
from adaptive.quadtree import Mesh, build
from pcbthermal import laminate
from pcbthermal.raster_topology import RasterTopology
from verify_stage2a_topology import _raw_problem, _thermal_copper_components


def fixture(n, axis, kind, reverse):
    """Two opposite copper orientations. Each stripe has width 1/n of a face."""
    low = np.arange(2*n) < n
    stripe = np.tile(low, (n, 1))
    if kind in ('mixed', 'parallel'):
        stripe[1::2] ^= True  # Contributions from both sides of a single face.
    if kind == 'break':
        stripe[:, n-2] ^= True  # An inner pixel disagrees with the one at the face.
    planes = np.stack((stripe, ~stripe))
    if kind == 'parallel':
        planes[:, 2, :] = True
        planes[:, 3, :] = False
    if axis:
        planes = planes.transpose(0, 2, 1)
    raw = planes[:, ::-1].astype(np.uint8)*255
    problem = _raw_problem(raw[0], layers=raw)
    problem.board.copper_thickness = [35e-6, 70e-6]
    rt = RasterTopology(problem)
    blocked = rt.blocked_y.transpose(0, 2, 1) if axis else rt.blocked_x
    if kind == 'blocked':
        blocked[:, :, n-1] = True
    if kind == 'interior':
        blocked[0, :, n-2] = blocked[1, :, n] = True
    if kind in ('uncertain', 'cut', 'one_cut'):
        pixels = rt.unresolved_mask if kind == 'uncertain' else rt.cut_pixels
        view = pixels.transpose(0, 2, 1) if axis else pixels
        rows = slice(0, 1) if kind == 'one_cut' else slice(None)
        # Include ambiguous sites away from the immediate face for n=4.
        view[0, rows, n+max(1, n//2)-1] = True
        view[1, rows, n-max(1, n//2)] = True
    origin = np.zeros((2, 2), dtype=np.intp)
    origin[1, axis] = n
    i, j = (1, 0) if reverse else (0, 1)
    cu = planes[:, origin[:, 1], origin[:, 0]]
    mesh = Mesh(planes.shape[1:], np.full(2, rt.pitch*1e-3), origin, np.full(2, n),
                cu, np.array([[i, j, axis]]), {}, raster_topology=rt)
    if kind == 'aperture':
        mesh.face_aperture = np.array([.375])
    if kind == 'partial':
        mesh.cover = np.array([.8, 1.])
    return problem, mesh


def analytic(net, n, kind, metal):
    """Resistances of two half-squares in series, summed over parallel stripes."""
    board = net.problem.board
    foil = np.asarray(board.copper_thickness)
    gap, = board.gap_thicknesses()
    steps = laminate.n_for_gap(gap, *laminate.parameters())
    # The central dielectric nodes take their own share of lateral flow.
    substrate = board.materials.k_fr4_inplane*gap/(2*steps)
    bare = substrate+board.materials.k_fr4_inplane*foil
    coated = substrate+foil[:, None]*metal
    result = np.zeros(2)
    for row in range(n):
        if kind == 'parallel' and row == 2:
            # The existing through-copper path is separate from the substrate.
            stripe = substrate+foil/(.5/metal[:, 0]+.5/metal[:, 1])
        elif ((kind == 'contact' and n <= 4) or (kind == 'one_cut' and row)
              or kind == 'mixed' or (kind == 'parallel' and row < 2)):
            side = row % 2 if kind in ('mixed', 'parallel') else 0
            cu = coated[[0, 1], [side, 1-side]]
            stripe = 1./(.5/cu+.5/bare)
        else:
            stripe = bare
        result += stripe/n
    return result*(.375 if kind == 'aperture' else 1.)


def check_matrix(net, matrix, expected):
    a = matrix.toarray()
    assert np.array_equal(a, a.T) and np.linalg.eigvalsh(a)[0] > 0.
    np.testing.assert_allclose(a.sum(axis=1), net.g.ravel(), rtol=0., atol=1e-16)
    actual = -a[[0, 2], [1, 3]]
    np.testing.assert_allclose(actual, expected, rtol=2e-14, atol=1e-17)
    load = np.zeros(len(a))
    load[0] = 1.e-3
    rise = np.linalg.solve(a, load)
    error = abs(net.g.ravel() @ rise-load.sum())
    assert error < 1e-13 and np.linalg.norm(a @ rise-load) < 1e-13
    return np.max(abs(actual-expected)), error


def check_pair(n, axis, kind, reverse):
    p, mesh = fixture(n, axis, kind, reverse)
    net = CoupledNetwork(p, mesh, False, mesh.shape)
    board, links = p.board, net.links
    k0 = board.materials.k_copper
    nominal = links.foil.copy()
    direct = np.asarray(board.copper_thickness)*k0*(1/n if kind == 'parallel' else 0.)
    np.testing.assert_allclose(links.foil_copper[:2, 0], direct, rtol=2e-14, atol=0.)
    if kind != 'parallel':
        assert not links.copper_width.any() and not links.foil_copper.any()
    expected = analytic(net, n, kind, np.full((2, 2), k0))
    errors = [check_matrix(net, net.K, expected)]
    for level in (1, 2):
        cfg = dict(level=level, kRef=386., tRef=board.ambient, aK=-.25)
        normal = CopperLaw(net, cfg)
        fast = CopperLaw(net, cfg, scale_raster=True)
        assert normal.raster_k0 is None and fast.raster_k0 == (k0 if level == 1 else None)
        for sign in (-1, 1):
            rise = np.zeros(net.C.size)
            rise[:4] = sign*np.array([-40., 20., 60., -10.])
            temps = rise[:4].reshape(2, 2)
            if level == 1:
                temps = np.repeat((temps @ mesh.area / mesh.area.sum())[:, None], 2, axis=1)
            expected = analytic(net, n, kind, 386.-.25*temps)
            d, h = normal.update(rise)
            quick, hq = fast.update(rise)
            np.testing.assert_allclose(quick.toarray(), d.toarray(), rtol=0., atol=1e-16)
            np.testing.assert_array_equal(h, hq)
            assert d[net.board_size:].nnz == 0
            errors.append(check_matrix(net, net.K+quick, expected))
    np.testing.assert_array_equal(nominal, links.foil)
    return np.max(errors, axis=0)


def check_exclusions():
    for axis in (0, 1):
        p, mesh = fixture(4, axis, 'contact', False)
        args = (np.ones((2, 1)), np.asarray(p.board.copper_thickness), p.board.layer_laminate()[0])
        assert tuple(_raster_contacts(mesh, *args))
        mesh.raster_topology.y_origin -= .07
        assert not tuple(_raster_contacts(mesh, *args))
        mesh.raster_topology.y_origin += .07
        mesh.size[1] //= 2
        assert not tuple(_raster_contacts(mesh, *args))


def check_gap():
    # Two disconnected strips, one pixel of FR-4 between them. Remove six
    # pixels of the gap as a slot, plus a circular hole in the first strip.
    raw = np.full((10, 12), 255, dtype=np.uint8)
    raw[:, 4] = 0
    for cut in (False, True):
        p = _raw_problem(raw, layers=[raw, raw])
        if cut:
            a = np.linspace(0., -2*np.pi, 64, endpoint=False)
            p.board.mesh_rings = (
                np.array([[0, 0], [2.4, 0], [2.4, 2], [0, 2]])*1e-3,
                np.array([[.8, .4], [.8, 1.6], [1., 1.6], [1., .4]])*1e-3,
                np.column_stack((.34+.18*np.cos(a), .52+.18*np.sin(a)))*1e-3)
        mesh = build(p, .2, max_level=0, max_extra_level=0)
        net = CoupledNetwork(p, mesh, False, mesh.shape)
        x, y = mesh.origin.T
        i, j, axis = mesh.faces.T
        gap = (axis == 0) & ((x[i] == 4) | (x[j] == 4))
        assert gap.sum() == (8 if cut else 20)
        assert not net.links.foil_copper[:, gap].any()
        if cut:
            assert np.any(mesh.cover < 1.) and set(y[i[gap]]) == {0, 1, 8, 9}
        for k in range(2):
            labels = _thermal_copper_components(net, k)
            assert set(labels[x < 4]).isdisjoint(labels[x > 4])
            ids = np.concatenate([ids for layer, ids, *_ in net.links.raster_contacts if layer == k])
            np.testing.assert_array_equal(np.sort(ids), np.flatnonzero(gap))


def main():
    errors = []
    for axis in (0, 1):
        for reverse in (False, True):
            for n in (1, 2, 4, 8):
                kinds = ['contact']
                if n < 8:
                    kinds += ['blocked', 'uncertain', 'cut', 'aperture', 'partial']
                if n in (2, 4):
                    kinds += ['mixed', 'one_cut']
                if n == 4:
                    kinds += ['break', 'interior', 'parallel']
                for kind in kinds:
                    errors.append(check_pair(n, axis, kind, reverse))
    check_exclusions()
    check_gap()
    dg, balance = np.max(errors, axis=0)
    print(f'PASS {len(errors)} raster contact cases, max conductance error {dg:.3e} W/K, '
          f'max power imbalance {balance:.3e} W')


if __name__ == '__main__':
    main()
