"""Independent checks of native-pixel thermal contacts at convex gray corners.

Run python3 -B solver/verify_gray_corner.py. No archive or external downloads.
"""
import numpy as np
from scipy.linalg import cholesky

from adaptive import quadtree
from adaptive.coupled import CoupledNetwork
from adaptive.materials import CopperLaw
from electrical.topology import Topology
from pcbthermal import laminate
from verify_stage2a_topology import _gerber_problem, _raw_problem, _thermal_copper_components
from verify_submodel import _gerber_rect


PIXEL_MM = .025
N, C = 12, 5


def corner(value):
    raw = np.zeros((N, N), dtype=np.uint8)
    raw[C:, C:] = 255
    raw[C, C] = value
    return raw


def build(planes, *, slot=False, detail=True):
    # Work bottom-up in these fixtures. Packed rasters have top-down rows.
    p = _raw_problem(planes[0, ::-1], pix_mm=PIXEL_MM, layers=planes[:, ::-1])
    p.board.copper_thickness = [35e-6, 70e-6]
    p.add_heater(1, 1.e-4, rect=(.025, .025, .100, .100), name='Q')
    if slot:
        p.board.mesh_rings = (
            np.array([[0, 0], [N, 0], [N, N], [0, N]]) * (PIXEL_MM*1e-3),
            np.array([[C, 2], [C, N-2], [C+1, N-2], [C+1, 2]]) * (PIXEL_MM*1e-3))
    mesh = quadtree.build(p, cell_mm=4*PIXEL_MM, max_level=0, halo=2, max_extra_level=2,
                          allow_coarse_raster=True, source_edge_detail=detail)
    if detail and not slot:
        assert mesh.source_edge_detail['active']
        np.testing.assert_allclose(mesh.pitch, PIXEL_MM*1e-3, rtol=1e-14, atol=0.)
    quadtree.validate_mesh_topology(mesh, full_rectangle=not slot)
    return p, mesh


def check_matrix(net, matrix, planes, k):
    """Compute four independent half-cell resistances on each layer."""
    a = matrix.toarray()
    assert np.max(abs(a-a.T)) < 1.e-16
    cholesky(a, lower=True)
    np.testing.assert_allclose(a.sum(axis=1), net.g.ravel(), rtol=0., atol=2.e-16)
    board = net.problem.board
    gap, = board.gap_thicknesses()
    step = gap/laminate.n_for_gap(gap, *laminate.parameters())
    resin = board.materials.k_fr4_inplane
    m = net.mesh
    i, j, _ = m.faces.T
    seen = set()
    worst = 0.
    for layer, ids, terminal, other, fraction, coated, bare in net.links.gray_corners:
        t = board.copper_thickness[layer]
        b = resin*(step/2+t)
        target, = np.flatnonzero((planes[layer] > 0) & (planes[layer] < 128))
        y, x = divmod(target, N)
        center, = np.flatnonzero((m.origin == [x, y]).all(axis=1))
        assert np.all(terminal == center) and np.all(m.size[other] == 1) and m.size[center] == 1
        assert np.all(((i[ids] == center) & (j[ids] == other)) |
                      ((j[ids] == center) & (i[ids] == other)))
        assert len(ids) == len(terminal) == len(other) == len(fraction) == len(coated) == len(bare)
        assert np.all(net.links.foil_copper[layer, ids] == 0.)
        assert np.all(net.links.copper_width[layer, ids] == 0.)
        f = planes[layer, y, x]/255.
        np.testing.assert_allclose(fraction, f, rtol=1.e-14, atol=0.)
        np.testing.assert_allclose(bare, b, rtol=1.e-14, atol=0.)
        ox, oy = m.origin[other].T
        copper = planes[layer, oy, ox] == 255
        np.testing.assert_array_equal(coated, copper)
        for q in ids:
            assert (layer, int(q)) not in seen
            seen.add((layer, int(q)))
        s1 = b+f*t*(k[layer, center]-resin)
        s2 = b+copper*t*(k[layer, other]-resin)
        expected = 1./(.5/s1+.5/s2)
        offset = len(m.size)*layer
        actual = -a[offset+center, offset+other]
        np.testing.assert_allclose(actual, expected, rtol=5.e-14, atol=1.e-17)
        worst = max(worst, float(abs(actual-expected).max()))
    assert len(seen) == 8, seen
    return worst


def check_legal(turns):
    planes = np.stack([np.rot90(corner(16), turns), np.rot90(corner(127), turns+1)])
    p, mesh = build(planes)
    net = CoupledNetwork(p, mesh, False, mesh.shape)
    np.testing.assert_array_equal(mesh.raster_topology.labels, Topology(p, {}, {}).labels)
    np.testing.assert_allclose(net.metal_area.sum(axis=1), planes.sum(axis=(1, 2))*(PIXEL_MM*1e-3)**2/255.,
                               rtol=1.e-13, atol=0.)
    board_k = p.board.materials.k_copper
    worst = check_matrix(net, net.K, planes, np.full(mesh.copper.shape, board_k))
    nominal = net.links.foil.copy()
    for level in (1, 2):
        cfg = dict(level=level, kRef=386., tRef=p.board.ambient, aK=-.25)
        normal = CopperLaw(net, cfg)
        fast = CopperLaw(net, cfg, scale_raster=True)
        assert normal.raster_k0 is None and fast.raster_k0 == (board_k if level == 1 else None)
        for sign in (1., -1.):
            rise = sign*np.linspace(-40., 140., net.C.size)
            temp = rise[:net.board_size].reshape(mesh.copper.shape)
            if level == 1:
                temp = np.broadcast_to(np.average(temp, axis=1, weights=mesh.area)[:, None], temp.shape)
            change, h = normal.update(rise)
            quick, hq = fast.update(rise)
            assert abs(quick-change).max() < 1.e-16
            np.testing.assert_allclose(hq, h, rtol=1.e-14, atol=1.e-16)
            assert change[net.board_size:].nnz == 0
            worst = max(worst, check_matrix(net, net.K+quick, planes, 386.-.25*temp))
    np.testing.assert_array_equal(net.links.foil, nominal)
    return worst


def check_ambiguous():
    # Start with a valid corner, then remove one necessary piece of evidence.
    malformed = {}
    for name, row, col, value in (
            ('single', C+1, C, 0), ('third', C, C-1, 255),
            ('gray_side', C-1, C, 16), ('missing_core', C+1, C+1, 0),
            ('gray_core', C+1, C+1, 192), ('different_island', C-1, C-1, 255),
            ('bare', C, C, 0), ('copper', C, C, 128)):
        raw = corner(16)
        raw[row, col] = value
        malformed[name] = raw
    u = np.zeros((N, N), np.uint8)
    u[2:, C-1:C+2] = 255
    u[3:, C] = 0
    u[C, C] = 16
    malformed['U_slot_same_island'] = u
    for name, raw in malformed.items():
        p, m = build(np.stack([raw, raw]))
        if name == 'U_slot_same_island':
            labels = m.raster_topology.labels[0]
            assert labels[C, C-1] == labels[C, C+1] > 0
        assert not CoupledNetwork(p, m, False, m.shape).links.gray_corners, name

    planes = np.stack([corner(16)]*2)
    for name in ('unresolved_mask', 'cut_pixels', 'blocked_x', 'blocked_y', 'corner_block',
                 'partial_face', 'partial_leaf'):
        p, m = build(planes)
        rt = m.raster_topology
        if name == 'corner_block':
            rt.blocked_x[:, C+1, C] = True
        elif name == 'partial_face':
            i, j, _ = m.faces.T
            t, = np.flatnonzero((m.origin == [C, C]).all(axis=1))
            m.face_aperture = np.ones(len(i))
            m.face_aperture[np.flatnonzero((i == t) | (j == t))[0]] = .5
        elif name == 'partial_leaf':
            m.cover = np.ones(len(m.size))
            m.cover[(m.origin == [C, C]).all(axis=1)] = .5
        else:
            getattr(rt, name)[:, C, C] = True
        assert not CoupledNetwork(p, m, False, m.shape).links.gray_corners, name


def check_slit():
    # Two separate copper bands. The 127/255 fringe in between must not
    # create a contact, either as a thin dielectric or inside a routed slot.
    raw = np.full((N, N), 255, np.uint8)
    raw[:, C] = 127
    for slot in (False, True):
        p, mesh = build(np.stack([raw, raw]), slot=slot)
        net = CoupledNetwork(p, mesh, False, mesh.shape)
        assert not net.links.gray_corners
        x, y = (mesh.centers.T/(PIXEL_MM*1e-3))
        i, j, axis = mesh.faces.T
        middle = (C <= x) & (x < C+1)
        seam = (axis == 0) & (middle[i] | middle[j])
        assert seam.any() and not net.links.foil_copper[:, seam].any()
        if slot:
            assert not np.any(middle & (y > 2) & (y < N-2))
            crossing = ((np.minimum(x[i], x[j]) < C) & (np.maximum(x[i], x[j]) > C+1))
            assert not crossing.any()
        for layer in (0, 1):
            labels = _thermal_copper_components(net, layer)
            assert set(labels[x < C]).isdisjoint(labels[x > C+1])
            dc = Topology(p, {}, {}).labels[layer]
            assert dc[C, C-1] != dc[C, C+1] and dc[C, C] == 0


def check_gerber_gap():
    # Each bank fills 3/4 of its outermost pixel. The shared pixel edge
    # appears conductive in a thresholded raster but not in the 4x artwork.
    shape = [(0, 0), (1.2, 0), (1.2, .8), (0, .8)]
    p, art, *_ = _gerber_problem([_gerber_rect(.05, .05, .5925, .75),
                                  _gerber_rect(.6075, .05, 1.15, .75)], shape, PIXEL_MM)
    p.add_heater(1, 1.e-4, rect=(.1, .1, .3, .3))
    dc = Topology(p, art, dict(pixel_mm=PIXEL_MM))
    assert (dc.raster_topology.raw[0, 16, 23:25] >= 128).all()
    assert dc.spurious_connections_removed and dc.labels[0, 16, 23] != dc.labels[0, 16, 24]
    mesh = quadtree.build(p, 4*PIXEL_MM, max_level=0, max_extra_level=2, halo=2, artwork=art,
                          allow_coarse_raster=True, source_edge_detail=True)
    assert mesh.source_edge_detail['active']
    net = CoupledNetwork(p, mesh, False, mesh.shape)
    i, j, _ = mesh.faces.T
    x = mesh.centers[:, 0]*1000
    gap = (np.minimum(x[i], x[j]) < .6) & (np.maximum(x[i], x[j]) > .6)
    assert gap.any() and not net.links.foil_copper[:, gap].any()
    assert not net.links.gray_corners


def check_straight():
    # A continuous low-coverage fringe must not turn into a parallel trace.
    for turn in range(4):
        raw = np.zeros((N, N), np.uint8)
        raw[:, C] = 64
        raw[:, C+1:] = 255
        planes = np.stack([np.rot90(raw, turn)]*2)
        p, mesh = build(planes)
        net = CoupledNetwork(p, mesh, False, mesh.shape)
        assert mesh.source_edge_detail['straight_pixels'] == 2*(N-2)
        assert mesh.source_edge_detail['corner_pixels'] == 0
        foil = p.board.copper_thickness
        for k, ids, tips, other, f, coated, b in net.links.gray_corners:
            assert len(ids) == 2*(N-2)
            assert (mesh.faces[ids, 2] == turn % 2).all()
            assert not net.links.foil_copper[k, ids].any()
            assert not net.links.copper_width[k, ids].any()
            np.testing.assert_allclose(f, 64/255.)
            contrast = foil[k]*(p.board.materials.k_copper-p.board.materials.k_fr4_inplane)
            expected = 1./(.5/(b+f*contrast) + .5/(b+coated*contrast))
            np.testing.assert_allclose(expected, net.links.foil[k, ids]+net.links.substrate[k, ids],
                                       rtol=5.e-14, atol=0.)
        # The same classified geometry with binary gray-to-resin conversion
        # must have the identical direct copper channels.
        p0, m0 = build(np.where(planes < 128, 0, 255).astype(np.uint8))
        alternate = CoupledNetwork(p0, m0, False, m0.shape)
        np.testing.assert_array_equal(net.links.foil_copper, alternate.links.foil_copper)
    # A single backed corner one pixel from the high board edges must
    # perform no reads beyond the 3 x 3 stencil.
    tip = np.zeros((2, N, N), np.uint8)
    tip[:, -2:, -2:] = 255
    tip[:, -2, -2] = 16
    p, mesh = build(tip)
    assert CoupledNetwork(p, mesh, False, mesh.shape).links.gray_corners


def check_subresolution():
    outline = [(0, 0), (1.2, 0), (1.2, .8), (0, .8)]
    p, art, *_ = _gerber_problem([_gerber_rect(.05, .05, .5975, .75),
                                  _gerber_rect(.6025, .05, 1.15, .75)], outline, PIXEL_MM)
    p.add_heater(1, .1, rect=(.1, .1, .3, .3))
    with np.testing.assert_raises_regex(ValueError, 'pixel_mm'):
        quadtree.build(p, 4*PIXEL_MM, max_level=0, artwork=art, allow_coarse_raster=True,
                       source_edge_detail=True)


def check_scope():
    # Identical corners at either end. Only one falls in the heater window.
    planes = np.zeros((2, N, 128), dtype=np.uint8)
    planes[:, :, :N] = planes[:, :, 96:96+N] = corner(16)
    p, m = build(planes)
    _, old = build(planes, detail=False)
    net = CoupledNetwork(p, m, False, m.shape)
    assert len(old.size) < len(m.size)
    assert sum(len(ids) for _, ids, *_ in net.links.gray_corners) == 8
    for _, _, nodes, *_ in net.links.gray_corners:
        assert np.all(m.origin[nodes] == [C, C])
    # The first retry must undo optional detail only. Original splits,
    # hanging faces, heat capacity and the full matrix must remain intact.
    retry = quadtree.build(p, 4*PIXEL_MM, max_level=0, max_extra_level=2, halo=2,
                           allow_coarse_raster=True, source_edge_detail=True, max_leaves=len(old.size))
    assert not retry.source_edge_detail['active'] and retry.source_edge_detail['reason']
    for field in ('origin', 'pitch', 'faces', 'size'):
        np.testing.assert_array_equal(getattr(retry, field), getattr(old, field))
    original = CoupledNetwork(p, old, False, old.shape)
    restored = CoupledNetwork(p, retry, False, retry.shape)
    assert not original.links.gray_corners and not restored.links.gray_corners
    assert (original.K-restored.K).nnz == 0
    np.testing.assert_array_equal(original.C, restored.C)
    np.testing.assert_allclose(net.C.sum(), original.C.sum(), rtol=1.e-12, atol=0.)


def check_uniform_quadrants():
    from unittest.mock import patch
    # One straight bank starts at x=15. Its right edge pixel and two
    # additional columns stay native. Only x=18..19 may be regrouped.
    planes = np.zeros((2, 32, 32), np.uint8)
    planes[0, :, 15:] = 255
    p, mesh = build(planes)
    with patch('adaptive.quadtree.source_quadrants', return_value=None):
        _, original = build(planes)
    saved = mesh.source_edge_detail['uniform_quadrants']
    assert saved > 0 and len(original.size)-len(mesh.size) == 3*saved
    x, y = mesh.origin.T
    protected = (x >= 12) & (x < 18)
    assert protected.sum() == 6*32 and np.all(mesh.size[protected] == 1)
    assert np.any((x == 18) & (y == 18) & (mesh.size == 2))
    rt = mesh.raster_topology
    targets = rt.refinement_targets(.1, rt.width, rt.height)
    selected = mesh.source_edge_mask

    def retained(**kw):
        grid = quadtree.source_quadrants(p, rt, 1.e-4, targets, selected, 2, {}, **kw)
        return grid is None or grid[9, 9] == 2

    assert not retained()
    for arr, replacement in ((rt.raw, 1), (rt.labels, 101), (rt.cut_pixels, True),
                             (rt.unresolved_mask, True), (rt.blocked_x, True), (rt.blocked_y, True)):
        value = arr[1, 18, 18]
        arr[1, 18, 18] = replacement
        assert retained()
        arr[1, 18, 18] = value
    targets[4, 4] = 2
    assert retained()
    targets[4, 4] = 0
    point = np.array([.00047, .00047])
    assert retained(refine=[point])
    assert retained(contact_boxes=[(point, point)])
    p.add_via(.47, .47, .1)
    assert retained()
    # Swapping the copper bank onto the far layer makes the source-side
    # dielectric the protected region throughout this window.
    _, bare = build(planes[::-1])
    assert bare.source_edge_detail['uniform_quadrants'] == 0


if __name__ == '__main__':
    worst = max(check_legal(turns) for turns in range(4))
    check_ambiguous()
    check_slit()
    check_gerber_gap()
    check_scope()
    check_straight()
    check_subresolution()
    check_uniform_quadrants()
    print(f'PASS gray corners, straight fringes, unresolved gap rejection, two layers, four rotations, nominal and nonlinear SPD, '
          f'max conductance error {worst:.3e} W/K, no false bridges, source scope and budget fallback')
