"""Check native leaf ladders against the independent regular thermal model."""
from unittest.mock import patch

import numpy as np

from adaptive.window_laminate import adapt
from adaptive.window_mesh import build_window
from adaptive.window_solve import WindowNetwork
from pcbthermal import copper, fvm
from pcbthermal.model import Dielectric, Problem


def compare(kind, layers, side=8.):
    nx, ny = 75, 69
    dx, dy = .47, .52
    w, h = nx*dx, ny*dy
    cuts = dict(left=True, right=True, top=True, bottom=False)
    info = dict(nx_f=nx, ny_f=ny, dx_f=dx, dy_f=dy, cut_edges=cuts)
    problem = Problem.new(w, h, layers, h_side=side)
    board = problem.board
    board.copper_thickness = [70e-6 if i in (0, layers-1) else 35e-6 for i in range(layers)]
    if layers == 4:
        board.dielectrics = [Dielectric(.18e-3), Dielectric(1.03e-3, 'Core', .32, 1.1, 1800, 1050),
                             Dielectric(.18e-3)]
    if kind == 'partial':
        problem.add_zone(1, rect=(3.36, 4.73, 29.49, 32.22))
        problem.add_full_copper(range(2, layers+1))
    elif kind == 'imported':
        plane = np.full((int(np.ceil(h/.1)), int(np.ceil(w/.1))), 255, np.uint8)
        raw = plane.copy()
        raw[:100, :150] = 0
        raw[100, :150] = 179
        problem.imported = copper.imported_from_rasters([plane]*(layers-1)+[raw], .1)
    else:
        problem.add_full_copper()
    if kind == 'translated':
        board.mesh_rings = (np.array([[-8., 0.], [w+5., 0.], [w+5., h+12.], [-8., h+12.]])*1e-3,)
    if layers > 1:
        problem.add_via(w/2, h/2, .32)
    with patch.object(fvm, 'Network', side_effect=AssertionError('fine FVM allocated')):
        mesh, stats = build_window(problem, dict(submodel=dict(smart_mesh=True)), info)
        assert mesh is not None, (kind, layers, stats)
        net = WindowNetwork(problem, mesh)
        before = net.C.sum()
        adapt(net, info)
        assert not hasattr(mesh, 'window_plans')
        net.attach_boundary(dict(nonlinear={}), [])
    ref = fvm.Network(problem, nx, ny, assemble=False)
    if kind == 'translated':
        # Only the bottom edge is real. The other three sides lie inside the board.
        assert np.all(mesh.origin[mesh.edge_length > 0, 1] == 0)
        np.testing.assert_allclose(net.boundary.side.sum(), ref._edge_lengths().sum()*board.total_thickness())
    active = np.broadcast_to(ref.active, ref.C.shape) & ~ref.drop
    assert net.window_reference == np.count_nonzero(active[:, :-1, 1:-1])
    np.testing.assert_allclose(net.C.sum(), before, rtol=2e-13)
    occupied = ~net.window_drop.all(axis=1)
    # A single-sided full plane may collapse the whole ladder to one link.
    np.testing.assert_allclose(net.C[occupied].sum(axis=1), ref.C.sum(axis=(1, 2)), rtol=1e-9)
    np.testing.assert_allclose(net.window_slab.sum(axis=0), board.total_thickness(), rtol=1e-12)
    np.testing.assert_array_equal(net.window_drop[occupied][:, net.owner[net.active]], ~active[:, net.active])
    assert np.all(net.C[~net.window_drop] > 0) and not net.C[net.window_drop].any()
    assert not net.boundary.side[net.window_drop].any()
    if layers > 1:
        (leaf, _, weights), *_ = net.links.via_records[0]
        (row, col, target), *_ = ref.via_records[0]
        np.testing.assert_array_equal(mesh.origin[leaf].T, [col, row])
        np.testing.assert_allclose(weights, target)
    # Every dropped row is a disconnected identity. The row sum of every
    # active row is precisely its thermal conductance to ambient.
    drop = net.window_drop.ravel()
    assert not (net.K - net.K.T).nnz
    assert net.K[drop].nnz == drop.sum() and np.all(net.K.diagonal()[drop] == 1.)
    np.testing.assert_allclose(net.K @ np.ones(net.C.size), net.g.ravel() + drop, atol=1e-14)
    i, j, _ = mesh.faces.T
    missing = net.window_drop[:, i] | net.window_drop[:, j]
    assert not net.G[:net.links.foil.size].reshape(net.links.foil.shape)[missing].any()


if __name__ == '__main__':
    for kind, layers in [('plane', 1), ('plane', 2), ('partial', 1), ('partial', 2),
                         ('partial', 4), ('translated', 2), ('imported', 2)]:
        compare(kind, layers)
    compare('partial', 2, side=0.)
    print('PASS window laminate, active rows, via footprints and physical sidewalls')
