"""Offline checks of the direct thermal window forest and its admission guards."""
from unittest.mock import patch

import numpy as np

from adaptive.coupled import CoupledNetwork
from adaptive.window_mesh import build_window
from pcbthermal import copper, fvm, memory
from pcbthermal.model import Problem


def _window():
    w, h, nx, ny = 31.83, 40.91, 61, 83
    info = dict(nx_f=nx, ny_f=ny, dx_f=w/nx, dy_f=h/ny,
                cut_edges=dict(left=True, right=False, bottom=False, top=True))
    return Problem.new(w, h, 2), dict(submodel=dict(smart_mesh=True)), info


def _check(p, d, info):
    with patch.object(fvm, 'Network', side_effect=AssertionError('fine FVM allocated')):
        mesh, meta = build_window(p, d, info)
        assert meta['mode'] == 'native' and not meta['reason'], meta
        nx, ny = info['nx_f'], info['ny_f']
        assert mesh.shape == (ny, nx) and mesh.extra_level == 0
        assert len(mesh.size) == meta['leaves'] <= .85 * meta['reference']
        np.testing.assert_allclose(mesh.pitch*1e3, [info['dx_f'], info['dy_f']], rtol=1e-13)
        a, b, _ = mesh.faces.T
        assert np.all(mesh.size[a] <= 2*mesh.size[b]) and np.any(mesh.size[a] > mesh.size[b])
        owner = np.zeros(mesh.shape, np.uint8)
        for (x, y), size in zip(mesh.origin, mesh.size):
            block = owner[y:y+size, x:x+size]
            assert block.shape == (size, size) and not block.any()
            block[:] = size
        assert np.count_nonzero(owner) == meta['reference']
        assert np.count_nonzero(owner == 1) == meta['protected']
        # Left/top cuts contain B plus two I rows, right/bottom are physical.
        for side in (owner[:, :3], owner[-3:], owner[:, -2:], owner[:2]):
            assert np.all(side == 1)
        net = CoupledNetwork(p, mesh, False, mesh.shape)
        assert net.nl > p.board.layers and net.C.shape == (net.nl, len(mesh.size))
        assert np.all(net.C > 0)
    return owner, net


def drawn():
    p, d, info = _window()
    p.add_full_copper([1]).add_zone(2, rect=(0, 0, 7.71, 40.91))
    p.add_heater(1, 1., rect=(11., 9., 14., 11.), name='Q')
    p.add_via(22., 18., diameter=.35)
    d.update(pads=[[2, 12., 29., 2., 2., 120.]],
             heatsinkBlocks=[dict(dynamic=True, pads=[[1, 24., 31., 2., 2., 300.]])],
             probes=[['T', 2, 18., 24., .1, .17]])
    owner, net = _check(p, d, info)
    assert owner.all()
    assert np.all(owner[:, int(7.71/info['dx_f'])] == 1)
    for x, y, w, h in ((12.5, 10., 3., 2.), (22., 18., .35, .35),
                        (12., 29., 2., 2.), (24., 31., 2., 2.), (18., 24., .1, .17)):
        i, j = np.floor([(x-w/2)/info['dx_f'], (y-h/2)/info['dy_f']]).astype(int)
        r, t = np.ceil([(x+w/2)/info['dx_f'], (y+h/2)/info['dy_f']]).astype(int)
        assert np.all(owner[j-2:t+2, i-2:r+2] == 1)
    np.testing.assert_allclose(net.metal_area.sum(axis=1)*1e6, [31.83*40.91, 7.71*40.91])


def ring():
    p, d, info = _window()
    p.add_full_copper()
    outer = np.array([[0, 0], [31.83, 0], [31.83, 40.91], [0, 40.91]])*1e-3
    hole = np.array([[13, 17], [13, 21], [21, 21], [21, 17]])*1e-3
    p.board.mesh_rings = (outer, hole)
    owner, net = _check(p, d, info)
    mesh = net.mesh
    assert owner[39, 32] == 0 and np.all(mesh.size[mesh.edge_length > 0] == 1)
    np.testing.assert_allclose(mesh.area.sum()*1e6, 31.83*40.91 - 8*4)


def imported():
    p, d, info = _window()
    # Top-down artwork rounds up at the bottom and right. Neither of the
    # features below can be reliably found from thermal cell centres.
    raw = np.full((410, 319), 255, np.uint8)
    back = raw.copy()
    raw[123, 83:199] = 0
    back[308, 215] = 47
    p.imported = copper.imported_from_rasters([raw, back], .1)
    owner, net = _check(p, d, info)
    assert net.mesh.raster_topology.y_origin < 0
    for k, mask in enumerate((raw, back)):
        fraction = copper.resample_coverage(mask, .0001, p.board.width, p.board.height, *owner.shape)
        assert np.any(fraction < .9999) and np.all(owner[fraction < .9999] == 1)
        np.testing.assert_allclose(net.metal_area[k].sum(), fraction.sum()*net.dx*net.dy, rtol=1e-6)
    back[:, 158] = 0
    p.imported = copper.imported_from_rasters([raw, back], .1)
    mesh, meta = build_window(p, d, info)
    assert mesh is None and '铜岛' in meta['reason'], meta


def fallback():
    p, d, info = _window()
    assert build_window(p, {}, info)[0] is None
    with patch.object(memory, 'check_desktop_budget', return_value=(False, {})), \
            patch('adaptive.window_mesh.quadtree.build', side_effect=AssertionError('over budget')):
        mesh, meta = build_window(p, d, info)
    assert mesh is None and '预算' in meta['reason']
    p.add_zone(1, rect=(0., 0., 15.8, 40.91)).add_zone(1, rect=(16., 0., 31.83, 40.91))
    mesh, meta = build_window(p, d, info)
    assert mesh is None and '铜岛' in meta['reason'], meta
    p, d, info = _window()
    p.add_heater(1, 1., rect=(1., 1., 30., 39.))
    mesh, meta = build_window(p, d, info)
    assert mesh is None and '15%' in meta['reason'], meta


if __name__ == '__main__':
    drawn()
    ring()
    imported()
    fallback()
    print('PASS direct thermal window mesh')
