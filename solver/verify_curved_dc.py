"""Synthetic annular copper, with exact circular bores and rotating triangle numbering."""
from types import SimpleNamespace
import unittest

import numpy as np
import shapely as s

from adaptive.hybrid_bores import attach_bores
from adaptive.hybrid_fem import operators
from adaptive.hybrid_mesh import Mesh
from adaptive.current_sections import _Plane
from electrical import mixed_dc
from pcbthermal.model import Board, Via


def annulus(n, angle, *, uneven=False):
    center = np.array([5., 5.])
    step = 2*np.pi/n
    theta = angle+step*np.arange(n)
    if uneven:
        theta[1] -= .15*step
        theta[2] += .3*step
    direction = np.column_stack((np.cos(theta), np.sin(theta)))
    rings = [center+r*direction for r in (1., 2.6, 3.4)]
    tri = []
    for band in range(2):
        for k in range(n):
            j = (k+1) % n
            for vertices in ([j, k, n+k], [j, n+k, n+j]):
                tri.append(np.roll(np.asarray(vertices)+band*n, (band+k) % 3))
    mesh = Mesh(np.vstack(rings), np.asarray(tri), np.empty((0, 4), int))
    specs = {tuple(center): (1., n)}
    mesh = attach_bores(mesh, specs)
    op = operators(mesh)
    domain = s.Polygon(rings[-1], [rings[0]])
    fill = np.zeros((3, len(tri)), bool)
    fill[0] = True
    # Only two adjacent angular strips of the lower foil reach the wall.
    fill[2] = np.tile(np.repeat(np.arange(n) < 2, 2), 2)
    lower = s.union_all(s.polygons(mesh.xy[mesh.tri[fill[2]]]))
    board = Board(width=.01, height=.01, layers=3, copper_thickness=[35.e-6]*3)
    heat = SimpleNamespace(board=board, integration_mesh=mesh, fill=fill, op=op, mean=op.mean,
                           C=np.ones((3, len(mesh.xy))))
    case = SimpleNamespace(domain=domain, copper=[domain, s.Polygon(), lower],
                           curved_rims=specs, vias=[(*center, 2.)], via_indices=[7],
                           bounds=(0., 0., 10., 10.))
    return case, heat


def drive():
    return dict(current_A=2., alpha_per_K=0., return_mode='shared', name='Annulus',
                ports=[dict(via_index=7, layer=k) for k in (1, 3)])


class CircularDC(unittest.TestCase):
    def test_perimeter_contacts_barrel_and_transpose(self):
        for n in (8, 12, 16):
            with self.subTest(n=n):
                case, heat = annulus(n, np.pi/n)
                layout = mixed_dc._Layout(case, heat)
                via, cells, sides, length, perimeter = layout.rims
                np.testing.assert_allclose(length, 2*np.pi/n, rtol=1.e-12)
                np.testing.assert_allclose(perimeter, [2*np.pi], rtol=1.e-12)
                self.assertEqual(len(np.unique(cells)), n)
                cfg = drive()
                # An electrode enclosing the drilled region exercises the CAD
                # chord-area audit while the foil operator retains the true area.
                cfg['ports'][0] = dict(layer=1, x_mm=5., y_mm=5., w_mm=10., h_mm=10.)
                dc = mixed_dc.build(case, heat, cfg, .1)
                net, = dc.members
                board = heat.board
                area = Via(.005, .005, .002).copper_area(board.via_plating)
                height = np.sum(board.gap_thicknesses())+2*board.copper_thickness[0]
                power, result = dc.solve(20.)
                expected = cfg['current_A']**2*1.724e-8*height/area
                np.testing.assert_allclose(result['via_W'], expected, rtol=5.e-12)
                np.testing.assert_allclose(result['ports'][0]['current_A'], 2., atol=1.e-12)
                np.testing.assert_allclose(result['vias'][0]['rim_contact'], [1., 0., 2/n])
                np.testing.assert_allclose(power.sum(axis=1), [expected/2, 0., expected/2],
                                           atol=1.e-13)
                np.testing.assert_allclose(power[0, cells], expected/(2*n), rtol=1.e-11)
                self.assertFalse(power[~heat.fill].any())
                self.assertEqual(len(net.mesh.curves.cell), n+2)
                np.testing.assert_allclose(net.op.areas, np.tile(heat.op.areas, 3)[net.rows])
                barrel = net.vias
                T = np.linspace(12., 78., len(net.rows))
                load = np.array([[.7, .3, .5]])
                np.testing.assert_allclose(T @ barrel.deposit(load), (barrel.sample(T)*load).sum())

    def test_missing_wrong_edge_and_antipad(self):
        case, heat = annulus(8, .17)
        mesh = heat.integration_mesh
        _, outer = mixed_dc._sides(mesh)
        arcs = mesh.curves
        wrong = SimpleNamespace(cell=arcs.cell, side=(arcs.side+1)%3, length=arcs.length)
        wrong_owner = SimpleNamespace(cell=arcs.cell, side=arcs.side, length=arcs.length,
                                      center=arcs.center+1.)
        for tags in (wrong, wrong_owner, None):
            with self.assertRaises(ValueError):
                mixed_dc._rims(case, outer, SimpleNamespace(curves=tags))
        cfg = drive()
        cfg['ports'][1]['layer'] = 2
        with self.assertRaises(mixed_dc.ConnectivityError):
            mixed_dc.build(case, heat, cfg, .1)

    def test_unequal_contact_arcs(self):
        case, heat = annulus(8, .27, uneven=True)
        dc = mixed_dc.build(case, heat, drive(), .1)
        power, report = dc.solve(20.)
        via, = report['vias']
        np.testing.assert_allclose(via['rim_contact'], [1., 0., 2.3/8], rtol=1.e-12)
        # The second arc spans 1.45 nominal intervals, the first spans .85.
        np.testing.assert_allclose(power[2, 2]/power[2, 0], 1.45/.85, rtol=1.e-11)

    def test_distinct_curved_and_polygon_holes(self):
        case, heat = annulus(8, .39)
        mesh = heat.integration_mesh
        # The legacy octagon is axis aligned, while the curved octagon is
        # rotated. A reversed via list exercises association by geometry.
        c, sn = np.cos(-.39), np.sin(-.39)
        legacy = .5*(mesh.xy-[5., 5.]) @ np.array([[c, sn], [-sn, c]])+[10.4, 5.]
        domain = s.Polygon(legacy[-8:], [legacy[:8]])
        merged = Mesh(np.vstack((mesh.xy, legacy)), np.vstack((mesh.tri, mesh.tri+len(mesh.xy))),
                      mesh.quad)
        heat.integration_mesh = attach_bores(merged, case.curved_rims)
        heat.op = operators(heat.integration_mesh)
        heat.mean = heat.op.mean
        heat.C = np.ones((3, len(merged.xy)))
        heat.fill = np.tile(heat.fill, 2)
        case.domain = case.domain.union(domain)
        case.bounds = (0., 0., 13., 10.)
        heat.board.width = .013
        case.vias.insert(0, (10.4, 5., 1.))
        case.via_indices.insert(0, 19)
        cfg = drive()
        cfg['ports'][0]['via_index'] = 19
        with self.assertRaises(mixed_dc.ConnectivityError):
            mixed_dc.build(case, heat, cfg, .1)
        cfg['ports'][1]['via_index'] = 19
        cfg['additional_networks'] = [dict(drive(), name='Curved')]
        dc = mixed_dc.build(case, heat, cfg, .1)
        _, report = dc.solve(20.)
        self.assertEqual({v['via_index'] for v in report['vias']}, {7, 19})
        payload = dc.mesh_geometry()
        self.assertTrue(all(row[0] >= len(dc.members[0].mesh.tri) for row in payload['curved_edges']))
        self.assertEqual(len(payload['curved_edges']), 10)
        heat.isothermal = True
        cold = mixed_dc.build(case, heat, cfg, .1)
        power, report = cold.solve(37.)
        masks = []
        def diagnose(index, fields, origin):
            np.testing.assert_allclose(fields[3].sum(), report['networks'][index]['copper_W'])
            masks.append(fields[0] > 0.)
        cold.add_fields(report, maps=False, diagnose=diagnose)
        self.assertFalse((masks[0] & masks[1]).any())
        np.testing.assert_allclose(power.sum(), report['copper_W'])

    def test_curved_current_and_raster_watts(self):
        case, heat = annulus(8, np.pi/8)
        layout = mixed_dc._Layout(case, heat)
        cfg = drive()
        key, dest = layout.contact(cfg['ports'][1])
        # A remote area source on the outer band drives a nonconstant foil field.
        net = mixed_dc._Network(layout, key, cfg, [np.array([21]), dest], (1.724e-8, 0., 20.), None)
        result, _ = net.solve(np.full(heat.fill.size, 20.), cfg['current_A'])
        self.assertGreater(result['foil_W'], 0.)
        self.assertLess(result['power_error_W'], 1.e-11)
        nx, pitch = 500, .02
        accum = np.zeros((7, 3*nx*nx))
        mixed_dc._raster(net, accum, np.zeros(2), pitch, nx, nx)
        np.testing.assert_allclose(accum[0].sum(), net.op.areas.sum(), rtol=1.e-12)
        np.testing.assert_allclose(accum[3].sum(), result['copper_W'], rtol=1.e-11)
        self.assertGreater(abs(accum[4:6]).max(), 0.)
        # Every point of each such square lies inside the actual drill.
        p = (np.arange(nx)+.5)*pitch-5.
        void = np.hypot(p[:, None], p) < 1.-pitch/np.sqrt(2)
        self.assertFalse(accum[0].reshape(3, nx, nx)[:, void].any())

    def test_diagnostic_window_at_circular_contact(self):
        case, heat = annulus(8, -np.pi/8)
        net, = mixed_dc.build(case, heat, drive(), .1).members
        mesh = net.mesh
        rows = np.flatnonzero((net.rows == 0))
        cell, = rows
        row = mesh.curves.rows(rows)[0]
        side = mesh.curves.side[row]
        apex_node = mesh.tri[cell, (side+2) % 3]
        origin = mesh.curves.center[row]
        apex = mesh.xy[apex_node]-origin
        net.voltage = np.zeros(net.n)
        net.voltage[apex_node] = 1.
        net.foil_rho = net.foil.copy()
        net.foil_loss = net.op.energy(net.voltage, 1.)
        plane = _Plane(net, rows, case.copper[0])
        np.testing.assert_allclose(plane.window(origin, 8.), net.foil_loss[cell])
        self.assertEqual(plane.window(origin+[.96, 0.], .02), 0.)
        self.assertIsNone(plane._integrate(origin+[1.03, 0.], .14, np.array([0., 1.])))

        # Independent integration in Cartesian coordinates. The square
        # straddles the circular boundary, with its other three edges
        # wholly inside this triangle's straight-sided envelope.
        t, w = np.polynomial.legendre.leggauss(24)
        h = .015
        y = h*t
        left = np.sqrt(1.-y*y)
        half = (1.+h-left)*.5
        x = left[:, None]+half[:, None]*(1.+t)
        q = np.stack((x-apex[0], np.broadcast_to(y[:, None]-apex[1], x.shape)), axis=-1)
        k = apex @ apex-1.
        dot = -(q @ apex)
        u = (dot+np.sqrt(dot*dot-k*np.sum(q*q, axis=-1)))/k
        # Implicitly differentiate |u*apex + q|² = u², where V=1-u.
        p = u[:, :, None]*apex+q
        grad2 = np.sum(p*p, axis=-1)/(p @ apex-u)**2
        expected = h*(w*half) @ grad2 @ w
        np.testing.assert_allclose(plane.window(origin+[1., 0.], 2*h), expected, rtol=1.e-10)


if __name__ == '__main__':
    unittest.main()
