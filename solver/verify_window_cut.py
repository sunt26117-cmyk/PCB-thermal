"""Native thermal window transfer and conservative edge audits. Run directly on CPU."""
import unittest
from unittest.mock import patch
import numpy as np

from adaptive.coupled import CoupledNetwork
from adaptive.quadtree import build
from adaptive.window_cut import compute_q_cut, cut_indices, window_recorder
from pcbthermal import copper, fvm, laminate
from pcbthermal.model import Problem
import submodel


def window(left=True, bottom=True):
    return dict(cut_edges=dict(left=left, right=True, bottom=bottom, top=True),
                pad_l=int(left), pad_r=1, pad_b=int(bottom), pad_t=1,
                sub_x0=3., sub_y0=2., dx_g=2., dy_g=2., dx_f=1., dy_f=1.)


def adaptive(problem, level=2):
    mesh = build(problem, 1 << level, level, max_extra_level=0)
    return CoupledNetwork(problem, mesh, False, mesh.shape)


class WindowCut(unittest.TestCase):
    def test_transfer(self):
        info = window(False, False)
        for layers in (1, 3):
            with self.subTest(layers=layers):
                problem = Problem.new(31, 23, layers)
                local = adaptive(problem)
                with laminate.using(n_max=2):
                    coarse = fvm.Network(Problem.new(40, 30, layers), 20, 15)
                self.assertGreater(coarse.nl, layers)
                self.assertGreater(local.nl, layers)
                coarse.active[12, 16] = False
                coarse.drop[layers, 12, 15] = True
                state = np.r_[np.random.default_rng(3).normal(size=coarse.C.size), 2., 5.]
                state[:coarse.C.size].reshape(coarse.C.shape)[layers, 12, 15] = 1e6
                aux = dict(Air=coarse.C.size, Shell_in=coarse.C.size + 1)
                names = ['Shell_in', 'Air']
                cut = cut_indices(local, info)
                recorder = window_recorder(coarse, info, cut, local, aux, names)
                regular = fvm.Network(problem, 31, 23)
                baseline = submodel.SlimBoundaryStripRecorder(coarse, info, np.array([], int),
                                                              regular, aux, names)
                display = baseline.extract_init_fine(state)
                np.testing.assert_allclose(recorder.extract_init_fine(state), display)
                rows, cols = np.array([21, 3, 21]), np.array([4, 29, 29])
                with patch.object(recorder, '_interpolate', side_effect=AssertionError):
                    for count in (1, layers, local.nl):
                        np.testing.assert_allclose(recorder.seam_values(state, rows, cols, count),
                                                   display[:count, rows, cols])
                mesh = local.mesh
                x, y = mesh.origin.T
                expected = np.flatnonzero(np.tile((x == 30) | (y == 22), local.nl))
                np.testing.assert_array_equal(cut, expected)
                self.assertLess(len(mesh.size), 31*23)
                layer, cell = divmod(cut, len(mesh.size))
                boundary = np.r_[display[layer, y[cell], x[cell]], 5., 2.]
                recorder.start_segment(0., state, {})
                recorder.append_step(1., 3*state, {})
                recorder.start_segment(1., 7*state, {})
                np.testing.assert_allclose(recorder.sample_theta_B(0, .5), 2*boundary)
                np.testing.assert_allclose(recorder.sample_theta_B(1, 1.), 7*boundary)
                init = recorder.theta_init_fine
                self.assertEqual(init.shape, (local.C.size,))
                np.testing.assert_allclose(init[cut], boundary[:-2])
                self.assertEqual(recorder.memory_bytes(), init.nbytes + 3*boundary.nbytes)
                # An affine field evaluates exactly at the centre of every leaf.
                r, c = np.indices((coarse.ny, coarse.nx))
                coarse.active[:] = True
                field = np.broadcast_to((2*c+1) - 3*(2*r+1), coarse.C.shape).ravel()
                other = window_recorder(coarse, info, cut, local, {}, [])
                other.start_segment(0., field, {})
                cx, cy = mesh.centers.T * 1000
                exact = (3+cx) - 3*(2+cy)
                np.testing.assert_allclose(other.theta_init_fine, np.tile(exact, local.nl), atol=1e-13)

    def test_local_laminate_drop(self):
        net = adaptive(Problem.new(12, 8, 2), 0)
        net.window_drop = np.zeros_like(net.C, dtype=bool)
        x, y = net.mesh.origin.T
        net.window_drop[2:, (x < 3) | (y > 4)] = True
        info = window()
        cut = cut_indices(net, info)
        strip = (x == 0) | (x == 11) | (y == 0) | (y == 7)
        np.testing.assert_array_equal(cut, np.flatnonzero(strip & ~net.window_drop))
        coarse = fvm.Network(Problem.new(20, 15, 2), 10, 8)
        recorder = window_recorder(coarse, info, cut, net, {}, [])
        recorder.start_segment(0., np.full(coarse.C.size, 7.), {})
        np.testing.assert_allclose(recorder.theta_init_fine.reshape(net.C.shape), 7*~net.window_drop)
        np.testing.assert_allclose(recorder.sample_theta_B(0, 0.), np.full(len(cut), 7.))
        # Pin values outside the active ladder carry no cut flux.
        state = np.zeros_like(net.C)
        state[net.window_drop] = np.random.default_rng(6).normal(size=net.window_drop.sum())
        flux = compute_q_cut(net, state, info)
        self.assertEqual(flux['total_W'], 0.)

    def test_uniform_flux(self):
        problem = Problem.new(12, 8, 2)
        problem.board.h_side = 0.
        for layer in (1, 2):
            problem.add_zone(layer, rect=(0, 0, 12, 8))
        net = adaptive(problem, 0)
        regular = fvm.Network(problem, 12, 8)
        x, y = net.mesh.origin.T
        field = np.random.default_rng(9).normal(size=regular.C.shape)
        for info in (window(), window(False, True), window(True, False)):
            expected = submodel.compute_q_cut_local(regular, field, info)
            actual = compute_q_cut(net, field[:, y, x], info)
            self.assertEqual(actual.keys(), expected.keys())
            for k, value in expected.items():
                if isinstance(value, dict):
                    self.assertEqual(actual[k].keys(), value.keys())
                    for subkey, watts in value.items():
                        self.assertAlmostEqual(actual[k][subkey], watts)
                else:
                    self.assertAlmostEqual(actual[k], value)

    def test_hanging_balance(self):
        # Odd dimensions give unit right/top strips touching 2:1 interfaces.
        problem = Problem.new(31, 23, 2)
        mesh = build(problem, 4, 2, max_extra_level=0)
        # Unequal subface apertures prevent the two tangential corrections
        # at any one coarse face from cancelling in the total.
        mesh.face_aperture = np.linspace(.25, 1., len(mesh.faces))
        net = CoupledNetwork(problem, mesh, False, mesh.shape)
        info = window(False, False)
        cut = cut_indices(net, info)
        state = np.random.default_rng(4).normal(size=net.C.size)
        correction = net.correction_rhs(state)
        self.assertGreater(abs(correction[cut].sum()), 1e-8)
        outflow = net.K @ state - net.g.ravel()*state - correction
        flux = compute_q_cut(net, state, info)
        self.assertAlmostEqual(flux['total_W'], -outflow[cut].sum(), places=13)
        self.assertAlmostEqual(flux['total_W'], sum(flux['by_node_layer'].values()))
        self.assertAlmostEqual(flux['total_W'], flux['by_medium']['dielectric_W'])
        self.assertEqual(flux['sides']['left'], 0.)
        self.assertEqual(flux['sides']['bottom'], 0.)
        self.assertEqual(compute_q_cut(net, np.zeros_like(state), info)['total_W'], 0.)
        with self.assertRaises(ValueError):
            cut_indices(net, window())

    def test_variable_copper(self):
        problem = Problem.new(31, 23, 2)
        problem.add_zone(1, rect=(0, 8.25, 31, 15.75))
        problem.add_zone(2, rect=(0, 0, 31, 23))
        net = adaptive(problem)
        info = window(False, False)
        cut = cut_indices(net, info)
        state = np.random.default_rng(39).uniform(0., 180., net.C.size)
        state.flags.writeable = False
        nominal = compute_q_cut(net, state, info)
        original = net.links.foil_copper.copy()
        for level in (1, 2):
            net.attach_boundary(dict(nonlinear=dict(copperK=dict(enabled=True, level=level))), [])
            law = net.boundary.law
            delta, hanging = law.update(state)
            outflow = ((net.K + delta) @ state - net.g.ravel()*state
                       - net.correction_rhs(state, hanging))
            with patch.object(law, '_laplacian', side_effect=AssertionError):
                flux = compute_q_cut(net, state, info)
            self.assertAlmostEqual(flux['total_W'], -outflow[cut].sum(), places=11)
            self.assertNotAlmostEqual(flux['by_medium']['copper_W'], nominal['by_medium']['copper_W'])
            self.assertAlmostEqual(flux['total_W'], sum(flux['by_medium'].values()))
            np.testing.assert_array_equal(original, net.links.foil_copper)

    def test_raster_contact(self):
        # Every boundary-to-interior link crosses a copper/resin transition.
        problem = Problem.new(16, 12, 2)
        raw = np.full((12, 16), 255, np.uint8)
        raw[1:-1, 1:-1] = 0
        problem.imported = copper.imported_from_rasters([raw, 255-raw], 1.)
        net = adaptive(problem, 0)
        net.attach_boundary(dict(nonlinear=dict(copperK=dict(enabled=True, level=2))), [])
        self.assertTrue(net.links.raster_contacts)
        state = np.random.default_rng(21).uniform(0., 180., net.C.size)
        delta, _ = net.boundary.law.update(state)
        outflow = (net.K + delta) @ state - net.g.ravel()*state
        flux = compute_q_cut(net, state, window())
        self.assertAlmostEqual(flux['total_W'], -outflow[cut_indices(net, window())].sum(), places=11)
        self.assertEqual(flux['by_medium']['copper_W'], 0.)

    def test_via_signs(self):
        net = adaptive(Problem.new(12, 8, 2), 0)
        info = window()
        # Synthetic cross-column reduced barrel in both orientations, plus
        # one link entirely within B. Production point barrels stay in-column.
        n = len(net.mesh.size)
        b, i = cut_indices(net, info)[0], np.flatnonzero((net.mesh.origin == [3, 3]).all(axis=1))[0]
        net.links.vias = (np.array([b, i, b]), np.array([n+i, n+b, n+b]), np.array([1., 2., 4.]))
        state = np.zeros(net.C.shape)
        state[1] = 3.
        flux = compute_q_cut(net, state, info)
        self.assertEqual(flux['via_abs_terms_W'], 9.)
        self.assertEqual(flux['via_W'], -3.)
        self.assertEqual(flux['total_W'], -3.)


if __name__ == '__main__':
    unittest.main(verbosity=2)
