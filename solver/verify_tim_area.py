"""Grid-phase, passive heat rejection and cut-cell checks for rectangular TIM."""
import unittest

import numpy as np
from scipy.sparse import csc_matrix, diags
from scipy.sparse.linalg import spsolve

import engine
import thermal_ports
from pcbthermal.fvm import Network
from verify_submodel import _base_payload


def board(width=None, dynamic=False, x=10., power=.1, layer=1):
    d = _base_payload(20, 10, cu=(35, 35), cell=1., run_mode='steady')
    d.update(sources=[['Q', 1, 10, 5, 4, 4, power]], probes=[['P', 1, 10, 5, 4, 4]],
             nonlinear=dict(enabled=False, deductTimOcclusion=True, tLimitC=75.), fields=True)
    if width is not None:
        pad = [layer, x, 5, width, 4, 10000]
        if dynamic:
            d['heatsinkBlocks'] = [dict(dynamic=True, name='B', pads=[pad], mass_g=10,
                                        cp=900, r_sink_K_W=2.)]
        else:
            d['pads'] = [pad]
    return d


def contacts(net, d, dynamic):
    if dynamic:
        k, *_ = thermal_ports.extend(net, d, np.zeros((net.C.size, 1)), dict(notes=[]))
        g = -k[:-1, -1].toarray().reshape(net.C.shape)
    else:
        g = net.g_heatsink
    masks = engine.build_tim_occlusion_masks(net, d)
    return g, np.array(masks) * net.cover * net.dx * net.dy


class TimArea(unittest.TestCase):
    def test_bare_board(self):
        result = engine.run(board())
        self.assertAlmostEqual(result['steady'][0][0], 21.01889744016717, delta=1.e-8)
        net = engine.prepare(board())['net']
        g, occ = contacts(net, board(), False)
        self.assertFalse(g.any())
        self.assertFalse(occ.any())

    def test_limit(self):
        for dynamic in (False, True):
            for w in (.3, .5):
                with self.subTest(dynamic=dynamic, width=w):
                    result = engine.run(board(w, dynamic, power=1.))
                    # Even with no spreading resistance and full films under the TIM.
                    bound = 25 + 1.e6 / ((12 + 10)*200 + 8*60*1.6 + 10000*w*4)
                    print(dynamic, w, bound, result['peak_ref_C'], result['verdict'], result['balance'])
                    self.assertGreaterEqual(result['peak_ref_C'], bound)
                    self.assertEqual(result['verdict'], 'exceeded' if w == .3 else 'pass')

    def test_probe(self):
        ctx = engine.prepare(board())
        net = ctx['net']
        for w in (.2, .3, .5):
            area = np.zeros_like(net.C)
            area[0, 3:7, 9:11] = .5*w*1.e-6
            base = net.K + diags(area.ravel() * (10000 - 12))
            g = csc_matrix(10000 * area.reshape(-1, 1))
            for dynamic in (False, True):
                with self.subTest(dynamic=dynamic, width=w):
                    # Eliminate the shared block analytically on the bare PCB matrix.
                    k = base - (g @ g.T)/(.5 + g.sum()) if dynamic else base
                    t = spsolve(k, .1 * ctx['Q_unit_board'][:, 0])
                    expected = (ctx['W_board'] @ t).item()
                    rise = engine.run(board(w, dynamic))['steady'][0][0]
                    print(dynamic, w, expected, rise)
                    self.assertLess(abs(rise - expected), 1.e-5)

    def test_phase(self):
        for dynamic in (False, True):
            for w in (.2, .3, .5):
                for x in np.linspace(10., 11., 17):
                    with self.subTest(dynamic=dynamic, width=w, x=x):
                        d = board(w, dynamic, x)
                        net = engine.prepare(d)['net']
                        g, occ = contacts(net, d, dynamic)
                        area = 4*w*1.e-6
                        print(dynamic, w, x, g.sum(), occ.sum())
                        self.assertLess(abs(g.sum()/(10000*area) - 1), 1.e-8)
                        self.assertLess(abs(occ.sum()/area - 1), 1.e-8)

    def test_cut_cell(self):
        for dynamic in (False, True):
            for x, width, effective in ((10.5, .2, 0.), (10.1, .2, .2), (10.5, 1., .6)):
                with self.subTest(dynamic=dynamic, x=x):
                    d = board(width, dynamic, x, layer=2)
                    problem = engine.prepare(d)['net'].problem
                    # A slot in partially occupied cells, with a strip on either side.
                    outer = np.array([[0, 0], [20, 0], [20, 10], [0, 10]]) * .001
                    slot = np.array([[10.3, 2], [10.7, 2], [10.7, 8], [10.3, 8]]) * .001
                    problem.board.mesh_rings = (outer, slot)
                    net = Network(problem, 20, 10)
                    g, occ = contacts(net, d, dynamic)
                    expected = np.zeros_like(occ)
                    expected[1, 3:7, 10] = effective * 1.e-6
                    np.testing.assert_allclose(g[:2], 10000*expected, rtol=1.e-10, atol=1.e-15)
                    np.testing.assert_allclose(occ, expected, rtol=1.e-10, atol=1.e-19)

    def test_outline(self):
        for dynamic in (False, True):
            with self.subTest(dynamic=dynamic):
                d = board(.6, dynamic, x=10.5)
                problem = engine.prepare(d)['net'].problem
                # The edge of the board cuts the TIM at 10.4 mm.
                problem.board.outline = np.array([[0, 0], [10.4, 0], [10.4, 10], [0, 10]]) * .001
                net = Network(problem, 20, 10)
                g, occ = contacts(net, d, dynamic)
                self.assertAlmostEqual(g.sum(), .008, delta=1.e-14)
                self.assertAlmostEqual(occ.sum(), .8e-6, delta=1.e-18)


if __name__ == '__main__':
    unittest.main(verbosity=2)
