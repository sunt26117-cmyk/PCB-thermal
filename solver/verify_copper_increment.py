"""In-plane copper updates against independent full integration and projection."""
from copy import copy
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import scipy.sparse as sp
import shapely as s

from adaptive.hybrid_heat import build_heat
from adaptive.mixed_primary import Boundary
from pcbthermal.model import Board
from physics_nonlinear import copper_k_at_temp


def _stack(copper=None, vias=()):
    board = Board(width=.005, height=.004, thickness=.001, layers=2,
                  copper_thickness=[70.e-6, 35.e-6], h_top=7., h_bottom=9., h_side=4., ambient=28.)
    domain = s.box(0., 0., 5., 4.)
    for x, y, diameter in vias:
        domain -= s.Point(x, y).buffer(.5*diameter, quad_segs=8)
    copper = copper or [s.box(.73, .61, 4.15, 3.29), s.box(.76, .58, 4.125, 3.41)]
    return build_heat(domain, .58, copper, thickness_um=[70, 35], dielectric_mm=[.895],
                      h=0., ambient_C=28., board_template=board, full_board=True, cut_C=None,
                      vias=vias, monitor_vias=True)


def _boundary(h, level, films=False, vias=()):
    system = SimpleNamespace(heat=h, case=SimpleNamespace(vias=vias))
    cfg = dict(enabled=True, autoNaturalConv=films, convectionInputMode='conv_only',
               radiation=dict(enabled=films), copperK=dict(enabled=True, level=level,
               kRef=h.board.materials.k_copper+8., aK=-.5, tRef=28.))
    return Boundary(system, SimpleNamespace(board=h.board), dict(nonlinear=cfg))


def _reference(h, t, level):
    """Old positive-minus-negative stiffness assembly on the physical mesh."""
    p = h.prolong_xy
    physical = t if p is None else (p @ t.T).T
    temp = (h.op.mean @ physical.T).T
    if level == 1:
        temp = np.average(temp, weights=h.op.areas, axis=1)[:, None]
    k0 = h.board.materials.k_copper
    kv = copper_k_at_temp(temp+h.board.ambient, k0+8., -.5, 28.)
    blocks = []
    for k, thickness in enumerate(h.board.copper_thickness):
        sheet = (kv[k]-k0)*h.fill[k]*thickness
        delta = h.op.stiffness(np.maximum(sheet, 0.))-h.op.stiffness(np.maximum(-sheet, 0.))
        blocks.append(delta if p is None else p.T @ delta @ p)
    return kv.ravel(), sp.block_diag(blocks, format='csr')


class CopperIncrement(unittest.TestCase):
    def test_signed_updates_and_packages(self):
        for reduced in (False, True):
            h = _stack()
            self.assertTrue(len(h.mesh.tri) and len(h.mesh.quad))
            if reduced:
                self.assertGreater(h.reduce_slivers(.12), 0)
                self.assertIsNone(h.prolong)  # No barrels on this board.
            # An extra passive branch exercises the extended CSC path, with
            # arbitrary board/auxiliary entries that must not change.
            base = sp.block_diag([h.K, sp.csr_matrix((1, 1))], format='csc')
            v = np.zeros(base.shape[0])
            v[0], v[-1] = 1., -1.
            link = sp.csc_matrix(v[:, None])
            base += link @ link.T
            original = base.copy()
            ground = np.r_[h.g.ravel(), 0.]
            rise = h.mesh.xy[:, 0]*12
            varying = np.array([rise-18., rise+10.])
            for level in (1, 2):
                with self.subTest(level=level, reduced=reduced):
                    boundary = _boundary(h, level)
                    first = graph = None
                    for t in (varying, np.full_like(varying, 16.), -varying, varying):
                        kv, delta = _reference(h, t, level)
                        state = np.r_[t.ravel(), 777.]
                        with patch.object(h.op, 'stiffness', side_effect=AssertionError('rebuilt K')):
                            matrix, g, _, _, signature = boundary.system(base, ground, state)
                        np.testing.assert_array_equal(g, ground)
                        np.testing.assert_allclose(signature[6:], kv, atol=1.e-12, rtol=0.)
                        expected = original + sp.block_diag([delta, sp.csr_matrix((1, 1))])
                        np.testing.assert_allclose((matrix-expected).data, 0., atol=1.e-13)
                        np.testing.assert_allclose((matrix-matrix.T).data, 0., atol=1.e-14)
                        np.testing.assert_allclose(matrix @ np.ones_like(g), g, atol=1.e-13)
                        np.linalg.cholesky(matrix.toarray())
                        if first is None:
                            self.assertLess(kv.min(), h.board.materials.k_copper)
                            self.assertGreater(kv.max(), h.board.materials.k_copper)
                            first = matrix.copy()
                            graph = matrix.indptr.copy(), matrix.indices.copy()
                        np.testing.assert_array_equal(matrix.indptr, graph[0])
                        np.testing.assert_array_equal(matrix.indices, graph[1])
                    np.testing.assert_array_equal(matrix.data, first.data)
                    np.testing.assert_array_equal(base.data, original.data)

    def test_projected_films_and_barrels(self):
        vias = [(2., 2., .4)]
        h = _stack(vias=vias)
        full = _boundary(copy(h), 2, True, vias)
        self.assertTrue(h.barrel_strips)
        self.assertGreater(h.reduce_slivers(.12), 0)
        boundary = _boundary(h, 2, True, vias)
        t = np.linspace(3., 65., h.C.size).reshape(h.C.shape)
        theta = h.prolong @ t.ravel()
        _, g_full, _, _, sig_full = full.system(full.heat.K, full.heat.g.ravel(), theta)
        matrix, g, _, _, sig = boundary.system(h.K, h.g.ravel(), t.ravel())
        np.testing.assert_allclose(sig, sig_full, atol=1.e-12)
        np.testing.assert_allclose(g, h.prolong.T @ g_full, atol=1.e-15)
        _, delta = _reference(h, t, 2)
        expected = h.K + delta + sp.diags(g-h.g.ravel())
        np.testing.assert_allclose((matrix-expected).data, 0., atol=1.e-13)
        np.testing.assert_allclose(matrix @ np.ones_like(g), g, atol=1.e-13)
        flux = boundary.flux(t.ravel())
        self.assertAlmostEqual(g @ t.ravel(), flux['convection_W']+flux['radiation_W'])

    def test_reference_cancellation(self):
        h = _stack()
        boundary = _boundary(h, 2)
        hot = np.full(h.C.shape, 35.)
        _, delta = _reference(h, hot, 2)
        # Simulate a pair whose two incident element terms canceled exactly
        # at nominal k. Changing k must restore the missing CSR entries.
        i, j = (ids[0] for ids in sp.triu(delta, k=1).nonzero())
        base = h.K.copy()
        base[i, j] = base[j, i] = 0.
        base.eliminate_zeros()
        nominal = boundary.system(base, h.g.ravel(), np.full(h.C.size, 16.))[0]
        heated = boundary.system(base, h.g.ravel(), hot.ravel())[0]
        np.testing.assert_array_equal(heated.indptr, nominal.indptr)
        np.testing.assert_array_equal(heated.indices, nominal.indices)
        np.testing.assert_allclose((heated-base-delta).data, 0., atol=1.e-13)
        self.assertNotEqual(heated[i, j], 0.)

    def test_no_copper(self):
        h = _stack([s.Polygon(), s.Polygon()])
        for level in (1, 2):
            boundary = _boundary(h, level, True)
            matrix, g, _, _, _ = boundary.system(h.K, h.g.ravel(), np.ones(h.C.size))
            np.testing.assert_allclose((matrix-h.K-sp.diags(g-h.g.ravel())).data, 0., atol=1.e-15)


if __name__ == '__main__':
    unittest.main()
