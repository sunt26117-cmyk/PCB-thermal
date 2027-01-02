"""Offline P3 reuse oracles. Run with python -B solver/verify_nonmatching_reuse.py."""
import unittest
from unittest.mock import patch

import numpy as np
import shapely as s
from scipy.sparse.linalg import spsolve

from adaptive import mixed_backend
from adaptive.hybrid_heat import build_heat
from adaptive.nonmatching_direct import build_independent
from adaptive.nonmatching_session import IndependentSession
from pcbthermal import fvm, memory
from pcbthermal.slotwall import PlatedSlot


class Reuse(unittest.TestCase):
    def setUp(self):
        self.domain = domain = s.box(0, 0, 3, 2)
        ref = build_heat(domain, .45, [domain]*2, thickness_um=[35]*2, dielectric_mm=[1.53],
                         thickness_mm=1.6, h=20., ambient_C=25., cut_C=None)
        self.board = ref.board
        self.args = dict(board=self.board, domain=domain, copper=[domain]*2, pitch=.5,
                         controls=True, fast_matching=True, overlap_workers=2)
        self.session = IndependentSession(coarse_mm=1.)
        self.addCleanup(self.session.close)

    def solve(self, w=.01, **kw):
        kw.setdefault('sources', [(0, self.domain, w)])
        return self.session.solve(**dict(self.args, **kw))

    def test_cauer_session(self):
        package = ((0, 'Q', ((2., .1),)),)
        for controls in (True, False):
            last = None
            for power in (.01, .02, 0.):
                step = self.solve(power, controls=controls, packages=package, dt=.25, previous=last)
                m = self.session.model
                self.assertEqual(len(step.field), sum(len(mesh.xy) for mesh in m.meshes))
                self.assertAlmostEqual(m.power.sum(), power)
                self.assertEqual(step.stats['matrix_reused'], last is not None)
                # Whole-surface contact on insulated edges gives uniform T
                # on each layer. Check the junction row independently.
                tj = step.rise[-1]
                pad = step.field[:len(m.meshes[0].xy)]
                self.assertAlmostEqual(float(np.ptp(pad)), 0., places=7)
                old = last.rise[-1] if last else 0.
                self.assertAlmostEqual((tj-pad.mean())/2 + .1*(tj-old)/.25, power, places=8)
                last = step
            with self.assertRaises(ValueError):
                self.solve(controls=controls, packages=((0,'Q',((3.,.1),)),), previous=last, dt=.25)
        for bad in (package*2, ((0,'Q',((2.,-.1),)),)):
            with self.assertRaises(ValueError):
                self.solve(packages=bad)

    def test_uniform_rc(self):
        # Independent 1-D analytic slab network, temperature rises in K.
        b = self.board
        area = 6.e-6
        G = b.gap_properties()[0][0]*area/b.gap_thicknesses()[0]
        h = float(b.face_film_h(20., 0, np.array([1.]))[0])
        K = np.array([[G+h*area, -G], [-G, G+h*area]])
        m = b.materials
        C = area*(35e-6*m.rho_copper*m.cp_copper+.765e-3*m.rho_fr4*m.cp_fr4)
        last = None
        truth = np.zeros(2)
        worst = 0.
        for i, (dt, w) in enumerate([(None,.01), (None,.015), (.1,.02), (.1,.012), (.2,.008)]):
            state = self.solve(w, dt=dt, previous=last)
            mass = C/dt if dt else 0.
            old = truth if last is not None else np.zeros(2)
            truth = np.linalg.solve(K+mass*np.eye(2), np.array([w,0])+mass*old)
            if dt:
                last = state
            expected = np.repeat(truth, len(state.field)//2)
            worst = max(worst, np.max(abs(expected-state.field)))
            np.testing.assert_allclose(state.field, expected, rtol=0., atol=1.e-7)
            self.assertEqual(state.stats['assembly_reused'], i>0)
            self.assertEqual(state.stats['numeric_builds'], 0 if i in (1,3) else 2)
            self.assertEqual(state.stats['coarse_reused'], i in (1,3))
            self.assertLess(state.stats['balance_W'], 1.e-7)
        print('analytical slab max K', worst, state.stats['actual'])
        fresh = self.solve(.02, dt=.1)
        cold = np.linalg.solve(K+C/.1*np.eye(2), [.02,0])
        np.testing.assert_allclose(fresh.field, np.repeat(cold, len(fresh.field)//2), rtol=0., atol=1.e-7)

    def test_sources(self):
        regions = (s.box(0,0,1,1), s.box(.5,.5,1.5,1.5), self.domain)
        for i, powers in enumerate([(.01,.02,.005), (.02,.003,.006), (.02,0.,.006), (.02,.003,.006)]):
            sources = [(k,r,w) for k,r,w in zip((0,0,1),regions,powers)]
            state = self.solve(sources=sources)
            base = build_independent(**self.args, sources=sources)
            ref = spsolve(base.K, base.power)
            np.testing.assert_allclose(state.rise, ref, atol=1.e-7, rtol=0.)
            self.assertEqual(state.stats['assembly_reused'], i==1)
            print('multi W', powers, 'max K', np.max(abs(ref-state.rise)), state.stats)
        self.assertFalse(self.solve(0.).rise.any())
        self.assertFalse(self.solve(.01).stats['assembly_reused'])

    def test_invalidation(self):
        state = self.solve(dt=.2)
        b = self.board
        for attr in ('h_side', 'h_bottom', 'h_top', 'thickness', 'via_plating'):
            setattr(b, attr, getattr(b, attr)*1.05 if getattr(b, attr) else 1.)
            self.assertFalse(self.solve().stats['assembly_reused'], attr)
        b.copper_thickness[0] *= 1.02
        self.assertFalse(self.solve().stats['assembly_reused'])
        for attr in ('k_copper', 'cp_copper', 'rho_fr4', 'k_fr4_through'):
            setattr(b.materials, attr, getattr(b.materials, attr)*1.01)
            self.assertFalse(self.solve().stats['assembly_reused'], attr)
        self.assertFalse(self.solve(probes=[('t',1,1.)]).stats['assembly_reused'])
        self.assertFalse(self.solve(probes=[('t',1,1.1)]).stats['assembly_reused'])
        self.assertFalse(self.solve(sources=[(1,self.domain,.01)]).stats['assembly_reused'])
        self.assertFalse(self.solve(sources=[(1,s.box(0,0,1,1),.01)]).stats['assembly_reused'])
        self.assertFalse(self.solve(pitch=.4).stats['assembly_reused'])
        self.assertTrue(self.solve(pitch=.4).stats['assembly_reused'])
        self.args['copper'][0] = s.box(0,0,2,2)
        self.assertFalse(self.solve(pitch=.4).stats['assembly_reused'])
        with self.assertRaises(ValueError):
            self.solve(dt=.2, previous=state)
        with self.assertRaises(TypeError):
            self.solve(nonlinear={'enabled':True})
        with self.assertRaises(ValueError):
            self.solve(float('nan'))

    def test_liners(self):
        path = np.array([[1.7,1.],[2.4,1.]])
        cut = s.LineString(path).buffer(.18, quad_segs=8)
        rim = cut.exterior
        slot = PlatedSlot(np.asarray(rim.coords)[:-1]*.001,path*.001,.00036)
        via = (.8,1.,.3)
        domain = self.domain.difference(cut.union(s.Point(*via[:2]).buffer(.15, quad_segs=16)))
        kw = dict(domain=domain, copper=[domain]*2, pitch=.23, sources=[(0,s.box(0,0,.5,.5),.02)],
                  vias=[via], slot_rims=((slot,rim),))
        old = self.solve(**kw)
        self.assertTrue(self.solve(**kw).stats['assembly_reused'])
        kw['slot_rims'] = ()
        without = self.solve(**kw)
        self.assertFalse(without.stats['assembly_reused'])
        self.assertGreater(np.max(abs(old.rise-without.rise)), 1.e-9)
        kw['vias'] = []
        self.assertFalse(self.solve(**kw).stats['assembly_reused'])

    def test_cleanup_and_refusal(self):
        with patch.object(fvm, 'USE_PARDISO', False):
            result = self.solve()
            self.assertEqual(result.stats['actual'], ['superlu']*2)
            factors = list(self.session._solver.factors)
            with patch.object(mixed_backend._Factor, 'solve', side_effect=RuntimeError('injected failure')):
                with self.assertRaises(RuntimeError):
                    self.solve()
            self.assertTrue(all(f.solver is None and f.matrix is None for f in factors))
            self.assertFalse(self.solve().stats['assembly_reused'])
            with self.assertRaisesRegex(ValueError, 'Block CG rejected'):
                self.solve(maxiter=1)
            self.assertIsNone(self.session._solver)
            with patch.object(mixed_backend._Factor, '_direct_factor', side_effect=MemoryError('budget')):
                with self.assertRaises(ValueError):
                    self.solve()
            self.assertIsNone(self.session._solver)
            factors = self.solve()
            self.assertFalse(factors.stats['assembly_reused'])
            self.session.close()
            with self.assertRaises(RuntimeError):
                self.solve()

    def test_pressure_and_invalid_time(self):
        self.solve()
        factors = list(self.session._solver.factors)
        with patch.object(memory, 'check_desktop_budget', return_value=(False, {})):
            with self.assertRaises(MemoryError):
                self.solve()
        self.assertTrue(all(f.solver is None and f.matrix is None for f in factors))
        for dt in [0., -1., np.nan, np.inf]:
            with self.assertRaises(ValueError):
                self.solve(dt=dt)
        self.assertFalse(self.solve().stats['assembly_reused'])

    def test_bad_cached_output(self):
        self.solve()
        with patch('adaptive.nonmatching_block.cg',
                   side_effect=lambda a,b,**kwargs: (np.zeros_like(b), 0)):
            with self.assertRaisesRegex(ValueError, 'Block CG rejected'):
                self.solve()
        self.assertIsNone(self.session._solver)
        self.assertFalse(self.solve().stats['assembly_reused'])

    def test_exclusive(self):
        from concurrent.futures import ThreadPoolExecutor
        self.solve()
        with ThreadPoolExecutor(max_workers=1) as pool:
            with self.assertRaisesRegex(RuntimeError, 'exclusive'):
                pool.submit(self.solve).result()
        self.assertTrue(self.solve().stats['assembly_reused'])


if __name__ == '__main__':
    unittest.main(verbosity=2)
