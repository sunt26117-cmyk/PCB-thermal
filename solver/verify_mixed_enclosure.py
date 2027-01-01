"""Mixed PCB + lumped Air/Shell_in/Shell_out. No external artwork required."""
import argparse
import json
import unittest
from time import perf_counter
from unittest.mock import patch

import numpy as np

import engine
import progress
from adaptive import mixed_primary
from pcbthermal import fvm
from submodel import run_submodel_ui
from verify_slot_electrical import fixture


def request(mode='metal', electrical=False):
    d = fixture()
    d.update(runMode='pulse', heat=.05, cool=0., steps=4, fields=True,
             hybrid_primary=True, auto_hybrid=True, hybrid_quality='fast', mixed_backend='direct',
             sources=[['Q1', 1, 2., 2., 1., 1., .05]], probes=[['P1', 1, 2., 2., .5, .5]],
             nonlinear=dict(enabled=True, relax=1., tolT=1.e-7, tolP=1.e-8))
    if mode != 'bare':
        metal = mode == 'metal'
        d['environment'] = dict(mode=mode, length=20., width=18., height=8., wall=1.,
                                density=2700. if metal else 1200., specific=900. if metal else 1400.,
                                conductivity=200. if metal else .2, inside=8., outside=15., base=0.)
    if electrical:
        d['electrical'].update(thermal_mode='smart', maps=True, adaptive_mesh=dict(enabled=True, solver='direct'))
    else:
        d.pop('electrical')
        d['submodel'] = dict(enabled=True, smart_mesh=True, window_strategy='fixed',
                             margin_mm=10., fine_cell_mm=.25)
    return d


class MixedShell(unittest.TestCase):
    def check_heat(self, r, mode):
        mesh = r['mixed_mesh']
        self.assertTrue(mesh['active'], mesh.get('reason'))
        self.assertEqual(mesh['geometry']['plated_slots'], 1)
        self.assertLess(r['balance'], 1.e-7)
        self.assertLess(r['transient_balance_W'], 1.e-7)
        p, = r['power_W']
        flux = r['boundary_flux'][0][0]
        self.assertAlmostEqual(flux['radiation_W']+flux['convection_W']+flux['heatsink_W'], p, delta=1.e-7)
        if mode == 'bare':
            self.assertNotIn('enclosure', mesh)
            return
        self.assertEqual(mesh['enclosure'], dict(mode=mode, model='lumped', nodes=3))
        self.assertEqual(r['aux_names'][-3:], ['Air','Shell_in','Shell_out'])
        air, inner, outer = r['aux_steady'][0][-3:]
        # Independent analytical checks on three successive cuts. Air only
        # receives convection. All gains leave through the outside conductance.
        self.assertAlmostEqual(outer * (2*15*(20*18+20*8+18*8)*1.e-6), p, delta=1.e-7)
        k = 200. if mode == 'metal' else .2
        self.assertAlmostEqual((inner-outer)*2*k*(19*17+19*7+17*7)*.001, p, delta=1.e-7)
        g_air = (2*18*16*.026/.0022+2*(18+16)*6*8)*1.e-6
        self.assertAlmostEqual((air-inner)*g_air, flux['convection_W'], delta=1.e-7)

    def test_public_routes_plated_slot(self):
        for electrical in (False, True):
            counts = set()
            for mode in ('bare', 'metal', 'plastic'):
                with self.subTest(electrical=electrical, mode=mode):
                    d = request(mode, electrical)
                    d['pause_after_mesh'] = True
                    events = []
                    with progress.mesh_scope(lambda data, pause=False: events.append((data['mesh'], pause))):
                        r = engine.run(d) if electrical else run_submodel_ui(d)
                    self.check_heat(r, mode)
                    self.assertEqual(events, [('mixed', not electrical)])
                    xy = r['auto_hybrid']['windows'][0]['thermal']
                    counts.add((len(xy['tri']), len(xy['quad'])))
                    self.assertTrue(xy['tri'] and xy['quad'])
                    if electrical:
                        self.assertEqual(r['electrical']['thermal_mesh'], 'mixed')
                        self.assertLess(r['electrical']['power_error_W'], 1.e-8)
                        self.assertLess(r['electrical']['projection_error_W'], 1.e-10)
            self.assertEqual(len(counts), 1, 'Lumped case must not refine the PCB')

    def test_variable_boundary_pad_and_package(self):
        # Both thermal and coupled paths, with the enclosure after a Cauer node.
        for electrical in (False, True):
            d = request('plastic', electrical)
            d.update(packages=dict(Q1=[[2., .05]]), pads=[[2, 2., 2., 2., 2., 500.]])
            d['nonlinear'].update(autoNaturalConv=True, radiation=dict(enabled=True),
                                  convectionInputMode='conv_only', copperK=dict(enabled=True, level=2),
                                  tolT=1.e-8, tolP=1.e-9, relax=.8, maxIter=70)
            system = mixed_primary.Boundary.system
            checks = []

            def audit(boundary, *args):
                out = system(boundary, *args)
                matrix, ground = out[:2]
                norm = abs(matrix).max()
                self.assertLessEqual(abs(matrix-matrix.T).max(), 1.e-12*norm)
                np.testing.assert_allclose(matrix @ np.ones(len(ground)), ground, rtol=1.e-10, atol=1.e-11)
                self.assertEqual(np.count_nonzero(ground), 1)
                self.assertGreater(ground[-1], 0)
                h = boundary.heat
                self.assertAlmostEqual(h.open_area[0].sum()-h.open_area[-1].sum(), 4.e-6, delta=1.e-15)
                checks.append(True)
                return out

            with patch.object(mixed_primary.Boundary, 'system', audit):
                r = mixed_primary.run(d)
            self.assertTrue(checks)
            self.check_heat(r, 'plastic')
            self.assertEqual(r['aux_names'][0], 'Tj_Q1')
            flux = r['boundary_flux'][0][0]
            self.assertGreater(flux['radiation_W'], 0.)
            self.assertGreater(flux['heatsink_W'], 0.)

    def test_linear_pulse_eliminates_shared_rows(self):
        d = request()
        d['nonlinear']['enabled'] = False
        r = mixed_primary.run(d)
        self.check_heat(r, 'metal')
        stats = r['mixed_mesh']['backend']['thermal']
        self.assertGreater(stats['shell_solves'], 1)
        self.assertLess(stats['shell_max_residual_W'], 1.e-8)

    @unittest.skipUnless(fvm.USE_PARDISO, 'requires the native Pardiso backend')
    def test_shell_reuses_symbolic_but_updates_mass_and_releases(self):
        # Exercise the production linear pulse path on a tiny board. Only
        # the size at which the native backend is selected is test-specific.
        d = request()
        d.update(cool=.027, mixed_backend='direct')
        d['nonlinear']['enabled'] = False
        phases = {}
        released = fvm.pardiso_stats()['releases']
        with patch.object(fvm, 'PARDISO_MIN_DOF', 1), fvm.record_pardiso_phases(phases):
            r = mixed_primary.run(d)
        self.check_heat(r, 'metal')
        stats = r['mixed_mesh']['backend']['thermal']
        self.assertEqual(stats['actual'], 'pardiso')
        self.assertGreater(phases['phase22']['calls'], 3)
        self.assertEqual(phases['phase11']['calls'], 2)  # steady + pulse (including cooling)
        self.assertEqual(fvm.pardiso_stats()['releases'] - released, 2)
        self.assertEqual(stats['symbolic_reuses'], phases['phase22']['calls'] - 2)
        with patch.object(fvm, 'USE_PARDISO', False):
            ref = mixed_primary.run(d)
        self.assertEqual(ref['mixed_mesh']['backend']['thermal']['actual'], 'superlu')
        for key in ('t', 'z', 'aux_steady', 'steady'):
            np.testing.assert_allclose(r[key], ref[key], rtol=1.e-10, atol=1.e-9)
        self.assertEqual(r['verdict'], ref['verdict'])

    @unittest.skipUnless(fvm.USE_PARDISO, 'requires the native Pardiso backend')
    def test_low_headroom_drops_optional_symbolic_cache(self):
        from pcbthermal import memory
        d = request()
        d['nonlinear']['enabled'] = False
        original = memory.check_desktop_budget
        def no_retention(stage, need, **kwargs):
            if stage == 'mixed_stage_reuse':
                return False, {}
            return original(stage, need, **kwargs)
        with patch.object(fvm, 'PARDISO_MIN_DOF', 1), \
                patch.object(memory, 'check_desktop_budget', side_effect=no_retention):
            r = mixed_primary.run(d)
        self.check_heat(r, 'metal')
        stats = r['mixed_mesh']['backend']['thermal']
        self.assertEqual(stats['actual'], 'pardiso')
        self.assertEqual(stats.get('symbolic_reuses', 0), 0)
        self.assertGreater(stats['stage_cache_drops'], 0)

    def test_air_gap_film_is_continuous_and_respects_input_floor(self):
        # No radiation, pads or other exit. All 50 mW must cross the
        # air-to-shell link. Inner dimensions are 18 x 16 x 6 mm.
        for mixed in (True, False):
            for gap, h in [(.001, 130.), (.2, 130.),
                           (2.4999, 26/2.4999), (2.5, 10.4), (2.5001, 26/2.5001),
                           (3.25, 8.), (3.4, 8.)]:
                with self.subTest(mixed=mixed, gap=gap):
                    d = request()
                    d['nonlinear']['enabled'] = False
                    d['environment'].update(topGap=gap, botGap=1.)
                    if mixed:
                        r = run_submodel_ui(d)
                        self.assertTrue(r['mixed_mesh']['active'])
                    else:
                        d.update(hybrid_primary=False, auto_hybrid=False)
                        d.pop('submodel')
                        r = engine.run(d)
                        self.assertFalse((r.get('mixed_mesh') or {}).get('active'))
                    air, inner, _ = r['aux_steady'][0][-3:]
                    conductance = (18*16*(h+26.)+2*(18+16)*6*8)*1.e-6
                    self.assertAlmostEqual((air-inner)*conductance, .05, delta=1.e-7)
                    self.assertAlmostEqual(r['shell']['eff_inside_top_h'], h, delta=.0005)
                    self.assertAlmostEqual(r['shell']['eff_inside_bot_h'], 26., delta=.0005)

    def test_contact_is_not_a_zero_thickness_air_film(self):
        for args in (dict(topGap=0., botGap=1.), dict(topGap=1., botGap=0.),
                     dict(topGap=4.4), dict(botGap=4.4), dict(topGap=-.01)):
            with self.subTest(args=args):
                d = request()
                d['environment'].update(args)
                with self.assertRaisesRegex(ValueError, '净空'):
                    run_submodel_ui(d)

    def test_five_watt_film_near_old_cutoff(self):
        for gap in (2.499, 2.500, 2.501):
            with self.subTest(gap=gap):
                d = request()
                d['nonlinear']['enabled'] = False
                d['environment'].update(topGap=gap, botGap=1., inside=5.)
                r = run_submodel_ui(d)
                air, inner, _ = r['aux_steady'][0][-3:]
                h = .026 / (gap * .001)
                self.assertAlmostEqual(r['shell']['eff_inside_top_h'], h, delta=.0005)
                g = (18*16*(h+26.)+2*(18+16)*6*5)*1.e-6
                self.assertAlmostEqual((air-inner)*g, .05, delta=1.e-7)

    def test_omitted_gap_uses_remaining_cavity_not_zero_clearance(self):
        for gap in ('topGap', 'botGap'):
            d = request()
            d['environment'][gap] = 1.
            d['nonlinear']['enabled'] = False
            shell = run_submodel_ui(d)['shell']
            other = 'bot' if gap == 'topGap' else 'top'
            self.assertAlmostEqual(shell[other + '_gap_mm'], 3.4)
            self.assertEqual(shell['eff_inside_' + other + '_h'], 8.)

    def test_shell_transient_mass_changes_with_unchanged_board(self):
        from scipy.sparse import csr_matrix
        from adaptive.mixed_backend import Backend, MixedShellFactor
        k = np.array([[5., -2., -1., -2., 0.], [-2., 3., -1., 0., 0.],
                      [-1., -1., 5., -3., 0.], [-2., 0., -3., 9., -4.],
                      [0., 0., 0., -4., 6.]])
        rhs = np.array([[1., 0.], [0., 2.], [0., .1], [0., 0.], [.2, 0.]])
        backend = Backend('direct')
        factor = MixedShellFactor(backend)
        try:
            for mass in (0., 8., .25, 0.):
                a = k + np.diag([0., 0., mass, 2*mass, 3*mass])
                factor.prepare(csr_matrix(a))
                np.testing.assert_allclose(factor.solve(rhs), np.linalg.solve(a, rhs),
                                           rtol=1.e-11, atol=1.e-12)
        finally:
            factor.close()
            backend.close()

    def test_shell_budget_denial_before_assembly(self):
        from adaptive import mixed_backend
        original = mixed_backend._budget

        def deny(stage, extra):
            if stage == 'shell_assembly':
                self.assertGreater(extra, 0)
                raise MemoryError(stage)
            original(stage, extra)

        with patch.object(mixed_backend, '_budget', side_effect=deny), patch.object(mixed_primary, 'Boundary') as boundary:
            with self.assertRaisesRegex(MemoryError, 'shell_assembly'):
                mixed_primary.run(request())
            boundary.assert_not_called()

    def test_pad_audit_tracks_inner_wall(self):
        for run_mode, frame in [('steady', 0), ('pulse', 1)]:
            d = request('plastic')
            d.update(runMode=run_mode, pads=[[2, 2., 2., 2., 2., 500.]])
            r = mixed_primary.run(d)
            audit = r['mixed_mesh']['heat_flow']
            self.assertAlmostEqual(audit['pad_W'], r['boundary_flux'][frame][0]['heatsink_W'], delta=1.e-11)
            self.assertGreater(audit['pad_W'], 0.)

    def test_unsupported_does_not_lose_thermal_paths(self):
        for extra in (dict(environment=dict(mode='ecu')), dict(heatsinkBlocks=[dict(dynamic=True)]),
                      dict(packagePaths={'Q1': [{}]})):
            with self.assertRaises(ValueError):
                mixed_primary._check(dict(request(), **extra), None)

    def test_fallback_names_boundary_and_keeps_thermal_nodes(self):
        d = request()
        d['heatsinkBlocks'] = [dict(name='B', dynamic=True, mass_g=2., cp=900.,
            r_sink_K_W=8., pads=[[1, 2., 2., 1., 1., 1400.]])]
        result = run_submodel_ui(d)
        self.assertFalse(result['mixed_mesh']['active'])
        self.assertEqual(result['aux_names'], ['HS_B', 'Air', 'Shell_in', 'Shell_out'])
        self.assertIn('动态散热块', result['mixed_mesh']['reason'])
        self.assertIn(result['mixed_mesh']['reason'], result['notes'][-1])
        for change, label in ((dict(environment=dict(mode='ecu')), 'STEP'),
                              (dict(packagePaths={'Q1':[{}]}), '多热路封装')):
            with self.assertRaisesRegex(ValueError, label):
                mixed_primary._check(dict(request(), **change), None)


def real_board(path, hybrid):
    """PCB2 reconstruction. Use a new process per mode to isolate RSS and cache."""
    from pcbthermal.memory import peak_rss_bytes
    from verify_pcb2_large import payload
    d = payload(path, heat_s=6., cool_s=0., steps=12, mos_W=4.)
    del d['electrical']
    d['sources'] = [s for s in d['sources'] if s[0] in ('Q2','Q6')]
    d['probes'] = [s for s in d['probes'] if s[0] in ('P_Q2','P_Q6')]
    assert len(d['sources']) == len(d['probes']) == 2
    d.update(environment=dict(mode='metal', length=70., width=90., height=15., wall=1.,
                              density=2700., specific=900., conductivity=200., inside=8., outside=15., base=0.),
             hybrid_primary=hybrid, auto_hybrid=hybrid, hybrid_quality='fast', mixed_backend='auto',
             submodel=dict(enabled=True, smart_mesh=True, window_strategy='fixed', margin_mm=15., fine_cell_mm=.5))
    start = perf_counter()
    r = run_submodel_ui(d)
    elapsed = perf_counter()-start
    assert r['aux_names'] == ['Air', 'Shell_in', 'Shell_out']
    assert r['balance'] < 1.e-7 and r['transient_balance_W'] < 1.e-7
    m = r.get('mixed_mesh', {})
    if hybrid:
        assert m['active'] and m['geometry']['plated_slots'] == 3, m.get('reason')
        mesh = r['auto_hybrid']['windows'][0]['thermal']
        stats = m['backend']['thermal']
        details = dict(triangles=len(mesh['tri']), quads=len(mesh['quad']), nodes=m['thermal_nodes'],
                       shell_solves=stats['shell_solves'], shell_max_residual_W=stats['shell_max_residual_W'],
                       backend=stats['actual'])
    else:
        assert r['submodel'] and r['window_decision']['selected'] == 'window'
        details = r['window_decision']
    print(json.dumps(dict(mode='mixed' if hybrid else 'window', time_s=elapsed,
                          peak_MiB=peak_rss_bytes()/2**20, peak_C=r['peak_ref_C'], verdict=r['verdict'],
                          steady_error_W=r['balance'], pulse_error_W=r['transient_balance_W'],
                          end_s=r['t'][-1], samples=len(r['t']), end_rise_K=r['z'][-1][0],
                          steady_rise_K=r['steady'][0], details=details), allow_nan=False, ensure_ascii=False))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--board')
    parser.add_argument('--fixed', action='store_true')
    args = parser.parse_args()
    if args.board:
        real_board(args.board, not args.fixed)
    else:
        unittest.main(argv=['verify_mixed_enclosure'], verbosity=2)
