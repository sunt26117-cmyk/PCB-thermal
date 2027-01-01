"""Synthetic STEP-equivalent solids and two Gerber layers through engine.run.

The test exercises wall discretization and coupling, not the CAD parser.
"""
import json
from time import perf_counter, process_time
import unittest
import numpy as np

import engine
from verify_ecu_thermal import payload
from verify_submodel import _gerber_rect, _make_outline_gerber, _wrap_gerber


def request(mode='steady', electrical=False, mixed=True):
    # Reuse the asymmetric TIM cooling arrangement from verify_ecu_thermal.reverse_flow.
    foil = _wrap_gerber([_gerber_rect(0., 0., 20., 10.)])
    d = payload(runMode=mode, cell=.5 if mixed else .25, rasterMM=.025,
                heat=.2, cool=.1, steps=4, fields=True,
                files=[dict(name=name, text=foil) for name in ('front.gtl', 'back.gbl')],
                edge=dict(name='board.gko', text=_make_outline_gerber([(0,0), (20,0), (20,10), (0,10)])),
                sources=[['Q', 1, 4., 5., 4., 4., .1]], probes=[['T', 1, 4., 5., 2., 2.]],
                pads=[[1, 4., 5., 4., 4., 3500.], [1, 16., 5., 4., 4., 3500.],
                      [2, 16., 5., 4., 4., 3500.]],
                hybrid_primary=mixed, auto_hybrid=mixed, hybrid_quality='balanced', mixed_backend='direct',
                nonlinear=dict(enabled=electrical, tolT=1.e-7, tolP=1.e-8, maxIter=50, relax=1.))
    d['ecu']['parts'][0]['k'] = 200.
    d['ecu']['base_W_K'] = .5
    if electrical:
        d['electrical'] = dict(enabled=True, action='coupled', current_A=2., pixel_mm=.05,
                               cell_mm=.25, thermal_mode='smart' if mixed else 'board',
                               transient_backend='cpu', maps=True, adaptive_mesh=dict(enabled=mixed),
                               ports=[dict(layer=1, x_mm=x, y_mm=5., w_mm=1., h_mm=2.) for x in (1.,19.)])
    else:
        d.update(thermal_smart_board=mixed, submodel=dict(enabled=False, fine_cell_mm=.25))
    return d


def solve(mode, electrical, mixed):
    d = request(mode, electrical, mixed)
    wall, cpu = perf_counter(), process_time()
    r = engine.run(d)
    elapsed, used = perf_counter()-wall, process_time()-cpu
    ecu = r['ecu']
    mesh = r.get('mixed_mesh') or {}
    # No packages or dynamic blocks in this fixture. Air is already in ecu.nodes.
    pcb_nodes = r['nodes'] - ecu['nodes']
    report = dict(request='mixed' if mixed else 'regular', mode=mode, electrical=electrical,
                  route='mixed' if mesh.get('active') else (r.get('electrical') or {}).get(
                      'thermal_mesh', (r.get('adaptive_mesh') or {}).get('mode', 'regular')),
                  reason=mesh.get('reason'), enclosure=mesh.get('enclosure'),
                  cpu_s=used, elapsed_s=elapsed, total_nodes=r['nodes'],
                  pcb_nodes=pcb_nodes, shell_nodes=ecu['nodes'],
                  power_W=r['power_W'][0], steady_rise_K=r['steady'][0][0], peak_C=r['peak_ref_C'],
                  air_C=ecu['air_C'], wall_peak_C=[p['peak_C'] for p in ecu['parts']],
                  tim_W=[c['heat_W'] for c in ecu['contacts']], balance_W=r['balance'],
                  transient_balance_W=r.get('transient_balance_W'))
    if mode == 'pulse':
        report.update(end_air_C=ecu['end']['air_C'], end_probe_K=r['z'][-1][0][0])
    print(json.dumps(report, allow_nan=False, ensure_ascii=False), flush=True)
    return r


class MixedStep(unittest.TestCase):
    def check_case(self, mode, electrical):
        ref = solve(mode, electrical, False)
        r = solve(mode, electrical, True)
        mesh = r.get('mixed_mesh') or {}
        self.assertTrue(mesh.get('active'), mesh.get('reason') or r.get('refinement_status'))
        self.assertEqual(mesh['enclosure']['model'], 'distributed')
        self.assertEqual(mesh['enclosure']['nodes'], r['ecu']['nodes'])
        self.assertEqual(mesh['thermal_nodes'] + r['ecu']['nodes'], r['nodes'])
        self.assertEqual(mesh['enclosure']['pitch_mm'], 4.)
        self.assertEqual(r['refinement_status'], 'mixed')
        self.assertEqual(r['ecu']['nodes'], 193)  # two walls of 8 x 6 x 2 tiles and one air node
        self.assertEqual(r['auto_hybrid']['scope'], 'board')
        self.assertLess(abs(r['balance']), 1.e-7)
        power = r['power_W'][0]
        self.assertAlmostEqual(sum(p['ambient_W'] for p in r['ecu']['parts']), power, delta=1.e-7)
        flux = r['boundary_flux'][0][0]
        board = sum(flux[k] for k in ('top_W', 'bottom_W', 'side_W', 'heatsink_W'))
        self.assertAlmostEqual(board, power, delta=1.e-7)
        pads = r['ecu']['contacts']
        self.assertEqual([p['side'] for p in pads], ['top', 'top', 'bottom'])
        np.testing.assert_allclose([p['area_mm2'] for p in pads], 16., rtol=0., atol=1.e-8)
        phi = [p['heat_W'] for p in pads]
        np.testing.assert_allclose(phi, [p['wall_heat_W'] for p in pads], rtol=0., atol=1.e-10)
        self.assertAlmostEqual(sum(phi), flux['heatsink_W'], delta=1.e-8)
        self.assertGreater(phi[0], .01)
        self.assertLess(phi[1], -.01)
        self.assertGreater(phi[2], .01)
        # The regular fine grid uses a separate PCB discretization and contact mapping.
        np.testing.assert_allclose(phi, [p['heat_W'] for p in ref['ecu']['contacts']], atol=.002, rtol=0.)
        np.testing.assert_allclose(r['steady'], ref['steady'], atol=.15, rtol=0.)
        self.assertAlmostEqual(r['peak_ref_C'], ref['peak_ref_C'], delta=.1)
        self.assertAlmostEqual(r['ecu']['air_C'], ref['ecu']['air_C'], delta=.15)
        for p, other in zip(r['ecu']['parts'], ref['ecu']['parts'], strict=True):
            self.assertEqual(p['id'], other['id'])
            self.assertAlmostEqual(p['capacity_J_K'], other['capacity_J_K'])
            self.assertAlmostEqual(p['peak_C'], other['peak_C'], delta=.15)
        if mode == 'pulse':
            self.assertLess(abs(r['transient_balance_W']), 1.e-8)
            self.assertAlmostEqual(r['ecu']['end_time_s'], .3)
            self.assertAlmostEqual(r['ecu']['end']['air_C'], ref['ecu']['end']['air_C'], delta=.02)
            self.assertAlmostEqual(r['z'][-1][0][0], ref['z'][-1][0][0], delta=.05)
            self.assertGreater(r['z'][-1][0][0], 0.)
        if electrical:
            e = r['electrical']
            self.assertEqual(e['thermal_mesh'], 'mixed')
            self.assertEqual(e['thermal_nodes'], mesh['thermal_nodes'])
            self.assertTrue(e['resolved'])
            self.assertGreater(power, .1)
            self.assertAlmostEqual(power, ref['power_W'][0], delta=.00025)
            self.assertLess(e['power_error_W'], 1.e-8)
            self.assertLess(e['projection_error_W'], 1.e-10)
        else:
            self.assertAlmostEqual(power, .1)

    def test_steady(self):
        self.check_case('steady', False)

    def test_pulse(self):
        self.check_case('pulse', False)

    def test_coupled(self):
        self.check_case('steady', True)

    def test_coupled_pulse(self):
        self.check_case('pulse', True)

    def test_ampacity_uses_wall_sink(self):
        d = request(electrical=True)
        el = d['electrical']
        el.update(rise_limit_K=6., search=dict(max_A=10., tolerance_A=.5,
                                             max_trials=10, response_model=True))
        rated = engine.run(d)['electrical']
        self.assertTrue(rated['resolved'] and not rated['exceeded'])
        el['action'] = 'ampacity'
        r = engine.run(d)
        self.assertEqual(r['mixed_mesh']['enclosure']['model'], 'distributed')
        search = r['electrical']['ampacity']
        self.assertEqual(search['status'], 'bracketed')
        trial = next(t for t in search['trials'] if t['current_A'] == el['current_A'])
        self.assertAlmostEqual(trial['peak_C'], rated['peak_C'], delta=1.e-6)
        # With only the external films, the fixed 100 mW heater alone exceeds 6 K.
        d['ecu']['base_W_K'] = 0.
        detached = engine.run(d)
        self.assertEqual(detached['mixed_mesh']['enclosure']['model'], 'distributed')
        search = detached['electrical']['ampacity']
        self.assertEqual(search['status'], 'background_exceeded')
        self.assertEqual(search['trials'][0]['current_A'], 0.)
        self.assertGreater(search['trials'][0]['peak_C'], d['ambient'] + el['rise_limit_K'])

    def test_wall_changes_with_radiation(self):
        # A repeated solve, finer walls and a detached base exercise distinct
        # matrix/cache states with identical PCB artwork and heat sources.
        rises = []
        for pitch, base in ((4., .5), (4., .5), (2., .5), (2., 0.)):
            d = request()
            d['ecu'].update(pitch_mm=pitch, base_W_K=base)
            d['nonlinear'].update(enabled=True, convectionInputMode='conv_only',
                                  radiation=dict(enabled=True, emissivity=.88), relax=.8)
            r = engine.run(d)
            self.assertTrue(r['mixed_mesh']['active'])
            self.assertEqual(r['ecu']['nodes'], 1 + 4*int(32/pitch)*int(24/pitch))
            f = r['boundary_flux'][0][0]
            self.assertGreater(f['radiation_W'], 0.)
            self.assertAlmostEqual(f['heatsink_W']+f['convection_W']+f['radiation_W'], .1, delta=1.e-7)
            self.assertLess(abs(r['balance']), 1.e-7)
            rises.append(r['steady'][0][0])
        self.assertAlmostEqual(rises[1], rises[0], delta=1.e-8)
        self.assertAlmostEqual(rises[2], rises[0], delta=.1)
        self.assertGreater(rises[3], rises[2]+1.)


if __name__ == '__main__':
    unittest.main(verbosity=2)
