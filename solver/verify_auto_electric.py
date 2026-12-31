"""Exercise inherited DC electrodes and conservative local heat inputs."""
import json
import unittest

import numpy as np
import shapely as s

import engine
from adaptive.auto_electric import ElectricLoad
from adaptive.hybrid_patch import CoupledPatch, Patch, heater_power, _metal
from electrical.multinet import build_circuit
from electrical.topology import Topology
from verify_electrical import fixture
from verify_multinet import rails
from verify_single_current_profile import profile, single


def bldc_sheet():
    """BLDC Gerber. Two top-layer pads on the same island, no net-name lookup."""
    from benchmark_bldc_pulse import reconstructed
    d = reconstructed()
    d.update(runMode='steady', fields=True, nonlinear=dict(enabled=False))
    e = d['electrical']
    e.update(current_A=2., maps=False, diagnostics=False, ports=[
        dict(name=name, layer=1, x_mm=x, y_mm=y, w_mm=.6, h_mm=.6)
        for name, x, y in [('D9_1', 36.99, 58.4), ('Q3_1', 38.224, 51.93)]])
    return d


def sample(d, bounds=None):
    """Use the actual DC graph and temperature transfer with output maps off."""
    e = d['electrical']
    e.update(action='coupled', diagnostics=False)
    ctx = engine.prepare(d, distributed=True)
    c = build_circuit(Topology(ctx['prob'], {}, e), e)
    if hasattr(c, 'configure_pulse'):
        c.configure_pulse(d)
        c.set_profile_time(d['heat']-1.e-10)
    c.map_to_heat(ctx['net'])
    thermal = dict(net=ctx['net'], state=np.full(ctx['net'].K.shape[0], 10.), ambient=d['ambient'],
                   sample_s=d['heat'] if d['runMode']=='pulse' else None)
    report = c.report(e['current_A'], None, False, thermal_ctx=thermal)
    load = ElectricLoad(d, c, thermal, report)
    window = s.box(*(bounds or [0., 0., d['width'], d['height']]))
    vias = [(v.x*1000., v.y*1000., v.diameter*1000.) for v in ctx['prob'].vias]
    domain = window.difference(s.union_all([s.Point(x, y).buffer(dia/2) for x, y, dia in vias]))
    copper = [_metal(s.union_all([s.Polygon(zone.polygon*1000) for zone in ctx['prob'].zones
                                  if zone.layer == k]).intersection(domain)) for k in range(len(d['cu']))]
    gap = (d['thick']-sum(d['cu'])*.001)/(len(copper)-1)
    case = Patch(window.bounds, domain, copper, d['cu'], [gap]*(len(copper)-1), d['plate'],
                 d['thick'], vias, [], 0, None, None, None)
    return load, case, report


class AutoElectric(unittest.TestCase):
    def test_sheet(self):
        d, e = fixture()
        e.update(rho_ohm_m=2.1e-8, reference_C=17., alpha_per_K=0., current_A=5.)
        for row in e['ports']+e['rects']:
            row['layer'] = 2
        e['rects'].append(dict(e['rects'][0], y_mm=2.))
        load, case, report = sample(d)
        self.assertNotIn('fields', report)
        self.assertEqual(load.required_bounds, (0., 4., 20., 6.))
        info = load.apply(case)
        self.assertEqual(info['mode'], 'sheet')
        self.assertEqual(case.layer, 1)
        self.assertAlmostEqual(case.source.area, .2)
        self.assertAlmostEqual(case.foil.area, 40.)
        self.assertEqual(case.sources, [])
        sim = CoupledPatch(case, .3, load_current_A=info['current_A'])
        _, r = sim.solve(info['current_A'])
        self.assertEqual(sim.electric.reference_C, 17.)
        self.assertGreater(r['electric_nodes'], 0)
        self.assertGreater(r['electric_quad'], 0)
        self.assertAlmostEqual(r['joule_W'], 5.**2 * 2.1e-8*19.8/(2*35.e-6), places=10)
        self.assertLess(r['balance_W'], 1.e-9)
        # A split exact foil must not be silently bridged by the raster.
        case.copper[1] = case.copper[1].difference(s.box(9., 4., 9.1, 6.))
        self.assertEqual(load.apply(case)['mode'], 'projected')
        self.assertIsNone(case.foil)

    def test_partial_projection_and_retry(self):
        d, e = fixture()
        load, case, report = sample(d, [5., 3., 15., 7.])
        info = load.apply(case)
        self.assertEqual(info['mode'], 'projected')
        self.assertIn('电极', info['reason'])
        self.assertAlmostEqual(info['projected_W']/report['copper_W'], 10/19.9, delta=.005)
        self.assertLessEqual(info['source_count'], 384)
        load, case, report = sample(d)
        case.sources.append((1, s.box(4., 5., 5., 6.), .1))
        for _ in range(2):
            info = load.apply(case, force_project=True)
            self.assertEqual(info['current_A'], 0.)
            self.assertEqual(info['first_source'], 1)
            self.assertAlmostEqual(info['projected_W'], report['copper_W'])
            self.assertAlmostEqual(sum(w for _, _, w in case.sources), report['copper_W']+.1)
        self.assertEqual(load.apply(case)['mode'], 'sheet')
        self.assertEqual(len(case.sources), 1)

    def test_profile_ends_off(self):
        d, e = fixture()
        d.update(runMode='pulse', heat=.35, cool=.15)
        e.update(current_profile=profile((0., 0.), (.043, .75), (.179, .25), (.281, 0.)))
        load, case, report = sample(d)
        self.assertEqual(report['copper_W'], 0.)
        info = load.apply(case)
        self.assertEqual(info['sample_A'], 0.)
        self.assertEqual(info['current_A'], 7.5)
        self.assertEqual(load.switches, [.043, .179, .281])
        np.testing.assert_allclose([load.scale(t)*load.current_A for t in [0., .043, .179, .281, .35]],
                                   [0., 7.5, 2.5, 0., 0.])
        sim = CoupledPatch(case, .32, load_current_A=info['current_A'], horizon_s=d['heat'])
        _, high = sim.solve(load.current_A, dt=.05, within_design=True)
        _, low = sim.solve(load.current_A*load.scale(.2), dt=.05, within_design=True)
        self.assertAlmostEqual(high['joule_W']/low['joule_W'], 9.)

    def test_outside_path(self):
        d, e = fixture()
        e['rects'][0]['h_mm'] = 8.
        e['ports'] = [dict(p, x_mm=x, w_mm=.4, h_mm=.4) for p, x in zip(e['ports'], [8., 12.])]
        load, case, report = sample(d, [7., 4., 13., 6.])
        info = load.apply(case)
        self.assertEqual(info['mode'], 'projected')
        self.assertIn('窗外铜耗', info['reason'])
        self.assertLess(info['projected_W'], .99*report['copper_W'])

    def test_via_port(self):
        d, e = single('shared')
        e['ports'] = [dict(via_index=0, layer=1), e['ports'][1]]
        load, case, report = sample(d)
        info = load.apply(case)
        self.assertIn('过孔端口', info['reason'])
        self.assertGreater(info['via_W'], 0.)
        self.assertAlmostEqual(info['projected_W'], report['copper_W'])

    def test_barrel_contact_and_split(self):
        d, e = single()
        load, case, report = sample(d)
        info = load.apply(case)
        self.assertIn('多端口', info['reason'])
        self.assertGreater(info['via_W'], report['vias'][0]['copper_W'])
        self.assertAlmostEqual(info['projected_W'], report['copper_W'], places=12)
        self.assertEqual({k for k, _, _ in case.sources}, {0, 1})
        sim = CoupledPatch(case, .45, load_current_A=0.)
        _, r = sim.solve()
        self.assertEqual(r['electric_nodes'], 0)
        self.assertAlmostEqual(r['heater_W'], report['copper_W'], places=12)
        self.assertLess(r['balance_W'], 1.e-9)
        self.assertIn((10., 5.), load.candidates)
        json.dumps(info, allow_nan=False)

    def test_parallel_vias_on_same_layer(self):
        d, e = fixture()
        d['cu'] = [35]*4
        e['rects'].append(dict(e['rects'][0], layer=4))
        e.update(via_arrays=[dict(nx=2, ny=1, x_mm=10., y_mm=5., w_mm=10., h_mm=1., diameter_mm=.4)],
                 alpha_per_K=.00393)
        load, case, report = sample(d)
        self.assertEqual(len(report['vias']), 2)
        self.assertIsNone(load.required_bounds)
        info = load.apply(case)
        self.assertIn('过孔', info['reason'])
        self.assertGreater(info['via_W'], 0.)
        self.assertAlmostEqual(info['projected_W'], report['copper_W'])
        self.assertEqual({k for k, _, _ in case.sources}, {0, 3})

    def test_independent_pulses(self):
        d, e = rails()
        d.update(runMode='pulse', heat=.35)
        e['current_profile'] = profile((0., .5), (.073, 0.))
        e['additional_networks'][0]['current_profile'] = profile((0., 0.), (.123, 1.), (.263, 0.))
        load, case, report = sample(d)
        self.assertEqual(report['copper_W'], 0.)
        info = load.apply(case)
        self.assertEqual(info['mode'], 'projected')
        self.assertIn('多网络', info['reason'])
        self.assertEqual(info['sample_A'], [0., 0.])
        self.assertEqual(load.peak_A, 8.)
        self.assertEqual(load.switches, [.073, .123, .263])
        self.assertEqual(info['current_A'], 0.)
        self.assertAlmostEqual(info['global_W'], info['projected_W'])
        sim = CoupledPatch(case, .45, load_current_A=0.)
        groups = []
        for group in info['groups']:
            a, n = group['first_source'], group['source_count']
            self.assertGreater(n, 0)
            q = heater_power(sim.heat, case.sources[a:a+n])
            self.assertAlmostEqual(q.sum(), group['projected_W'])
            groups.append(q)
        np.testing.assert_allclose(sum(groups), sim.base, atol=1.e-14)
        self.assertAlmostEqual(groups[1].sum()/groups[0].sum(), 16.)
        for t, expected in [(.01, groups[0]), (.10, 0.), (.20, groups[1]), (.30, 0.), (.36, 0.)]:
            q = sum(g*load.scale(t, i)**2 for i, g in enumerate(groups))
            np.testing.assert_allclose(q, expected, atol=1.e-14)


if __name__ == '__main__':
    unittest.main(verbosity=2)
