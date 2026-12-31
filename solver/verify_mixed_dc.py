"""Run with python -B solver/verify_mixed_dc.py. All boards are generated here."""
from base64 import b64decode
from copy import deepcopy
import json
import unittest

import numpy as np

import engine
from adaptive import mixed_board
from adaptive.mixed_backend import Backend
from electrical import mixed_dc
from verify_electrical import fixture
from verify_hybrid_isolation import artwork
from verify_multinet import rails
from verify_submodel import _gerber_rect, _make_excellon, _make_outline_gerber, _wrap_gerber


def _model(project):
    project['electrical']['action'] = 'coupled'
    problem, _ = engine.board(project, artwork={})
    return mixed_board.build(project, problem)


def _circuit(d, model, backend=None):
    return mixed_dc.build(model.case, model.heat, d['electrical'], model.pitch,
                          levels=model.levels, project=d, backend=backend)


def _port(x, y, layer=1):
    return dict(layer=layer, x_mm=x, y_mm=y, w_mm=.08, h_mm=.08)


class MixedDC(unittest.TestCase):
    def solve(self, dc, temperature, t=None):
        q, report = dc.solve(temperature, t)
        json.dumps(report, allow_nan=False)
        self.assertEqual(q.shape, dc.heat.fill.shape)
        self.assertTrue((q >= 0.).all())
        self.assertFalse(q[~dc.heat.fill].any())
        self.assertAlmostEqual(float(q.sum()), report['copper_W'], delta=1.e-11)
        for error, limit in [('kcl_error_A', 1.e-8), ('power_error_W', 1.e-9),
                             ('transfer_error_W_C', 1.e-10), ('projection_error_W', 1.e-12)]:
            self.assertLess(report[error], limit)
        return q, report

    def test_analytic_strip_and_fields(self):
        d, cfg = fixture()
        d.update(cu=[35])
        cfg.update(alpha_per_K=.00393)
        m = _model(d)
        backend = Backend('direct')
        self.addCleanup(backend.close)
        dc = _circuit(d, m, backend)
        q, cold = self.solve(dc, 20.)
        # Ideal area electrodes remove their entire lengths from the free strip.
        R = 1.724e-8*.0198/(.002*35.e-6)
        self.assertAlmostEqual(cold['resistance_ohm'], R, delta=1.e-12)
        self.assertAlmostEqual(cold['drop_V'], 10.*R, delta=1.e-11)
        self.assertGreater(cold['electric_tri'], 0)
        self.assertGreater(cold['electric_quad'], 0)
        self.assertGreater(backend.stats['electric']['calls'], 0)
        dc.add_fields(cold)
        mask = np.unpackbits(np.frombuffer(b64decode(cold['network']['mask_bits_le']), 'u1'),
                             bitorder='little')
        self.assertEqual(mask.sum(), cold['network']['pixel_count'])
        self.assertEqual(mask.sum(), 4000)
        fields = {k: np.frombuffer(b64decode(v), '<f4') for k, v in cold['fields'].items()}
        np.testing.assert_allclose(fields['J_A_mm2'].reshape(20, 200)[:, 1:-1], 10./(.035*2), rtol=1.e-6)
        np.testing.assert_allclose(fields['copper_W'].sum(), q.sum(), rtol=1.e-6)
        _, hot = self.solve(dc, 120.)
        np.testing.assert_allclose(hot['copper_W']/cold['copper_W'], 1.393, rtol=1.e-9)
        T = m.heat.solve(q)
        _, coupled = self.solve(dc, T)
        self.assertGreater(coupled['drop_V'], cold['drop_V'])
        self.assertLess(m.heat.balance_W, 1.e-9)

    def test_area_terminals_and_return_modes(self):
        d, cfg = fixture()
        p, q = cfg['ports']
        cfg['ports'] = [p, dict(q, y_mm=4.4, h_mm=.8, share=.25, outlet_A=2.5),
                        dict(q, y_mm=5.6, h_mm=.8, share=.75, outlet_A=7.5)]
        m = _model(d)
        for mode, expected in [('shared', [10,-5,-5]), ('split', [10,-2.5,-7.5]),
                               ('amps', [10,-2.5,-7.5])]:
            cfg['return_mode'] = mode
            _, report = self.solve(_circuit(d, m), 25.)
            np.testing.assert_allclose([p['current_A'] for p in report['ports']], expected)
            self.assertEqual('drop_mV' in report, mode == 'shared')
        cfg['return_mode'] = 'split'
        cfg['ports'][1]['share'] = .5
        with self.assertRaisesRegex(ValueError, '份额'):
            _circuit(d, m)
        cfg.update(ports=[p, p], return_mode='shared')
        with self.assertRaisesRegex(mixed_dc.ConnectivityError, '重叠'):
            _circuit(d, m)
        cfg['ports'] = [p, dict(q, y_mm=4.5, h_mm=1.), dict(q, y_mm=5.5, h_mm=1.)]
        _, joined = self.solve(_circuit(d, _model(d)), 25.)
        np.testing.assert_allclose([p['current_A'] for p in joined['ports']], [10., -5., -5.])

    def test_multinet_profiles_and_probe_restore(self):
        d, cfg = rails()
        d.update(runMode='pulse', heat=.5)
        cfg['current_profile'] = [dict(time_s=0., scale=.5), dict(time_s=.1, scale=0.)]
        second = cfg['additional_networks'][0]
        second['current_profile'] = [dict(time_s=0., scale=0.), dict(time_s=.15, scale=1.)]
        m = _model(d)
        dc = _circuit(d, m)
        self.assertEqual(dc.switches, [.1, .15])
        q, first = self.solve(dc, 25., 0.)
        self.assertEqual([n['current_A'] for n in first['networks']], [2., 0.])
        original = dc.view()
        fields = dc.add_fields(first)['fields']
        restore = dc.snapshot()
        self.assertFalse(self.solve(dc, 25., .1)[0].any())
        other, report = self.solve(dc, 25., .15)
        self.assertEqual([n['current_A'] for n in report['networks']], [0., 8.])
        self.assertFalse(np.any(q*other))
        np.testing.assert_allclose(other.sum()/q.sum(), 16., rtol=1.e-8)
        self.assertFalse(self.solve(dc, 25., .5)[0].any())
        restore()
        self.assertEqual(dc.view(), original)
        self.assertEqual(dc.add_fields({})['fields'], fields)
        second['ports'] = cfg['ports']
        with self.assertRaisesRegex(mixed_dc.ConnectivityError, '同一连通网络'):
            _circuit(d, m)

    def test_two_nets_share_temperature_only(self):
        d, cfg = rails()
        cfg.update(alpha_per_K=.00393)
        m = _model(d)
        both = _circuit(d, m)
        q, cold = self.solve(both, 25.)
        main = deepcopy(d)
        del main['electrical']['additional_networks']
        a = _circuit(main, m)
        first, _ = self.solve(a, 25.)
        second = q-first
        _, warmed = self.solve(a, m.heat.solve(second))
        self.assertGreater(warmed['copper_W'], cold['networks'][0]['copper_W'])
        for _ in range(40):
            previous = q
            q, result = self.solve(both, m.heat.solve(previous))
            if abs(q-previous).sum() < 1.e-10:
                break
        self.assertLess(abs(q-previous).sum(), 1.e-10)
        for start, final in zip(cold['networks'], result['networks']):
            self.assertGreater(final['effective_mOhm'], start['effective_mOhm'])

    def test_analytic_barrel_skips_antipads(self):
        d, cfg = fixture()
        d.update(cu=[35]*4)
        cfg['rects'] = [dict(cfg['rects'][0], layer=k) for k in (1, 4)]
        cfg['via_arrays'] = [dict(nx=1, ny=1, x_mm=10, y_mm=5, w_mm=1, h_mm=1, diameter_mm=.4)]
        cfg['ports'] = [dict(via_index=0, layer=k) for k in (1, 4)]
        m = _model(d)
        dc = _circuit(d, m)
        q, result = self.solve(dc, 20.)
        via, = result['vias']
        np.testing.assert_allclose(via['segments_A'], [10.]*3)
        np.testing.assert_allclose(via['rim_contact'], [1.,0.,0.,1.], atol=1.e-7)
        area = np.pi*d['plate']*1.e-6*(.4e-3-d['plate']*1.e-6)
        resistance = 1.724e-8*(d['thick']-.035)*1.e-3/area
        np.testing.assert_allclose(result['resistance_ohm'], resistance, rtol=1.e-9)
        np.testing.assert_allclose(q.sum(axis=1), [50.*resistance, 0., 0., 50.*resistance], rtol=1.e-9)
        self.assertGreater(max(via['barrel_peak_C']), 20.)
        cfg.update(alpha_per_K=.00393)
        dc = _circuit(d, m)
        _, hot = self.solve(dc, 20.)
        self.assertGreater(hot['via_W'], result['via_W'])
        antipad = np.full(m.heat.C.shape, 20.)
        antipad[1:3] = 80.
        _, insulated = self.solve(dc, antipad)
        self.assertAlmostEqual(insulated['via_W'], hot['via_W'], delta=1.e-10)
        np.testing.assert_allclose(insulated['vias'][0]['board_layer_C'], [20., 80., 80., 20.])
        prior = dc.view()
        restore = dc.snapshot()
        _, changed = self.solve(dc, np.full(m.heat.C.shape, 100.))
        self.assertGreater(changed['via_W'], hot['via_W'])
        restore()
        self.assertEqual(dc.view(), prior)
        cfg['ports'][0]['layer'] = 2
        with self.assertRaisesRegex(mixed_dc.ConnectivityError, '孔壁铜接触'):
            _circuit(d, m)

    def test_parallel_vias_and_split_current(self):
        d, cfg = fixture()
        d.update(cu=[35]*4)
        cfg['rects'] = [dict(cfg['rects'][0], layer=k, h_mm=10) for k in (1, 4)]
        cfg['ports'][1]['layer'] = 4
        cfg['via_arrays'] = [dict(nx=1, ny=2, x_mm=10, y_mm=5, w_mm=2, h_mm=4, diameter_mm=.4)]
        m = _model(d)
        dc = _circuit(d, m)
        _, result = self.solve(dc, 25.)
        self.assertEqual(len(result['vias']), 2)
        for via in result['vias']:
            np.testing.assert_allclose(via['segments_A'], [5.]*3, atol=1.e-7)

    def test_corner_on_one_net_keeps_two_distinct_potentials(self):
        # The sole path between the two top lands crosses the bottom foil.
        # Equal XY alone would spuriously connect them even though they belong
        # to the same globally connected network.
        d, cfg = fixture()
        d.update(width=4., height=4.)
        cfg['rects'] = [dict(layer=1, x_mm=x, y_mm=x, w_mm=2, h_mm=2) for x in (1,3)]
        cfg['rects'].append(dict(layer=2, x_mm=2, y_mm=2, w_mm=4, h_mm=4))
        cfg['ports'] = [_port(.5,.5), _port(3.5,3.5)]
        cfg['via_arrays'] = [dict(nx=2, ny=2, x_mm=2, y_mm=2, w_mm=4, h_mm=4, diameter_mm=.4)]
        m = _model(d)
        dc = _circuit(d, m)
        _, report = self.solve(dc, 25.)
        self.assertEqual(sorted(v['via_index'] for v in report['vias']), [0,3])
        np.testing.assert_allclose(sorted(v['segments_A'][0] for v in report['vias']), [-10.,10.])
        view = dc.view()
        mask = (np.asarray(view['layer']) == 0) & (np.asarray(view['xy']) == [2.,2.]).all(axis=1)
        self.assertEqual(mask.sum(), 2)
        self.assertGreater(np.ptp(np.asarray(view['voltage_V'])[mask]), .001)

    def test_gerber_drill_plating(self):
        def foil(name, *rects):
            return dict(name=name, text=_wrap_gerber([_gerber_rect(*r) for r in rects]))
        d, cfg = fixture()
        del cfg['rects']
        d.update(edge=dict(name='edge.gko', text=_make_outline_gerber([(0,0),(20,0),(20,10),(0,10)])),
                 files=[foil('t.gtl', (0,4,9.8,6), (10.2,4,20,6)), foil('b.gbl', (0,4,20,6))],
                 drill=dict(name='d.drl', text=_make_excellon([(4,5),(16,5)])), pth=True)
        _, report = self.solve(_circuit(d, _model(d)), 25.)
        np.testing.assert_allclose(sorted(v['segments_A'][0] for v in report['vias']), [-10.,10.])
        d['pth'] = False
        with self.assertRaisesRegex(mixed_dc.ConnectivityError, '未导通'):
            _circuit(d, _model(d))

    def test_real_clearances_and_point_contacts(self):
        d, cfg = fixture()
        del cfg['rects']
        d.update(artwork(.02), width=5., height=5., pth=True)
        cfg['ports'] = [_port(.55,2.3), _port(2.45,3.06)]
        m = _model(d)
        self.solve(_circuit(d, m), 25.)
        for a, b in [((.8,.8), (2.,.8)), ((.55,2.3), (2.45,3.54)),
                     ((3.5,.6), (4.2,1.4)), ((4.2,3.2), (4.5,3.2))]:
            cfg['ports'] = [_port(*a), _port(*b)]
            with self.assertRaisesRegex(mixed_dc.ConnectivityError, '未导通'):
                _circuit(d, _model(d))


if __name__ == '__main__':
    unittest.main()
