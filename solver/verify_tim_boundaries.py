"""Regular-grid TIM validation and single-copper-layer surface films."""
import unittest
from unittest.mock import patch

import numpy as np

import engine
from physics_nonlinear import apply_nonlinear_state, h_natural_horizontal
from verify_excellon import mill
from verify_submodel import _base_payload, _gerber_rect, _make_outline_gerber, _wrap_gerber


def board(mode='steady'):
    d = _base_payload(20, 10, cu=(35, 35), cell=1., run_mode=mode)
    d.update(sources=[['Q', 1, 10, 5, 4, 4, .1]], probes=[['P', 1, 10, 5, 4, 4]],
             nonlinear=dict(enabled=False, deductTimOcclusion=True), fields=True)
    return d


def pad(x=10, layer=1):
    return [layer, x, 5, 2, 2, 10000]


def block(name, *pads):
    return dict(dynamic=True, name=name, pads=list(pads), mass_g=10, cp=900, r_sink_K_W=2.)


class Contacts(unittest.TestCase):
    def test_radiation_below_200_kelvin_with_fixed_convection(self):
        from physics_nonlinear import h_radiation, local_radiation_h
        cfg = dict(convectionInputMode='conv_only', radiation=dict(enabled=True, emissivity=.9))
        expected = .9 * 5.670374419e-8 * (183.15**4 - 173.15**4)
        for h in (h_radiation(-90., -100.), local_radiation_h([-90.], -100., cfg)[0]):
            with self.subTest(h=h):
                self.assertAlmostEqual(10.*h, expected, delta=1.e-12)

    def test_local_radiation_on_one_percent_hotspot(self):
        d = _base_payload(100, 100, cu=(35, 35), cell=1., run_mode='steady')
        d.update(sources=[['Q',1,50,50,10,10,1.]], probes=[['P',1,50,50,10,10]])
        d.update(ambient=25., nonlinear=dict(enabled=True, convectionInputMode='conv_only',
                 autoNaturalConv=False, radiation=dict(enabled=True, emissivity=.9)))
        ctx = engine.prepare(d)
        net = ctx['net']
        T = np.full_like(net.C, 25.)
        T[0, 45:55, 45:55] = 150.
        control = dict(d, nonlinear=dict(d['nonlinear'], convectionInputMode='combined'))
        apply_nonlinear_state(net, ctx['base_state'], T, control)
        g0 = net.g_top.copy()
        k0 = net.K.diagonal()
        apply_nonlinear_state(net, ctx['base_state'], T, d)
        expected = .9 * 5.670374419e-8 * 1e-4 * (423.15**4 - 298.15**4)
        self.assertAlmostEqual(float(((net.g_top-g0)*(T-25.)).sum()), expected, places=10)
        self.assertAlmostEqual(float((net.K.diagonal()-k0) @ (T-25.).ravel()), expected, places=10)
        flux = engine._compute_boundary_flux(net,(T-25.).ravel(),net.problem.board,25.)
        self.assertEqual(flux['top_W'], round(expected+float((g0*(T-25.)).sum()), 4))

    def test_invalid_geometry(self):
        for label, static, blocks in [
            ('static-dynamic', [pad()], [block('B', pad())]),
            ('dynamic-dynamic', [], [block('B', pad()), block('C', pad(11))]),
            ('same-block', [], [block('B', pad(), pad(9))]),
            ('outside', [], [block('B', pad(22))]),
            ('partial', [], [block('B', pad(.5))]),
        ]:
            with self.subTest(label=label):
                d = board()
                d.update(pads=static, heatsinkBlocks=blocks)
                with self.assertRaisesRegex(ValueError, '重叠|板框|接触区'):
                    engine.run(d)

    def test_profile_and_slot(self):
        for dynamic in (False, True):
            for x in (4., 17., 18., 14.):
                with self.subTest(dynamic=dynamic, x=x):
                    d = board()
                    copper = _wrap_gerber([_gerber_rect(0., 0., 20., 10.)])
                    outline = [(0, 0), (20, 0), (20, 10), (18, 10), (18, 4),
                               (16, 4), (16, 10), (0, 10)]
                    d.update(files=[dict(name=name, text=copper) for name in ('top.gtl', 'bottom.gbl')],
                             edge=dict(name='edge.gko', text=_make_outline_gerber(outline)),
                             drill=dict(name='NPTH.drl', text=mill('G00X3000Y5000\nM15\nG01X5000',
                                                                  'Non-Plated', '.800')), pth=False)
                    if dynamic:
                        d['heatsinkBlocks'] = [block('B', pad(x))]
                    else:
                        d['pads'] = [pad(x)]
                    if x == 14.:
                        self.assertGreater(engine.run(d)['steady'][0][0], 0.)
                    else:
                        with self.assertRaisesRegex(ValueError, '板框|接触区'):
                            engine.run(d)

    def test_valid_contacts(self):
        d = board()
        d.update(pads=[pad(8)], heatsinkBlocks=[block('B', pad(), pad(12)), block('C', pad(layer=2))])
        result = engine.run(d)
        self.assertEqual(result['aux_names'], ['HS_B', 'HS_C'])
        self.assertTrue(np.all(np.array(result['aux_steady']) > 0))

    def test_names(self):
        for mode in ('steady', 'pulse'):
            for first, second in [('B', 'B'), ('HS2', ''), ('B', 'C')]:
                with self.subTest(mode=mode, first=first, second=second):
                    d = board(mode)
                    d['heatsinkBlocks'] = [block(first, pad()), block(second, pad(3))]
                    if second == 'C':
                        r = engine.run(d)
                        self.assertEqual(r['aux_names'], ['HS_B', 'HS_C'])
                        self.assertGreater(r['aux_steady'][0][0], r['aux_steady'][0][1])
                    else:
                        with self.assertRaisesRegex(ValueError, '重名|重复'):
                            engine.run(d)


def single(mode='steady', natural=False):
    d = board(mode)
    d.update(cu=[35], thick=3., heat=40., cool=10., steps=16,
             nonlinear=dict(enabled=True, convectionInputMode='conv_only',
                            autoNaturalConv=natural, radiation=dict(enabled=True, emissivity=.9)))
    d['sources'][0][-1] = 1.
    return d


class SingleLayer(unittest.TestCase):
    def test_bottom_flux(self):
        for mode in ('steady', 'pulse'):
            for natural in (False, True):
                d = single(mode, natural)
                # The exported copper layer does not contain the underside of
                # a single-layer PCB. Sample the actual laminate node states.
                bottom_frames = []
                report = engine._compute_boundary_flux
                def capture(net, state, b, amb, *args, **kwargs):
                    slabs = state[:net.C.size].reshape(net.C.shape)
                    bottom_frames.append(slabs[net.laminate_layers[-1]].copy() + amb)
                    return report(net, state, b, amb, *args, **kwargs)
                with patch.object(engine, '_compute_boundary_flux', capture):
                    r = engine.run(d)
                self.assertEqual(len(bottom_frames), len(r['boundary_flux']))
                for i, (flux,) in enumerate(r['boundary_flux']):
                    with self.subTest(mode=mode, natural=natural, frame=i):
                        surface = bottom_frames[i]
                        t = float(surface.mean())
                        self.assertEqual(flux['T_bot_mean_C'], round(t, 2))
                        h = h_natural_horizontal(t, 25., .0002, .06, 'bottom') if natural else 10.
                        expected = .0002*(h*(t-25.) + .9*5.670374419e-8*((surface+273.15)**4-298.15**4).mean())
                        print(mode, natural, i, flux, expected)
                        # Public flux and temperature fields round to 0.0001 W and 0.01 C.
                        self.assertAlmostEqual(flux['bottom_W'], expected, delta=.0001)

    def test_bottom_coefficient(self):
        for natural in (False, True):
            d = single(natural=natural)
            d['nonlinear']['copperK'] = dict(enabled=natural, level=2)
            ctx = engine.prepare(d)
            net = ctx['net']
            for bottom in (35., -5.):
                with self.subTest(natural=natural, bottom=bottom):
                    temps = np.full_like(net.C, 125.)
                    temps[net.laminate_layers[-1]] = bottom
                    laminate = net.S[1:].copy()
                    films = apply_nonlinear_state(net, ctx['base_state'], temps, d)
                    rb = .9*5.670374419e-8*((bottom+273.15)**4-298.15**4)/(bottom-25.)
                    hb = h_natural_horizontal(bottom, 25., .0002, .06, 'bottom') if natural else 10.
                    self.assertAlmostEqual(films['h_rad_bot'], rb, delta=1.e-6)
                    self.assertAlmostEqual(films['h_bot_eff'], rb+hb, delta=1.e-6)
                    np.testing.assert_array_equal(net.S[1:], laminate)


if __name__ == '__main__':
    unittest.main(verbosity=2)
