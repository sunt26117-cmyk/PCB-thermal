"""E2. Exercise barrel contacts through production pick, DC and coupled requests."""
import base64
import unittest

import numpy as np

import engine
from verify_submodel import _base_payload


def _layer(left, right):
    a, b = round(left * 10000), round(right * 10000)
    return ('%MOMM*%\n%FSLAX44Y44*%\n%LPD*%\n%ADD10C,0.2000*%\nG01*\nD10*\nG36*\n'
            f'X{a}Y40000D02*\nX{b}Y40000D01*\nX{b}Y60000D01*\n'
            f'X{a}Y60000D01*\nX{a}Y40000D01*\nG37*\nM02*\n')


def _request(gerber, pitch, action, left=6.24, *, second=False):
    d = _base_payload(width=12, height=10, cu=[35, 35], cell=1, run_mode='steady')
    e = d['electrical'] = dict(
        enabled=True, action=action, current_A=2, pixel_mm=pitch, cell_mm=.1, alpha_per_K=0,
        ports=[dict(layer=1, x_mm=3.05, y_mm=5., w_mm=3.1-3, h_mm=2),
               dict(layer=2, x_mm=8.95, y_mm=5., w_mm=9-8.9, h_mm=2)],
        maps=action == 'coupled')
    if action == 'coupled':
        e.update(thermal_mode='board', drop_limit_mV=15)
    if action == 'pick':
        d['hybrid_primary'] = True
        e['ports'] = [dict(layer=1, x_mm=4., y_mm=5.)]
    if gerber:
        d.update(files=[dict(name='a.gtl', text=_layer(3, 7)), dict(name='b.gbl', text=_layer(left, 9))],
                 edge=dict(name='o.gko', text='%MOMM*%\n%FSLAX44Y44*%\n%ADD10C,0.1000*%\nG01*\nD10*\n'
                           'X0Y0D02*\nX120000Y0D01*\nX120000Y100000D01*\nX0Y100000D01*\nX0Y0D01*\nM02*\n'),
                 drill=dict(name='d.drl', text='M48\nMETRIC,TZ\nT1C0.400\n%\nT1\nX6.000Y5.000\n'
                            + ('X6.700Y5.000\n' if second else '') + 'M30\n'), pth=True)
    else:
        e.update(rects=[dict(layer=1, x_mm=5., y_mm=5., w_mm=4, h_mm=2),
                        dict(layer=2, x_mm=(left+9)/2, y_mm=5., w_mm=9-left, h_mm=2)],
                 via_arrays=[dict(nx=1, ny=1, x_mm=x, y_mm=5, w_mm=1, h_mm=1, diameter_mm=.4)
                             for x in ([6, 6.7] if second else [6])])
    return d


def _pick(d):
    net = engine.run(d)['electrical']['network']
    mask = np.unpackbits(np.frombuffer(base64.b64decode(net['mask_bits_le']), dtype='u1'),
                         bitorder='little', count=int(np.prod(net['shape']))).reshape(net['shape'])
    return net['via_indices'], tuple(int(layer.sum()) for layer in mask)


class ViaClearance(unittest.TestCase):
    def test_circular_antipad(self):
        # A 0.4002 mm clear flash around a 0.400 mm drill has a 0.1 µm
        # radial clearance, smaller than the sagitta of the polygonal aperture.
        for diameter, restore in (('0.4002', False), ('0.4003', False),
                                  ('0.3998', False), ('0.4002', True)):
            clear = f'%LPC*%\n%ADD11C,{diameter}*%\nD11*\nX60000Y50000D03*\n'
            if restore:
                # Restore just the right-hand arc so the antipad remains elsewhere.
                clear += '%LPD*%\n%ADD12C,0.3000*%\nD12*\nX62000Y50000D03*\n'
            contact = restore or float(diameter) < .4
            for action in ('pick', 'dc', 'coupled'):
                with self.subTest(diameter=diameter, restore=restore, action=action):
                    d = _request(True, .1, action, left=5.5)
                    layer = d['files'][1]
                    layer['text'] = layer['text'].replace('M02*', clear + 'M02*')
                    if action == 'pick':
                        self.assertEqual(_pick(d)[1][1] > 0, contact)
                    elif contact:
                        result = engine.run(d)['electrical']
                        self.assertAlmostEqual(result['vias'][0]['peak_A'], 2., delta=1e-9)
                    else:
                        with self.assertRaisesRegex(ValueError, '未导通'):
                            engine.run(d)

    def test_open(self):
        for gerber in (True, False):
            for pitch in (.1, .05, .025):
                for action in ('dc', 'coupled'):
                    with self.subTest(gerber=gerber, pitch=pitch, action=action):
                        with self.assertRaisesRegex(ValueError, '未导通'):
                            engine.run(_request(gerber, pitch, action))
                d = _request(gerber, pitch, 'pick')
                for layer, x in ((1, 4.), (2, 8.)):
                    with self.subTest(gerber=gerber, pitch=pitch, pick=layer):
                        d['electrical']['ports'] = [dict(layer=layer, x_mm=x, y_mm=5.)]
                        vias, pixels = _pick(d)
                        self.assertGreater(pixels[layer-1], 0)
                        self.assertEqual(pixels[2-layer], 0)
                        self.assertEqual(vias, [0] if layer == 1 else [])

    def test_no_port_on_antipad(self):
        for gerber in (True, False):
            for left in (6.2, 6.24, 6.25, 6.27):  # Includes exact point tangency.
                with self.subTest(gerber=gerber, left=left):
                    d = _request(gerber, .1, 'dc', left)
                    d['electrical']['ports'][0] = dict(layer=2, via_index=0)
                    with self.assertRaisesRegex(ValueError, '未命中有效铜面'):
                        engine.run(d)

    def test_only_second_via_reaches_bottom(self):
        # The nets are connected elsewhere. Label filtering alone would still
        # allow a spurious resistor from via 0 into the bottom trace.
        for gerber in (True, False):
            with self.subTest(gerber=gerber):
                result = engine.run(_request(gerber, .1, 'dc', second=True))['electrical']
                currents = {v['via_index']: v['peak_A'] for v in result['vias']}
                self.assertAlmostEqual(currents[0], 0., delta=1e-9)
                self.assertAlmostEqual(currents[1], 2., delta=1e-9)

    def test_real_contact(self):
        for gerber in (True, False):
            for pitch in (.1, .05, .025):
                for left in (6.10, 5.5):  # Partial arc and a complete annulus.
                    with self.subTest(gerber=gerber, pitch=pitch, left=left):
                        vias, pixels = _pick(_request(gerber, pitch, 'pick', left))
                        self.assertEqual(vias, [0])
                        self.assertGreater(min(pixels), 0)
                        for action in ('dc', 'coupled'):
                            d = _request(gerber, pitch, action, left)
                            result = engine.run(d)['electrical']
                            self.assertAlmostEqual(result['vias'][0]['peak_A'], 2., delta=1e-9)
                            self.assertAlmostEqual(result['copper_W'], .002*result['drop_mV'], delta=1e-10)
                            if action == 'coupled':
                                self.assertTrue(result['resolved'])
                                self.assertAlmostEqual(result['projected_W'], result['copper_W'], delta=1e-10)
                        d = _request(gerber, pitch, 'dc', left)
                        d['electrical']['ports'] = [dict(via_index=0, layer=k) for k in (1, 2)]
                        result = engine.run(d)['electrical']
                        self.assertAlmostEqual(result['vias'][0]['peak_A'], 2., delta=1e-9)


if __name__ == '__main__':
    unittest.main(verbosity=2)
