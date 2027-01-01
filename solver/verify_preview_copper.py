"""Verify preview geometry in board-local millimetres without solving a thermal or electrical model."""
import base64
import json
import unittest
from unittest.mock import patch

import numpy as np
import shapely as s

import engine
from pcbthermal import gerber
from preview_copper import layers_for_preview
from verify_si_geometry import EDGE, HEADER, TOP, payload
from verify_submodel import _base_payload


def inside(entry, x, y):
    xy = np.frombuffer(base64.b64decode(entry['xy']), dtype='<f4').reshape(-1, 2)
    p = s.Point(x, y)
    pos = hits = 0
    for count in entry['rings']:
        hits += s.Polygon(xy[pos:pos+count]).contains(p)
        pos += count
    assert pos == len(xy)
    return bool(hits % 2)


class PreviewCopper(unittest.TestCase):
    def test_preview(self):
        d = _base_payload(cu=[35, 35], cell=1.)
        d.update(payload(), rasterMM=.08)
        d['files'][1]['text'] = HEADER + TOP + ('%LPC*%X150000Y220000D03*%LPD*%'
                                              '%ADD11C,0.4*%D11*X153000Y220000D03*M02*')
        result = engine.run(d, preview=True)
        a, b = result['copper_vectors']
        self.assertEqual(len(result['hi_fill']), 2)
        self.assertTrue(inside(a, 5, 2))
        self.assertFalse(inside(b, 5, 2))  # Clear flash in an otherwise identical layer.
        self.assertTrue(inside(b, 5.3, 2))  # A later dark operation redeposits copper in the clearance.
        for layer in (a, b, result['copper_domain']):
            self.assertFalse(inside(layer, 2, 2))  # Through-drill at original (12,22).
            self.assertTrue(inside(layer, 2.5, 2))
        self.assertFalse(inside(a, 8, 8))
        self.assertTrue(inside(result['copper_domain'], 8, 8))

    def test_fallback_notice_and_raster_unchanged(self):
        d = _base_payload(cu=[35,35], cell=1.)
        d.update(payload(), rasterMM=.08)
        vector = engine.run(d, preview=True)
        with patch('preview_copper.layers_for_preview', return_value=([None, vector['copper_vectors'][1]],
                                                                     vector['copper_domain'])):
            fallback = engine.run(d, preview=True)
        for key in ('fill', 'hi_fill', 'vias', 'nodes', 'origin', 'w', 'h'):
            self.assertEqual(fallback[key], vector[key])
        self.assertEqual(fallback.get('outline'), vector.get('outline'))
        messages = [msg for msg in fallback['notes'] if '位图预览' in msg]
        self.assertEqual(len(messages), 1)
        self.assertIn('L1', messages[0])
        self.assertNotIn('L2', messages[0])
        self.assertFalse(any('位图预览' in msg for msg in vector['notes']))

    def test_negative_and_fallback(self):
        negative = gerber.parse_layer('%IPNEG*%'+HEADER+TOP+'M02*', 'negative')
        dot = gerber.parse_layer('%FSLAX24Y24*%%MOMM*%%AMDOT*1,1,1,0,0*%%ADD10DOT*%D10*'
                                 'X120000Y220000D03*M02*', 'macro')
        unsupported = gerber.parse_layer('%FSLAX24Y24*%%MOMM*%%ADD10C,1X0.3X0.4*%D10*'
                                         'X120000Y220000D03*M02*', 'rectangular hole')
        args = ((negative, dot, unsupported), (10, 20, 20, 30), EDGE, '', False)
        result = layers_for_preview(*args)
        self.assertIs(result, layers_for_preview(*args))
        (layer, flash, missing), _ = result
        self.assertIsNone(missing)
        self.assertIsNotNone(flash)
        self.assertTrue(inside(flash, 2.4, 2))
        self.assertFalse(inside(flash, 2.6, 2))
        self.assertTrue(inside(layer, 9, 9))
        self.assertFalse(inside(layer, 2, 2))
        json.dumps(result, allow_nan=False)

    def test_macro_layers_and_local_clearance(self):
        # A rotated 2 x 1 pad with a 0.4 mm opening. Erasures in a macro
        # are local to the aperture and must not erase existing copper.
        header = ('%FSLAX24Y24*%%MOMM*%%AMPad*21,1,$1,$2,0,0,$3*1,0,0.4,0,0*%'
                  '%ADD10Pad,2X1X90*%%ADD11C,0.1*%')
        pads = 'D10*X120000Y220000D03*X150000Y220000D03*M02*'
        d = _base_payload(cu=[70,35,35,70], cell=1.)
        d.update(payload(), rasterMM=.08)
        d['files'] = [dict(name=name, text=header + ('D11*X150000Y220000D03*' if i==0 else '') + pads)
                      for i,name in enumerate(('b.GTL','b.G1','b.G2','b.GBL'))]
        result = engine.run(d, preview=True)
        self.assertEqual(len(result['copper_vectors']), 4)
        for i, layer in enumerate(result['copper_vectors']):
            self.assertIsNotNone(layer)
            self.assertTrue(inside(layer, 5, 2.9))
            self.assertFalse(inside(layer, 5.6, 2))
            self.assertEqual(inside(layer, 5, 2), i==0)
            self.assertFalse(inside(layer, 5, 2.15))
            self.assertFalse(inside(layer, 2, 2.22))  # 0.5 mm physical drill

    def test_dense_strokes_and_order(self):
        # Many short contiguous draws across layers. Changing width, moving
        # without drawing, clearing and redepositing must all end a run.
        prefix = '%FSLAX24Y24*%%MOMM*%%ADD10C,0.2*%%ADD11C,0.6*%D10*'
        chain = 'X110000Y210000D02*' + ''.join(f'X{110000+i*10}Y210000D01*' for i in range(1,6001))
        tail = ('D11*X180000Y210000D01*X180000Y230000D02*X170000Y230000D01*'
                '%LPC*%D10*X150000Y205000D02*X150000Y210000D01*X150000Y215000D01*'
                '%LPD*%X150000Y215000D01*X155000Y215000D01*M02*')
        layer = gerber.parse_layer(prefix + chain + tail, 'dense')
        original = layer.ops.copy()
        result = layers_for_preview((layer,)*6, (10, 20, 20, 30), EDGE, '', False)
        self.assertIsNotNone(result)
        self.assertEqual(original, layer.ops)
        for entry in result[0]:
            self.assertTrue(inside(entry, 3, 1.05))
            self.assertFalse(inside(entry, 3, 1.2))
            self.assertTrue(inside(entry, 7.5, 1.2))
            self.assertFalse(inside(entry, 8, 2))
            self.assertFalse(inside(entry, 5, 1))
            self.assertTrue(inside(entry, 5.3, 1.5))


if __name__ == '__main__':
    unittest.main()
