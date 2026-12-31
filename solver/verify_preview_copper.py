"""Verify preview geometry in board-local millimetres without solving a thermal or electrical model."""
import base64
import json
import unittest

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

    def test_negative_and_fallback(self):
        negative = gerber.parse_layer('%IPNEG*%'+HEADER+TOP+'M02*', 'negative')
        unsupported = gerber.parse_layer('%FSLAX24Y24*%%MOMM*%%AMDOT*1,1,1,0,0*%%ADD10DOT*%D10*'
                                         'X120000Y220000D03*M02*', 'macro')
        args = ((negative, unsupported), (10, 20, 20, 30), EDGE, '', False)
        result = layers_for_preview(*args)
        self.assertIs(result, layers_for_preview(*args))
        (layer, missing), _ = result
        self.assertIsNone(missing)
        self.assertTrue(inside(layer, 9, 9))
        self.assertFalse(inside(layer, 2, 2))
        json.dumps(result, allow_nan=False)


if __name__ == '__main__':
    unittest.main()
