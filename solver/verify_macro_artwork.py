"""Gerber macro geometry checks with analytic dimensions and independent raster predicates."""
import math
from pathlib import Path
import unittest
import zipfile

import numpy as np
import shapely as s

from pcbthermal import gerber
from signal_integrity.geometry_artwork import islands, primitive


def layer(body, commands='D10*X50000Y50000D03*', params='', prefix='', units='MM'):
    text = (f'%FSLAX24Y24*%%MO{units}*%{prefix}%AMPad*{body}*%'
            f'%ADD10Pad{params}*%{commands}M02*')
    return gerber.parse_layer(text, 'test.gtl')


def image(body, **kwargs):
    return primitive(layer(body, **kwargs).ops[0])


class MacroArtwork(unittest.TestCase):
    def test_units_expression_rotation_and_repeat(self):
        # 0.1 x 0.05 inch rectangle, offset 0.1 inch in X then turned 90 degrees.
        data = layer('0 offset rectangle*$3=($2/2+0.025)x2*21,1,$3,$2,$1,0,90',
                     params=',0.1X0.05', units='IN',
                     commands='D10*X10000Y10000D03*X20000Y10000D03*')
        a,b = map(primitive,data.ops)
        np.testing.assert_allclose(a.bounds, [24.765,26.67,26.035,29.21], atol=1e-12)
        self.assertAlmostEqual(a.area,2.54*1.27)
        self.assertAlmostEqual(b.centroid.x-a.centroid.x,25.4)
        self.assertAlmostEqual(b.centroid.y,a.centroid.y)

    def test_analytic(self):
        self.assertTrue(image('22,1,3,2,1,2,0').equals(s.box(6,7,9,9)))
        self.assertTrue(image('4,1,4,0,0,2,0,2,1,0,1,0,0,90').equals(s.box(4,5,5,7)))
        self.assertAlmostEqual(image('20,1,2,0,0,3,4,30').area, 10.)
        hexagon = image('5,1,6,1,0,4,90')
        self.assertAlmostEqual(hexagon.area,6*math.sqrt(3))
        np.testing.assert_allclose(hexagon.centroid.coords,[(5,6)],atol=1e-12)
        disk = image('1,1,2,1,0,90')
        self.assertLess(disk.symmetric_difference(primitive(gerber.parse_layer(
            '%FSLAX24Y24*%%MOMM*%%ADD10C,2*%D10*X50000Y60000D03*M02*','dot').ops[0])).area, 1.e-13)
        thermal = image('7,1,0,4,2,0.4,90')
        self.assertEqual(len(thermal.geoms),4)
        self.assertFalse(thermal.contains(s.Point(5,7.5)))
        self.assertTrue(thermal.contains(s.Point(6,7)))

    def test_raster_predicate(self):
        # The importer uses arithmetic and point-in-polygon tests, not GEOS.
        rng = np.random.default_rng(81)
        xy = rng.uniform(-4,4,(32000,2))
        for body in ['7,1,0,4,2,0.4,30','5,1,7,1,-1,3,80','22,1,2,1,0,0,-40',
                     '4,1,3,0,0,2,0,2,1,0,0,25','20,1,1,1,0,-2,2,30',
                     '21,1,4,2,0,0,22*1,0,1.5,0.2,0,30*1,1,0.2,0,0']:
            op = layer(body).ops[0]
            p = primitive(op)
            u,v = xy.T
            expected = op[2][0].inside(u,v)
            actual = s.contains_xy(p,u+5,v+5)
            # The existing circular artwork approximation uses 24 segments
            # per quadrant. Its maximum sagitta for these samples is 1.1 um.
            delta = s.points(xy[expected != actual]+5.)
            self.assertTrue(np.all(s.distance(p.boundary,delta) < .0011),body)
            self.assertTrue(expected.any())

    def test_polarity_order_holes_and_slits(self):
        domain, cut = s.box(0,0,10,10), s.Polygon()
        ring = '21,1,6,6,0,0,0*21,0,2,2,0,0,0'
        prior = '%ADD11R,0.5X0.5*%D11*X50000Y50000D03*D10*X50000Y50000D03*'
        positive = islands(layer(ring, commands=prior),domain,cut)
        self.assertEqual(len(positive),2)
        self.assertAlmostEqual(sum(g.area for g in positive),32.25)
        # Clear layer flash must only remove the silhouette, not its opening.
        erase = '%ADD11R,8X8*%D11*X50000Y50000D03*%LPC*%D10*X50000Y50000D03*'
        result = islands(layer(ring,commands=erase),domain,cut)
        self.assertEqual(len(result),2)
        self.assertAlmostEqual(sum(g.area for g in result),32.)
        neg = islands(layer(ring,commands=prior,prefix='%IPNEG*%'),domain,cut)
        self.assertAlmostEqual(sum(g.area for g in neg),100-32.25)
        self.assertAlmostEqual(image(ring+'*21,1,1,1,0,0,0').area,33.)
        slit = '21,1,4,1,0,0,0*21,0,0.003,2,0,0,0'
        left,right = islands(layer(slit),domain,cut)
        self.assertAlmostEqual(left.distance(right),.003)
        joined = islands(layer(slit+'*21,1,1,0.1,0,0,0'),domain,cut)
        self.assertEqual(len(joined),1)
        self.assertAlmostEqual(joined[0].area,4-.003*.9)
        # Through-hole cuts are applied after all flash operations.
        self.assertAlmostEqual(sum(g.area for g in islands(layer(ring),domain,s.box(3,2,3.5,8))),29.)

    def test_existing_trace_beneath_aperture_erase(self):
        data = layer('21,1,4,4,0,0,0*1,0,2,0,0',
                     commands='%ADD11R,6X0.2*%D11*X0Y0D03*D10*X0Y0D03*')
        copper, = islands(data, s.box(-5,-5,5,5), s.Polygon())
        self.assertTrue(copper.contains(s.Point(0,0)))
        self.assertFalse(copper.contains(s.Point(0,.5)))
        exact = 16 - math.pi + .4 + 2*(.1*math.sqrt(.99) + math.asin(.1))
        self.assertLess(abs(copper.area-exact), .0023)
        print('Local-clear trace area', copper.area, 'analytic', exact)

    def test_x2_center_requires_own_copper(self):
        from signal_integrity.geometry import build
        from verify_si_geometry import payload, HEADER
        d = payload()
        d['parts'] = {}
        # A labelled ring above an existing track cannot label the track.
        flash = ('%ADD11Pad*%D11*%TO.N,OUT*%%TO.P,R3,1*%X150000Y220000D03*M02*')
        text = (HEADER+'X150000Y220000D03*%AMPad*1,1,1,0,0*1,0,.3,0,0*%'+flash)
        d['files'][0]['text'] = text
        self.assertNotIn('OUT',build(d)['nets'])
        d['files'][0]['text'] = text.replace('1,0,.3,0,0*','')
        self.assertIn('OUT',build(d)['nets'])
        # The same annulus over an actual plated drill has a copper rim.
        d['files'][0]['text'] = text.replace('X150000','X120000')
        self.assertIn('OUT',build(d)['nets'])
        d['files'][0]['text'] = text.replace('X150000','X120000').replace('1,0,.3','1,0,.8')
        self.assertNotIn('OUT',build(d)['nets'])

    def test_refusals(self):
        for bad in ['6,0,0,1,0.1,0.1,1,1,1,0','99,1,2,3','1,2,1,0,0',
                    '21,1,-1,2,0,0,0','21,1,1,2,0,0,0,1','1,1,1,2',
                    '1,1,1/0+1,0,0','7,0,0,2,3,0.1,0','5,1,13,0,0,1,0',
                    '4,1,3,0,0,1,0,1,1,0,1,0','4,1,4,0,0,1,1,0,1,1,0,0,0,0',
                    '1,0,1,0,0','1,1,1,0,0*'*512+'1,1,1,0,0']:
            with self.subTest(bad=bad[:60]), self.assertRaises(ValueError):
                image(bad)
        for cmd in ['D10*X100Y100D01*','%LR30*%D10*X100Y100D03*',
                    '%OFA1B2*%D10*X100Y100D03*']:
            with self.assertRaises(ValueError):
                image('1,1,1,0,0',commands=cmd)
        with self.assertRaises(ValueError):
            islands(layer('1,1,1,0,0',prefix='%TF.FilePolarity,Negative*%'),
                    s.box(0,0,10,10), s.Polygon())

    def test_repository_non_copper_macros(self):
        # The BLDC fixture contains AMRoundRect on the masks, not the copper.
        source = Path(__file__).resolve().parents[1]/'fixtures'/'gerber'/'Gerber_无刷驱动_2026-12-25.zip'
        counts = {}
        with zipfile.ZipFile(source) as files:
            for name in files.namelist():
                if not name.endswith(('.GTS','.GBS','.GDD')):
                    continue
                parsed = gerber.parse_layer(files.read(name).decode('utf8'),name)
                shapes = [primitive(op) for op in parsed.ops if op[0]=='flash' and op[2][0].kind=='M']
                self.assertTrue(all(p.is_valid and p.area>0 for p in shapes))
                counts[name[-3:]] = len(shapes)
        self.assertEqual(counts,{'GTS':231,'GBS':9,'GDD':304})


if __name__ == '__main__':
    unittest.main()
