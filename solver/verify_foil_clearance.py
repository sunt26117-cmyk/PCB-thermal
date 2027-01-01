"""A connected return need not conduct directly across its local clearances."""
import unittest

import engine
import verify_submodel as v


def bend(shift, *, gerber, vertical=True, gap=.04, pixel=.1, offset=0.):
    def rect(l, b, r, t):
        return (l, b, r, t) if vertical else (b, l, t, r)

    def box(x, y, r, t):
        return dict(layer=1, x_mm=(x+r)/2, y_mm=(y+t)/2, w_mm=r-x, h_mm=t-y)

    left, right = 6+shift-gap/2, 6+shift+gap/2
    copper = [rect(5, 1, left, 9), rect(right, 1, 7, 9), rect(5, 8, 7, 9)]
    d = v._base_payload(width=12, height=10, cu=[35,35], cell=1, run_mode='steady')
    e = d['electrical'] = dict(enabled=True, action='coupled', current_A=2., alpha_per_K=0.,
                              thermal_mode='board', pixel_mm=pixel, cell_mm=.2, maps=True,
                              drop_limit_mV=10., ports=[box(*rect(5,1,5.9,1.1)), box(*rect(6.1,1,7,1.1))])
    if gerber:
        def translated(bounds):
            return v._gerber_rect(*(x+offset for x in bounds))
        d.update(edge=dict(name='o.gko', text=v._make_outline_gerber(
            [(x+offset,y+offset) for x,y in [(0,0),(12,0),(12,10),(0,10)]])),
            files=[dict(name='a.gtl', text=v._wrap_gerber([translated(a) for a in copper])),
                   dict(name='b.gbl', text=v._wrap_gerber([translated((1,1,2,2))]))])
    else:
        e.update(rects=[box(*a) for a in copper])
    # Both legs must conduct all 2 A across at least 6.9 mm. Uniform J minimizes loss.
    lower_mv = 2 * 1e3 * 1.724e-8 / 35e-6 * 6.9 * (1/(left-5) + 1/(7-right))
    return d, lower_mv


class FoilClearance(unittest.TestCase):
    def test_inclined_return(self):
        # The combined leg width stays 1.96 mm on every cut, so at least
        # 4/1.96 squares per mm are required by the two equal/opposite flows.
        for slope, offset in ((.1,0.), (.3,0.), (-.3,0.), (.6,0.), (.2,.04)):
            with self.subTest(shift=slope, offset=offset):
                d, lower = bend(0., gerber=True)
                a, b = 5.98+offset, 6.02+offset
                contour = [(5,1),(a,1),(a+slope,8),(b+slope,8),(b,1),(7,1),(7,9),(5,9)]
                d['files'][0]['text'] = v._wrap_gerber([v._gerber_region(contour)])
                r = engine.run(d)
                self.assertGreaterEqual(r['electrical']['max_drop_mV'], lower)
                self.assertEqual(r['verdict'], 'exceeded')

    def test_clear_polarity_separates_islands(self):
        d, _ = bend(0., gerber=True)
        d['files'][0]['text'] = v._wrap_gerber([
            v._gerber_rect(5,1,7,9), '%LPC*%', v._gerber_rect(5.99,.9,6.01,9.1)])
        with self.assertRaisesRegex(ValueError, '未导通|阻断'):
            engine.run(d)

    def test_macro_flash_next_to_slit(self):
        # Existing supported Gerber macros must not disable slit detection
        # elsewhere on the layer, or prevent a well-formed board from loading.
        d, bound = bend(.024, gerber=True)
        data = d['files'][0]
        data['text'] = data['text'].replace('D10*', '%AMMARK*1,1,0.5,0,0*%\n%ADD11MARK*%\nD10*')
        data['text'] = data['text'].replace('M02*','D11*\nX20000Y20000D03*\nM02*')
        r = engine.run(d)
        self.assertGreaterEqual(r['electrical']['max_drop_mV'], bound)
        self.assertEqual(r['verdict'], 'exceeded')

    def test_no_shortcut(self):
        for gerber in (True, False):
            for vertical in (True, False):
                for shift, pitch in ((.024,.1), (-.024,.1), (.044,.05), (0.,.1)):
                    with self.subTest(gerber=gerber, vertical=vertical, shift=shift, pitch=pitch):
                        d, bound = bend(shift, gerber=gerber, vertical=vertical, pixel=pitch,
                                        offset=8.5 if not vertical else 0.)
                        r = engine.run(d)
                        el = r['electrical']
                        self.assertEqual(el['thermal_mesh'], 'board')
                        self.assertTrue(el['resolved'])
                        self.assertGreaterEqual(el['max_drop_mV'], bound)
                        self.assertGreaterEqual(el['copper_W'], 2*bound/1000)
                        self.assertTrue(el['exceeded'])
                        self.assertEqual(r['verdict'], 'exceeded')

    def test_uncut_foil(self):
        for gerber in (True, False):
            with self.subTest(gerber=gerber):
                d, _ = bend(0., gerber=gerber, gap=0.)
                r = engine.run(d)
                self.assertLess(r['electrical']['max_drop_mV'], 2.)
                self.assertEqual(r['verdict'], 'pass')


if __name__ == '__main__':
    unittest.main()
