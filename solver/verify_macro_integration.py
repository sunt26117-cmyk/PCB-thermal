"""Synthetic Gerber macro vs standard aperture through the production thermal and DC routes."""
import unittest

import numpy as np
import shapely as s

import engine
from adaptive import mixed_board
from electrical.mixed_dc import ConnectivityError
from verify_electrical import fixture
from verify_submodel import _wrap_gerber, _gerber_rect, _make_outline_gerber


def project(macro=True, gap=False):
    d, cfg = fixture()
    del cfg['rects']
    cfg.update(action='coupled', thermal_mode='smart')
    width = '9.8' if gap else '20'
    ap = ('%AMSTRIP*21,1,$1,$2,0,0,0*%\n%ADD10STRIP,' if macro else '%ADD10R,') + width + 'X2*%'
    xy = 'X49000Y50000D03*\nX151000Y50000D03*' if gap else 'X100000Y50000D03*'
    top = '%MOMM*%\n%FSLAX44Y44*%\n%LPD*%\n'+ap+'\nD10*\n'+xy+'\nM02*\n'
    d.update(files=[dict(name='top.gtl', text=top),
                    dict(name='bottom.gbl', text=_wrap_gerber([_gerber_rect(0,0,20,10)]))],
             edge=dict(name='outline.gko', text=_make_outline_gerber([(0,0),(20,0),(20,10),(0,10)])),
             hybrid_primary=True, hybrid_quality='fast', mixed_backend='direct', fields=True)
    return d


def bridge(macro):
    # Synthetic copper bridge, using the RoundRect primitive sequence from
    # the public BLDC solder mask. The mask itself is never imported as foil.
    d = project(False, gap=True)
    top = d['files'][0]['text']
    hdr = ("%AMRoundRect*1,1,$1,$2,$3*1,1,$1,$4,$5*1,1,$1,0-$2,0-$3*1,1,$1,0-$4,0-$5*"
           "20,1,$1,$2,$3,$4,$5,0*20,1,$1,$4,$5,0-$2,0-$3,0*"
           "20,1,$1,0-$2,0-$3,0-$4,0-$5,0*20,1,$1,0-$4,0-$5,$2,$3,0*"
           "4,1,4,$2,$3,$4,$5,0-$2,0-$3,0-$4,0-$5,$2,$3,0*%\n"
           "%ADD11RoundRect,0.4X-0.6X1.2X0.6X1.2*%")
    if macro:
        flashes = 'D11*X100000Y50000D03*'
    else:
        hdr = '%ADD11R,1.6X2.4*%\n%ADD12R,1.2X2.8*%\n%ADD13C,0.4*%'
        flashes = ('D11*X100000Y50000D03*D12*X100000Y50000D03*D13*'
                   'X94000Y38000D03*X94000Y62000D03*X106000Y38000D03*X106000Y62000D03*')
    d['files'][0]['text'] = top.replace('D10*\n', hdr+'\nD10*\n').replace('M02*',flashes+'\nM02*')
    return d


def contact(macro):
    # The clear circle is local to the aperture. It must leave earlier copper intact.
    d = project()
    d['electrical'].update(current_A=.5, pixel_mm=.025, cell_mm=.05,
                           ports=[dict(layer=1,x_mm=x,y_mm=5.,w_mm=.1,h_mm=.2)
                                  for x in (7.05,12.95)])
    ap = ('%AMLOCAL*21,1,4,4,0,0,0*1,0,2,0,0*%\n%ADD11LOCAL*%' if macro
          else '%ADD11R,4X4X2*%')
    d['files'][0]['text'] = ('%MOMM*%\n%FSLAX44Y44*%\n%LPD*%\n%ADD10R,6X0.2*%\n'+ap+
                             '\nD10*X100000Y50000D03*\nD11*X100000Y50000D03*\nM02*\n')
    return d


class MacroIntegration(unittest.TestCase):
    def foil(self, d):
        problem, _ = engine.board(d)
        return mixed_board._outline(d, problem)[0].copper[0]

    def solve(self, d):
        r = engine.run(d)
        mesh = r['mixed_mesh']
        self.assertTrue(mesh['active'], mesh.get('reason'))
        self.assertEqual(r['refinement_status'], 'mixed')
        self.assertGreater(mesh['backend']['thermal']['calls'], 0)
        self.assertLess(abs(r['balance']), 1.e-7)
        if 'electrical' in d:
            e = r['electrical']
            self.assertTrue(e['resolved'])
            self.assertEqual(e['thermal_mesh'], 'mixed')
            self.assertGreater(mesh['backend']['electric']['calls'], 0)
            self.assertLess(abs(e['kcl_error_A']), 1.e-8)
            self.assertLess(abs(e['mapping_max_error_W']), 1.e-9)
            self.assertLess(abs(e['power_error_W']), 1.e-8)
            self.assertAlmostEqual(e['projected_W'],e['copper_W'],delta=1.e-10)
            self.assertAlmostEqual(e['copper_W'],d['electrical']['current_A']**2*e['resistance_ohm'],delta=1.e-8)
        return r

    def compare(self, generator, *, center=False, rtol=1.e-9):
        results = []
        for macro in (False,True):
            d = generator(macro)
            if center:
                # Force a terminal inside the opening: an outside-only circuit
                # could still go around the hole if the underlying trace vanished.
                d['electrical']['ports'][1]['x_mm'] = 10.
            foil = self.foil(d)
            self.assertEqual(len(s.get_parts(foil)),1)
            if macro:
                self.assertLess(foil.symmetric_difference(reference).area,1.e-9)
            else:
                reference = foil
            results.append(self.solve(d)['electrical'])
        e = results[1]
        np.testing.assert_allclose(e['resistance_ohm'],results[0]['resistance_ohm'],rtol=rtol,atol=0.)
        print(generator.__name__, 'center' if center else 'end', 'mixed', foil.area, 'mm²',
              e['effective_mOhm'], 'mΩ', e['kcl_error_A'], 'A KCL')
        return foil, e

    def test_analytic_strip_dc(self):
        foil, e = self.compare(project)
        self.assertAlmostEqual(foil.area,40.)
        # Ideal electrodes occupy 0.1 mm at each end of a 20 x 2 mm foil.
        self.assertAlmostEqual(e['resistance_ohm'],1.724e-8*.0198/(.002*35.e-6),delta=1.e-11)

    def test_open_gap_and_roundrect_bridge(self):
        for macro in (False,True):
            d = project(macro,gap=True)
            left,right = s.get_parts(self.foil(d))
            self.assertAlmostEqual(left.distance(right),.4)
            with self.assertRaises(ConnectivityError):
                engine.run(d)
        # Different contour subdivisions give slightly different unstructured meshes.
        self.compare(bridge,rtol=1.e-5)

    def test_local_clear_retains_underlying_trace(self):
        foil, _ = self.compare(contact)
        self.assertTrue(foil.covers(s.LineString([(7.,5.),(13.,5.)])))
        self.assertFalse(foil.covers(s.Point(10.,5.5)))
        self.assertEqual(len(s.get_parts(foil)[0].interiors),2)
        self.compare(contact,center=True)

    def test_heat(self):
        for macro in (False,True):
            d = project(macro)
            del d['electrical']
            d.update(auto_hybrid=True,submodel=dict(enabled=True,smart_mesh=True,fine_cell_mm=.5),
                     sources=[['U1',1,10,5,6,5,1]],probes=[['P1',1,10,5,1.5,1.5]])
            r = self.solve(d)
            if not macro:
                reference = r
                field = bytes(engine.LAST_FIELD_BYTES)
            else:
                np.testing.assert_allclose(r['steady'],reference['steady'],rtol=1.e-8)
                np.testing.assert_allclose(np.frombuffer(engine.LAST_FIELD_BYTES,'<f4'),
                                           np.frombuffer(field,'<f4'),atol=1.e-5)
                self.assertAlmostEqual(r['peak_ref_C'],reference['peak_ref_C'],delta=.001)
                print('thermal mixed',r['peak_ref_C'],'°C',r['balance'],'W')


if __name__ == '__main__':
    unittest.main(verbosity=2)
