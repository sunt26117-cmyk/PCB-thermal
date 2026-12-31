"""Normal dispatch, mapped cuts and load inheritance, without a manual local_hybrid form."""
import json
import unittest
from unittest.mock import patch

import numpy as np

import engine
import progress
import submodel
from adaptive.auto_hybrid import Cut, _pad_sources, _geometry
from adaptive.hybrid_patch import geometry_patch
from verify_electrical import fixture
from verify_single_current_profile import profile, single
from verify_submodel import _base_payload


def thermal(mode='steady'):
    d = _base_payload(width=36, height=30, cu=[35,35], run_mode=mode, steps=4, heat=.25)
    d.update(sources=[['A', 1, 18., 15., 1., 1., .15]],
             submodel=dict(enabled=True, smart_mesh=True, fine_cell_mm=.5, margin_mm=6.))
    return d


def checked(result):
    auto = result['auto_hybrid']
    assert auto['active'], auto.get('reason')
    json.dumps(auto, allow_nan=False)
    assert len(auto['windows']) == 1, len(auto['windows'])
    w = auto['windows'][0]
    assert w['mapped_cut'] and w['load_adaptive'] and w['balance_W'] < 1.e-8
    assert len(w['thermal']['temperature_C'][0]) == len(w['thermal']['xy'])
    return w


class Integration(unittest.TestCase):
    def test_linear_cut(self):
        meta = dict(moments=3, cases=1, layers=2, nx=5, ny=4)
        result = dict(fields_meta=meta, w=10., h=8., moment_times_s=[None,1.,2.])
        x, y = np.meshgrid(1.+2*np.arange(5), 1.+2*np.arange(4))
        planes = np.stack([x+2*y, 10+x+2*y])
        raw = np.array([planes*30, planes, planes*2], '<f4').tobytes()
        p = np.array([[2., 3.], [3., 4.]])
        c = Cut(result, raw, [1.,1.,9.,7.], 23., 2.)
        for t in [.5, 1., 1.25, 2.]:
            c.time = t
            np.testing.assert_allclose(c(1, p), 23+t*np.array([18.,21.]))
        c = Cut(result, raw, [1.,1.,9.,7.], 23., None)
        np.testing.assert_allclose(c(0, p), 23+30*np.array([8.,11.]))

    def test_thermal_dispatch(self):
        d = thermal()
        before = submodel.run_submodel_ui(dict(d, auto_hybrid=False))
        self.assertNotIn('auto_hybrid', before)
        stored = engine.LAST_FIELD_BYTES
        result = engine.run(d)
        w = checked(result)
        self.assertEqual(w['cut_source'], 'submodel')
        self.assertAlmostEqual(w['heater_W'], .15)
        self.assertEqual(w['selection']['source_names'], ['A'])
        self.assertEqual(w['joule_W'], 0.)
        self.assertNotIn('electric', w)
        self.assertEqual(result['verdict'], before['verdict'])
        self.assertEqual(engine.LAST_FIELD_BYTES, stored)
        self.assertEqual(w['quality']['preset'], 'balanced')
        self.assertGreater(sum(w['direct_factors'].get(k, 0) for k in ('pardiso', 'superlu')), 0)
        preview = engine.run(dict(d, hybrid_peak_A=18.), preview=True)
        self.assertNotIn('auto_hybrid', preview)
        self.assertEqual(preview['hybrid_sizes']['profiles']['balanced']['pitch_mm'], .1)

    def test_package_pulse(self):
        d = thermal('pulse')
        d.update(packages={'A': [[1.2,.02], [2.,.01]]})
        w = checked(submodel.run_submodel_ui(d))
        self.assertAlmostEqual(w['package_capacity_J_K'], .03)
        self.assertGreater(w['junction_C']['A'], 25.)
        self.assertEqual(w['time_s'], .25)
        self.assertGreater(w['storage_W'], 0.)
        self.assertTrue(all(r['balance_W'] < 1.e-8 for r in w['history']))

    def test_partial_contact(self):
        d, e = fixture()
        p, _ = engine.board(d)
        board, _ = _geometry(d, p)
        # The window contains 75% of the source rectangle, but all its copper.
        d.update(sources=[['A', 1, 10., 5., 2., 4., 3.]], copperOnly=True)
        info = dict(source_indices=[0], partial_sources=[0])
        case = geometry_patch(d, board, dict(bounds_mm=[5., 4., 15., 8.],
                              heaters=[dict(layer=0, bounds_mm=[9.,4.,11.,7.],power_W=2.25)]))
        _pad_sources(case, board, d, {'ports':[]}, info)
        self.assertAlmostEqual(case.sources[0][2], 3.)
        self.assertAlmostEqual(case.sources[0][1].area, 4.)

    def test_static_pad(self):
        import shapely as s
        from adaptive.hybrid_heat import build_heat
        box = s.box(0, 0, 4, 4)
        pad = s.box(-2, 0, 2, 4)
        args = dict(thickness_um=[35,35], dielectric_mm=[1.53], h=10., ambient_C=25.)
        base = build_heat(box, .5, [box,box], **args)
        for deduct in [False, True]:
            net = build_heat(box, .5, [box,box], contacts=[(1, pad, 200., deduct)], **args)
            np.testing.assert_allclose(net.g[0], base.g[0])
            self.assertAlmostEqual(net.g[1].sum()-base.g[1].sum(), 8.e-6*(190 if deduct else 200))

    def test_heated_resin_only(self):
        import shapely as s
        from adaptive.hybrid_grading import loaded_resin
        d = thermal()
        problem, _ = engine.board(d)
        cfg = dict(bounds_mm=[13.,10.,23.,20.], heaters=[
            dict(layer=0, bounds_mm=[16.,13.,20.,17.], power_W=1.)])
        case = geometry_patch(d, _geometry(d, problem)[0], cfg)
        case.device_count = 1
        targets = np.zeros((100,100), dtype=np.uint8)
        self.assertEqual(loaded_resin(case,.1,targets,{})[0], .1)
        case.copper[0] = case.copper[0].difference(s.box(18.,10.,18.2,20.))
        step, detail, stats = loaded_resin(case,.1,targets,{})
        self.assertEqual(step, .025)
        self.assertEqual(detail[200,201], 0)
        self.assertEqual(detail[200,101], 2)
        self.assertLess(stats['core_pct'], 3.)
        for finer in (.08, .0625):
            n = int(10/finer)
            step, detail, _ = loaded_resin(case, finer, np.zeros((n,n), dtype=np.uint8), {})
            self.assertEqual(step, .025)
            self.assertEqual(detail[200,201], 0)
            self.assertGreater(detail[200,101], 0)

    def test_sheet(self):
        d, e = fixture()
        e.update(action='coupled', thermal_mode='smart', current_A=2., pixel_mm=.1, cell_mm=1.,
                 adaptive_mesh=dict(max_level=1, max_extra_level=0, solver='cg'))
        d.update(sources=[['H', 1, 8., 5., 1., 1., .01]], mixed_backend='direct')
        events = []
        with progress.progress_scope(events.append, job_id='auto', min_interval_s=0.):
            result = engine.run(d)
        w = checked(result)
        self.assertGreater(sum(w['direct_factors'].get(k, 0) for k in ('pardiso', 'superlu')), 0)
        report = [ev for ev in events if ev['phase_id'] == 'report']
        self.assertTrue(any('局部求解' in (ev['message'] or '') for ev in report))
        self.assertEqual(report[0]['thermal_mesh'], 'quadtree')
        self.assertEqual(report[0]['adaptive_solver'], 'cg+jacobi')
        self.assertGreater(report[0]['cg_iterations'], 0)
        for field in ('thermal_mesh', 'adaptive_solver', 'actual_backend', 'fallback_reason',
                      'native_threads', 'cg_iterations', 'cg_residual_W'):
            self.assertTrue(all(ev.get(field) == report[0].get(field) for ev in report), field)
        self.assertEqual(w['electrical_load']['mode'], 'sheet')
        self.assertEqual(w['current_A'], 2.)
        self.assertAlmostEqual(w['heater_W'], .01)
        self.assertAlmostEqual(w['joule_W'], 2.*w['drop_V'], places=10)
        self.assertIn('electric', w)
        self.assertIn('auto_hybrid_s', result['electrical']['performance'])
        e.update(action='dc')
        self.assertNotIn('auto_hybrid', engine.run(d))

    def test_projected_switches(self):
        d, e = single()
        e.update(action='coupled', thermal_mode='smart', cell_mm=1.,
                 current_profile=profile((0.,.5), (.107,1.), (.281,0.)))
        w = checked(engine.run(d))
        self.assertNotIn('electric', w)
        self.assertEqual(w['electrical_load']['mode'], 'projected')
        self.assertGreater(w['electrical_load']['via_W'], 0.)
        self.assertEqual(w['time_s'], d['heat'])
        self.assertEqual(w['joule_W'], 0.)
        by_time = {r['time_s']:r for r in w['history']}
        self.assertIn(.107, by_time)
        self.assertAlmostEqual(by_time[.281]['joule_W'], 4.*by_time[.107]['joule_W'])
        self.assertTrue(all(r['heater_W'] == 0. for r in w['history']))

    def test_fallback(self):
        with patch('adaptive.auto_hybrid._geometry', side_effect=ValueError('窗口预算')):
            r = submodel.run_submodel_ui(thermal())
        self.assertFalse(r['auto_hybrid']['active'])
        self.assertIn('窗口预算', r['auto_hybrid']['reason'])
        self.assertTrue(engine.LAST_FIELD_BYTES)
        from shapely.errors import ShapelyError
        with patch('adaptive.auto_hybrid._geometry', side_effect=ShapelyError('bad contour')):
            r = submodel.run_submodel_ui(thermal())
        self.assertIn('bad contour', r['auto_hybrid']['reason'])
        self.assertTrue(engine.LAST_FIELD_BYTES)
        d = thermal()
        d['submodel']['smart_mesh'] = False
        self.assertNotIn('auto_hybrid', submodel.run_submodel_ui(d))


if __name__ == '__main__':
    unittest.main()
