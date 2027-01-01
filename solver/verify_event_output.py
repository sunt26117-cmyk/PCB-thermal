"""Numerical output contracts at the production request boundary."""
import unittest
import engine
from verify_submodel import _base_payload


class EventOutput(unittest.TestCase):
    def test_submodel_time_labels(self):
        from submodel import run_submodel_ui
        from verify_steady_snapshot import board
        d = board()
        d.update(runMode='pulse', heat=20., cool=.001, snapshotStep=4.,
                 submodel=dict(margin_mm=6, fine_cell_mm=1, bidirectional_power=False))
        r = run_submodel_ui(d)
        self.assertEqual(r['moment_times_s'][r['default_moment_idx']], 20.)
        self.assertIn('20.001 s (冷却结束)', r['moment_labels'])

    def test_small_submodel_load(self):
        from submodel import run_submodel_ui
        from verify_steady_snapshot import board
        d = board()
        d['sources'][0][-1] = 1e-6
        d.update(submodel=dict(margin_mm=6, fine_cell_mm=1, bidirectional_power=False))
        r = run_submodel_ui(d)
        self.assertAlmostEqual(r['power_W'][0], 1e-6, delta=1e-15)

    def test_close_cooling_event(self):
        for heat,cool in ((20.,.001),(20.,.01),(1000.,.08),(1.,.00005)):
            with self.subTest(heat=heat, cool=cool):
                d = _base_payload(10.,10.,cu=(35,35),cell=1.,h_top=10.,h_bottom=10.,
                                  h_side=0.,run_mode='pulse',steps=8,heat=heat,cool=cool)
                d.update(sources=[[a,i,5.,5.,10.,10.,.1] for i,a in enumerate('AB',1)],
                         probes=[['P',1,5.,5.,10.,10.]], fields=True, snapshotStep=heat/5,
                         nonlinear=dict(enabled=False,tLimitC=35.))
                r = engine.run(d)
                labels, times = r['moment_labels'], r['moment_times_s']
                self.assertEqual(times[-2:], [heat, heat+cool])
                self.assertEqual(times[r['default_moment_idx']], heat)
                self.assertEqual(sum('加热结束' in a for a in labels), 1)
                self.assertIn('加热结束', labels[-2])
                self.assertIn('冷却结束', labels[-1])
                self.assertNotEqual(labels[-2].split(' (')[0], labels[-1].split(' (')[0])
                self.assertEqual(r['verdict'], 'pass' if heat == 1. else 'exceeded')

    def test_micro_watt_log(self):
        d = _base_payload(20.,10.,cu=(35,35),cell=1.,run_mode='steady')
        d.update(sources=[['Q1',1,5.,5.,2.,2.,1e-6]], probes=[['P1',1,5.,5.,1.,1.]],
                 nonlinear=dict(enabled=True,powerModels={'Q1':dict(kind='alpha',p0=1e-6,alpha=0.)}))
        r = engine.run(d)
        self.assertAlmostEqual(r['power_W'][0], 1e-6, delta=1e-15)
        self.assertAlmostEqual(r['nonlinear_log']['final_powers_W'][0], 1e-6, delta=1e-15)


if __name__ == '__main__':
    unittest.main()
