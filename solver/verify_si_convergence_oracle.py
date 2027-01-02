"""Independent analytic and adversarial inputs for the PEEC grid comparison.

No board files, GroundTruth installation or previous PEEC answers required.
"""
import cmath
import json
import math
import unittest

from signal_integrity.peec_convergence import compare


F = 140e6


def frame(z, first=.6, displacement=0j, hz=F):
    """Signed 1 A return through two layers and an optional capacitive path."""
    layers = [dict(index=k, name=f'L{k+1}', cut_real_A=i.real, cut_imag_A=i.imag)
              for k, i in enumerate((first, 1-first-displacement))]
    cut = dict(axis='x', at_mm=2.37, direction=1, error_A=0.,
               displacement_real_A=displacement.real, displacement_imag_A=displacement.imag)
    return dict(frequency_Hz=hz, re_mOhm=z.real, im_mOhm=z.imag, kcl_error_A=0.,
                cut=cut, layers=layers)


def sample(pitch, *frames, **changes):
    n = math.ceil(6/pitch)+1
    row = dict(requested_mesh_mm=pitch, mesh_mm=pitch, geometry_subsamples=7,
               origin_mm=[0., 0.], nodes=2*n*n, nx=n, ny=n, status='ok', reason='',
               mesh_id=f'grid-{pitch}', physics_id='A->B/ref', topology_id='ABC',
               fragments=0, frames=list(frames))
    row.update(changes)
    return row


def pair(a, b):
    result = compare([sample(.5, a), sample(.25, b)], [F])
    json.dumps(result, allow_nan=False)
    row, = result['comparisons']
    return result['status'], row


class GridComparison(unittest.TestCase):
    def test_parallel_paths(self):
        # Unit excitation into two equal parallel RL paths bypassed by C.
        # Scaling R,L by s and C by 1/s scales the voltage but leaves every
        # branch phasor unchanged, even when conductor current differs from 1 A.
        def circuit(f, scale):
            jw = 2j*math.pi*f
            z = scale*(.06+jw*1e-9)
            y = jw*300e-12/scale
            v = z/(2+z*y)
            return frame(-1000*v, v/z, v*y, f)

        hz = [0., 115e6, 175e6]
        rows = [sample(pitch, *(circuit(f, s) for f in hz)) for pitch, s in ((.5, .98), (.25, 1.))]
        out = compare(rows, hz)
        self.assertEqual(out['status'], 'agreement')
        self.assertEqual(len(out['comparisons']), len(hz))
        for row, f in zip(out['comparisons'], hz, strict=True):
            self.assertEqual((row['a'], row['b'], row['frequency_Hz']), (0, 1, f))
            self.assertAlmostEqual(row['z_relative_pct'], 2.)
            self.assertAlmostEqual(row['max_cut_pp'], 0.)
            self.assertAlmostEqual(row['phase_delta_deg'], 0.)
        self.assertAlmostEqual(out['comparisons'][0]['z_abs_mOhm'], .6)

    def test_complex_difference_and_wrap(self):
        for sign in (-1, 1):
            z = cmath.rect(100, math.radians(sign*179))
            status, row = pair(frame(z), frame(z.conjugate()))
            self.assertAlmostEqual(row['phase_delta_deg'], 2*sign)
            self.assertAlmostEqual(row['z_abs_mOhm'], 200*math.sin(math.radians(1)))
            self.assertFalse(row['z_ok'])  # Identical magnitudes hide a >3% complex change.
            self.assertEqual(status, 'disagreement')
        for a, ok in ((97., True), (96.99999, False)):
            _, row = pair(frame(a), frame(100.))
            self.assertEqual(row['z_ok'], ok)

    def test_null_and_near_null(self):
        for a, b, ok in ((0., 0., True), (0., .001j, True), (0., .001001j, False),
                         (-.0008, .0008, False), (1e-12, -.00099, True)):
            status, row = pair(frame(a), frame(b))
            self.assertEqual(row['z_ok'], ok)
            self.assertEqual(status, 'agreement' if ok else 'disagreement')
            self.assertIsNone(row['z_relative_pct'])
            self.assertIsNone(row['phase_delta_deg'])
        _, row = pair(frame(.01), frame(.0109))
        self.assertTrue(row['z_ok'])
        self.assertIsNone(row['z_relative_pct'])

    def test_signed_cut(self):
        # Equal layer-current magnitudes and equal shares conceal reversed flux.
        # A 4+4j mA change also exceeds the limit despite each component passing.
        for a, b, pp, ok in ((.6+.003j, .6-.003j, .6, False),
                             (.6, .604+.004j, math.sqrt(.32), False),
                             (.6, .6+.005j, .5, True), (.6,.605,.5,True)):
            status, row = pair(frame(10., a), frame(10., b))
            self.assertAlmostEqual(row['max_cut_pp'], pp)
            self.assertEqual(row['cut_ok'], ok)
            self.assertEqual(status, 'agreement' if ok else 'disagreement')

    def test_section_identity(self):
        for change in (dict(direction=-1), dict(axis='y'), dict(at_mm=2.371)):
            b = frame(10.)
            b['cut'].update(change)
            status, row = pair(frame(10.), b)
            self.assertNotEqual(status, 'agreement')
            self.assertFalse(row['cut_comparable'])
            self.assertIsNone(row['max_cut_pp'])
            self.assertIsNone(row['cut_ok'])
            self.assertTrue(row['reason'])

            self.assertIsNone(row['observed_cut_pp'])
            self.assertFalse(row['layer_deltas'])

    def test_unmatched_topology(self):
        a, b = sample(.5,frame(10.)),sample(.25,frame(10.,.596+.003j),topology_id='other')
        report = compare([a,b],[F])
        self.assertEqual(report['status'],'incomplete')
        row, = report['comparisons']
        self.assertAlmostEqual(row['observed_cut_pp'],.5)
        self.assertIsNone(row['max_cut_pp'])
        self.assertIsNone(row['cut_ok'])
        self.assertAlmostEqual(row['layer_deltas'][0]['re_pp'],-.4)
        self.assertAlmostEqual(row['layer_deltas'][0]['im_pp'],.3)
        self.assertAlmostEqual(row['layer_deltas'][1]['im_pp'],-.3)

    def test_sample_identity(self):
        a = sample(.5, frame(10.))
        # A request for 2/3 mm falling back to .5 mm is the same sample.
        fallback = sample(.5, frame(10.), requested_mesh_mm=2/3)
        for rows in ([fallback, a], [a, sample(.25, frame(10., hz=F+1))],
                     [a, sample(.25, frame(10.), origin_mm=[.01, 0.])],
                     [a, sample(.25, frame(10.), geometry_subsamples=5)],
                     [a, sample(.25, frame(10.), fragments=1)],
                     [a, sample(.25, frame(10.), physics_id='B->A/ref')],
                     [a, sample(.25, frame(10.), topology_id='A+BC')]):
            with self.subTest(rows=rows):
                out = compare(rows, [F])
                self.assertNotEqual(out['status'], 'agreement')
                self.assertGreater(len(out['warnings']), 1)  # Plus the general sampling disclaimer.
        for key, value in (('name', 'other'), ('index', 3)):
            b = frame(10.)
            b['layers'][0][key] = value
            status, row = pair(frame(10.), b)
            self.assertNotEqual(status, 'agreement')
            self.assertFalse(row['cut_comparable'])

    def test_duplicate_actual_grids(self):
        a = sample(.5, frame(10.))
        for b in (sample(.25, frame(10.), mesh_id=a['mesh_id']),
                  sample(.5, frame(10.), mesh_id='different-id')):
            out = compare([a, b], [F])
            self.assertEqual(out['status'], 'incomplete')
            self.assertEqual(out['samples'][1]['status'], 'duplicate')
            self.assertFalse(out['comparisons'])

    def test_invalid_frame(self):
        # A run is not a valid sample if even one frequency fails its checks.
        for key in ('cut', 'kcl_error_A', 're_mOhm', 'layer'):
            b = frame(10.)
            if key == 'cut':
                b['cut']['error_A'] = 1e-4
            elif key == 'layer':
                b['layers'][1]['cut_real_A'] = math.nan
            else:
                b[key] = 1e-4 if key == 'kcl_error_A' else math.inf
            out = compare([sample(.5, frame(1., hz=0.), frame(10.)),
                           sample(.25, frame(1., hz=0.), b)], [0., F])
            self.assertEqual(out['status'], 'incomplete')
            self.assertEqual(out['samples'][1]['status'], 'failed')
            json.dumps(out,allow_nan=False)
            self.assertFalse(out['comparisons'])

    def test_empty_frequencies(self):
        with self.assertRaises(ValueError):
            compare([sample(.5),sample(.25)],[])

    def test_incomplete_sweep(self):
        for status in ('failed', 'duplicate'):
            rows = [sample(.5, frame(10.)), sample(.375, status=status, reason='skipped'),
                    sample(.25, frame(10.))]
            out = compare(rows, [F])
            self.assertEqual(out['status'], 'incomplete')
            self.assertTrue(out['warnings'])

    def test_three_samples(self):
        # Adjacent pairs can pass 3% while the sampled range exceeds 3%.
        out = compare([sample(.5, frame(100)), sample(.375, frame(102)),
                       sample(.25, frame(104))], [F])
        self.assertEqual(out['status'], 'disagreement')
        self.assertEqual({(r['a'], r['b']) for r in out['comparisons']}, {(0, 1), (1, 2), (0, 2)})
        out = compare([sample(.5, frame(100)), sample(.375, frame(108)),
                       sample(.25, frame(101))], [F])
        self.assertTrue(any('非单调' in w for w in out['warnings']))
        # Nonmonotone cut alone, despite constant transfer and sub-threshold changes.
        out = compare([sample(.5, frame(100)), sample(.375, frame(100, .6+.003j)),
                       sample(.25, frame(100, .6+.001j))], [F])
        self.assertTrue(any('非单调' in w for w in out['warnings']))


if __name__ == '__main__':
    unittest.main(verbosity=2)
