"""Synthetic impedance regression through the board-free engine entry."""
import os
from pathlib import Path
import tempfile
import unittest

import numpy as np

import engine
from signal_integrity.spice_runtime import run_spice
from signal_integrity.spice import _part


def solve(kind, f, z, unit='Hz', polar=False, **options):
    scale = dict(Hz=1, kHz=1e3, MHz=1e6, GHz=1e9)[unit]
    lines = ['Frequency(' + unit + '),' + ('|Z|(Ω),Phase(°)' if polar else 'R(Ω),X(Ω)')]
    for hz, value in zip(f, z, strict=True):
        a, b = (abs(value), np.angle(value, deg=True)) if polar else (value.real, value.imag)
        lines.append(f'{hz/scale},{a},{b}')
    cfg = dict(action='impedance_fit', kind=kind, dcr_ohm=.05, text='\n'.join(lines))
    cfg.update(options)
    return engine.run(dict(signal_integrity=cfg))['signal_integrity']


class Fit(unittest.TestCase):
    def test_models(self):
        f = np.geomspace(1e4, 3e9, 121)
        x = 2j*np.pi*f*100e-9
        for kind, z, expected, deck in [
            ('L', .05+x, dict(nH=100, dcr_ohm=.05), ['Ra in ra', 'La ra na']),
            ('FB', .05+600*x/(600+x), dict(nH=100, dcr_ohm=.05, ohm=600),
             ['Ra in ra', 'La ra na', 'Rlossa ra na']),
            ('C', .1+x/100+1/(2j*np.pi*f*1e-9), dict(pF=1000, esr_ohm=.1, esl_nH=1),
             ['Ra in ra', 'La ra la', 'Ca la na', 'Rbiasa na 0'])]:
            for unit in ('Hz', 'kHz', 'MHz', 'GHz'):
                result = solve(kind, f, z, unit, unit != 'Hz')
                self.assertTrue(result['applicable'], result['reason'])
                self.assertLess(result['max_pct'], 1e-5)
                params = result['params']
                for key, value in expected.items():
                    self.assertAlmostEqual(params[key]/value, 1)
                lines = []
                _part(lines, 'a', dict(kind=kind, connection='series', **params), 'in')
                self.assertEqual([line.rsplit(' ', 1)[0] for line in lines], deck)
                np.testing.assert_allclose([float(line.split()[-1]) for line in lines],
                    {'L': [.05, 1e-7], 'FB': [.05, 1e-7, 600], 'C': [.1, 1e-9, 1e-9, 1e12]}[kind])
            noisy = solve(kind, f, z*(1+.001*np.random.default_rng(42).normal(size=len(f))))
            self.assertTrue(noisy['applicable'], noisy['reason'])

    @unittest.skipUnless(os.environ.get('PCB_THERMAL_NGSPICE'), 'set PCB_THERMAL_NGSPICE for AC comparison')
    def test_ac(self):
        # One ampere into each grounded branch makes its voltage equal to Z.
        lines = ['SI impedance cross-check']
        for tag, part in [('a', dict(kind='L', nH=100, dcr_ohm=.05)),
                          ('b', dict(kind='FB', nH=100, dcr_ohm=.05, ohm=600)),
                          ('c', dict(kind='C', pF=1000, esr_ohm=.1, esl_nH=1))]:
            lines.append(f'I{tag} 0 {tag} DC 0 AC 1')
            _part(lines, tag, dict(part, connection='shunt'), tag)
        lines.extend(['.save v(a) v(b) v(c)', '.ac dec 20 1e4 1e9', '.end', ''])
        with tempfile.TemporaryDirectory() as directory:
            work = Path(directory)
            (work/'circuit.cir').write_text('\n'.join(lines), encoding='ascii')
            (work/'spinit').write_text('set filetype=binary\n', encoding='ascii')
            self.assertEqual(run_spice(['-n', '-b', '-r', 'trace.raw', 'circuit.cir'], work, 30), 0)
            header, binary = (work/'trace.raw').read_bytes().split(b'Binary:\n', 1)
            data = np.frombuffer(binary, dtype=np.complex128).reshape(-1, 4)
            names = [line.split()[1] for line in header.decode().rsplit('Variables:', 1)[1].splitlines() if line.strip()]
            for kind, name in [('L', 'v(a)'), ('FB', 'v(b)'), ('C', 'v(c)')]:
                result = solve(kind, data[:, 0].real, data[:, names.index(name)])
                self.assertTrue(result['applicable'], result['reason'])
                self.assertLess(result['max_pct'], 1e-4)

    def test_band(self):
        f = np.geomspace(1e3, 1e10, 141)
        x = 2j*np.pi*f*100e-9
        for kind, branch in [('L', x), ('FB', 600*x/(600+x))]:
            z = .05+branch/(1+branch*2j*np.pi*f*1e-12)
            self.assertFalse(solve(kind, f, z)['applicable'])
            self.assertFalse(solve(kind, f, z, stop_Hz=4.9e8)['applicable'])
        band = solve('L', f, .05+x, start_Hz=1e6, stop_Hz=1e7)
        self.assertEqual(len(band['curve']), 21)
        self.assertFalse(solve('FB', f, .05+600*x/(600+x), stop_Hz=1e5)['applicable'])
        self.assertFalse(solve('C', f, .1+x/100+100/x, stop_Hz=1e5)['applicable'])
        self.assertFalse(solve('L', f, .05-x)['applicable'])

    def test_limits(self):
        f = np.geomspace(1e6, 1e9, 80)
        z = .05+2j*np.pi*f*100e-9
        z[-1] *= 1.08
        result = solve('L', f, z)
        self.assertTrue(result['applicable'])
        self.assertFalse(solve('L', f, z, max_pct=6)['applicable'])
        self.assertFalse(solve('L', f, z, rms_pct=.1)['applicable'])
        rows = np.array(result['curve'])
        np.testing.assert_allclose(rows[:, 5], 100*abs(z-(rows[:, 3]+1j*rows[:, 4]))/abs(z))

    def test_invalid(self):
        f = np.arange(1., 10.)
        for options in [dict(start_Hz=0), dict(stop_Hz=4), dict(dcr_ohm=-1),
                        dict(dcr_ohm=None), dict(max_pct=101), dict(rms_pct=float('nan')),
                        dict(text='MHz,|Z|(Ω)\n100,600'), dict(text='Hz,Z(Ω)\n'+'1,2\n'*6)]:
            with self.assertRaises(ValueError):
                solve('L', f, f, **options)
        for header, row in [('Hz,R(Ω),X(Ω)', 'nan,2'), ('Hz,R(Ω),X(Ω)', '-1,1'),
                            ('Hz,|Z|(Ω),Phase(°)', '2,91'), ('Hz,|Z|(Ω),Phase(rad)', '2,1'),
                            ('mHz_bad,R(Ω),X(Ω)', '2,1'), ('Hz,R(mΩ),X(mΩ)', '2,1')]:
            with self.assertRaises(ValueError):
                solve('L', f, f, text=header+'\n'+'\n'.join(f'{i},{row}' for i in f))


if __name__ == '__main__':
    unittest.main()
