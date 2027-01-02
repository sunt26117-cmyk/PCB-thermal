"""Desktop solver dispatch, pinned GroundTruth grids and physical flux checks."""
from copy import deepcopy
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from signal_integrity import peec_convergence as pc, geometry
from verify_si_distributed import board, api, settings


def config():
    return dict(settings(), action='peec_convergence', known_terms_only=True,
                peec=dict(mode='distributed', mesh_mm=.2, confirmed=True, hz=[0, 140e6]),
                convergence=dict(pitches_mm=[.1, .12], sub=5, hz=[0, 140e6]))


class GridSweep(unittest.TestCase):
    def test_api(self):
        d, cfg = board(), config()
        original = deepcopy(cfg)
        with patch.object(pc.model, '_build_once', wraps=pc.model._build_once) as fixed:
            result = api(d, cfg)
            self.assertEqual([call.args[-2:] for call in fixed.call_args_list], [(.12, 5), (.1, 5)])
        self.assertEqual(cfg, original)
        self.assertEqual(result['action'], 'peec_convergence')
        self.assertFalse({'waveform', 'baseline', 'peec'} & set(result))
        self.assertEqual(len(result['comparisons']), 2, result['warnings'])
        locations = set()
        for s in result['samples']:
            self.assertEqual(s['status'], 'ok')
            self.assertEqual(s['requested_mesh_mm'], s['mesh_mm'])
            legacy = dict(settings(), known_terms_only=True, peec=dict(cfg['peec'], mesh_mm=s['mesh_mm']))
            preview = api(d, legacy)['peec']
            self.assertEqual(preview['geometry_subsamples'], 5)
            self.assertEqual(preview['nodes'], s['nodes'])
            self.assertEqual(preview['via_contacts'], s['via_contacts'])
            self.assertEqual(preview['closure_geometry'], s['closure_geometry'])
            self.assertEqual([c['model'] for c in s['closure_geometry']], ['cad_anchor_approx']*2)
            for f, ref in zip(s['frames'], preview['drives'][0]['frequencies'], strict=True):
                z = ref['transfers'][0]
                np.testing.assert_allclose([f['re_mOhm'], f['im_mOhm']],
                                           [z['real_mOhm'], z['imag_mOhm']], rtol=1e-7, atol=1e-9)
                c = f['cut']
                locations.add((c['axis'], c['at_mm'], c['direction']))
                flux = sum(complex(r['cut_real_A'], r['cut_imag_A']) for r in f['layers'])
                flux += complex(c['branch_real_A'], c['branch_imag_A'])
                flux += complex(c['displacement_real_A'], c['displacement_imag_A'])
                self.assertLess(abs(flux - 1), 1.e-4)
        self.assertEqual(len(locations), 1)
        self.assertNotEqual(result['samples'][0]['mesh_id'], result['samples'][1]['mesh_id'])
        cfg.update(peec=dict(mode='preview', mesh_mm=.2))
        cfg['convergence'].update(hz=[0], sub=7)
        plain = api(d, cfg)
        self.assertEqual(len(plain['comparisons']), 1, plain['warnings'])
        for s in plain['samples']:
            self.assertEqual([c['model'] for c in s['closure_geometry']], ['legacy_snapped']*2)
        self.assertEqual(plain['samples'][0]['frames'][0]['cut']['displacement_real_A'], 0.)

    def test_physical_segments_are_not_numerical_branches(self):
        cfg = config()
        cfg['convergence'].update(pitches_mm=[.12,.1,.08],sub=7,hz=[1000])
        report = api(board(bore='0.30000'), cfg)
        self.assertEqual(len(report['comparisons']), 3, report['warnings'])
        samples = report['samples']
        self.assertEqual(len({s['mesh_id'] for s in samples}), 3)
        self.assertEqual(len({s['topology_id'] for s in samples}), 1)
        self.assertEqual({s['via_contacts']['segments'] for s in samples}, {2})
        self.assertGreater(len({s['via_contacts']['branches'] for s in samples}), 1)
        self.assertTrue(all(c['cut_comparable'] for c in report['comparisons']))

    def test_no_retry_or_hidden_failure(self):
        with patch.object(pc.model, '_build_once', side_effect=pc.model._MeshResolutionError('bad port')) as f:
            out = api(board(), config())
        self.assertEqual(f.call_count, 2)
        self.assertEqual(out['status'], 'incomplete')
        self.assertFalse(out['comparisons'])
        for s in out['samples']:
            self.assertEqual(s['reason'], 'bad port')
            self.assertNotIn('nodes', s)
        with patch.object(pc.model, '_build_once', side_effect=InterruptedError()) as f:
            with self.assertRaises(InterruptedError):
                api(board(), config())
            self.assertEqual(f.call_count, 1)

    def test_budget(self):
        d, cfg = board(), config()
        cfg['convergence'].update(pitches_mm=[.38, .37, .36], hz=[0, 1e3, 500e6])
        # Scale only the preallocation envelope. Avoid actually allocating a large board.
        b = dict(geometry.build(d), width_mm=60., height_mm=80., layers=list('abcd'))
        with patch.object(pc.board_transient, '_validate', return_value=pc.board_transient._validate(d, geometry.build(d), cfg)), \
             patch.object(pc, '_sample', side_effect=ValueError('stop')) as compute:
            out = pc.solve(d, b, cfg)
            self.assertEqual(compute.call_count, 2)
            self.assertIn('预算', out['samples'][-1]['reason'])
            cfg['convergence']['pitches_mm'] = [.1, .2]
            out = pc.solve(d, b, cfg)
            self.assertEqual(compute.call_count, 2)
            self.assertTrue(all('预算' in s['reason'] for s in out['samples']))

    def test_refusals(self):
        d = board()
        with patch.object(pc.model, '_build_once') as build:
            for key, bad in [('pitches_mm', [[.3], [.3, .3], [.3, .3000000001], [.04, .2],
                                            [True, .2], [.1, 1.51], [.1, .2, .3, .4]]),
                             ('hz', [[0], [], [999], [1e3, 1e3], [500e6+1], [1e6, 0], [0, 1e6, 2e6, 3e6]]),
                             ('sub', [True, 6, 7.5])]:
                for value in bad:
                    cfg = config()
                    cfg['convergence'][key] = value
                    with self.assertRaises(ValueError, msg=str(value)):
                        api(d, cfg)
            for change in [dict(confirmed=False), dict(peec=dict(mode='pair')),
                           dict(peec=dict(mode='replace')), dict(peec=dict(mode='preview', branches=[{}]))]:
                with self.assertRaises(ValueError):
                    api(d, dict(config(), **change))
            build.assert_not_called()

    def test_signed_half_space(self):
        # Two reference sheets, one signal sheet. An oppositely oriented
        # strip, a same-coordinate capacitor, a diagonal via and a signal
        # strip carrying arbitrary current. Node positions include an offset.
        nid = np.arange(6).reshape(3, 2, 1)
        masks = np.ones_like(nid, dtype=bool)
        masks[2] = False
        grid = SimpleNamespace(x0=.9, y0=.25, d=.4)
        st = SimpleNamespace(layers=[SimpleNamespace(name=str(k), grid=grid) for k in range(3)],
                             N=3, nx=2, ny=1, n_nodes=6, nid=nid, node=nid>=0,
                             a_nodes=np.array([0, 3, 4, 0, 0]), b_nodes=np.array([1, 2, 5, 4, 3]),
                             ns=3, ncap=1)
        drive = SimpleNamespace(stack=st, injections=[(0, 1), (1, -1), (4, 1), (5, -1)])
        currents = np.array([.8+.03j, -.1+.08j, 5., .05j, .1])
        for pitch in (.4, .25):
            grid.d = pitch
            cut, rows, error = pc._flux(drive, currents, ('x', 1.1, 1), masks)
            self.assertFalse(error)
            np.testing.assert_allclose([pc._current(r) for r in rows], [.8+.03j, .1-.08j, 0.])
            self.assertEqual(cut['displacement_imag_A'], .05)
            self.assertEqual(cut['branch_real_A'], .1)
            self.assertLess(cut['error_A'], 1.e-12)
        for plane in [('x', .9, 1), ('x', 1.1, -1), ('y', .3, 1)]:
            self.assertIsNone(pc._flux(drive, currents, plane, masks)[0])
        with self.assertRaises(ValueError):
            pc._flux(drive, currents*1.1, ('x', 1.1, 1), masks)


if __name__ == '__main__':
    unittest.main(verbosity=2)
