"""Two independent rails, two two-stage Cauer devices, CPU versus opt-in CPU.
Default is a small public API regression. For Windows benchmark runs use
--large --dll <trusted amg_cpu.dll> --output <result directory>.
Only native library discovery is replaced. All solver guards remain active.
"""
import argparse
from contextlib import nullcontext
import ctypes
import hashlib
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np

import engine
from adaptive import native_amg
from pcbthermal import memory
from verify_via_history import fixture


def payload(large):
    d = fixture(mesh='smart')
    e = d['electrical']
    if large:
        d.update(width=160., height=120., cell=1.6)
        e.update(pixel_mm=.2, cell_mm=1.6)
        for y, net, via in zip((64., 56.), (e, e['additional_networks'][0]), e['via_arrays']):
            via.update(x_mm=80., y_mm=y, diameter_mm=.8)
            for p in net['ports']:
                p.update(x_mm=32. if p['x_mm'] < 10 else 128., y_mm=y, w_mm=1.6, h_mm=3.2)
        e['rects'] = [dict(layer=k, x_mm=80., y_mm=y, w_mm=100., h_mm=3.2)
                      for k in (1, 3) for y in (64., 56.)]
    devices = [(1, 48., 64.), (3, 112., 56.)] if large else [(1, 6., 7.), (3, 14., 3.)]
    probes = [[f'P{i}', k, x, y, 1.2, 1.2] for i, (k, x, y) in enumerate(devices, 1)]
    d.update(nonlinear=dict(enabled=True, relax=1.), fields=False, heat=.008, cool=0., steps=4, probes=probes,
             sources=[[f'Q{i}', *p[1:], watts] for i, (p, watts) in
                      enumerate(zip(probes, (.04, .07)), 1)],
             packages={'Q1': [[.7, .005], [1.8, .01]], 'Q2': [[1.2, .006], [1., .015]]})
    e.update(adaptive_mesh=dict(solver='cg'), transient_backend='cpu', current_A=2.)
    e['additional_networks'][0]['current_A'] = 3.
    return d


def run(large, mode, output):
    d = payload(large)
    e = d['electrical']
    e.update(fast_pulse_cpu=mode != 'base', fast_pulse_reference=mode != 'base',
             cpu_chebyshev=mode == 'chebyshev')
    r = engine.run(d)
    e = r['electrical']
    perf = e['performance']
    trial, = perf['trials']
    native = trial.get('native_amg', {})
    rss = memory.peak_rss_bytes()
    if output:
        output.mkdir(exist_ok=True, parents=True)
        (output / f'{mode}.json').write_text(json.dumps(r, allow_nan=False, ensure_ascii=False), encoding='utf8')
    print(json.dumps(dict(mode=mode, rss_bytes=rss, thermal_nodes=perf['thermal_nodes'],
                          total_s=perf['total_s'], trial=trial, peak_C=e['peak_C'],
                          transient_balance_W=r['transient_balance_W'], residual_W=r['residual_W'],
                          power_error_W=e['power_error_W'], kcl_A=e['kcl_error_A'],
                          projected_W=e['projected_W'], copper_W=e['copper_W'],
                          tj_minus_pad_K=(np.subtract(r['aux_steady'], r['steady'])).tolist()),
                     allow_nan=False), flush=True)
    assert e['resolved'] and e['thermal_mesh'] == 'quadtree'
    assert r['aux_names'] == ['Tj_Q1', 'Tj_Q2']
    np.testing.assert_allclose(np.subtract(r['aux_steady'], r['steady']), [[.1, .154]], atol=2e-6, rtol=0.)
    assert abs(r['transient_balance_W']) < 1e-8
    assert abs(e['kcl_error_A']) < 1e-7 and abs(e['power_error_W']) < 1e-8
    np.testing.assert_allclose(sum(n['copper_W'] for n in e['networks']), e['projected_W'], atol=1e-10, rtol=0.)
    assert [n['current_A'] for n in e['networks']] == [2., 3.]
    history = e['via_history']
    assert history['via_indices'] == [1, 0]
    for sample in history['samples']:
        assert [v['via_index'] for v in sample['vias']] == [1, 0]
        for v, current in zip(sample['vias'], (3., 2.)):
            np.testing.assert_allclose(v['segments_A'], [current, current, 0.], atol=1e-7, rtol=0.)
            np.testing.assert_allclose(v['copper_W'], sum(v['segment_W']), atol=1e-12)
    assert 'reference' not in native
    if mode == 'base':
        assert not native
    elif large:
        assert 100000 <= perf['thermal_nodes'] <= 150000
        assert native['calls'] > native['steady_calls'] > 0 and 'fallback' not in native
    else:
        assert native['calls'] == native['setups'] == 0
    return dict(board_peak_C=e['board_peak_C'], peak_C=e['peak_C'], copper_W=e['copper_W'],
                max_drop_mV=e['max_drop_mV'], steady=r['steady'], junction_steady=r['aux_steady'],
                junction=r['aux'], probes=r['z'], time=r['t'],
                wall_C=[[v['barrel_layer_C'] for v in s['vias']] for s in history['samples']],
                segments_A=[[v['segments_A'] for v in s['vias']] for s in history['samples']])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--large', action='store_true')
    parser.add_argument('--dll', type=Path)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    scope = nullcontext()
    if args.large:
        if not args.dll:
            parser.error('--large requires a trusted Windows --dll')
        dll = args.dll.resolve(strict=True)
        print('DLL', dll, hashlib.sha256(dll.read_bytes()).hexdigest(), flush=True)
        lib = native_amg._bind(ctypes.CDLL(str(dll), winmode=0x1100))
        scope = patch.object(native_amg, '_load_library', return_value=lib)
    with scope:
        ref = run(args.large, 'base', args.output)
        for mode in ('fast', 'chebyshev'):
            test = run(args.large, mode, args.output)
            errors = {k: float(np.max(np.abs(np.subtract(test[k], v)))) for k, v in ref.items()}
            print('max absolute differences', mode, json.dumps(errors), flush=True)
            for k, err in errors.items():
                assert err < (1e-9 if k in ('time', 'copper_W') else 1e-6), (k, err)


if __name__ == '__main__':
    main()
