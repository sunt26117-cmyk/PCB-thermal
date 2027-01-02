"""Run with --required for the pinned optional solver, --bldc for the real fixture."""
import argparse
from unittest.mock import patch

from verify_si_board_transient import api, artwork, settings, series_cfg
from verify_si_board_routes import linked
from signal_integrity import peec, peec_model, waveform
import numpy as np


def coupon():
    data = artwork()
    data['files'].append(dict(name='bottom.GBL',
        text='%FSLAX24Y24*%%MOMM*%%ADD10R,8.4X0.9*%D10*X150000Y288000D03*M02*'))
    data.update(cu=[35,35], gaps=[1.53], drill=dict(name='holes.drl', plated=True, text=(
        'M48\nMETRIC,LZ,0000.00000\nT01C0.30000\n%\nG05\nG90\nT01\n'
        'X12.00000Y28.80000\nX18.00000Y28.80000\nM30\n')))
    return data


def optional():
    data, cfg = coupon(), settings()
    pins = api(data, dict(action='inspect'))['nets']
    assert next(n for n in pins if n['name']=='R')['vias'][0] == dict(x=2.,y=8.8,diameter=.3,layers=[0,1])
    with patch.object(peec_model, 'backend', side_effect=ImportError('missing')) as unavailable:
        old = api(data, cfg)
        assert 'peec' not in old and not unavailable.called
        cfg['peec'] = dict(mode='replace', mesh_mm=.2)
        fallback = api(data, cfg)
        assert unavailable.call_count == 1 and fallback['waveform'] == old['waveform']
        assert fallback['peec']['status']=='fallback' and 'missing' in fallback['warnings'][0]
    with patch.object(peec_model, '_DIGEST', 'wrong'):
        assert api(data, cfg)['peec']['status']=='fallback'
    print('PASS legacy default and missing or incompatible optional solver')


def topology_retry():
    calls = []
    def attempt(p, d, board, settings, opts, count, pitch, sub):
        calls.append((pitch, sub))
        if len(calls) < 4:
            raise peec_model._MeshResolutionError('unresolved physical contact')
        return (None, None, None, None, None, {'mesh_mm': pitch, 'geometry_subsamples': sub})
    with patch.object(peec_model, '_build_once', side_effect=attempt):
        result = peec_model.build(None, None, None, None, {'mesh_mm': .6}, 7)[-1]
    assert calls == [(.6, 5), (.6, 7), (.45, 5), (.45, 7)], calls
    assert result['requested_mesh_mm'] == .6 and result['mesh_mm'] == .45
    assert result['geometry_subsamples'] == 7 and len(result['mesh_retries']) == 3
    for message in ('memory limit', 'unsupported via geometry'):
        with patch.object(peec_model, '_build_once', side_effect=ValueError(message)) as trial:
            try:
                peec_model.build(None, None, None, None, {'mesh_mm': .6}, 7)
            except ValueError as exc:
                assert str(exc) == message
            else:
                raise AssertionError('Non-topology rejection was overridden')
            assert trial.call_count == 1
    with patch.object(peec_model, '_build_once', side_effect=[peec_model._MeshResolutionError('contact'), ValueError('memory limit')]) as trial:
        try:
            peec_model.build(None, None, None, None, {'mesh_mm': .6}, 7)
        except ValueError as exc:
            assert 'contact' in str(exc) and 'memory limit' in str(exc)
        else:
            raise AssertionError('Safety budget was overridden')
        assert trial.call_count == 2
    with patch.object(peec_model, '_build_once', side_effect=peec_model._MeshResolutionError('contact')) as trial:
        try:
            peec_model.build(None, None, None, None, {'mesh_mm': .6, 'mode': 'pair'}, 7)
        except peec_model._MeshResolutionError:
            pass
        else:
            raise AssertionError('Fixed-grid mixed-mode rejection was overridden')
        assert trial.call_count == 1
    print('PASS bounded topology retry, diagnostic, and budget/unsupported refusal')


def spectral():
    # Compare edge integration with a uniform quadrature including wrapped delay.
    pulse = waveform._Pulse(-.08, 19., 27., 9996., 4000., 10000.)
    samples = 100000
    y = np.array([pulse.at(pulse.period*j/samples)[0] for j in range(samples)])
    np.testing.assert_allclose(peec.coefficients(pulse, np.arange(128)),
                               np.fft.rfft(y)[:128]/samples, atol=1e-9)
    spec = peec._spectrum(pulse)
    assert spec[0]['harmonic']==0 and spec[1]['harmonic']==1
    assert spec[-1]['frequency_Hz'] >= 1.5e9/pulse.rise
    for f in spec:
        h = f['harmonic']
        f['transfers'] = [dict(real_mOhm=3.,imag_mOhm=-2.*h)]
    # Log interpolation reconstructs constant R plus jωL, independently
    # filtered by the same RC denominator as the lumped transient model.
    observed = peec._transfer(dict(frequencies=spec), 0, pulse, [(35.,0.,1.)])
    n = np.arange(len(observed))
    expected = peec.coefficients(pulse, n)*(3.-2j*n)/(1+2j*np.pi*n*35./pulse.period)
    np.testing.assert_allclose(observed,expected,atol=1e-14)
    print('PASS signed trapezoid spectrum, harmonic selection, RC transfer')


def verified(out, applied=True):
    result = out['peec']
    assert result['status']=='estimated' and result['applied']==applied, result['warnings']
    for drive in result['drives']:
        for fr in drive['frequencies']:
            assert fr['kcl_error_A'] < 1e-4 and fr['cut']['error_A'] < 1e-4
            np.testing.assert_allclose(sum(l['share_pct'] for l in fr['layers']),100.)
            for layer in fr['layers']:
                assert len(layer['sheet_A_m']) == result['nx']*result['ny']
    if applied:
        for group in (out['waveform'],out['baseline']):
            if not group:
                continue
            for r in group['receivers']:
                assert not any(r['inductive_mV']) and not any(r['common_mV'])
                np.testing.assert_allclose(r['total_mV'], np.add(r['peec_mV'],r['capacitive_mV']), atol=1e-12)
                np.testing.assert_allclose(r['total_mV'], np.sum([v['signal_mV'] for v in r['contributions']],
                                                                 axis=0), atol=1e-12)
                assert np.max(np.abs(r['total_mV'])) == r['peak_abs_mV']
                assert r['sample_mV'] == r['total_mV'][r['time_ns'].index(r['sample_ns'])]
                assert 0 <= r['over_limit_ns'] <= r['period_ns']
    return result['drives'][0]['frequencies']


def multilayer():
    data, cfg = coupon(), settings()
    old = api(data,cfg)
    cfg['peec'] = dict(mode='preview', mesh_mm=.2)
    preview = api(data,cfg)
    frames = verified(preview, False)
    assert old['waveform']==preview['waveform'] and preview['extraction_reused']
    assert len(frames[0]['branches'])==2
    assert frames[0]['transfers'][0]['real_mOhm'] < 0
    for fr in frames:
        lower = fr['layers'][1]['cut_real_A']
        assert 0 < lower < 1 and max(fr['layers'][1]['sheet_A_m']) > 0
        assert abs(lower-fr['branches'][1]['real_A']) < 1e-4
    cfg['peec']['mode']='replace'
    result = api(data,cfg)
    assert verified(result)==frames and result['waveform']!=old['waveform']
    assert result['matrix']==old['matrix']
    # No partial swap on a downstream failure, including a failed baseline.
    with patch.object(peec,'_replace',side_effect=ValueError('synthesis')):
        rejected = api(data,cfg)
        assert rejected['waveform']==old['waveform'] and not rejected['peec']['applied']
    cfg['sources'][0]['port'].update(start='JA_2', end='JA_1', ref_start='JR_2', ref_end='JR_1')
    rev = verified(api(data,cfg))
    for f,b in zip(frames, rev):
        for key in ('real_mOhm','imag_mOhm'):
            np.testing.assert_allclose(f['transfers'][0][key],-b['transfers'][0][key],rtol=1e-5,atol=1e-6)
    print('PASS two-layer X2, via currents, signed cuts, preview, replacement and reversal')


def branches():
    cfg = linked()
    branch = dict(net='R',pad='JR_2',other_net='E',other_pad='JE_2',
                  resistance_mOhm=15.,inductance_nH=1.,capacitance_nF=1000.)
    cfg['peec'] = dict(mode='replace', mesh_mm=.25, branches=[branch])
    frames = verified(api(artwork(),cfg))
    assert [b['kind'] for b in frames[0]['branches']] == ['resistor']
    assert abs(frames[0]['branches'][0]['real_A']+1.) < 1e-6
    parts = frames[-1]['branches']
    assert len(parts)==2 and parts[1]['kind']=='capacitor' and abs(parts[1]['real_A'])>.01
    assert abs(sum(complex(b['real_A'],b['imag_A']) for b in parts)+1.) < 1e-4
    for bad in ([branch,branch], [dict(branch, pad='JA_1')], [dict(branch,other_net='B')],
                [dict(branch, capacitance_nF=0., resistance_mOhm=0.)]):
        cfg['peec']['branches'] = bad
        result = api(artwork(),cfg)
        assert result['peec']['status']=='fallback' and not result['peec']['applied']
    for trial in (series_cfg(),settings(True)):
        if len(trial['sources'])>1:
            trial['sources'][1]['frequency_kHz']=200.
        trial['peec'] = dict(mode='replace',mesh_mm=.25)
        verified(api(artwork(with_series=True),trial))
    print('PASS star jumper, AC capacitor, invalid parts, two-pole receiver, mixed PWM')


def long_harness():
    from types import SimpleNamespace
    # Equal length parallel segments have a closed-form double integral.
    length, gap = .2, .00025
    line = SimpleNamespace(a=np.array([0.,0.,0.]), b=np.array([length,0.,0.]))
    other = SimpleNamespace(a=np.array([0.,gap,0.]), b=np.array([length,gap,0.]))
    reference = 2.e-7*(length*np.arcsinh(length/gap)-np.hypot(length,gap)+gap)
    value = peec_model._segment_pair(line, other)
    np.testing.assert_allclose(value, reference, rtol=1.e-10, atol=1.e-18)
    assert value == peec_model._segment_pair(other, line)
    np.testing.assert_allclose(peec_model._segment_pair(line, SimpleNamespace(a=other.b,b=other.a)),
                               -value, rtol=1.e-10, atol=1.e-18)
    data, cfg = artwork(), settings()
    cfg['known_terms_only'] = True
    cfg['peec'] = dict(mode='replace', mesh_mm=.25)
    a, b = cfg['sources'][0], cfg['receivers'][0]
    b['harness'] = dict(start=[[1.75, -95.], [1.75, 105.]])
    first = verified(api(data, cfg))
    a['harness'] = b.pop('harness')
    for k in ('name', 'port'):
        a[k], b[k] = b[k], a[k]
    second = verified(api(data, cfg))
    for f, r in zip(first, second, strict=True):
        assert f['frequency_Hz'] == r['frequency_Hz']
        def impedance(frame):
            z = frame['transfers'][0]
            return complex(z['real_mOhm'], z['imag_mOhm'])
        # Compare the full complex transfer, including the iterative PEEC
        # solves. A small resistive part can cross zero at high frequency.
        np.testing.assert_allclose(impedance(f), impedance(r), rtol=1.e-4, atol=1.e-7)
    print('PASS long harness transfer reciprocity', first[1]['transfers'][0])


def bldc():
    from verify_si_board_caps import bldc_input
    data = bldc_input()
    cfg = dict(settings(), frequency_kHz=20., reference='GND', pitch_mm=.16, mesh_mm=1., contact_mm=.35)
    cfg['sources'][0].update(name='W',port=dict(start='P7_1', end='Q6_4', ref_start='P4_2', ref_end='R2_1'))
    cfg['receivers'][0].update(name='H_A',port=dict(start='P1_1', end='R3_1', ref_start='C11_1', ref_end='C6_1'))
    cfg['peec'] = dict(mode='replace', mesh_mm=.6)
    result = api(data,cfg)
    frames = verified(result)
    assert len(frames[0]['layers'])==4 and len(frames[0]['branches'])==279
    print('PASS BLDC W -> H_A',result['peec']['nodes'],'nodes')
    for fr in frames:
        print(fr['frequency_Hz'],fr['kcl_error_A'],fr['cut']['error_A'],fr['transfers'][0],
              [round(l['cut_real_A'],6) for l in fr['layers']])
    cfg['peec']['mesh_mm'] = .25
    fail = api(data,cfg)
    assert fail['peec']['status']=='fallback' and '预算' in fail['warnings'][0]
    del cfg['peec']
    assert fail['waveform']==api(data,cfg)['waveform']


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bldc',action='store_true')
    parser.add_argument('--required',action='store_true')
    args = parser.parse_args()
    optional()
    topology_retry()
    spectral()
    try:
        peec_model.backend()
    except (ValueError,ImportError) as exc:
        if args.required or args.bldc:
            raise
        print('SKIP optional numerical cases',exc)
    else:
        multilayer()
        branches()
        long_harness()
        if args.bldc:
            bldc()
