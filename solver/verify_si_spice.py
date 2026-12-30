"""ngspice integration checks. Set PCB_THERMAL_NGSPICE to an absolute executable path."""
import argparse
import json
import math
from pathlib import Path
import tempfile
from unittest.mock import patch

from verify_si_board_transient import api, artwork, series_cfg, settings
from signal_integrity import spice, spice_runtime
from signal_integrity.spice_result import read_raw, summarize
import numpy as np


def finite(cfg, duration=10000., step=1.):
    return dict(cfg, engine='ngspice', periodic=False, duration_ns=duration, step_ns=step)


def compare(board, cfg, step=1.):
    expected = api(board, cfg)
    run = api(board, finite(cfg, 1e6/cfg['frequency_kHz'], step))
    assert run['extraction_reused'] and run['matrix'] == expected['matrix']
    for key in ('waveform', 'baseline'):
        observed = run[key]
        assert observed['engine'] == 'ngspice' and not observed['periodic']
        for row, ref in zip(observed['receivers'], expected[key]['receivers'], strict=True):
            assert row['time_ns'][0] == 0. and row['time_ns'][-1] == row['period_ns']
            assert row['sample_ns'] in row['time_ns'] and not row['contributions']
            assert max(map(abs, row['total_mV'])) == row['peak_abs_mV']
            for field in ('peak_abs_mV', 'sample_mV', 'over_limit_ns'):
                np.testing.assert_allclose(row[field], ref[field], rtol=.008, atol=.00001,
                                           err_msg=f'{key} {field}')
    return run


def board_channels():
    cfg = settings(True)
    cfg['sources'][0]['phase_deg'] = 10.
    for row in cfg['receivers']:
        row['sample_ns'] = 289.
    cfg['receivers'][0]['component'] = dict(kind='C', ref='C7', pad='C7_1', ground_pad='C7_2',
                                            value_pF=330., side='source')
    run = compare(artwork(), cfg)
    assert run['waveform']['receivers'][1]['time_ns'] == run['baseline']['receivers'][1]['time_ns']
    assert run['waveform']['raw_points'] > len(run['waveform']['receivers'][0]['time_ns'])
    mixed = finite(cfg)
    mixed['sources'][1] = dict(name='D', port=cfg['sources'][1]['port'], stimulus=dict(
        voltage=dict(kind='sine', frequency_kHz=500., offset=1., amplitude=2., phase_deg=22.),
        current=dict(kind='noise', amplitude=.1, offset=0., interval_ns=100., seed=17)))
    mixed['receivers'][0]['ladder'] = [dict(kind='R', connection='series', ohm=20.)]
    data = api(artwork(), mixed)
    assert data['extraction_reused'] and data['waveform']['deck'] != run['waveform']['deck']
    assert 'Cboard0 a0 0' in data['waveform']['deck'] and 'Cin0 nx0_0 0' in data['waveform']['deck']
    print('PASS 2x2 Gerber PWM and mixed excitation, same extraction, common baseline and retained peaks')


def board_series():
    cfg = series_cfg()
    cfg['sources'][0]['phase_deg'] = 10.
    cfg['receivers'][0]['sample_ns'] = 289.
    for ref, side in [('C7', 'source'), ('C8', 'input')]:
        cfg['receivers'][0]['component'] = dict(kind='C', ref=ref, pad=ref+'_1', ground_pad=ref+'_2',
                                                value_pF=330., side=side)
        run = compare(artwork(with_series=True), cfg)
        assert 'Cb0_0 v0 b0' in run['waveform']['deck']
    narrow = artwork(21.95, with_series=True)
    refuse(lambda: api(narrow, finite(cfg)))
    partial = api(narrow, finite(dict(cfg, known_terms_only=True)))
    assert partial['known_terms_only'] and partial['omitted'] and 'deck' not in partial['waveform']
    assert partial['matrix'][0][0]['cm_input_pF'] > 0
    print('PASS physical R7, both capacitor placements, split Cm, analytic peak/sample/threshold comparison')


def bldc():
    from verify_si_board_caps import bldc_input
    cfg = dict(settings(), frequency_kHz=20., reference='GND', pitch_mm=.16, mesh_mm=1., contact_mm=.35)
    cfg['sources'][0].update(name='W', port=dict(start='P7_1', end='Q6_4', ref_start='P4_2', ref_end='R2_1'))
    cfg['receivers'][0].update(
        name='H_A', port=dict(start='P1_1', end='P5_1', ref_start='C11_1', ref_end='C6_1'),
        component=dict(kind='C', ref='C6', pad='C6_2', ground_pad='C6_1', value_pF=1000., side='source'),
        series=dict(kind='R', ref='R3', pad='R3_1', other_pad='R3_2', other_net='$1N3189', value_ohm=100.))
    run = compare(bldc_input(), cfg, .75)
    print('PASS four-layer BLDC W to H_A through R3 with C6, peak mV:',
          run['waveform']['receivers'][0]['peak_abs_mV'], run['baseline']['receivers'][0]['peak_abs_mV'])


def dc(value):
    return dict(kind='dc', value=value)


def network(current, parts, *, voltage=None, cm=0., mutual=0., transfer=1000., duration=2000., step=.5):
    # This low-level test supplies synthetic extracted values directly. The
    # board API separately rejects all manually supplied coupling matrices.
    source = dict(name='A\n.control\nshell bad\n.endc', stimulus=dict(voltage=voltage or dc(0), current=current))
    row = dict(name='B\n.include bad', sample_ns=duration*.75, receiver_ohm=200., input_pF=10.,
               limit_mV=20., ladder=parts)
    settings = finite(dict(sources=[source], receivers=[row]), duration, step)
    pair = dict(cm_pF=cm, mutual_nH=mutual, transfer_mOhm=transfer)
    rows = [dict(row, couplings=[pair])]
    result, baseline = spice.solve(settings, rows, rows)
    json.dumps([result, baseline], allow_nan=False)
    deck = result['deck']
    assert 'bad' not in deck and '.control' not in deck and '.include' not in deck
    assert deck.endswith('.end\n')
    return result['receivers'][0], baseline and baseline['receivers'][0]


def circuit():
    parts = [dict(kind='R', connection='series', ohm=50.),
             dict(kind='L', connection='series', nH=1200., dcr_ohm=3.),
             dict(kind='FB', connection='series', nH=1500., dcr_ohm=2., ohm=100.),
             dict(kind='C', connection='shunt', pF=500., esr_ohm=.5, esl_nH=15.),
             dict(kind='R', connection='shunt', ohm=500.)]
    response, base = network(dc(1.), parts)
    np.testing.assert_allclose(response['sample_mV'], 1000*500/(500+200+50+3+2), rtol=1e-6)
    np.testing.assert_allclose(base['sample_mV'], 1000., rtol=1e-6)
    # Independent AC divider at 10 MHz. Check both magnitude and polarity
    # using the last five periods after the startup transient has decayed.
    sine = dict(kind='sine', amplitude=1., offset=0., frequency_kHz=10000., phase_deg=0.)
    response, _ = network(sine, parts)
    s = 2j*math.pi*1e7
    series = 200+50+3+s*1200e-9+2+1/(1/100+1/(s*1500e-9))
    load = 1/(1/500+s*10e-12+1/(.5+s*15e-9+1/(s*500e-12)))
    t = np.linspace(1500., 2000., 151)
    expected = 1000*np.imag(load/(load+series)*np.exp(s*t*1e-9))
    np.testing.assert_allclose(np.interp(t, response['time_ns'], response['total_mV']), expected,
                               rtol=.004, atol=.15)
    tvs = dict(kind='TVS', connection='shunt', bv_V=3.3, rs_ohm=1., pF=20.)
    step = dict(kind='pwl', points=[[0., 0.], [500., 0.], [505., 8.], [900., 8.], [905., -8.]])
    clamped, base = network(step, [tvs])
    assert 3300 < clamped['max_mV'] < 3600 and -900 < clamped['min_mV'] < -600
    assert base['max_mV'] > 7999 and base['min_mV'] < -7999
    blocked, _ = network(dc(1.), [dict(kind='C', connection='series', pF=100., esr_ohm=0., esl_nH=0.)])
    assert blocked['peak_abs_mV'] < 1e-6
    print('PASS DC and AC impedance, FB parallel loss, DCR, ESL/ESR, termination, TVS and series C bias')


def signed():
    ramp = dict(kind='pwl', points=[[0., 0.], [10., 0.], [20., 1.]])
    for polarity in (-1, 1):
        response, base = network(ramp, [], mutual=polarity, transfer=0., duration=20., step=.01)
        assert base is None
        # 1 nH * 0.1 A/ns = 100 mV. Receiver time constant is 2 ns.
        np.testing.assert_allclose(response['sample_mV'], polarity*100*(1-math.exp(-5/2)), rtol=.002)
    # Cm contributes to the denominator too. 1 pF * 0.1 V/ns * 200 ohm = 20 mV.
    response, _ = network(dc(0.), [], voltage=ramp, cm=1., duration=20., step=.01)
    np.testing.assert_allclose(response['sample_mV'], 20*(1-math.exp(-5/2.2)), rtol=.002)
    print('PASS signed mutual EMF, displacement current and input loading on a measured ramp')


def refuse(call):
    try:
        call()
    except ValueError:
        return
    raise AssertionError('Expected validation failure')


def guards():
    cfg = finite(settings())
    row = cfg['receivers'][0]
    part = dict(kind='R', connection='series', ohm=20.)
    for invalid in ([part]*13, [dict(part, ohm=True)], [dict(part, ohm='1\n.end')],
                    [dict(part, kind='.control')], [dict(part, model='D(...)')],
                    [dict(part, connection='series\n.end')], [dict(part, ohm=float('nan'))],
                    [dict(kind='TVS', connection='series', bv_V=5., rs_ohm=.1, pF=10.)]):
        refuse(lambda: spice.validate(dict(cfg, receivers=[dict(row, ladder=invalid)])))
    for changes in (dict(step_ns=.001), dict(step_ns=0), dict(duration_ns=1e10),
                    dict(netlist='* test'), dict(executable='bad'), dict(commands=['run'])):
        refuse(lambda: spice.validate(dict(cfg, **changes)))
    with tempfile.TemporaryDirectory() as directory:
        folder = Path(directory)
        refuse(lambda: spice_runtime.run_spice(['-b', 'user.cir'], folder, 1))
        args = ['-n', '-b', '-r', 'trace.raw', 'circuit.cir']
        for excessive_output in (False, True):
            if excessive_output:
                (folder/'trace.raw').write_bytes(b'')
                with (folder/'trace.raw').open('wb') as handle:
                    handle.truncate(64*1024**2+1)
            with (patch.object(spice_runtime.subprocess, 'Popen') as launch,
                  patch.object(spice_runtime, '_windows_job', return_value=None)):
                child = launch.return_value
                child.poll.return_value = None
                refuse(lambda: spice_runtime.run_spice(args, folder, 1 if excessive_output else 0))
                child.kill.assert_called_once()
                child.wait.assert_called_once()
        raw = folder/'trace.raw'
        header = (b'Plotname: Transient Analysis\nFlags: real\nNo. Variables: 2\nNo. Points: 2\n'
                  b'Variables:\n0 time time\n1 v(a0) voltage\nBinary:\n')
        body = np.array([0., 1., 1e-9, 0.]).tobytes()
        for corrupt in (b'', header+body[:-1], header+body+b'!', header.replace(b'v(a0)', b'v(b0)')+body,
                        header+np.array([0., np.nan, 1e-9, 0.]).tobytes(),
                        header+np.array([0., 0., 5e-10, 0.]).tobytes()):
            raw.write_bytes(corrupt)
            refuse(lambda: read_raw(raw, ['a0'], 1.))
    dirs = []

    def fail(args, cwd, timeout):
        dirs.append(cwd)
        assert (cwd/'circuit.cir').is_file() and timeout <= 120
        raise ValueError('timeout')

    with patch.object(spice_runtime, 'run_spice', side_effect=fail):
        for _ in range(2):
            refuse(lambda: network(dc(0.), []))
    assert len(set(dirs)) == 2 and all(not tmp.exists() for tmp in dirs)
    print('PASS injection, component bounds, run budget, corrupt raw files and cleanup after failure')


def metrics():
    # Both thresholds can be crossed within one integration step.
    time = np.array([0., 1., 3., 5., 7.])
    signal = np.array([0., 10., -10., -5., 0.])
    row = dict(name='B', sample_ns=2., limit_mV=5.)
    result, _ = summarize([time, signal], [], [row], 7., 2., False)
    measured = result['receivers'][0]
    assert measured['first_exceeded_ns'] == .5 and measured['over_limit_ns'] == 3.5
    assert measured['sample_mV'] == 0. and measured['peak_mV'] == 10.
    print('PASS bipolar first crossing and interpolated time over threshold')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bldc', action='store_true')
    args = parser.parse_args()
    guards()
    metrics()
    circuit()
    signed()
    board_channels()
    board_series()
    if args.bldc:
        bldc()
