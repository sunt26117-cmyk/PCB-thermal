"""End-to-end board transient checks. Add --bldc for the four-layer Gerber fixture."""
import argparse
from copy import deepcopy
import json
import math
import os
import time
from unittest.mock import patch

for key in ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OMP_NUM_THREADS'):
    os.environ[key] = '1'

import numpy as np
import engine
import signal_integrity as si
from signal_integrity import board_caps, geometry, loop_inductance, return_matrix, waveform
from verify_si_geometry import EDGE


def artwork(y=22.8, *, with_series=False):
    # Five X2 strips on one layer, each with two explicit contacts. The
    # outline's origin is (10,20). C7 bridges the first victim to the return.
    code = ['%FSLAX24Y24*%%MOMM*%%ADD10R,8.4X0.9*%%ADD11R,0.45X0.45*%']
    for net, level in zip(('A', 'B', 'D', 'E', 'R'), (21., y, 24.6, 26.4, 28.8)):
        ordinate = round(level*10000)
        code.append(f'D10*X150000Y{ordinate}D03*D11*%TO.N,{net}*%')
        for pin,x in ((1,11.5), (2,18.5)):
            code.append(f'%TO.P,J{net},{pin}*%X{round(x*10000)}Y{ordinate}D03*')
        if net in ('B','R'):
            pin = 1 if net == 'B' else 2
            code.append(f'%TO.P,C7,{pin}*%X150000Y{ordinate}D03*')
        if with_series and net in ('B','E'):
            pin = 1 if net == 'B' else 2
            code.append(f'%TO.P,R7,{pin}*%X141000Y{ordinate}D03*')
        if with_series and net in ('E','R'):
            pin = 1 if net == 'E' else 2
            code.append(f'%TO.P,C8,{pin}*%X163000Y{ordinate}D03*')
        code.append('%TD*%')
    return dict(files=[dict(name='rails.GTL',text=''.join(code)+'M02*')],
                edge=dict(text=EDGE), cu=[35], thick=1.6, plate=20)


def port(name):
    return dict(start=f'J{name}_1', end=f'J{name}_2', ref_start='JR_1', ref_end='JR_2')


def settings(multi=False):
    sources = [dict(name=name, port=port(name), swing_V=12., current_A=.08,
                    duty_pct=50., phase_deg=phase, rise_ns=15., fall_ns=22.,
                    current_rise_ns=19., current_fall_ns=27., delay_ns=3.)
               for name,phase in [('A',0.),('D',23.)]]
    receivers = [dict(name=name, port=port(name), receiver_ohm=r, input_pF=10.,
                      sample_ns=22., limit_mV=20.) for name,r in [('B',200.),('E',150.)]]
    count = 2 if multi else 1
    return dict(action='board_transient', reference='R', er=4.2, pitch_mm=.15, mesh_mm=.5,
                contact_mm=.3, temperature_C=55., closure_mm=1., confirmed=True,
                periodic=True, frequency_kHz=100., sources=sources[:count], receivers=receivers[:count])


def series_cfg():
    cfg = settings()
    receiver = cfg['receivers'][0]
    receiver['port']['end'] = 'JE_2'
    receiver['series'] = dict(kind='R', ref='R7', pad='R7_1', other_pad='R7_2',
                              other_net='E', value_ohm=330.)
    return cfg


def api(d, cfg):
    data = engine.run(dict(d, signal_integrity=cfg))['signal_integrity']
    json.dumps(data, allow_nan=False)
    return data


def refused(d, cfg, message):
    try:
        api(d, cfg)
    except ValueError as exc:
        assert message in str(exc), (message, str(exc))
        return
    raise AssertionError(f'Invalid settings accepted ({message})')


def compare(x, y):
    for key in ('time_ns', 'total_mV', 'capacitive_mV', 'inductive_mV', 'common_mV',
                'peak_mV', 'peak_ns', 'sample_mV', 'over_limit_ns'):
        np.testing.assert_allclose(x[key], y[key], atol=1e-9, rtol=1e-11, err_msg=key)


def single():
    d, cfg = artwork(), settings()
    si._recent = None
    with patch.object(geometry, 'build', wraps=geometry.build) as build:
        run = api(d, cfg)
        assert build.call_count == 1
    assert not run['geometry_reused'] and not run['extraction_reused']
    assert not run['known_terms_only'] and not run['omitted'] and run['baseline'] is None
    cell = run['matrix'][0][0]
    assert cell['source_port'] == port('A') and cell['receiver_port'] == port('B')
    provenance = run['provenance']
    assert provenance['origin_mm'] == [10.,20.] and len(provenance['board_sha256']) == 64
    assert provenance['conditions'] == cfg
    # Hand-map all three independent board solvers. Rt is negative here
    # because the drive and sense span the same strip in opposite directions.
    b = geometry.build(d)
    cap = board_caps.extract(d, b, dict(aggressors=['A'], victims=['B'], reference='R',
                                         er=4.2, pitch_mm=.15))['cells'][0]['cm_pF']
    loop = loop_inductance.estimate(d, b, dict(
        source=dict(net='A', start='JA_1', end='JA_2', return_start='JR_2', return_end='JR_1'),
        victim=dict(net='B', start='JB_1', end='JB_2', return_start='JR_2', return_end='JR_1'),
        reference='R', mesh_mm=.5, contact_mm=.3, assume_closure=True))
    rt = return_matrix.solve_returns(d, b, dict(
        drives=[dict(id='a', source='JR_2', sink='JR_1')],
        probes=[dict(id='b', positive='JR_1', negative='JR_2')],
        net='R', temperature_C=55., mesh_mm=.5, contact_mm=.3))['transfer_mOhm'][0][0]
    assert rt < 0 < cell['drive_mOhm']
    terms = dict(cm_pF=cap, mutual_nH=loop['mutual_nH'], transfer_mOhm=rt)
    for key in terms:
        assert math.isclose(cell[key], terms[key], rel_tol=1e-9)
    manual = {**cfg['sources'][0], **cfg['receivers'][0], **terms, 'frequency_kHz':100., 'periodic':True}
    compare(run['waveform']['receivers'][0], waveform.solve_waveform(manual))

    for name, expected in [('A','JA_1'), ('B','JB_1'), ('R','JR_1')]:
        pin = b['pins'][name][0]
        hit = api(d, dict(action='board_pick', layer=0, point_mm=[pin['x'], pin['y']], tolerance_mm=.15))
        assert hit['pin'] == expected and hit['net'] == name
    # Tampering with a previously returned response must not poison reuse.
    cell['cm_pF'] = 999.
    provenance['conditions']['receivers'].clear()
    provenance['settings']['sources'][0]['port']['start'] = 'invalid'
    filtered = deepcopy(cfg)
    shunt = dict(kind='C', ref='C7', pad='C7_1', ground_pad='C7_2', value_pF=470.)
    filtered['receivers'][0]['component'] = shunt
    with patch.object(board_caps, 'extract', side_effect=AssertionError('repeat extraction')):
        trial = api(d, filtered)
        assert trial['extraction_reused'] and trial['matrix'][0][0]['cm_pF'] == cap
        assert trial['provenance']['loaded_input_pF'] == [480.]
        compare(trial['baseline']['receivers'][0], waveform.solve_waveform(manual))
        compare(trial['waveform']['receivers'][0], waveform.solve_waveform(dict(manual, input_pF=480.)))
        shunt['value_pF'] = 630.
        filtered['sources'][0]['phase_deg'] = 18.
        revised = api(d, filtered)
        assert revised['extraction_reused'] and revised['provenance']['loaded_input_pF'] == [640.]
        assert trial['waveform']['receivers'][0]['peak_ns'] != revised['waveform']['receivers'][0]['peak_ns']
        shunt['ground_pad'] = 'JA_2'
        refused(d, filtered, '焊盘')

    swapped = deepcopy(cfg)
    swapped['sources'][0]['port'] = dict(start='JA_2', end='JA_1', ref_start='JR_2', ref_end='JR_1')
    rev = api(d, swapped)
    assert rev['geometry_reused'] and not rev['extraction_reused']
    for key in terms:
        sign = 1 if key == 'cm_pF' else -1
        assert math.isclose(rev['matrix'][0][0][key], sign*terms[key], rel_tol=1e-8)
    swapped = deepcopy(cfg)
    swapped['receivers'][0]['port'].update(ref_start='JR_2', ref_end='JR_1')
    reversed_probes = api(d, swapped)['matrix'][0][0]
    assert math.isclose(reversed_probes['transfer_mOhm'], -rt, rel_tol=1e-8)
    assert math.isclose(reversed_probes['cm_pF'], cap, rel_tol=1e-8)
    shifted = api(d, dict(cfg, closure_mm=1.5))
    assert math.isclose(shifted['matrix'][0][0]['mutual_nH'],
                        loop['closure_sensitivity']['cases'][-1]['mutual_nH'], rel_tol=1e-9)
    changed = api(artwork(23.1), cfg)
    assert not changed['geometry_reused'] and not changed['extraction_reused']
    assert changed['provenance']['board_sha256'] != provenance['board_sha256']
    assert changed['matrix'][0][0]['cm_pF'] < cap
    print('PASS 1x1 direct solver equivalence, shunt, reversed loop, probes, closure and artwork invalidation')


def multiple():
    d, cfg = artwork(), settings(True)
    with (patch.object(board_caps, 'extract', wraps=board_caps.extract) as caps,
          patch.object(return_matrix, 'solve_returns', wraps=return_matrix.solve_returns) as rt,
          patch.object(loop_inductance, 'estimate', wraps=loop_inductance.estimate) as loop):
        normal = api(d, cfg)
        assert caps.call_count == rt.call_count == 1 and loop.call_count == 4
        assert all(call.args[1] is caps.call_args.args[1] for call in loop.call_args_list+[rt.call_args])
    cfg['sources'].reverse()
    swapped = api(d, cfg)
    assert not swapped['extraction_reused'] and swapped['geometry_reused']
    for i, receiver in enumerate(('B', 'E')):
        before, after = [r['waveform']['receivers'][i] for r in (normal, swapped)]
        assert before['name'] == after['name'] == receiver
        compare(before, after)
        assert len(before['contributions']) == 2
        for j, source in enumerate(('A', 'D')):
            a = normal['matrix'][i][j]
            b = swapped['matrix'][i][1-j]
            assert a['source'] == b['source'] == source and a['receiver'] == b['receiver'] == receiver
            for key in ('cm_pF', 'mutual_nH', 'transfer_mOhm'):
                assert math.isclose(a[key], b[key], rel_tol=1e-9)
    print('PASS 2x2 single board and extraction batch, source permutation and time-domain invariance')


def series():
    d, cfg = artwork(with_series=True), series_cfg()
    rx = cfg['receivers'][0]
    # Independently request the two separate physical victim electrodes.
    field = board_caps.extract(d, geometry.build(d), dict(
        aggressors=['A'], victims=['B','E'], reference='R', er=4.2, pitch_mm=.15))
    ca, cb = [x['cm_pF'] for x in field['cells']]
    with patch.object(board_caps, 'extract', wraps=board_caps.extract) as caps:
        run = api(d, cfg)
        assert caps.call_count == 1
    cell = run['matrix'][0][0]
    assert cell['loop']['victim']['outgoing_after']['net'] == 'E'
    assert cell['receiver_other_net'] == 'E'
    np.testing.assert_allclose([cell[k] for k in ('cm_source_pF','cm_input_pF','cm_pF','coupling_before_pct')],
                               [ca,cb,ca+cb,100.*(ca/(ca+cb))], rtol=1e-9)
    assert run['provenance']['capacitance']['chains'][1]['endpoint']['pin'] == 'JE_2'
    link = dict(cm_pF=ca+cb, coupling_before_pct=100.*(ca/(ca+cb)), mutual_nH=cell['mutual_nH'],
                transfer_mOhm=cell['transfer_mOhm'])

    def manual(**changes):
        dest = dict(name='B', receiver_ohm=200., input_pF=10., limit_mV=20.,
                    sample_ns=22., couplings=[link], **changes)
        return waveform.solve_waveform(dict(frequency_kHz=100., periodic=True, sources=cfg['sources'],
                                            receivers=[dest]))['receivers'][0]

    base = manual()
    compare(run['baseline']['receivers'][0], base)
    compare(run['waveform']['receivers'][0], manual(filter_ohm=330.))
    peaks = []
    for ref, side, resistance in [('C7','source',100.), ('C8','input',100.), ('C8','input',500.)]:
        rx['series']['value_ohm'] = resistance
        rx['component'] = dict(kind='C', ref=ref, pad=ref+'_1', ground_pad=ref+'_2', value_pF=220.)
        if side == 'source':
            rx['component']['side'] = side
        trial = api(d, cfg)
        assert trial['extraction_reused']
        assert trial['provenance']['loaded_input_pF'] == ([230.] if side == 'input' else [10.])
        compare(trial['baseline']['receivers'][0], base)
        actual = trial['waveform']['receivers'][0]
        compare(actual, manual(filter_ohm=resistance, filter_pF=220., filter_cap_side=side))
        peaks.append(actual['peak_abs_mV'])
    assert len(set(peaks)) == 3
    # Reversing the complete victim exchanges the physical electrodes and
    # reverses both signed loop terms without altering the total capacitance.
    reversed_path = series_cfg()
    v = reversed_path['receivers'][0]
    v.update(name='E', port=dict(start='JE_2', end='JB_1', ref_start='JR_2', ref_end='JR_1'))
    v['series'].update(pad='R7_2', other_pad='R7_1', other_net='B')
    back = api(d, reversed_path)['matrix'][0][0]
    for key in ('mutual_nH','transfer_mOhm'):
        assert math.isclose(back[key], -cell[key], rel_tol=1e-8)
    np.testing.assert_allclose([back['cm_source_pF'], back['cm_input_pF']], [cb,ca], rtol=1e-9)
    mixed = series_cfg()
    mixed['receivers'].append(dict(settings()['receivers'][0], name='D', port=port('D')))
    both = api(d, mixed)
    assert both['provenance']['capacitance']['victims'] == ['B','D','E']
    assert [row[0]['receiver'] for row in both['matrix']] == ['B','D']
    compare(both['baseline']['receivers'][1], both['waveform']['receivers'][1])
    # A virtual resistor need not appear among the inferred board neighbors.
    virtual = series_cfg()
    v = virtual['receivers'][0]
    v['port']['end'] = 'JD_2'
    v['series'].update(virtual=True, ref='RV1', pad='JB_2', other_pad='JD_1', other_net='D')
    assert api(artwork(), virtual)['matrix'][0][0]['cm_input_pF'] > 0

    invalid = dict(cfg, known_terms_only=True)
    for field, update, msg in [
            ('series', dict(value_ohm=0.), '阻值'), ('series', dict(value_ohm=1e8), '阻值'),
            ('series', dict(other_net='B'), '重复'), ('series', dict(other_net='A'), '重复'),
            ('series', dict(other_net='R'), '重复'), ('series', dict(other_pad='JE_1'), '焊盘'),
            ('port', dict(end=''), '逐一指定'), ('port', dict(end='JB_2'), 'JB_2'),
            ('port', dict(end='R7_2'), '不能相同'), ('component', dict(side='source'), '焊盘'),
            ('component', dict(side='unknown'), '串阻')]:
        test = deepcopy(invalid)
        test['receivers'][0][field].update(update)
        refused(d, test, msg)
    refused(d, dict(invalid, receivers=[rx,settings(True)['receivers'][1]]), '重复')
    narrow = artwork(21.95, with_series=True)
    refused(narrow, cfg, '串阻源侧')
    partial = api(narrow, invalid)
    c = partial['matrix'][0][0]
    assert c['cm_pF'] is None and c['cm_source_pF'] is None and c['cm_input_pF'] > 0
    assert [(x['net'],x['side']) for x in partial['omitted']] == [('B','source')]
    link.update(cm_pF=c['cm_input_pF'], coupling_before_pct=0., mutual_nH=c['mutual_nH'],
                transfer_mOhm=c['transfer_mOhm'])
    compare(partial['waveform']['receivers'][0], manual(filter_ohm=500., filter_pF=220., filter_cap_side='input'))
    print('PASS physical and virtual R, both shunt positions, separate Cm, baseline and partial-side retention')


def errors():
    d, cfg = artwork(), settings()
    src, rec = cfg['sources'][0], cfg['receivers'][0]
    for changes, part in [
            (dict(confirmed=1), '确认'), (dict(periodic=False), '周期稳态'),
            (dict(reference='AGND'), 'AGND'), (dict(reference='A'), '重复'),
            (dict(mesh_mm=0), '网格'), (dict(closure_mm=True), '高度'),
            (dict(temperature_C=float('nan')), '铜温'), (dict(known_terms_only='yes'), '确认'),
            (dict(sources=[src]*7), '6'), (dict(receivers=[dict(rec,couplings=[])]), '手填'),
            (dict(sources=[dict(src, current_A=None)]), 'current_A'),
            (dict(receivers=[dict(rec, filter_pF=1)]), '手填'),
            (dict(receivers=[dict(rec, sample_ns=1e6)]), 'sample_ns'),
            (dict(includes_return_impedance=True), '重复')]:
        refused(d, dict(cfg, **changes), part)
    for changes, part in [(dict(start='JB_1'), 'JA_2'), (dict(end='JA_1'), '不能相同'),
                          (dict(ref_end='JR_1'), '不能相同'), (dict(ref_end=''), '参考引脚'),
                          (dict(start=dict(x=1.5,y=1.,layer=0)), '逐一指定')]:
        invalid = dict(src, port=dict(src['port'], **changes))
        refused(d, dict(cfg, sources=[invalid], known_terms_only=True), part)
    duplicate = settings(True)
    for rec, ref in zip(duplicate['receivers'], ['CV1', 'cv1']):
        rec['component'] = dict(kind='C', ref=ref, pad=rec['port']['end'],
                                ground_pad='JR_2', value_pF=15., virtual=True)
    refused(d, duplicate, '位号重复')
    # Deliberately put B just 50 um from A. This is connected copper
    # on separate nets, but the field mesh cannot resolve their gap.
    narrow = artwork(21.95)
    refused(narrow, cfg, 'cm_pF')
    trial = api(narrow, dict(cfg, known_terms_only=True))
    assert trial['known_terms_only'] and [row['term'] for row in trial['omitted']] == ['cm_pF']
    assert trial['matrix'][0][0]['cm_pF'] is None
    assert all(v == 0. for v in trial['waveform']['receivers'][0]['capacitive_mV'])
    refused(narrow, cfg, 'cm_pF')
    refused(artwork(21.7), dict(cfg, known_terms_only=True), '共铜')
    print('PASS invalid topology, settings, manual values and explicit known-terms-only handling')


def bldc():
    from verify_si_board_caps import bldc_input
    d = bldc_input()
    # Trial contacts and component values, not measured PCB or device data.
    paths = [('W', dict(start='P7_1', end='Q6_4', ref_start='P4_2', ref_end='R2_1')),
             ('PWMUH', dict(start='H4_1', end='U10_1', ref_start='H4_7', ref_end='U10_4'))]
    for source, path in paths:
        partial = source == 'PWMUH'
        cfg = dict(settings(), frequency_kHz=20., reference='GND', pitch_mm=.16,
                   mesh_mm=1., contact_mm=.35, known_terms_only=partial)
        cfg['sources'][0].update(name=source, port=path)
        c = dict(kind='C', ref='C6', pad='C6_2', ground_pad='C6_1')
        cfg['receivers'][0].update(name='H_A', component=c, port=dict(
            start='P1_1', end='R3_1', ref_start='C11_1', ref_end='C6_1'))
        before = None
        peaks = []
        for value in (1000.,330.):
            c['value_pF'] = value
            start = time.perf_counter()
            result = api(d, cfg)
            elapsed = time.perf_counter()-start
            cell = result['matrix'][0][0]
            assert result['extraction_reused'] == (before is not None)
            assert result['known_terms_only'] == partial
            if partial:
                assert cell['cm_pF'] is None and [v['term'] for v in result['omitted']] == ['cm_pF']
            else:
                assert cell['cm_pF'] > 0 and not result['omitted']
            assert all(math.isfinite(cell[k]) for k in ('mutual_nH', 'transfer_mOhm'))
            base = result['baseline']['receivers'][0]
            now = result['waveform']['receivers'][0]
            assert 0 < now['peak_abs_mV'] < base['peak_abs_mV']
            if before is not None:
                compare(base, before)
            before = base
            peaks.append(now['peak_abs_mV'])
            mode = 'known terms only' if partial else 'all terms'
            print(f"BLDC {source} -> H_A ({mode}), C6={value:g} pF, {elapsed:.2f} s, "
                  f"reuse={result['extraction_reused']}, "
                  f"peak {base['peak_abs_mV']:.6g} -> {now['peak_abs_mV']:.6g} mV")
        assert peaks[0] < peaks[1]
        if partial:
            refused(d, dict(cfg, known_terms_only=False), 'cm_pF')
        else:
            # Move the measurement past R3 onto its second net. Do not
            # recursively add another electrode beyond the unmodeled R8.
            rx = cfg['receivers'][0]
            rx['port']['end'] = 'P5_1'
            c.update(value_pF=1000., side='source')
            rx['series'] = dict(kind='R', ref='R3', pad='R3_1', other_pad='R3_2', other_net='$1N3189')
            before = None
            for ohms in (100.,1000.):
                rx['series']['value_ohm'] = ohms
                start = time.perf_counter()
                run = api(d, cfg)
                elapsed = time.perf_counter()-start
                assert run['extraction_reused'] == (before is not None) and not run['omitted']
                cell = run['matrix'][0][0]
                assert cell['cm_source_pF'] > 0 and cell['cm_input_pF'] > 0
                assert len(run['provenance']['capacitance']['cells']) == 2
                base, now = [run[key]['receivers'][0] for key in ('baseline','waveform')]
                assert 0 < now['peak_abs_mV'] < base['peak_abs_mV']
                if before is not None:
                    compare(base, before)
                before = base
                print(f"BLDC W -> H_A -> R3 -> P5_1, {ohms:g} ohm, C6=1000 pF, {elapsed:.2f} s, "
                      f"reuse={run['extraction_reused']}, "
                      f"peak {base['peak_abs_mV']:.6g} -> {now['peak_abs_mV']:.6g} mV")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bldc', action='store_true')
    args = parser.parse_args()
    single()
    multiple()
    series()
    errors()
    if args.bldc:
        bldc()
