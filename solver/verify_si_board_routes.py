"""Small X2 copper fixture for local references, one star link and XY harnesses."""
import argparse
from copy import deepcopy
import math
from unittest.mock import patch

from verify_si_board_transient import api, artwork, refused, series_cfg, settings
from signal_integrity import board_caps, board_transient, geometry, return_matrix


def linked():
    cfg = settings()
    cfg['reference_link'] = dict(net='R', pad='C7_2', other_net='E', other_pad='JE_1',
                                 resistance_mOhm=2.5)
    for path in cfg['sources'] + cfg['receivers']:
        path['end_reference'] = 'E'
        path['port']['ref_end'] = 'JE_2'
    return cfg


def copper(d, net, source, sink):
    case = dict(net=net, mesh_mm=.5, temperature_C=55., contact_mm=.3,
                drives=[dict(id='d', source=source, sink=sink)],
                probes=[dict(id='p', positive=source, negative=sink)])
    return return_matrix.solve_returns(d, geometry.build(d), case)['drives'][0]['drive_mOhm']


def separate():
    d, cfg = artwork(), settings()
    rx = cfg['receivers'][0]
    rx['reference'] = 'E'
    rx['port'].update(ref_start='JE_1', ref_end='JE_2')
    result = api(d, cfg)
    cell = result['matrix'][0][0]
    assert cell['transfer_mOhm'] == 0. and cell['mutual_nH'] > 0 and cell['cm_pF'] > 0
    assert cell['receiver_reference'] == cell['receiver_end_reference'] == 'E'
    assert cell['loop']['victim']['return_path']['net'] == 'E'
    assert result['provenance']['capacitance']['chains'][0]['endpoint']['reference_net'] == 'E'
    assert all(x == 0. for x in result['waveform']['receivers'][0]['common_mV'])
    print('PASS distinct references, zero shared DC drop and nonzero field terms')


def star(spice):
    d, cfg = artwork(), linked()
    # Check the KVL sum against two independent, ordinary one-net solves.
    expected = copper(d, 'E', 'JE_2', 'JE_1') + copper(d, 'R', 'C7_2', 'JR_1') + 2.5
    first = api(d, cfg)['matrix'][0][0]
    assert math.isclose(first['drive_mOhm'], expected, rel_tol=1e-8)
    assert math.isclose(first['transfer_mOhm'], -expected, rel_tol=1e-8)
    assert len(first['loop']['closure_sensitivity']['cases']) == 3
    assert first['loop']['source']['return_after']['net'] == 'R'
    assert first['loop']['source']['return_path']['net'] == 'E'

    src = cfg['sources'][0]
    src['harness'] = dict(start=[[-3., 1.], [-3., 8.]])
    trial = api(d, cfg)
    assert trial['geometry_reused'] and not trial['extraction_reused']
    routed = trial['matrix'][0][0]
    info = routed['harness_sensitivity']
    assert math.isclose(info['direct_mutual_nH'], first['mutual_nH'], abs_tol=1e-9)
    assert abs(info['delta_nH']) > 1.
    assert math.isclose(info['delta_nH'], routed['mutual_nH']-first['mutual_nH'], abs_tol=1e-9)
    path = routed['loop']['source']
    assert path['assumed_links'][1]['waypoints_mm'] == src['harness']['start'][::-1]
    assert path['closure_error_A_mm'] < 1e-4
    for key in ('transfer_mOhm', 'cm_pF', 'drive_mOhm'):
        assert math.isclose(first[key], routed[key], rel_tol=1e-9)
    print('PASS star KVL and matched direct vs routed M', first['mutual_nH'], routed['mutual_nH'],
          'nH, Rt', routed['transfer_mOhm'], 'mΩ')
    if spice:
        from verify_si_spice import finite
        ng = api(d, finite(cfg, step=.5))
        assert ng['extraction_reused'] and ng['matrix'] == trial['matrix']
        def peak(run):
            return run['waveform']['receivers'][0]['peak_abs_mV']
        assert math.isclose(peak(ng), peak(trial), rel_tol=.008)
        print('PASS ngspice and periodic routed peak', peak(ng), peak(trial), 'mV')

    # Reverse one whole loop, including the start/end harnesses.
    src.update(port=dict(start='JA_2', end='JA_1', ref_start='JE_2', ref_end='JR_1'),
               reference='E', end_reference='R', harness=dict(end=src['harness']['start']))
    reverse = api(d, cfg)['matrix'][0][0]
    for key in ('transfer_mOhm', 'mutual_nH'):
        assert math.isclose(reverse[key], -routed[key], rel_tol=1e-8)
    cfg['reference_link']['resistance_mOhm'] = 8.
    change = api(d, cfg)
    assert not change['extraction_reused']
    after = change['matrix'][0][0]
    assert math.isclose(after['transfer_mOhm'] - reverse['transfer_mOhm'], 5.5, abs_tol=1e-9)
    assert math.isclose(after['mutual_nH'], reverse['mutual_nH'], rel_tol=1e-9)
    # Both jumper pads coincide with terminals. No copper loss to invent.
    cfg['reference_link'].update(pad='JR_1', other_pad='JE_2')
    case = api(d, cfg)
    assert case['provenance']['returns']['copper'] == []
    assert case['matrix'][0][0]['transfer_mOhm'] == 8.
    cfg['reference_link']['resistance_mOhm'] = 0.
    zero = api(d, cfg)['matrix'][0][0]
    assert zero['transfer_mOhm'] == zero['drive_mOhm'] == 0.
    assert math.isclose(zero['mutual_nH'], case['matrix'][0][0]['mutual_nH'], rel_tol=1e-9)
    print('PASS signed loop reversal, jumper resistance, cache and coincident terminals')


def direct_height():
    d, cfg = artwork(), dict(settings(), closure_mm=1.5, mesh_mm=.9)
    rx = cfg['receivers'][0]
    rx['port'].update(ref_start='JR_2', ref_end='JR_1')
    rx['harness'] = dict(start=[[1.5, 8.8]])
    trial = api(d, cfg)
    cell = trial['matrix'][0][0]
    direct = cell['loop']['direct_sensitivity']
    assert direct['nominal_status'] == 'unresolved'
    selected = next(c for c in direct['cases'] if c['source_height_mm'] == c['victim_height_mm'] == 1.5)
    assert selected['status'] == 'estimated' and selected['mutual_nH'] < 0 < cell['mutual_nH']
    info = cell['harness_sensitivity']
    assert info['direct_mutual_nH'] == selected['mutual_nH'], info
    assert math.isclose(info['delta_nH'], cell['mutual_nH'] - selected['mutual_nH'])
    assert info['sign_change'] and any('相对直连变号' in w for w in trial['critical_warnings'])
    assert not any('直连对照未通过' in w for w in trial['warnings'])

    # Conversely a resolved nominal case cannot rescue the selected height.
    trial = api(d, dict(cfg, closure_mm=.5, mesh_mm=.8))
    cell = trial['matrix'][0][0]
    assert cell['loop']['direct_sensitivity']['nominal_status'] == 'estimated'
    assert cell['harness_sensitivity'] == dict(direct_mutual_nH=None, delta_nH=None, sign_change=False)
    assert any('直连对照未通过' in w for w in trial['warnings'])
    print('PASS harness comparison uses the mesh check at the selected height')


def series_return():
    # The resistor splits only the outgoing path. The receiver references D
    # at the input, so a local R source shares just the R side of its return.
    d, cfg = artwork(with_series=True), series_cfg()
    rx = cfg['receivers'][0]
    rx.update(end_reference='D')
    rx['port']['ref_end'] = 'JD_2'
    cfg['reference_link'] = dict(net='R', pad='C7_2', other_net='D', other_pad='JD_1',
                                 resistance_mOhm=0.)
    case = api(d, cfg)
    cell = case['matrix'][0][0]
    result = cell['loop']['victim']
    assert [result[k]['net'] for k in ('outgoing', 'outgoing_after', 'return_path', 'return_after')] == [
        'B', 'E', 'D', 'R']
    assert [l['start'] for l in result['assumed_links']] == ['JE_2', 'JR_1', 'R7_1', 'JD_1']
    assert case['provenance']['returns']['link_transfer_mOhm'] == [[0.]]
    rt = return_matrix.solve_returns(d, geometry.build(d), dict(
        net='R', mesh_mm=.5, temperature_C=55., contact_mm=.3,
        drives=[dict(id='d', source='JR_2', sink='JR_1')],
        probes=[dict(id='p', positive='JR_1', negative='C7_2')]))
    assert math.isclose(cell['transfer_mOhm'], rt['transfer_mOhm'][0][0], rel_tol=1e-9)
    print('PASS series resistor and independent return jumper, one shared copper segment')


def errors():
    d, cfg = artwork(), dict(linked(), known_terms_only=True)
    with patch.object(board_caps, 'extract', side_effect=AssertionError('unexpected field solve')):
        incomplete = deepcopy(cfg)
        del incomplete['reference_link']
        refused(d, incomplete, '明确指定')
        refused(d, dict(settings(), reference_link=cfg['reference_link']), '未使用')
        for key, value, msg in [('net', 'E', '同一条'), ('other_net', 'D', '同一条'),
                                ('pad', 'JE_1', '跨接焊盘'), ('resistance_mOhm', True, '电阻'),
                                ('resistance_mOhm', -1., '电阻'), ('resistance_mOhm', 1e7, '电阻')]:
            change = deepcopy(cfg)
            change['reference_link'][key] = value
            refused(d, change, msg)
        for h in (None, {'other': []}, {'start': [[1., 2.]]*17}, {'end': [[2.]]},
                  {'end': [[float('nan'), 0.]]}, {'start': [[0., True]]}, {'end': [[1001., 0.]]}):
            refused(d, dict(cfg, sources=[dict(cfg['sources'][0], harness=h)]), '线束')
        huge = dict(cfg['sources'][0], harness=dict(start=[[-999., -999.]]))
        refused(d, dict(cfg, sources=[huge]), '预算')
        change = deepcopy(cfg)
        change['receivers'][0]['component'] = dict(kind='C', ref='C7', pad='C7_1',
                                                   ground_pad='C7_2', value_pF=100.)
        refused(d, change, '焊盘')
        # Synthetic second face. Only the jumper would cross the stack.
        board = geometry.build(d)
        board['layers'].append('bottom')
        for layers in board['nets'].values():
            layers.append(layers[0])
        next(p for p in board['pins']['R'] if p['id'] == 'C7_2')['layer'] = 1
        try:
            board_transient._validate(dict(d, cu=[35, 35]), board, cfg)
        except ValueError as exc:
            assert '同一外层' in str(exc), exc
        else:
            raise AssertionError('non-coplanar jumper accepted')
    print('PASS missing, unused or mismatched links, shunt ownership and invalid harnesses rejected')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--spice', action='store_true')
    args = parser.parse_args()
    errors()
    separate()
    direct_height()
    series_return()
    star(args.spice)
