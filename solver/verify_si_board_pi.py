"""Check a board-bound C7–R7–C8 filter. Pass --spice for actual ngspice runs."""
import argparse
from copy import deepcopy
import math

from verify_si_board_transient import api, artwork, compare, series_cfg, waveform
from verify_si_spice import compare as compare_spice, finite, refuse


def setup():
    cfg = series_cfg()
    cfg['sources'][0]['phase_deg'] = 10.
    cfg['receivers'][0].update(
        sample_ns=289.,
        component=dict(kind='C', ref='C7', side='source', pad='C7_1', ground_pad='C7_2', value_pF=100.),
        extra_component=dict(kind='C', ref='C8', side='input', pad='C8_1', ground_pad='C8_2', value_pF=220.))
    return cfg


def check(board, spice):
    cfg = setup()
    rx = cfg['receivers'][0]
    for swap in (False, True):
        if swap:
            rx['component'], rx['extra_component'] = rx['extra_component'], rx['component']
        result = api(board, cfg)
        evidence = result['provenance']
        assert evidence['conditions'] == cfg and evidence['loaded_input_pF'] == [230.]
        assert evidence['receiver_loads'][0]['filter_extra_pF'] == rx['extra_component']['value_pF']
        cell = result['matrix'][0][0]
        link = {k: cell[k] for k in ('cm_pF', 'coupling_before_pct', 'mutual_nH', 'transfer_mOhm')}
        # Use the old independent matrix format, always listing the input capacitor first.
        for key, filters in [('baseline', {}), ('waveform', dict(
                filter_ohm=330., filter_cap_side='input', filter_pF=220., filter_extra_pF=100.))]:
            load = dict(name='B', receiver_ohm=200., input_pF=10., limit_mV=20.,
                        sample_ns=289., couplings=[link], **filters)
            direct = waveform.solve_waveform(dict(frequency_kHz=100., periodic=True,
                                                  sources=cfg['sources'], receivers=[load]))
            compare(result[key]['receivers'][0], direct['receivers'][0])
        if spice:
            run = compare_spice(board, cfg)
            deck = run['waveform']['deck']
            taps = {'source': 'a0', 'input': 'b0'}
            for name, tap, pf in [('Cboard0', taps[rx['component']['side']], rx['component']['value_pF']),
                                  ('Cextra0', taps[rx['extra_component']['side']], rx['extra_component']['value_pF']),
                                  ('Cin0', 'b0', 10.), ('Crawinput0', 'base0', 10.)]:
                line, = [s for s in deck.splitlines() if s.startswith(name + ' ')]
                assert line.split()[:3] == [name, tap, '0'] and math.isclose(float(line.split()[3])*1e12, pf)
            assert 'Rboard0 a0 b0' in deck
        print('PASS', rx['component']['side'], 'first, baseline and filtered peaks (mV)',
              *(result[k]['receivers'][0]['peak_abs_mV'] for k in ('baseline', 'waveform')))
    if spice:
        rx['ladder'] = [dict(connection='series', kind='R', ohm=50.)]
        deck = api(board, finite(cfg))['waveform']['deck']
        assert 'Cboard0 b0 0' in deck and 'Cextra0 a0 0' in deck and 'Cin0 nx0_0 0' in deck
        print('PASS ngspice both orders and board shunts before external ladder')


def invalid(board):
    cfg = setup()
    rx = cfg['receivers'][0]
    extra = rx['extra_component']
    for edits in (dict(component=None), dict(series=None)):
        refuse(lambda: api(board, dict(cfg, receivers=[dict(rx, **edits)])))
    for changes in (dict(side='source'), dict(side=None), dict(ground_pad='JE_2'), dict(pad='C7_1'),
                    dict(virtual=True, ref='CX', pad='missing'), dict(value_pF=0), dict(value_pF=1e8)):
        bad = dict(rx, extra_component=dict(extra, **changes))
        refuse(lambda: api(board, dict(cfg, receivers=[bad])))
    refuse(lambda: api(board, dict(cfg, extra_component=extra)))
    refuse(lambda: api(board, dict(cfg, sources=[dict(cfg['sources'][0], extra_component=extra)])))
    virtual = deepcopy(cfg)
    row = virtual['receivers'][0]
    row['component'].update(virtual=True, ref='CX')
    row['extra_component'].update(virtual=True, ref='cx')
    refuse(lambda: api(board, virtual))
    row['extra_component']['ref'] = 'CY'
    api(board, virtual)
    print('PASS topology, signal and reference pins, value limits, duplicate devices and virtual mounts')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--spice', action='store_true')
    board = artwork(with_series=True)
    check(board, parser.parse_args().spice)
    invalid(board)
