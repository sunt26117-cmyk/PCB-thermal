"""Integration checks of measured SI sections through engine.run, without thermal solves."""
import json
import os
from pathlib import Path
from unittest.mock import patch

for key in ('MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS'):
    os.environ[key] = '1'

from shapely.errors import GEOSException

import engine
from intake import archive
import si_geometry_extract
import signal_integrity
from verify_si_geometry_extract import CFG, coupon


def pair(d, **options):
    cfg = dict(CFG, action='pair')
    cfg.update(options)
    reply = engine.run(dict(d, signal_integrity=cfg))
    json.dumps(reply, ensure_ascii=False, allow_nan=False)
    assert list(reply) == ['signal_integrity'] and engine.LAST_FIELD_BYTES is None
    result = reply['signal_integrity']
    assert result['action'] == 'pair' and result['closest']['gap_mm'] > 0
    return result


def regression():
    d = coupon()
    with patch.object(si_geometry_extract, 'extract', side_effect=AssertionError('unexpected extraction')):
        for old in ({}, dict(extract_parasitics=False), dict(extract_parasitics=1)):
            assert 'extraction' not in pair(d, **old)

    settings = dict(extract_parasitics=True, er=4.2, stack_confirmed=True, direction=1)
    first = pair(d, **settings)
    assert first['geometry_reused']
    measured = first['extraction']
    assert measured['scope'] == 'individual_segments' and measured['section_index'] == 0
    assert measured['estimated_count'] == 1
    row, = measured['segments']
    result = row['parasitics']
    assert result['status'] == 'estimated' and result['m_nH'] > 0.
    forged = dict(row, length_mm=999., gap_mm=.001, width_a_mm=.001)
    forged['parasitics'] = dict(cm_pF=999., m_nH=999.)
    # A mutated response and client-supplied segment must never poison cached geometry.
    row['a_edge_mm'][0][0] = -99.
    other = pair(d, **dict(settings, er=2.1, direction=-1, segments=[forged], segment=forged))
    assert other['geometry_reused']
    actual, = other['extraction']['segments']
    assert actual['length_mm'] == 6. and actual['a_edge_mm'][0][0] == 2.
    changed = actual['parasitics']
    assert 0. < changed['cm_pF'] < result['cm_pF'] and changed['m_nH'] == -result['m_nH']
    assert changed['detail']['er'] == 2.1
    missing = pair(d, **dict(settings, stack_confirmed=False))['extraction']
    assert missing['estimated_count'] == 0
    assert missing['segments'][0]['parasitics']['status'] == 'unsupported'
    for i in (-1, 1, 0., False, '0'):
        rejected = pair(d, **dict(settings, section_index=i))['extraction']
        assert rejected['section_index'] is None and rejected['estimated_count'] == 0
        assert 'parasitics' not in rejected['segments'][0]
        assert any('所选截面' in warning for warning in rejected['warnings'])
    for exc in (ValueError('test budget'), GEOSException('test geometry')):
        with patch.object(si_geometry_extract, 'extract', side_effect=exc):
            recovered = pair(d, **settings)
        assert 'extraction' not in recovered and recovered['closest'] == first['closest']
        assert any(str(exc) in note for note in recovered['warnings'])
    print('PASS: opt-in, geometric cache only, Dk and polarity, forged sections, invalid selection, warnings')

    # Two contiguous positive draws form two independently selectable source records.
    split = coupon()
    layer = split['files'][0]
    layer['text'] = layer['text'].replace('X180000Y240000D01*', 'X150000Y240000D01*X180000Y240000D01*')
    test = pair(split, **dict(settings, section_index=1))
    assert not test['geometry_reused']
    m = test['extraction']
    assert len(m['segments']) == 2 and m['section_index'] == 1 and m['estimated_count'] == 1
    assert 'parasitics' not in m['segments'][0]
    assert m['segments'][1]['parasitics']['status'] == 'estimated'
    print('PASS: changed artwork invalidates cache, one selected segment only')

    path = Path(__file__).resolve().parents[1]/'fixtures/gerber/Gerber_无刷驱动_2026-12-25.zip'
    board = archive(path.read_bytes())
    board.update(cu=[70, 35, 35, 70], gaps=[.1968, .9964, .1968], thick=1.6, plate=20)
    opts = dict(settings, aggressor='W', victim='H_C', segment=forged, segments=[forged])
    for index in (None, 0):
        test = pair(board, **dict(opts, section_index=index))
        m = test['extraction']
        assert abs(test['closest']['gap_mm']-1.1059) < 1.e-6
        assert m['grade'] == 'geometry_only' and m['section_index'] is None and m['estimated_count'] == 0
        seg, = m['segments']
        assert seg['source_b']['kind'] == 'region' and 'parasitics' not in seg
    print('PASS: BLDC W to H_C keeps measured gap and refuses an unverified double trace')


if __name__ == '__main__':
    with patch.object(signal_integrity, '_recent', None):
        regression()
