"""Single-threaded geometry regressions. Run python -B solver/verify_si_geometry_extract.py."""
import os
for _key in ('MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS'):
    os.environ[_key] = '1'

import json
import math
from pathlib import Path

from intake import archive
from signal_integrity import geometry
from si_geometry_extract import extract
from verify_si_geometry import EDGE, HOLE, payload, rejected


CFG = dict(aggressor='A', victim='B', reference='GND')
HEADER = '%FSLAX24Y24*%%MOMM*%%ADD10C,0.2*%%ADD11C,0.25*%%ADD12R,9X9*%'


def coupon(*, top='', bottom='', reverse=False):
    """Two opposed Gerber draws, nonzero board datum and a 9 mm ground square."""
    a = ('D10*%TO.N,A*%X120000Y240000D03*%TD*%'
         'X120000Y240000D02*X180000Y240000D01*')
    b = ('D11*%TO.N,B*%X180000Y245000D03*%TD*%'
         'X180000Y245000D02*X120000Y245000D01*')
    g = 'D12*%TO.N,GND*%X150000Y250000D03*%TD*%'
    files = [dict(name='a.GTL', text=HEADER+a+b+top+'M02*'),
             dict(name='b.GBL', text=HEADER+g+bottom+'M02*')]
    return dict(files=files[::-1] if reverse else files, edge=dict(text=EDGE),
                cu=[35, 35], gaps=[.2], thick=.27, plate=20)


def evaluate(d, cfg=CFG):
    return extract(d, geometry.build(d), cfg)


def synthetic():
    for reverse in (False, True):
        d = coupon(reverse=reverse)
        result = evaluate(d)
        assert result['grade'] == 'uniform' and len(result['segments']) == 1
        row, = result['segments']
        assert row['layer'] == int(reverse) and row['reference_layer'] == int(not reverse)
        assert row['reference_continuous'] and row['reference_coverage'] == 1.
        assert math.isclose(row['reference_margin_mm'], .6)
        assert row['width_a_mm'] == .2 and row['width_b_mm'] == .25
        assert math.isclose(row['gap_mm'], .275) and row['length_mm'] == 6.
        assert row['axis'] == [1., 0.] and not row['current_confirmed']
        other, = evaluate(d, dict(CFG, aggressor='B', victim='A'))['segments']
        assert other['width_a_mm'] == .25 and other['width_b_mm'] == .2
        assert math.isclose(row['gap_mm'], other['gap_mm'])
    diagonal = coupon()
    for before, after in (('120000Y240000','120000Y220000'), ('180000Y240000','170000Y270000'),
                          ('180000Y245000','165000Y275000'), ('120000Y245000','115000Y225000')):
        top = diagonal['files'][0]
        top['text'] = top['text'].replace(before, after)
    row, = evaluate(diagonal)['segments']
    assert row['grade'] == 'uniform' and math.isclose(row['length_mm'], math.sqrt(50))
    assert math.isclose(row['gap_mm'], math.sqrt(.5)-.225)
    assert all(math.isclose(abs(x), math.sqrt(.5)) for x in row['axis'])
    assert evaluate(coupon(), dict(CFG, distance_mm=.25))['grade'] == 'none'
    assert evaluate(coupon(), dict(CFG, reference=None))['grade'] == 'geometry_only'
    assert evaluate(dict(coupon(), gaps=[]))['grade'] == 'geometry_only'
    assert evaluate(dict(coupon(), thick=.32))['grade'] == 'geometry_only'
    for change in (dict(reference='A'), dict(victim='A'), dict(victim='bad'), dict(distance_mm=True)):
        rejected(evaluate, coupon(), dict(CFG, **change))
    print('PASS: outer layers, reversed nets, nonzero datum, diagonal, stack and selection')


def exclusions():
    notch = coupon(bottom='%LPC*%D10*X150000Y235000D03*')
    row, = evaluate(notch)['segments']
    assert row['reference_gap_coverage'] == 1. and row['reference_coverage'] < 1.
    assert row['restricted'] and not row['reference_continuous']
    for attrs in ('', '%TO.N,GUARD*%'):
        d = coupon(top='D10*'+attrs+'X150000Y242375D03*')
        row, = evaluate(d)['segments']
        assert row['grade'] == 'geometry_only'
        assert (row['between'].get('GUARD') if attrs else row['unnamed_fraction']) > 0
    d = coupon(top='D10*X150000Y235000D03*')
    row, = evaluate(d)['segments']
    assert row['restricted'] and not row['between'] and row['unnamed_fraction'] == 0
    d = coupon(top='D10*X150000Y240000D02*X150000Y235000D01*')
    segments = evaluate(d)['segments']
    assert math.isclose(sum(seg['length_mm'] for seg in segments), 6.)
    for row in segments:
        assert row['restricted'] and row['width_a_mm'] is None and row['nominal_width_a_mm'] == .2
    d = coupon()
    text = HOLE.replace('C0.50000','C0.10000').replace('12.00000Y22.00000','15.00000Y24.25000')
    d['drill'] = dict(name='via.drl', text=text, plated=True)
    row, = evaluate(d)['segments']
    assert row['restricted'] and any('钻孔' in reason for reason in row['reasons'])
    row, = evaluate(payload(), dict(CFG, reference='C'))['segments']
    assert row['restricted'] and row['width_a_mm'] is None and row['source_b']['kind'] == 'flash'
    print('PASS: plane notch, third and unnamed copper, branches, hole and pad rejection')


def bldc():
    path = Path(__file__).resolve().parents[1]/'fixtures/gerber/Gerber_无刷驱动_2026-12-25.zip'
    d = archive(path.read_bytes())
    board = geometry.build(d)
    for a, b, radius, expected, length in (('W', 'H_C', 1.5, 1.1059, 3.40839),
                                            ('W', '$1N3188', 10., 9.20951, 1.60001),
                                            ('U', 'U_AD', 1.5, 24.991314, None)):
        data = extract(d, board, dict(aggressor=a, victim=b, reference='GND', distance_mm=radius))
        json.dumps(data, allow_nan=False)
        assert abs(data['closest']['gap_mm'] - expected) < 1.e-6
        if length is None:
            assert data['grade'] == 'none' and data['closest']['source_b']['kind'] == 'flash'
            continue
        row, = data['segments']
        assert abs(row['length_mm'] - length) < 1.e-6
        assert row['nominal_width_a_mm'] == .381
        assert row['width_b_mm'] is None and row['source_b']['kind'] == 'region'
        assert data['grade'] == row['grade'] == 'geometry_only'
        if b == 'H_C':
            assert row['width_a_mm'] == .381
            assert abs(row['between']['GND']-.53605420) < 1.e-7
            assert row['reference_gap_coverage'] == 1. and not row['reference_continuous']
            assert row['branch_groups_a'] == [
                dict(pins=['C3_1', 'U1_12'], holes=0),
                dict(pins=['P7_1', 'Q5_3', 'Q6_4', 'R15_2'], holes=16)]
        else:
            assert row['between']['H_C'] > .79
    print('PASS: BLDC archive, three measured gaps, two parallel faces and W branch connectivity')


if __name__ == '__main__':
    synthetic()
    exclusions()
    bldc()
