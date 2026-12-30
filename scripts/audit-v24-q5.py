"""Compare the archived uniform Q5 square with frozen R9 or R10 native fields.

--input DIR contains registered-coarse and registered-fine. No solver import,
interpolation, temperature remapping across layers or search result is needed.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path
from zipfile import ZipFile

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
UNIFORM = ROOT/'docs/handoff/desktop/v24-uniform-cell.json'
UNIFORM_SHA = '2ee041e66d66f14f349ce0b5b5326bc7ab235c263fa31e46e2e6b6f233fe70c6'
SOLVER = '1072d97dfe66cac725d9c4a5519f9a7d3bc0aa3989a3a8f89e4f6503aa73fbcf'
CONDITIONS = '70726af766b39f850e43bfb19c77d5e178b5ae309f8120a238dae0cde96d2677'
# The R9 reports of run 52620945876 in turn bind the two full field archives.
R9 = {'coarse': '6a4b9800d65084daef496069727911d9f17a0bf757ff367314ce34ea6afdb1c0',
      'fine': '02c3b03bb1c6b7a8e174f958e729453b78f165a468ce3cb06804560966a334a9'}
R10 = dict(previous_comparison_sha256='2766a86040e8dd86b546d116f10526d553b1b7911aaee5a52cac9a330a71e6d4',
           mask_sha256='c1f52c304bc2e4ed042628b0e4a4d6564bcf592dcfd2211803f3e6e564127828',
           split_sha256='0a9220a1719c5188b282bd54e5da960550dd5b3bf7b737d77d4bc4f6d49ad78b')
BOX = [29300, 89000, 29400, 89100]  # µm, y upwards
AMPS = [0, 10, 35]


def check(ok, message):
    if not ok:
        raise ValueError(message)


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024**2), b''):
            h.update(chunk)
    return h.hexdigest()


def support(bounds, n):
    """Both registered meshes fully split this square. Prove an exact tiling.

    Each native integer unit is 100/n µm. Matching every expected rectangle
    rejects a duplicated cell replacing a missing one even with equal area.
    """
    x, y, u, v = [a*n//100 for a in BOX]
    ids = np.flatnonzero((bounds[:, 0] < u) & (bounds[:, 1] < v) &
                         (bounds[:, 2] > x) & (bounds[:, 3] > y))
    expected = {(i, j, i+1, j+1) for i in range(x, u) for j in range(y, v)}
    check(len(ids) == n*n and set(map(tuple, bounds[ids])) == expected,
          'Missing, repeated or misaligned Q5 support')
    return ids


def samples(z, name, count, ids, trials):
    """Stream one FP64 plane at a time. Only L1 over the footprint survives."""
    shape = (4, count) if trials == 1 else (trials, 4, count)
    with z.open(name+'.npy') as stream:
        check(np.lib.format.read_magic(stream) == (1, 0)
              and np.lib.format.read_array_header_1_0(stream) == (shape, False, np.dtype('<f8')),
              'Unexpected native array layout: '+name)
        rows = []
        for plane in range(trials*4):
            values = np.frombuffer(stream.read(8*count), dtype='<f8')
            check(len(values) == count, 'Truncated native plane')
            if plane % 4 == 0:
                rows.append(values[ids])
            del values
        check(not stream.read(1), 'Trailing native data')
    a = np.asarray(rows)
    check(np.isfinite(a).all() and a.min() >= 0, 'Invalid local '+name)
    return a


def lane(root, kind, old):
    folder = root/('registered-'+kind)
    raw = (folder/'report.json').read_bytes()
    report_sha = hashlib.sha256(raw).hexdigest()
    row = json.loads(raw)
    origin = row['lineage']
    case = origin['round']
    if case == 9:
        check(report_sha == R9[kind], 'Unexpected R9 report')
    else:
        check(case == 10 and all(origin[k] == v for k, v in R10.items())
              and all(row[k] == R10[k] for k in ('mask_sha256', 'split_sha256')),
              'Expected the frozen R10 geometry')
    n = 4 if kind == 'coarse' else 8
    count = {9: 284383, 10: 285312}[case]*(n//4)**2
    physical = json.dumps(row['conditions'], sort_keys=True, separators=(',', ':')).encode()
    check(row['solver_sha256'] == SOLVER and hashlib.sha256(physical).hexdigest() == CONDITIONS
          and all(row[k] == old[k] for k in ('board_sha256', 'thermal_sha256'))
          and row['grid'] == kind and row['control_volumes'] == count and row['layers'] == 4
          and row['bounds_unit_mm'] == .1/n and row['order'] == 'trial,layer,native_cell'
          and row['status'] == 'complete' and row['formal_pass'] is row['ampacity_verified'] is False
          and [t['current_A'] for t in row['trials']] == AMPS
          and all(t['status'] == 'converged' for t in row['trials']), 'Incompatible fixed trial')
    path = folder/'fields.npz'
    sha = digest(path)
    check(sha == row['fields_sha256'] and (folder/'SHA256SUMS.txt').read_text('ascii') ==
          f'{report_sha}  report.json\n{sha}  fields.npz\n', 'Archive digest mismatch')
    with ZipFile(path) as z:
        check(sorted(z.namelist()) == ['bounds.npy', 'joule_W.npy', 'mos_W.npy', 'parent.npy', 'rise_K.npy']
              and sum(f.file_size for f in z.infolist()) <= count*244+4096, 'Wrong field archive')
        with z.open('bounds.npy') as stream:
            check(np.lib.format.read_magic(stream) == (1, 0)
                  and np.lib.format.read_array_header_1_0(stream) == ((count, 4), False, np.dtype('<i4')),
                  'Unexpected bounds layout')
            bounds = np.frombuffer(stream.read(16*count), dtype='<i4').reshape(count, 4)
            check(not stream.read(1), 'Trailing bounds')
            ids = support(bounds, n)
            del bounds
        power = math.fsum(samples(z, 'mos_W', count, ids, 1)[0])
        check(abs(power-old['mos_W']['coarse']) <= 1.e-12
              and not samples(z, 'joule_W', count, ids, 3).any(), 'Local power differs')
        rises = samples(z, 'rise_K', count, ids, 3)
    means = [row['conditions']['ambient'] + math.fsum(a)/len(ids) for a in rises]
    evidence = dict(report_sha256=report_sha, fields_sha256=sha, cells=len(ids), pitch_um=100/n,
                    area_um2=10000, mos_W=power, joule_W=0.)
    return (origin, row['versions']), means, evidence


def audit(root):
    raw = UNIFORM.read_bytes().replace(b'\r\n', b'\n')
    check(hashlib.sha256(raw).hexdigest() == UNIFORM_SHA, 'Changed uniform reference')
    old = json.loads(raw)
    check(old['bounds_xyxy_um'] == BOX and old['layer'] == 1
          and [r['current_A'] for r in old['trials']] == AMPS
          and digest(ROOT/'fixtures/gerber/Gerber_无刷驱动_2026-12-25.zip') == old['board_sha256'],
          'Different board or footprint')
    origin, a, coarse = lane(root, 'coarse', old)
    other, b, fine = lane(root, 'fine', old)
    check(origin == other, 'Mixed rounds or producer versions')
    rows = [dict(current_A=t['current_A'], uniform100_C=t['coarse_C'], uniform50_C=t['fine_mean_C'],
                 coarse_C=x, fine_C=y, coarse_minus_fine_K=x-y, fine_minus_uniform50_K=y-t['fine_mean_C'],
                 fine_minus_uniform100_K=y-t['coarse_C']) for x, y, t in zip(a, b, old['trials'], strict=True)]
    return dict(status='diagnostic_only', formal_pass=False, ampacity_verified=False,
                scope='One L1 square. Distinct whole-board grids. No uniform convergence inference.',
                board_sha256=old['board_sha256'], thermal_sha256=old['thermal_sha256'],
                uniform_cell_sha256_lf=UNIFORM_SHA, round=origin[0]['round'], layer=1, bounds_xyxy_um=BOX,
                coarse=coarse, fine=fine, trials=rows)


def self_test():
    for n in (4, 8):
        x, y = [a*n//100 for a in BOX[:2]]
        boxes = np.array([[x+i, y+j, x+i+1, y+j+1] for i, j in np.ndindex(n, n)], dtype=np.int32)
        boxes = np.vstack(([x-1, y, x, y+1], boxes[::-1]))
        check(np.array_equal(support(boxes, n), np.arange(1, n*n+1)), 'Wrong boundary inclusion')
        boxes[1] = boxes[2]
        try:
            support(boxes, n)
        except ValueError:
            continue
        raise AssertionError('Accepted duplicate and missing cells')
    print('PASS both pitches, edge exclusion, reordered cells and overlap rejection')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path)
    parser.add_argument('--out', type=Path)
    parser.add_argument('--self-test', action='store_true')
    args = parser.parse_args()
    if args.self_test and not (args.input or args.out):
        self_test()
    elif not args.self_test and args.input and args.out and not args.out.exists():
        result = audit(args.input)
        with args.out.open('x', encoding='utf-8') as out:
            json.dump(result, out, indent=2, allow_nan=False)
            out.write('\n')
        for row in result['trials']:
            print(row['current_A'], 'A, nested fine minus uniform 50 µm', row['fine_minus_uniform50_K'], 'K')
    else:
        parser.error('Use --self-test or --input DIR --out NEW.json')
