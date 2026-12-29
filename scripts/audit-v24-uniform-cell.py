"""Recheck the L1 Q5 maximum in Windows run 52598887450 without a solve.

--source SNAPSHOT --input ARTIFACTS --out NEW.json
SNAPSHOT is 8fc1fa3 with solver and fixtures/gerber. ARTIFACTS contains
v24-compact-100 and v24-compact-50 with the original three files each.
--source SNAPSHOT --self-test uses synthetic fields only.
"""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

PIN = '8fc1fa39cd9179dc852fda014e8342e5ca388389'
SOLVER = 'e7ecc799b221f6cb9e433abbaf837b5366aa6841d23af4ee6910dd13162e9e3e'
# SHA256SUMS.txt digests and independent comparison in docs/handoff/desktop/v24-uniform-50.json.
MANIFESTS = {100: '64d6f7cc0c096d2f0902741744bae298b0487856e05d23f52a0ec25a841e1ef4',
             50: '7ba14511aaa4bb8229465226dec90a76ae743dbc650182a33f6e977a474dbff5'}
MAXIMA = {0: 3.1020547865101946, 10: 3.2455547409161767, 35: 5.167396277570234}
X, Y = 29300, 89000  # Lower left in micrometres from the board's bottom left.


def pin(root):
    global uniform, compare, windows, require
    h = hashlib.sha256()
    for p in sorted((root/'solver').rglob('*.py')):
        h.update(p.relative_to(root).as_posix().encode())
        h.update(p.read_bytes().replace(b'\r\n', b'\n'))
    if h.hexdigest() != SOLVER:
        raise ValueError('Expected solver from '+PIN)
    sys.path.insert(0, str(root/'solver'))
    import verify_v24_uniform as uniform
    import verify_v24_uniform_compare as compare
    import verify_v24_windows as windows
    from verify_v24_accuracy import require
    require(uniform.v24.solver_digest() == SOLVER and uniform.digest(windows.BOARD) == uniform.v24.BOARD_SHA,
            'Unexpected imported solver or public board')


def lane(root, pitch):
    folder = root/f'v24-compact-{pitch}'
    require(uniform.digest(folder/'SHA256SUMS.txt') == MANIFESTS[pitch], 'Wrong Windows artifact')
    # read_case checks both files, cold trials, layout, FP64, projection, PCG and endpoint audits.
    row, a = uniform.read_case(folder, pitch)
    shape = row['shape']
    require([t['current_A'] for t in row['trials']] == list(MAXIMA)
            and row['order'] == 'trial,layer,y-up,x-fast' and row['layers'] == 4, 'Wrong trials or layout')
    compare._check_heat(a['mos_W'].reshape(4, *shape), row['conditions']['sources'], pitch)
    temp = a['rise_K'].reshape(3, 4, *shape)
    n = 100//pitch
    ys, xs = slice(Y//pitch, Y//pitch+n), slice(X//pitch, X//pitch+n)
    mos = a['mos_W'].reshape(4, *shape)[0, ys, xs].copy()
    joule = a['joule_W'].reshape(temp.shape)[:, 0, ys, xs].copy()
    require(not a['joule_W'][0].any(), 'Nonzero Joule heating at 0 A')
    return row, temp, mos, joule


def coverage(raw, x, y):
    # The archived raster starts at the top. Thermal fields start at the bottom.
    tile = raw[::-1][y:y+4, x:x+4]
    require(tile.shape == (4, 4) and tile.dtype == np.uint8, 'Missing 25 um coverage')
    return dict(raw_25um_uint8=tile.tolist(), coarse_fraction=float(tile.mean()/255),
                fine_fraction=(tile.reshape(2, 2, 2, 2).mean((1, 3))/255).tolist())


def artwork(sources):
    with np.load(windows.FIXTURE, allow_pickle=False) as data:
        windows.verify_inputs(data)
        x0, y0, dx, dy, w, h = data['Q5_box']
        raw = data['Q5_raw']
    (q5,) = [row for row in sources if row[0] == 'Q5']
    _, layer, cx, cy, width, height, watts = q5
    edge = cy+height/2
    require(layer == 1 and watts == 1 and raw.shape == (4, 240, 240)
            and np.allclose([x0+dx, y0+dy, w, h], [cx, cy, width, height], rtol=0., atol=1.e-12)
            and cx-width/2 < X/1000 < (X+100)/1000 < cx+width/2
            and Y/1000 < edge < (Y+100)/1000, 'Q5 window or source edge mismatch')
    x, y = (X-x0*1000)/25, (Y-y0*1000)/25
    require(x == int(x) and y == int(y) and min(x, y) >= 0, 'Misaligned raw pixels')
    return dict(window_sha256=windows.DIGEST, top_edge_mm=edge, **coverage(raw[0], int(x), int(y)))


def worst(a, b, ambient):
    # Retain the producer's area weights and first-maximum tie order across all layers.
    return max((compare._worst(local, mean, abs(local-mean), k, i, 100, ambient)
                for k, i, local, mean in compare._blocks(a, b, 100, 50)), key=lambda r: r['maximum_K'])


def watts(a, b):
    p, q = float(a.sum()), float(b.sum())
    return dict(coarse=p, fine=b.tolist(), fine_sum=q, signed=p-q)


def audit(root):
    a, left, mos_a, ja = lane(root, 100)
    b, right, mos_b, jb = lane(root, 50)
    require(all(a[k] == b[k] for k in ('conditions', 'thermal_sha256', 'dc_sha256', 'via_geometry_sha256',
                                         'via_rim_sha256', 'request_sha256')), 'Incompatible physical inputs')
    ambient = a['conditions']['ambient']
    source = watts(mos_a, mos_b)
    require(abs(source['signed']) <= uniform.GATES['projection_W'], 'Different local MOS input')
    trials = []
    for i, (current, expected) in enumerate(MAXIMA.items()):
        r = worst(left[i], right[i], ambient)
        fine = right[i, 0, Y//50:Y//50+2, X//50:X//50+2]+ambient
        require(r['worst_at'] == compare._location(0, Y//100, X//100, 100)
                and r['signed_K'] == -expected and abs(fine.mean()-r['fine_mean_C']) < 1.e-12,
                'Changed maximum, sign, layer or child location')
        trials.append(dict(**r, current_A=current, fine_C=fine.tolist(), joule_W=watts(ja[i], jb[i])))
    zero, _, high = trials
    diff = np.array(high['fine_C'])-zero['fine_C']
    change = dict(coarse_K=high['coarse_C']-zero['coarse_C'], fine_K=diff.tolist(), fine_mean_K=float(diff.mean()),
                  signed_gap_K=high['signed_K']-zero['signed_K'], absolute_gap_K=high['maximum_K']-zero['maximum_K'])
    require(abs(change['coarse_K']-change['fine_mean_K']-change['signed_gap_K']) < 1.e-12, 'Inconsistent changes')
    return dict(status='diagnostic_only', formal_pass=False, ampacity_verified=False, reference_stable=None,
                run=52598887450, commit=PIN, solver_sha256=SOLVER, manifest_sha256=MANIFESTS,
                board_sha256=a['board_sha256'], thermal_sha256=a['thermal_sha256'], layer=1,
                bounds_xyxy_um=[X, Y, X+100, Y+100], Q5=artwork(a['conditions']['sources']), mos_W=source,
                trials=trials, change_35A_minus_0A=change,
                order='Rows increase in y from bottom, columns in x from left. Coverage bytes range from 0 to 255.',
                scope='L1 coarse minus four-child mean for K and sum for W. Current changes include thermal '
                      'feedback and do not isolate a cause. No window temperatures enter this comparison.')


def self_test():
    raw = np.arange(24, dtype=np.uint8).reshape(4, 6)
    tile = coverage(raw, 1, 0)
    np.testing.assert_array_equal(tile['raw_25um_uint8'][0], [19, 20, 21, 22])
    np.testing.assert_allclose(tile['fine_fraction'], np.array([[16.5, 18.5], [4.5, 6.5]])/255)
    a, b = np.zeros((2, 3, 3)), np.zeros((2, 6, 6))
    b[1, 4:, 2:4] = [[1, 2], [3, 4]]
    r = worst(a, b, 25.)
    require(r['worst_at'] == dict(layer=2, x_mm=.15, y_mm=.25) and r['signed_K'] == -2.5
            and watts(np.array([9.]), b[1, 4:, 2:4])['signed'] == -1., 'Bad native temperatures or watts')
    print('PASS y-up copper, native maximum, area mean and watt sum')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source', type=Path, required=True)
    p.add_argument('--input', type=Path)
    p.add_argument('--out', type=Path)
    p.add_argument('--self-test', action='store_true')
    args = p.parse_args()
    pin(args.source.resolve())
    if args.self_test and not (args.input or args.out):
        return self_test()
    if args.self_test or not args.input or not args.out or args.out.exists():
        p.error('Specify --source with --self-test or with --input and a new --out file')
    report = audit(args.input)
    with args.out.open('x', encoding='utf8') as f:
        json.dump(report, f, indent=2, allow_nan=False)
        f.write('\n')
    print(report['change_35A_minus_0A'])


if __name__ == '__main__':
    main()
