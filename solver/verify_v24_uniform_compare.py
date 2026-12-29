"""Diagnostic comparison of three immutable V24 uniform-grid artifacts.

Compare copper temperatures at their native maxima and over equal areas. A
piecewise constant reconstruction is used for partial cells. No grid is a
certified reference, and this is not an ampacity search.
"""
import argparse
from itertools import combinations
import json
import math
from pathlib import Path
import re
import sys
from zipfile import BadZipFile

import numpy as np

from verify_v24_accuracy import GATES, Unverified, require

PITCHES = (250, 125, 100)
FINE_PAIR = (100, 50)
CURRENTS = (0, 10, 35)
# Bounds of verify_v24_patch's 6 mm window and the historical 0.50 mm
# control volume at (44.75, 50.25) in verify_v24_q3_mechanism, in microns.
Q3_WINDOW = (40500, 46500, 46500, 52500)
Q3_CELL = (44500, 50000, 45000, 50500)


def _axis(n, m, coarse, fine):
    """Split each target interval at every intersecting source boundary."""
    require(n*coarse == m*fine and coarse > fine > 0, 'Different physical extents or reversed pitch')
    edges = np.union1d(np.arange(n+1)*coarse, np.arange(m+1)*fine)
    source = edges[:-1] // fine
    length = np.diff(edges)
    start = np.flatnonzero(edges % coarse == 0)
    require(len(start) == n+1 and np.all(np.add.reduceat(length, start[:-1]) == coarse)
            and np.all(np.bincount(source, weights=length) == fine), 'Nonconservative overlap')
    return source, length, start


def _blocks(a, b, coarse, fine, rows=64):
    """Yield one coarse layer strip and the matching mean of fine cells."""
    require(a.ndim == b.ndim == 3 and a.shape[0] == b.shape[0] > 0, 'Different copper layers')
    ys, dy, iy = _axis(a.shape[1], b.shape[1], coarse, fine)
    xs, dx, ix = _axis(a.shape[2], b.shape[2], coarse, fine)
    for k in range(len(a)):
        for i in range(0, a.shape[1], rows):
            stop = min(i+rows, a.shape[1])
            seg = slice(iy[i], iy[stop])
            vertical = np.add.reduceat(b[k, ys[seg]] * dy[seg, None], iy[i:stop]-iy[i], axis=0)
            projected = np.add.reduceat(vertical[:, xs] * dx, ix[:-1], axis=1)
            projected /= coarse**2
            yield k, i, a[k, i:stop], projected


class _Tail:
    """Exact linear P95. Discard only samples below the final lower rank."""
    def __init__(self, n):
        lower, self.fraction = divmod(95*(n-1), 100)
        self.keep = n-lower
        self.remaining = n
        self.values = np.empty(0, dtype=np.float64)

    def add(self, block):
        self.remaining -= block.size
        data = np.concatenate((self.values, block.ravel()))
        cut = max(0, data.size-self.keep)
        if cut:
            data.partition(cut)
        self.values = data[cut:]

    def p95(self):
        require(self.remaining == 0 and self.values.size == self.keep, 'Incomplete sample count')
        if not self.fraction:
            return float(self.values.min())
        self.values.partition(1)
        x, y = self.values[:2]
        return float(x+(y-x)*self.fraction/100)


def _location(k, y, x, pitch):
    return dict(layer=int(k)+1, x_mm=(int(x)+.5)*pitch/1000, y_mm=(int(y)+.5)*pitch/1000)


def _peak(field, pitch, ambient, x0=0, y0=0, layer0=0):
    k, y, x = np.unravel_index(field.argmax(), field.shape)
    return dict(_location(k+layer0, y+y0, x+x0, pitch), temperature_C=ambient+float(field[k, y, x]))


def _native(a, b):
    dx = b['x_mm']-a['x_mm']
    dy = b['y_mm']-a['y_mm']
    return dict(coarse=a, fine=b, native_peak_K=abs(a['temperature_C']-b['temperature_C']),
                dx_mm=dx, dy_mm=dy, distance_xy_mm=math.hypot(dx, dy))


def _worst(a, mean, mag, k, y0, pitch, ambient, x0=0):
    y, x = np.unravel_index(mag.argmax(), mag.shape)
    return dict(maximum_K=float(mag[y, x]), signed_K=float(a[y, x]-mean[y, x]),
                coarse_C=ambient+float(a[y, x]), fine_mean_C=ambient+float(mean[y, x]),
                worst_at=_location(k, y+y0, x+x0, pitch))


def _region(a, b, coarse, fine, ambient, bounds):
    """Both historical Q3 boxes align with all three lattices."""
    def cut(field, pitch):
        require(all(t % pitch == 0 for t in bounds), 'Misaligned diagnostic window')
        x0, y0, x1, y1 = (t//pitch for t in bounds)
        require(0 <= x0 < x1 <= field.shape[2] and 0 <= y0 < y1 <= field.shape[1],
                'Diagnostic window outside board')
        sub = field[:, y0:y1, x0:x1]
        return sub, _peak(sub, pitch, ambient, x0, y0)
    left, peak_a = cut(a, coarse)
    right, peak_b = cut(b, fine)
    x0, y0 = bounds[0]//coarse, bounds[1]//coarse
    layers, values = [], []
    for k, _, local, mean in _blocks(left, right, coarse, fine, rows=left.shape[1]):
        mag = np.abs(local-mean)
        values.append(mag)
        layers.append(dict(_worst(local, mean, mag, k, y0, coarse, ambient, x0),
                           layer=k+1, samples=local.size, p95_K=float(np.percentile(mag, 95)),
                           coarse_area_mean_C=ambient+float(local.mean()),
                           fine_area_mean_C=ambient+float(right[k].mean()),
                           mean_signed_K=float(local.mean()-right[k].mean())))
    worst = max(layers, key=lambda r: r['maximum_K'])
    return dict(bounds_xyxy_um=list(bounds), samples=left.size, layers=layers,
                maximum_K=worst['maximum_K'], worst_at=worst['worst_at'],
                p95_K=float(np.percentile(values, 95)), native_hotspot=_native(peak_a, peak_b))


def compare_fields(a, b, coarse, fine, ambient, *, tiny=False):
    total = _Tail(a.size)
    layers = []
    for k, i, local, mean in _blocks(a, b, coarse, fine):
        if i == 0:
            count = a[k].size
            tail = _Tail(count)
            row = dict(layer=k+1, samples=count, maximum_K=-1., above_1K=0,
                       native_hotspot=_native(_peak(a[k:k+1], coarse, ambient, layer0=k),
                                              _peak(b[k:k+1], fine, ambient, layer0=k)))
            layers.append(row)
        mag = np.abs(local-mean)
        require(np.isfinite(mag).all(), 'Invalid temperature difference')
        total.add(mag)
        tail.add(mag)
        row['above_1K'] += int(np.count_nonzero(mag > 1.))
        if mag.max() > row['maximum_K']:
            row.update(_worst(local, mean, mag, k, i, coarse, ambient))
        if i+len(local) == len(a[k]):
            row['p95_K'] = tail.p95()
    worst = max(layers, key=lambda r: r['maximum_K'])
    native = _native(_peak(a, coarse, ambient), _peak(b, fine, ambient))
    result = dict(coarse_um=coarse, fine_um=fine, samples=a.size, fine_samples=b.size,
                  maximum_K=worst['maximum_K'], signed_K=worst['signed_K'],
                  worst_at=worst['worst_at'], p95_K=total.p95(), layers=layers,
                  above_1K=sum(row['above_1K'] for row in layers),
                  native_peak_K=native['native_peak_K'], native_hotspot=native)
    if not tiny:
        result.update(q3_window=_region(a, b, coarse, fine, ambient, Q3_WINDOW),
                      q3_historical_cell=_region(a, b, coarse, fine, ambient, Q3_CELL))
    return result


def _focus(field, pitch, layer, box, ambient):
    """Mean over a fixed physical box, including fractions of edge cells."""
    def cut(lo, hi, n):
        first, last = lo//pitch, (hi+pitch-1)//pitch
        require(0 <= first < last <= n, 'Focus cell outside board')
        edges = np.arange(first, last)*pitch
        return slice(first, last), np.minimum(hi, edges+pitch)-np.maximum(lo, edges)
    x, dx = cut(box[0], box[2], field.shape[2])
    y, dy = cut(box[1], box[3], field.shape[1])
    area = np.outer(dy, dx)
    require(area.sum() == (box[2]-box[0])*(box[3]-box[1]) and area.min() > 0, 'Incomplete focus cell')
    values = field[layer-1, y, x]
    return dict(pitch_um=pitch, samples=values.size, mean_C=ambient+float(np.average(values, weights=area)),
                min_C=ambient+float(values.min()), max_C=ambient+float(values.max()))


def _check_layout(fields, shape, pitch):
    """All coordinates are XYXY in units of 25 um, from bottom left."""
    ny, nx = shape
    bounds, parent = fields['bounds'], fields['parent']
    require(bounds.shape == (ny*nx, 4) and parent.shape == (ny*nx,) and bounds.dtype.kind in 'iu'
            and parent.dtype.kind in 'iu' and pitch in (*PITCHES, 50)
            and nx*pitch % 500 == ny*pitch % 500 == 0,
            'Invalid grid layout or pitch')
    step, macro_width = pitch//25, nx*pitch//500
    x = np.arange(nx)*step
    for i in range(0, ny, 64):
        j = min(ny, i+64)
        y = np.arange(i, j)[:, None]*step
        block = bounds[i*nx:j*nx].reshape(j-i, nx, 4)
        require(np.all(block[..., 0] == x) and np.all(block[..., 1] == y)
                and np.all(block[..., 2] == x+step) and np.all(block[..., 3] == y+step)
                and np.array_equal(parent[i*nx:j*nx].reshape(j-i, nx), y//20*macro_width+x//20),
                'Misplaced, missing or reordered uniform control volumes')


def _check_heat(source, rows, pitch):
    """Reconstruct each fixed rectangular load without using the FVM ports."""
    _, ny, nx = source.shape
    x, y = (np.arange(n)*pitch/1000 for n in (nx, ny))
    def length(edges, center, span):
        return np.maximum(0., np.minimum(edges+pitch/1000, center+span/2)-np.maximum(edges, center-span/2))
    parts = [(k-1, length(x, cx, w), length(y, cy, h), watts/(w*h))
             for _, k, cx, cy, w, h, watts in rows]
    for k, plane in enumerate(source):
        for i in range(0, ny, 64):
            local = plane[i:i+64]
            expected = np.zeros_like(local)
            for layer, dx, dy, density in parts:
                if layer == k and dy[i:i+64].any():
                    expected += density*np.outer(dy[i:i+64], dx)
            require(np.max(np.abs(local-expected)) <= GATES['projection_W'], 'Misplaced fixed power')


def _load(folder, pitch, *, tiny):
    from stage_archive import fingerprint

    names = ('report.json', 'fields.npz', 'SHA256SUMS.txt')
    require(all((folder/name).is_file() and not (folder/name).is_symlink() for name in names),
            f'Missing or linked files in {pitch} um artifact')
    from verify_v24_uniform import read_case
    # The producer checks both SHA entries, request identity and solve audits.
    # Rehash after loading so the provenance matches the files actually read.
    digests = {name: fingerprint(folder/name) for name in names}
    report, fields = read_case(folder, pitch, tiny=tiny)
    require(all(fingerprint(folder/name) == digests[name] for name in names), 'Artifact changed during read')
    for key in ('thermal_sha256', 'dc_sha256', 'via_rim_sha256', 'block_rim_sha256', 'via_geometry_sha256'):
        require(re.fullmatch('[a-f0-9]{64}', report[key]), f'Invalid {key}')
    condition = report['conditions']
    board = (8000, 4000, 2) if tiny else (100000, 100000, 4)
    width, height, layers = board
    ny, nx = height//pitch, width//pitch
    require((condition['width']*1000, condition['height']*1000, len(condition['cu'])) == board
            and report['pitch_um'] == pitch and report['shape'] == [ny, nx]
            and report['order'] == 'trial,layer,y-up,x-fast' and report['parent_pitch_mm'] == .5
            and report['method'] == 'ambient_cold_start' and report['model'] == 'block_fvm_uniform'
            and report['formal_pass'] is False and report['ampacity_verified'] is False
            and report['control_volumes'] == nx*ny and report['layers'] == layers
            and report['rows'] == report['stack_layers']*ny*nx
            and math.isfinite(report['capacity_J_K']) and report['capacity_J_K'] > 0
            and [r['current_A'] for r in report['trials']] == list(CURRENTS),
            'Wrong board, dimensions, trials, capacity or acceptance claims')
    _check_layout(fields, (ny, nx), pitch)
    rises, power, source = (fields[k] for k in ('rise_K', 'joule_W', 'mos_W'))
    require(rises.shape == power.shape == (len(CURRENTS), layers, ny*nx) and source.shape == (layers, ny*nx)
            and all(f.dtype == np.float64 and f.flags.c_contiguous for f in (rises, power, source)),
            'Wrong copper sample count, precision or ordering')
    require(abs(float(source.sum())-report['sources_W']) <= GATES['projection_W'], 'Fixed heat input differs')
    _check_heat(source.reshape(layers, ny, nx), condition['sources'], pitch)
    temperatures = rises.reshape(len(CURRENTS), layers, ny, nx)
    # read_case validates the recorded hotspot against the native field.
    # A tied maximum can be visited first in a different linear solver order.
    return report, temperatures, digests


def study(folders, *, tiny=False):
    """Keep only the native temperature fields between artifact reads."""
    pitches = tuple(sorted(folders, reverse=True))
    require(pitches in (PITCHES, FINE_PAIR), 'Expected the three original grids or the 100/50 um pair')
    reports, fields, hashes = {}, {}, {}
    shared = ('solver_sha256', 'request_sha256', 'board_sha256', 'conditions', 'thermal_sha256', 'thermal_topology',
              'via_rim_sha256', 'via_geometry_sha256', 'block_rim_sha256', 'heater_rim_changes',
              'dc_sha256', 'dc_topology', 'dc_nodes', 'dc_branches',
              'thermal_pixel_mm', 'dc_pixel_mm', 'sources_W', 'stack_layers')
    for pitch in pitches:
        report, fields[pitch], hashes[str(pitch)] = _load(folders[pitch], pitch, tiny=tiny)
        reports[pitch] = report
        first = reports[pitches[0]]
        for key in shared:
            require(report[key] == first[key], f'Different {key} at {pitch} um')
    ambient = first['conditions']['ambient']
    comparisons, focus_cells = [], []
    for index, current in enumerate(CURRENTS):
        sites = {} if tiny else {'historical_Q3': (1, Q3_CELL)}
        for coarse, fine in combinations(pitches, 2):
            a, b = reports[coarse], reports[fine]
            capacity = abs(a['capacity_J_K']/b['capacity_J_K']-1.)
            require(capacity <= GATES['capacity_relative'], 'Heat capacity changed across grids')
            result = compare_fields(fields[coarse][index], fields[fine][index], coarse, fine, ambient, tiny=tiny)
            trial_a, trial_b = a['trials'][index], b['trials'][index]
            result.update(current_A=current, capacity_relative=capacity,
                          copper_delta_W=trial_a['copper_W']-trial_b['copper_W'],
                          drop_delta_mV=trial_a['drop_mV']-trial_b['drop_mV'])
            comparisons.append(result)
            spot = result['worst_at']
            x, y = (round(spot[axis]*1000-coarse/2) for axis in ('x_mm', 'y_mm'))
            sites[f'worst_{coarse}_{fine}'] = (spot['layer'], (x, y, x+coarse, y+coarse))
        for name, (layer, box) in sites.items():
            focus_cells.append(dict(current_A=current, site=name, layer=layer, bounds_xyxy_um=list(box),
                                    grids=[_focus(fields[p][index], p, layer, box, ambient) for p in pitches]))
    return dict(status='diagnostic_only', formal_pass=False, ampacity_verified=False, reference_stable=None,
                method='Coarse minus area-mean fine, piecewise constant per cell. No grid is ground truth.',
                percentile='Linear P95 of absolute differences over all equal-area target copper samples.',
                coordinates='Bottom-left origin in mm, layer 1 is top. Boxes use integer micrometres. '
                            'Ties use the first maximum in layer, y, x order.',
                solver_sha256=first['solver_sha256'], request_sha256=first['request_sha256'],
                board_sha256=first['board_sha256'],
                thermal_sha256=first['thermal_sha256'], dc_sha256=first['dc_sha256'],
                via_rim_sha256=first['via_rim_sha256'], via_geometry_sha256=first['via_geometry_sha256'],
                block_rim_sha256=first['block_rim_sha256'], heater_rim_changes=first['heater_rim_changes'],
                scope='Uniform grids only. Older block studies may use different heater and via contacts.',
                ambient_C=ambient, sources_W=first['sources_W'],
                artifact_sha256=hashes, capacity_J_K={str(p): reports[p]['capacity_J_K'] for p in pitches},
                comparisons=comparisons, focus_cells=focus_cells)


def self_test():
    """Compare fractional overlaps to an independent 25 um raster on tiny fields."""
    from tempfile import TemporaryDirectory
    from verify_v24_uniform import run, checksums

    rng = np.random.default_rng(623)
    for coarse, fine in combinations(PITCHES, 2):
        a = rng.normal(size=(4, 9000//coarse, 1500//coarse))
        b = rng.normal(size=(4, 9000//fine, 1500//fine))
        scale = fine//25
        raster = b.repeat(scale, 1).repeat(scale, 2)
        factor = coarse//25
        expected = raster.reshape(4, a.shape[1], factor, a.shape[2], factor).mean(axis=(2, 4))
        delta = a-expected
        worst = np.unravel_index(abs(delta).argmax(), a.shape)
        result = compare_fields(a, b, coarse, fine, 25., tiny=True)
        require(result['samples'] == a.size and result['worst_at'] == _location(*worst, coarse),
                'Wrong sample count or coordinates')
        np.testing.assert_allclose(result['signed_K'], delta[worst], atol=1e-14)
        np.testing.assert_allclose(result['p95_K'], np.percentile(abs(delta), 95), atol=1e-14)
        np.testing.assert_allclose(result['native_peak_K'], abs(a.max()-b.max()), atol=1e-14)
        for row, values in zip(result['layers'], delta, strict=True):
            np.testing.assert_allclose([row['maximum_K'], row['p95_K']],
                                       [abs(values).max(), np.percentile(abs(values), 95)], atol=1e-14)
        for k, i, local, mean in _blocks(a, b, coarse, fine, rows=3):
            np.testing.assert_allclose(mean, expected[k, i:i+len(local)], atol=1e-14)
        region = _region(a, b, coarse, fine, 25., (500, 500, 1000, 1000))
        np.testing.assert_allclose(region['layers'][0]['fine_area_mean_C'],
                                   25.+raster[0, 20:40, 20:40].mean())
        sample = _focus(b, fine, 2, (25, 75, 275, 325), 25.)
        np.testing.assert_allclose(sample['mean_C'], 25.+raster[1, 3:13, 1:11].mean())
        json.dumps(result, allow_nan=False)
    fixture = dict(bounds=np.array([[0, 0, 10, 10], [10, 0, 20, 10], [0, 10, 10, 20], [10, 10, 20, 20]]),
                   parent=np.zeros(4, dtype=np.int32))
    _check_layout(fixture, (2, 2), 250)
    for bad in (dict(fixture, bounds=fixture['bounds'][::-1]), dict(fixture, parent=np.arange(4))):
        try:
            _check_layout(bad, (2, 2), 250)
        except Unverified:
            continue
        raise AssertionError('Incorrect coordinates or parent map accepted')
    print('PASS integer and fractional overlap, strip boundaries, native peaks, focus cells and exact P95')

    with TemporaryDirectory() as root:
        folders = {p: Path(root)/str(p) for p in PITCHES}
        for pitch, folder in folders.items():
            run(folder, pitch, current=35., tiny=True)
        result = study(folders, tiny=True)
        fine = {100: folders[100], 50: Path(root)/'50'}
        run(fine[50], 50, current=35., tiny=True)
        pair = study(fine, tiny=True)
        require(len(pair['comparisons']) == 3 and pair['formal_pass'] is False
                and tuple(pair['capacity_J_K']) == ('100', '50'), 'Wrong uniform comparison pair')
        require(len(result['comparisons']) == 9 and result['status'] == 'diagnostic_only'
                and not result['formal_pass'] and not result['ampacity_verified'], 'Wrong diagnostic scope')
        json.dumps(result, allow_nan=False)
        # Change geometry provenance, first with a stale SHA then with a
        # consistent manifest. Neither may be paired with the other grids.
        folder = folders[125]
        path = folder/'report.json'
        report = json.loads(path.read_bytes())
        report['via_geometry_sha256'] = '0'*64
        path.write_text(json.dumps(report), encoding='utf8')
        for rehash in (False, True):
            if rehash:
                (folder/'SHA256SUMS.txt').write_bytes(checksums(folder).encode('ascii'))
            try:
                study(folders, tiny=True)
            except Unverified:
                continue
            raise AssertionError('Damaged or incompatible grid accepted')
    print('PASS twelve tiny artifact comparisons and rejection of stale SHA and inconsistent geometry')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for pitch in (*PITCHES, 50):
        parser.add_argument(f'--uniform-{pitch}', type=Path, metavar='DIR')
    parser.add_argument('--report', type=Path)
    parser.add_argument('--self-test', action='store_true')
    args = parser.parse_args()
    folders = {p: path for p in (*PITCHES, 50) if (path := getattr(args, f'uniform_{p}'))}
    if args.self_test:
        if args.report or any(folders.values()):
            parser.error('--self-test takes no input or output files')
        self_test()
        return 0
    target = args.report
    if not target or tuple(folders) not in (PITCHES, FINE_PAIR):
        parser.error('Supply grids 250/125/100 or 100/50 and a new --report path')
    if target.exists() or any(target.resolve().is_relative_to(d.resolve()) for d in folders.values()):
        parser.error('The report must be a new file outside the input directories')
    try:
        result = study(folders)
        payload = json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False)
    except (Unverified, BadZipFile, EOFError, ValueError, KeyError, TypeError, IndexError, OSError, MemoryError) as exc:
        result = dict(status='unverified', formal_pass=False, ampacity_verified=False,
                      reference_stable=None, reason=str(exc) or type(exc).__name__)
        payload = json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False)
    with target.open('x', encoding='utf8') as out:
        out.write(payload+'\n')
    print(result['status'], result.get('reason', ''), target)
    return 0 if result['status'] == 'diagnostic_only' else 2


if __name__ == '__main__':
    sys.exit(main())
