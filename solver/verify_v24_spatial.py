"""Spatial diagnostics for the uniform V24 reference grids.

Run this file to test overlap, hotspot displacement and the single-current CLI
using a generated two-layer board. No large reference solve is needed.
"""
import math

import numpy as np


def _axis(n, pitch, centre, width):
    edges = np.arange(n+1)*pitch
    lo, hi = centre-width/2, centre+width/2
    overlap = np.minimum(edges[1:], hi) - np.maximum(edges[:-1], lo)
    # Exclude zero-area contact, including roundoff at a shared edge.
    ids = np.flatnonzero(overlap > 8*np.finfo(float).eps*max(1., n*pitch))
    if not len(ids):
        raise ValueError('Source rectangle outside V24 board')
    region = slice(int(ids[0]), int(ids[-1])+1)
    return region, overlap[region]


def _location(index, pitch, row0=0, col0=0):
    k, row, col = index
    return dict(layer=int(k)+1, x_mm=float((col0+col+.5)*pitch), y_mm=float((row0+row+.5)*pitch))


def _peak(values, pitch, row0=0, col0=0, layer=0):
    k, row, col = np.unravel_index(values.argmax(), values.shape)
    return dict(_location((k+layer, row, col), pitch, row0, col0),
                rise_K=float(values[k, row, col]))


def _shift(coarse, fine):
    dx = fine['x_mm']-coarse['x_mm']
    dy = fine['y_mm']-coarse['y_mm']
    return dict(coarse=coarse, fine=fine, dx_mm=dx, dy_mm=dy, distance_xy_mm=math.hypot(dx, dy),
                signed_peak_K=coarse['rise_K']-fine['rise_K'])


def _layers(coarse, fine, delta, pitch, box=None):
    """Compare the same control volumes as the global metric, restricted in XY."""
    if box is None:
        rc = cc = rf = cf = slice(0, None)
        weights = None
    else:
        x, y, w, h = box
        cc, wx = _axis(coarse.shape[2], pitch, x, w)
        rc, wy = _axis(coarse.shape[1], pitch, y, h)
        cf, vx = _axis(fine.shape[2], pitch/2, x, w)
        rf, vy = _axis(fine.shape[1], pitch/2, y, h)
        weights = np.outer(wy, wx)
        if not math.isclose(weights.sum(), vx.sum()*vy.sum(), rel_tol=1e-10, abs_tol=1e-12):
            raise ValueError('Inconsistent MOS footprint area')
    rows = []
    for k, layer in enumerate(delta[:, rc, cc]):
        mag = np.abs(layer)
        j, i = np.unravel_index(mag.argmax(), mag.shape)
        a = _peak(coarse[k:k+1, rc, cc], pitch, rc.start, cc.start, k)
        b = _peak(fine[k:k+1, rf, cf], pitch/2, rf.start, cf.start, k)
        row = dict(layer=k+1, samples=mag.size, maximum_K=float(mag[j, i]), signed_K=float(layer[j, i]),
                   worst_at=_location((k, j, i), pitch, rc.start, cc.start),
                   p95_K=float(np.percentile(mag, 95)), mean_signed_K=float(np.average(layer, weights=weights)),
                   hotspot=_shift(a, b))
        if weights is not None:
            # Inverse weighted empirical CDF. The ordinary P95 above remains
            # comparable with V24's unweighted percentile over touched cells.
            order = mag.ravel().argsort()
            cumulative = np.cumsum(weights.ravel()[order])
            row.update(area_mm2=float(weights.sum()),
                       area_p95_K=float(mag.ravel()[order[cumulative.searchsorted(.95*cumulative[-1])]]))
        rows.append(row)
    return rows


def spatial_metrics(coarse, fine, delta, pitch, sources):
    """Hotspots use native cells. Errors use the existing 2x2 restriction."""
    mos = {}
    for name, source_layer, x, y, w, h, *_ in sources:
        box = (x, y, w, h)
        mos[name] = dict(source_layer=int(source_layer), centre_size_mm=list(box),
                         layers=_layers(coarse, fine, delta, pitch, box))
    return dict(error='coarse minus 2x2 mean fine, sampled at coarse cell centres',
                footprint='positive area overlap, area-weighted mean and area_p95_K, unweighted p95_K',
                displacement='native peak cell centres, fine minus coarse, first maximum in scan order',
                native_hotspot=_shift(_peak(coarse, pitch), _peak(fine, pitch/2)),
                layers=_layers(coarse, fine, delta, pitch), mos=mos)


def check_projection():
    import json

    # The first footprint covers 7/8 of cell 0 and only 1/8 of cell 1.
    # The second touches cell 1 only along an edge. The third contains no
    # centre of either grid and must still have positive coverage.
    coarse = np.array([[[10., 2., 1000.]], [[1., 2., 3.]]])
    fine = np.array([[[16., 0., 30., 2., 0., 0.], [8., 8., 0., 0., 0., 0.]],
                     [[1., 1., 2., 2., 3., 3.], [1., 1., 2., 2., 3., 3.]]])
    delta = coarse-fine.reshape(2, 1, 2, 3, 2).mean(axis=(2, 4))
    rows = [['partial', 1, .625, .5, 1., 1.], ['touch', 1, .5, .5, 1., 1.],
            ['sliver', 1, .03125, .5, .0625, 1.]]
    result = spatial_metrics(coarse, fine, delta, 1., rows)
    json.dumps(result, allow_nan=False)
    m = result['mos']
    part = m['partial']['layers'][0]
    assert part['samples'] == 2 and part['area_mm2'] == 1.
    assert part['signed_K'] == -6. and part['maximum_K'] == 6.
    assert part['worst_at'] == dict(layer=1, x_mm=1.5, y_mm=.5)
    assert part['mean_signed_K'] == 1. and part['area_p95_K'] == 6.
    np.testing.assert_allclose(part['p95_K'], 5.8)
    assert part['hotspot']['dx_mm'] == .75 and part['hotspot']['dy_mm'] == -.25
    assert result['native_hotspot']['dx_mm'] == -1.25
    assert m['touch']['layers'][0]['maximum_K'] == 2.
    assert m['sliver']['layers'][0]['area_mm2'] == .0625
    assert m['partial']['layers'][1]['maximum_K'] == 0.
    assert result['layers'][0]['maximum_K'] == 1000.


def check_cli():
    import contextlib
    import io
    import json
    from pathlib import Path
    import subprocess
    import sys
    import tempfile
    from unittest.mock import patch
    import verify_v24_accuracy as study

    # Re-enter the actual CLI for each child with a tiny generated board.
    # Exercise argument forwarding, .npy fields, and the final JSON report.
    real_run, payload = subprocess.run, study.payload

    def tiny_child(cmd, **kwargs):
        if '--child' not in cmd:
            return real_run(cmd, **kwargs)
        assert '--rated-only' in cmd and '--limit-C' not in cmd
        output = io.StringIO()
        with patch.object(sys, 'argv', cmd[4:]), contextlib.redirect_stdout(output):
            code = study.main()
        return subprocess.CompletedProcess(cmd, code, stdout=output.getvalue(), stderr='')

    cli = ['verify_v24_accuracy.py', '--suite', 'full', '--rated-only', '--reference-solver', 'cg']
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory)/'report.json'
        with patch.object(sys, 'argv', cli+['--report', str(path)]), \
                patch.object(study, 'payload', lambda *a: payload(*a, tiny=True)), \
                patch.object(subprocess, 'run', tiny_child):
            assert study.main() == 0
        report = json.loads(path.read_text(encoding='utf8'))
    assert report['status'] == 'diagnostic_only' and report['formal_pass'] is False
    assert report['rated_A'] == 10. and report['limit_C'] is None and report['max_A'] is None
    assert set(report['cases']) == {'coarse', 'fine'}
    assert 'current_worst_relative' not in report['reference_sensitivity']
    for case in report['cases'].values():
        assert case['conditions']['electrical']['action'] == 'coupled'
        assert [t['current_A'] for t in case['trials']] == [10.]
    spatial = report['reference_sensitivity']['spatial']
    assert set(spatial['mos']) == set(study.MOS) and len(spatial['layers']) == 2
    for flags in (['--references-only'], ['--preflight'], ['--topology-only'], ['--limit-C', '150'],
                  ['--max-A', '100'], ['--suite', 'pilot'], ['--child', 'smart']):
        output = io.StringIO()
        with patch.object(sys, 'argv', cli+flags), contextlib.redirect_stderr(output):
            try:
                study.main()
            except SystemExit as exc:
                assert exc.code == 2 and '--rated-only requires' in output.getvalue()
            else:
                raise AssertionError('Accepted incompatible flags: '+str(flags))


if __name__ == '__main__':
    check_projection()
    check_cli()
    print('V24 spatial overlap, hotspot shift and 10 A CLI checks passed')
