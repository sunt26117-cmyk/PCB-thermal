"""Steady board-rise comparison. Run this module directly for a synthetic check."""
import numpy as np


def _stats(model, ref, valid, step, x0=0., y0=0.):
    rows, cols = np.nonzero(valid)
    if not rows.size:
        return dict(samples=0, reason='No common active cells in this domain')
    a, b = (v[:, rows, cols].ravel() for v in (model, ref))
    if not (np.isfinite(a).all() and np.isfinite(b).all()):
        raise ValueError('Nonfinite temperature on common active cells')

    def point(i):
        layer, j = divmod(int(i), rows.size)
        return dict(layer=layer + 1, x_mm=float(x0 + (cols[j] + .5) * step),
                    y_mm=float(y0 + (rows[j] + .5) * step))

    err = a - b
    mag = abs(err)
    worst = mag.argmax()
    p95 = float(np.percentile(mag, 95))
    i, j = a.argmax(), b.argmax()
    p, q = point(i), point(j)
    return dict(samples=int(a.size), worst_signed_K=float(err[worst]),
                max_abs_K=float(mag[worst]), worst_at=point(worst), p95_abs_K=p95,
                p95_nearest_at=point(abs(mag - p95).argmin()),
                model_peak_K=float(a[i]), reference_peak_K=float(b[j]),
                model_peak_at=p, reference_peak_at=q, peak_delta_K=float(a[i] - b[j]),
                peak_shift_layers=p['layer'] - q['layer'],
                peak_shift_mm=float(np.hypot(p['x_mm'] - q['x_mm'], p['y_mm'] - q['y_mm'])))


def _field(net, result):
    shape = (net.ny, net.nx)
    if (net.problem.board.layers != 4 or net.nl < 4 or net.cover.shape != shape
            or net.fill[:4].shape != (4, *shape)
            or not np.array_equal(net.active, net.cover > 0)):
        raise ValueError('Expected four board layers and consistent cover/active/fill shapes')
    drop = getattr(net, 'drop', None)
    if drop is not None and np.any(drop[:4] & net.active):
        raise ValueError('Dropped active copper nodes are not supported')
    n = net.nl * net.ny * net.nx
    return np.asarray(result['steady_full'][:n], float).reshape(net.nl, *shape)[:4]


def _coverage(cover, expected, fill, target):
    common = (cover > 0) & (expected > 0)
    out = dict(active_mismatch_cells=int(np.count_nonzero((cover > 0) != (expected > 0))),
               max_abs_cover=float(abs(cover - expected).max()), common_cells=int(common.sum()))
    if not common.any():
        return dict(out, reason='No common active cells for copper audit')
    diff = abs(fill[:, common] - target[:, common])
    if not np.isfinite(diff).all():
        raise ValueError('Nonfinite copper fill')
    return dict(out, max_abs_fill=float(diff.max()), max_abs_fill_by_layer=diff.max(axis=1).tolist(),
                mean_abs_fill_by_layer=diff.mean(axis=1).tolist(), changed_samples=int((diff != 0).sum()))


def compare(raw, ref_field, ref_active, ref_fill, focus=None):
    """ref_active is fractional board cover. Input arrays follow engine [layer,y,x]."""
    w = raw['window']
    g, f = raw['_global_ctx']['net'], raw['_sub_ctx']['net']
    coarse = _field(g, raw['_global_res'])
    local = _field(f, raw['_local_res'])
    ref, cover, fill = (np.asarray(v, float) for v in (ref_field, ref_active, ref_fill))
    step = .5
    k = int(w['mx'])
    h = k * step
    shape = (g.ny * k, g.nx * k)
    if k not in (2, 4) or cover.shape != shape or ref.shape != (4, *shape) or fill.shape != ref.shape:
        raise ValueError('Reference must be four aligned 0.5 mm layers with 2D cover')
    for area in (cover, g.cover, f.cover):
        if not np.all((area >= 0) & (area <= 1)):
            raise ValueError('Invalid board cover')
    l, r, b, t = (int(w[key]) for key in ('c_left', 'c_right', 'r_bot', 'r_top'))
    if not (0 <= l < r <= g.nx and 0 <= b < t <= g.ny):
        raise ValueError('Invalid window bounds')
    pl, pr, pb, pt = map(int, (l > 0, r < g.nx, b > 0, t < g.ny))
    x, y = l * h, b * h
    nx, ny = (r-l)*k + pl + pr, (t-b)*k + pb + pt
    expected = dict(mx=k, my=k, dx_g=h, dy_g=h, dx_f=step, dy_f=step,
                    pad_l=pl, pad_r=pr, pad_b=pb, pad_t=pt, nx_f=nx, ny_f=ny,
                    sub_x0=x-pl*step, sub_y0=y-pb*step, sub_x1=r*h+pr*step, sub_y1=t*h+pt*step,
                    x_I_min=x, y_I_min=y, x_I_max=r*h, y_I_max=t*h)
    for key, value in expected.items():
        if not np.isclose(w[key], value, rtol=0, atol=1e-9):
            raise ValueError(f'Misaligned {key}: {w[key]} vs {value}')
    if (f.ny, f.nx) != (ny, nx) or not np.allclose(
            [g.dx, g.dy, f.dx, f.dy], np.array([h, h, step, step])/1000, rtol=0, atol=1e-12):
        raise ValueError('Network shape or pitch disagrees with window')

    def block_sum(v):
        return v.reshape(*v.shape[:-2], g.ny, k, g.nx, k).sum(axis=(-3, -1))

    weight = block_sum(cover)

    def restrict(v):
        total = block_sum(np.where(cover > 0, v, 0.) * cover)
        return np.divide(total, weight, out=np.zeros_like(total), where=weight > 0)

    inner = np.s_[pb:ny-pt, pl:nx-pr]
    patch = np.s_[b*k:t*k, l*k:r*k]
    local = local[(slice(None), *inner)]
    target = ref[(slice(None), *patch)]
    valid = f.active[inner] & (cover[patch] > 0)
    seam = np.zeros_like(valid)
    if pb: seam[0] = True
    if pt: seam[-1] = True
    if pl: seam[:, 0] = True
    if pr: seam[:, -1] = True
    outside = g.active & (weight > 0)
    outside[b:t, l:r] = False
    stitched = coarse.repeat(k, axis=1).repeat(k, axis=2)
    stitched[(slice(None), *patch)] = local
    mask = outside.repeat(k, axis=0).repeat(k, axis=1) & (cover > 0)
    mask[patch] = valid
    audit = dict(grid_mm=expected, reference_shape=list(ref.shape), local_shape_with_B=[4, ny, nx],
                 layer_order='Engine first four board nodes, 1-based; reference labels assumed in same order',
                 global_raster_mm=float(g.copper.pix * 1000), local_raster_mm=float(f.copper.pix * 1000),
                 local=_coverage(f.cover[inner], cover[patch], f.fill[(slice(4), *inner)], fill[(slice(None), *patch)]),
                 coarse=_coverage(g.cover, weight / k**2, g.fill[:4], restrict(fill)),
                 excluded_reference_cells=int(((cover > 0) & ~mask).sum()))
    result = dict(audit=audit, convention='Steady rise model minus reference; cell centers; first layer/y/x tie. '
                'Interior excludes B, includes seam (first inner row/column at cuts). Outside uses cover-weighted '
                'reference means. Stitched extends coarse cells as constants outside on 0.5 mm grid. '
                'P95 is linear over common active layer-cells; location is nearest observed magnitude.',
                interior=_stats(local, target, valid, step, x, y),
                seam=_stats(local, target, seam & valid, step, x, y),
                outside=_stats(coarse, restrict(ref), outside, h),
                stitched=_stats(stitched, ref, mask, step))
    if focus is not None:
        layer, fx, fy = focus['layer'], focus['x_mm'], focus['y_mm']
        col, row = int(round(fx/step-.5)), int(round(fy/step-.5))
        if not (1 <= layer <= 4 and 0 <= row < shape[0] and 0 <= col < shape[1]):
            raise ValueError('Invalid focus point')
        inside = b*k <= row < t*k and l*k <= col < r*k
        local_index = (slice(None), row-b*k, col-l*k) if inside else None
        result['focus'] = dict(
            layer=layer, x_mm=fx, y_mm=fy, inside_window=inside,
            active=bool(ref_active[row, col] > 0), model_K=float(stitched[layer-1, row, col]),
            reference_K=float(ref[layer-1, row, col]),
            delta_K=float(stitched[layer-1, row, col]-ref[layer-1, row, col]),
            local_K=float(local[layer-1, row-b*k, col-l*k]) if inside and valid[row-b*k, col-l*k] else None,
            coarse_K=float(coarse[layer-1, row//k, col//k]))
    return result


def _self_test():
    import json
    from types import SimpleNamespace as NS

    def network(n, pitch):
        return NS(nx=n, ny=n, nl=4, dx=pitch, dy=pitch, active=np.ones((n, n), bool),
                  cover=np.ones((n, n)), fill=np.zeros((4, n, n)), copper=NS(pix=.00005),
                  problem=NS(board=NS(layers=4)))

    w = dict(mx=2, my=2, dx_g=1, dy_g=1, dx_f=.5, dy_f=.5, c_left=1, r_bot=1,
             c_right=3, r_top=3, pad_l=1, pad_r=1, pad_t=1, pad_b=1, nx_f=6, ny_f=6,
             sub_x0=.5, sub_y0=.5, sub_x1=3.5, sub_y1=3.5,
             x_I_min=1, y_I_min=1, x_I_max=3, y_I_max=3)
    a = np.full((4, 6, 6), 999.)
    a[:, 1:-1, 1:-1] = 0
    a[2, 1, 3] = -7
    g = np.zeros((4, 4, 4))
    g[0, 0, 0] = 2
    ref = np.zeros((4, 8, 8))
    ref[0, 0, 0] = 14
    cover = np.ones((8, 8))
    cover[0, 0] = .5
    raw = dict(window=w, _global_ctx=dict(net=network(4, .001)), _sub_ctx=dict(net=network(6, .0005)),
               _global_res=dict(steady_full=g.ravel()), _local_res=dict(steady_full=a.ravel()))
    raw['_sub_ctx']['net'].fill[3, 2, 3] = .25
    out = compare(raw, ref, cover, np.zeros_like(ref))
    json.dumps(out, allow_nan=False)
    assert out['outside']['max_abs_K'] == 0 and out['stitched']['worst_signed_K'] == -12
    assert out['interior']['samples'] == 64 and out['seam']['samples'] == 48
    assert out['seam']['worst_signed_K'] == -7 and out['audit']['local']['max_abs_fill'] == .25
    assert out['seam']['worst_at'] == dict(layer=3, x_mm=2.25, y_mm=1.25)
    w['sub_x0'] += .25
    try:
        compare(raw, ref, cover, np.zeros_like(ref))
    except ValueError as exc:
        assert 'sub_x0' in str(exc)
    else:
        raise AssertionError('Misaligned window accepted')


if __name__ == '__main__':
    _self_test()
    print('Synthetic board comparison passed')
