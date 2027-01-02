"""Native desktop scope. Compare candidate meshes with fresh physical solves."""
from copy import deepcopy
from unittest.mock import patch

import numpy as np

from adaptive import job_cache, mixed_primary as mixed
from verify_mixed_primary import _project


def solve(d, hit, scope='window', factor=False):
    with job_cache.job(scope, 'mixed'):
        result = mixed.run(deepcopy(d))
    c = result['mixed_mesh']['job_cache']
    assert c['mesh_reused'] == c['board_operator_reused'] == hit, c
    assert c['factor_reused'] == factor and not c['assembly_reused'], c
    assert c['assembly_s'] >= c['network_s'] > 0
    assert max(result['balance'], result['transient_balance_W']) < 1.e-7
    return result


def compare(a, b):
    assert a['nodes'] == b['nodes']
    for k in ('steady', 'z', 'aux', 't'):
        np.testing.assert_allclose(a[k], b[k], rtol=1.e-9, atol=1.e-10)


def verify():
    d, _ = _project(electric=False)
    d.update(fields=False)
    a = solve(d, False)
    compare(solve(d, True, factor=True), a)
    d['sources'][0][-1] *= 1.001
    b = solve(d, True, factor=True)
    assert b['peak_ref_C'] > a['peak_ref_C']
    compare(b, solve(d, False, 'other'))
    solve(d, False)
    d['sources'][0][-1] *= 10
    solve(d, False)
    d['ambient'] += 1
    solve(d, False)
    d.update(runMode='pulse', steps=4, heat=.5, cool=0.)
    solve(d, False)
    d.update(steps=6, heat=.9)
    compare(solve(d, True), solve(d, False, 'fresh'))
    d.update(hybrid_quality='balanced')
    solve(d, False)
    d.update(heat=.45)
    compare(solve(d, True), solve(d, False, 'fresh'))
    solve(d, False)
    d.update(heat=.2)
    solve(d, False)
    d['sources'][0][-1] *= .999
    solve(d, False)
    with patch.object(mixed, '_cache_limit', return_value=1):
        assert not solve(d, False)['mixed_mesh']['job_cache']['retained']
    solve(d, False)
    # An unsupported mode caught by the dispatcher before _take_mesh must
    # retire the old model even when a different solve then succeeds.
    with job_cache.job('window', 'mixed'):
        try:
            mixed.run(dict(d, runMode='multistage'))
        except ValueError:
            pass
        else:
            raise AssertionError('unsupported mode accepted')
    assert mixed._worker.last is None
    solve(d, False)
    print('PASS scoped mixed thermal loads, project, time, predictor, budget, fallback')


if __name__ == '__main__':
    try:
        verify()
    finally:
        job_cache.clear()
