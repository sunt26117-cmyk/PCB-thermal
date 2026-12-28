"""Focused mesh review at a thermal decision and compact geometry round trip."""
import os
import base64
import json
from copy import deepcopy
if __name__ == '__main__':
    os.environ.setdefault('MKL_NUM_THREADS', '1')
    os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
import numpy as np
import engine
from verify_load_focus import fixture
from electrical.coupling import probe_solver, _mesh_overlay
from types import SimpleNamespace


def decode(blob):
    assert blob['encoding'] == 'u16le_xy_size'
    raw = np.frombuffer(base64.b64decode(blob['data'], validate=True), '<u2')
    leaves = raw.reshape((blob['count'], 3)).astype(np.int64)
    x, y, size = leaves.T
    dx, dy = blob['pitch_mm']
    assert np.all((size > 0) & ((size & (size-1)) == 0))
    assert np.all((x % size == 0) & (y % size == 0))
    shape = (round(14.4/dy), round(28.8/dx))
    assert (x+size).max() == shape[1] and (y+size).max() == shape[0]
    occupied = np.zeros(shape, dtype=np.uint16)
    for xx, yy, w in leaves:
        occupied[yy:yy+w, xx:xx+w] += 1
    assert np.all(occupied == 1)
    return leaves


def test_limits():
    assert not _mesh_overlay(SimpleNamespace())
    assert not _mesh_overlay(SimpleNamespace(mesh=SimpleNamespace(size=range(350001))))
    request = fixture(True)
    cold = probe_solver(deepcopy(request))
    assert cold['load_focus']['active']
    mesh = decode(cold['overlay'])
    result = engine.run(deepcopy(request))['electrical']
    np.testing.assert_array_equal(mesh, decode(result['adaptive_mesh']['overlay']))
    assert result['adaptive_mesh']['load_focus']['active']
    print('PASS preview = actual, exact cover', len(mesh))
    for delta in (.94, 1.1):
        focused = deepcopy(request)
        focused['electrical']['rise_limit_K'] = delta
        plain = deepcopy(focused)
        del plain['electrical']['adaptive_mesh']['load_focus']
        original = json.dumps(focused['electrical']['adaptive_mesh'], sort_keys=True)
        e = engine.run(focused)['electrical']
        e0 = engine.run(plain)['electrical']
        review = e['adaptive_mesh']['load_focus']
        assert not review['active'] and review['review_s'] > 0
        assert e['resolved'] and e['exceeded'] == e0['exceeded'] == (delta < 1.)
        assert e['first_exceeded'] == e0['first_exceeded']
        assert e['adaptive_mesh']['overlay'] == e0['adaptive_mesh']['overlay']
        assert json.dumps(focused['electrical']['adaptive_mesh'], sort_keys=True) == original
        np.testing.assert_allclose(e['peak_C'], e0['peak_C'], rtol=0, atol=1e-8)
        print('PASS original grid at limit', delta, 'event', e['first_exceeded'])


if __name__ == '__main__':
    test_limits()
