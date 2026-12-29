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
from verify_submodel import _gerber_rect, _make_outline_gerber, _wrap_gerber
from electrical.coupling import probe_solver, _mesh_overlay
from types import SimpleNamespace
from unittest.mock import patch


def test_desktop_overlay_budget():
    # Exercise both sides of the original 350k guard without a thermal solve.
    ids = np.arange(600 * 600, dtype=np.int32)
    net = SimpleNamespace(mesh=SimpleNamespace(size=np.ones(len(ids), np.uint16),
        shape=(600, 600), origin=np.column_stack((ids % 600, ids // 600)),
        pitch=np.array([.0001, .0001])))
    with patch.dict(os.environ, PCB_THERMAL_NATIVE_64BIT='0'):
        assert not _mesh_overlay(net)
    if np.dtype(np.intp).itemsize == 8:
        with patch.dict(os.environ, PCB_THERMAL_NATIVE_64BIT='1'):
            with patch('pcbthermal.memory.check_desktop_budget', return_value=(False, {})):
                assert not _mesh_overlay(net)
            with patch('pcbthermal.memory.check_desktop_budget', return_value=(True, {})):
                assert _mesh_overlay(net)['overlay']['count'] == len(ids)
    print('PASS desktop mesh display budget and portable fallback')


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
    assert not _mesh_overlay(SimpleNamespace(mesh=SimpleNamespace(size=range(1_000_001))))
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


def test_dense_fallback():
    # A full-width rail protects all the back-layer slits from coarsening.
    # Every base cell needs two extra splits, triggering the full-fine guard.
    request = fixture(True)
    w, h = 4.8, 2.4
    request.update(width=w, height=h, sources=[], probes=[], packages={})
    request['edge']['text'] = _make_outline_gerber([(0, 0), (w, 0), (w, h), (0, h)])
    request['files'][0]['text'] = _wrap_gerber([_gerber_rect(0, 0, w, h)])
    request['files'][1]['text'] = _wrap_gerber([
        _gerber_rect(i*.3, 0, i*.3+.15, h) for i in range(16)])
    cfg = request['electrical']
    del cfg['additional_networks']
    cfg['ports'] = [dict(layer=1, x_mm=x, y_mm=h/2, w_mm=.6, h_mm=1.2) for x in (.6, w-.6)]
    cfg['rise_limit_K'] = .1
    cold = probe_solver(deepcopy(request))
    assert cold['mesh'] == 'full_fine' and cold['reason'] == 'dense_refinement'
    status = cold['load_focus']
    assert status['networks'] == 1 and not status['active'] and status['reason']
    e = engine.run(request)['electrical']
    assert e['thermal_mesh'] == 'full_fine' and e['resolved'] and e['exceeded']
    assert cold['grid_shape'] == e['grid_shape'] and min(e['grid_shape']) > 1
    assert e['adaptive_mesh']['load_focus'] == status and 'review_s' not in status
    print('PASS dense full-fine fallback without a second limit review')


if __name__ == '__main__':
    test_desktop_overlay_budget()
    test_limits()
    test_dense_fallback()
