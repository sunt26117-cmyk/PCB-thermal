"""Small offline checks for the desktop thermal basis cache. No board files."""
from dataclasses import replace
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import scipy.sparse as sp

import thermal_rom_cache as cache
from thermal_krylov import Basis, build_basis


def _keys():
    # Unsorted, repeated row indices and explicit zeros. Never edit solver inputs.
    a = sp.csc_matrix(([-1., 1., 1., 2., -1., 0.], [1, 0, 0, 1, 0, 0], [0, 3, 6]), (2, 2))
    original = a.copy()
    k = np.array([[2., -1.], [-1., 2.]])
    c = np.array([1., 0.])
    key = cache.operator_key(a, c)
    assert key == cache.operator_key(sp.csr_matrix(k), sp.diags(c))
    assert key == cache.operator_key(k, np.diag(c))
    for attr in ('data', 'indices', 'indptr'):
        np.testing.assert_array_equal(getattr(a, attr), getattr(original, attr))
    assert key != cache.operator_key(k, np.nextafter(c, 2.))
    k[0, 0] = np.nextafter(k[0, 0], 0.)
    assert key != cache.operator_key(k, c)
    with np.testing.assert_raises(ValueError):
        cache.operator_key(k, sp.csr_matrix(k))

    b = np.array([[.75, 0., .75], [.25, 1., .25]])
    keys = cache.column_keys(b)
    assert keys[0] == keys[2] != keys[1]
    assert keys == cache.column_keys(sp.csr_matrix(b))
    assert keys[0:1] == cache.column_keys(sp.coo_matrix(([.25, .5, .25, 0.],
                                         ([1, 0, 0, 1], [0]*4)), shape=(2, 1)))
    assert keys[::-1] == cache.column_keys(b[:, ::-1])
    assert cache.column_keys(b[:, [1, 0]]) == (keys[1], keys[0])
    assert cache.column_keys(np.vstack([b, [0.]*3])) != keys
    b[0, 0] = np.nextafter(b[0, 0], 1.)
    assert cache.column_keys(b)[0] != keys[0]


def _reuse():
    k = sp.diags([[-1.]*3, [3.]*4, [-1.]*3], [-1, 0, 1], format='csc')
    c = np.arange(4.)
    b = np.eye(4)[:, [0, 3]]
    ports = cache.column_keys(b)
    key = cache.operator_key(k, c)
    basis = build_basis(k, c, b[:, :1], [1.])
    basis.stats.update(validation_error_pct=0.15, private='do not store')
    entry = cache.Entry(basis, ports[:1], (0., 1.))
    assert cache.get(key) is None and cache.put(key, entry)
    saved = cache.get(key)
    assert cache.cache_info()['last_hit'] == 'memory'
    assert saved.ports == ports[:1] and saved.shifts == (0., 1.)
    assert saved.basis.stats == {'validation_error_pct': 0.15}
    assert saved.basis.V.flags.f_contiguous
    with np.testing.assert_raises(ValueError):
        saved.basis.V[0, 0] = 0.
    extended = build_basis(k, c, b[:, 1:], saved.shifts, previous=saved.basis)
    assert extended.stats['rhs_solves'] == 2 and extended.rank > basis.rank
    np.testing.assert_array_equal(extended.V[:, :basis.rank], basis.V)
    basis.V.fill(0.)
    saved.basis.stats.clear()
    again = cache.get(key)
    np.testing.assert_array_equal(again.basis.V, saved.basis.V)
    assert again.basis.stats['validation_error_pct'] == .15
    for bad in (replace(extended, Kr=-extended.Kr), replace(extended, Cr=-extended.Cr),
                replace(extended, stats={'validation_error_pct': float('nan')})):
        assert not cache.put(key, replace(entry, basis=bad))
    assert cache.get(key).ports == ports[:1]
    cache.clear()
    assert cache.get(key) is None


def _entry(n):
    v = np.full((n, 1), n ** -.5)
    basis = Basis(v, np.eye(1), np.zeros((1, 1)), dict(validation_error_pct=.25, private='private'))
    return cache.Entry(basis, ('a'*64,), (0.,))


def _limits():
    # About 400 kB apiece. Two snapshots fit in 1 MiB.
    entry = _entry(50000)
    assert cache.put('a', entry) and cache.put('b', entry)
    assert cache.get('a') and cache.put('c', entry)
    assert cache.get('b') is None and cache.get('a')
    info = cache.cache_info()
    assert info['bytes'] <= 1 << 20 and info['evictions'] == 1 and info['entries'] == 2
    assert not cache.put('too big', _entry(131072))
    with patch.object(cache.memory, 'check_desktop_budget', return_value=(False, {})):
        assert not cache.put('low memory', entry)
    cache.clear()


def _disk(root):
    os.environ.update(PCB_THERMAL_ROM_CACHE_DIR=str(root), PCB_THERMAL_ROM_CACHE_MIB='0')
    key = '../never-use-as-filename'
    entry = _entry(20)
    assert cache.put(key, entry) and cache.cache_info()['entries'] == 0
    path, = root.iterdir()
    data = path.read_bytes()
    assert b'private' not in data and key.encode() not in data
    cache.clear()
    saved = cache.get(key)
    assert cache.cache_info()['last_hit'] == 'disk'
    assert saved.basis.stats == {'validation_error_pct': .25}
    for name in ('V', 'Kr', 'Cr'):
        np.testing.assert_array_equal(getattr(saved.basis, name), getattr(entry.basis, name))
    with patch.object(cache.memory, 'check_desktop_budget', return_value=(False, {})):
        assert cache.get(key) is None
    # Failed replacement must leave a previous good file intact, with no temp file.
    with patch.object(os, 'replace', side_effect=OSError('full disk')):
        assert not cache.put(key, _entry(22))
    assert list(root.iterdir()) == [path] and path.read_bytes() == data
    assert cache.put('other', entry)
    other, = set(root.iterdir()) - {path}
    for bad in (data[:7], data[:-2], data + b'x', b'\xff'*len(data), other.read_bytes(),
                data[:80] + bytes([data[80] ^ 1]) + data[81:]):
        path.write_bytes(bad)
        assert cache.get(key) is None
    other.unlink()
    assert cache.get('other') is None
    for i in range(4):
        assert cache.put(str(i), _entry(50000))
    assert sum(p.stat().st_size for p in root.iterdir()) <= 1 << 20
    unrelated = root / 'private.rom'
    unrelated.write_bytes(b'keep')
    cache.clear(disk=True)
    assert list(root.iterdir()) == [unrelated]
    os.environ['PCB_THERMAL_ROM_CACHE_DIR'] = str(unrelated)
    assert not cache.put(key, entry) and cache.get(key) is None
    os.environ['PCB_THERMAL_ROM_CACHE_DIR'] = 'relative'
    assert not cache.put(key, entry)


def test_thermal_rom_cache():
    with patch.dict(os.environ, PCB_THERMAL_ROM_CACHE_DIR='', PCB_THERMAL_ROM_CACHE_MIB='1',
                    PCB_THERMAL_ROM_DISK_MIB='1'):
        cache.clear()
        try:
            _keys()
            _reuse()
            _limits()
            with TemporaryDirectory() as directory:
                _disk(Path(directory))
        finally:
            cache.clear()


if __name__ == '__main__':
    test_thermal_rom_cache()
    print('Thermal ROM cache checks passed')
