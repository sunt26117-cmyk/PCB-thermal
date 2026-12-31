"""Bounded caches for one desktop worker. Never persist case data to disk."""
from collections import OrderedDict
from copy import deepcopy
from hashlib import blake2b
import json
import threading

import numpy as np

from pcbthermal import fvm, memory

_worker = threading.local()
_MIB = 1 << 20
# The hybrid review runs after packing the original board and fine windows.
# Its controls cannot change these networks or their direct factors. Restore
# current request values on a hit, never a previous review's settings.
_REQUEST_FIELDS = ('ambient', 'heat', 'cool', 'auto_hybrid', 'hybrid_quality', 'hybrid_peak_A')


def _geometry_key(d):
    # Keep list and mapping order: auxiliary and source indices are positional.
    case = dict(d)
    for k in _REQUEST_FIELDS:
        case.pop(k, None)
    case['sources'] = [r[:6] for r in d['sources']]
    digest = blake2b(digest_size=24)
    for part in json.JSONEncoder(separators=(',', ':')).iterencode(case):
        digest.update(part.encode())
    return digest.digest()


def _operator_key(a):
    # Exact numeric reuse requires identical storage, values AND shape.
    digest = blake2b(digest_size=24)
    digest.update(str((a.shape, a.format)).encode())
    for arr in (a.indptr, a.indices, a.data):
        digest.update(arr.dtype.str.encode())
        digest.update(memoryview(np.ascontiguousarray(arr)).cast('B'))
    return digest.digest()


class Cache:
    def __init__(self, key):
        self.key = key
        self.windows = {}
        self.global_net = None
        self.factors = OrderedDict()
        self.bytes = 0
        self.factor_bytes = 0

    def clear(self):
        for lu, _ in self.factors.values():
            fvm._close_factor(lu)
        self.factors.clear()
        self.windows.clear()
        self.global_net = None
        self.bytes = self.factor_bytes = 0

    def reserve(self, size):
        if self.key is None or self.bytes + size > 512 * _MIB:
            return False
        return memory.check_desktop_budget('submodel_cache', memory.process_rss_bytes() + 2 * size)[0]

    def network(self, problem, nx, ny):
        if self.global_net is not None:
            net = deepcopy(self.global_net)
            net.problem = problem
            self.stats['global_hit'] = True
            return net
        net = fvm.Network(problem, nx, ny)
        size = 640 * net.K.shape[0] + 2 * _MIB
        if self.reserve(size):
            self.global_net = deepcopy(net)
            self.bytes += size
        return net

    def put_window(self, key, sub, warnings):
        size = (768 * sub['net'].K.shape[0] + sub['Q_unit_board'].nbytes
                + 2 * int(np.prod(sub['raster_shape'])) * sub['prob'].board.layers + 2 * _MIB)
        if self.reserve(size) and len(self.windows) < 6:
            # No recorders, temperature histories or nonlinear state in this snapshot.
            self.windows[key] = (deepcopy(sub), list(warnings))
            self.bytes += size

    def window(self, key, info, d, notes):
        if key not in self.windows:
            return None
        saved, warnings = self.windows[key]
        sub = deepcopy(saved)
        notes.extend(warnings)
        local = sub['d']
        for field in _REQUEST_FIELDS:
            if field in d:
                local[field] = d[field]
            else:
                local.pop(field, None)
        sub['prob'].board.ambient = float(d['ambient'])
        for row, index in zip(local['sources'], info['in_source_indices']):
            row[6] = float(d['sources'][index][6])
        sub['face_workers'] = 1
        self.stats['window_hits'] += 1
        return sub

    def factor(self, a, fresh, steady):
        # Leave the single PARDISO symbolic handle in charge of large pulse
        # stages. Keeping a separate numeric factor per dt can exhaust RAM.
        n = a.shape[0]
        if self.key is None or (not steady and n >= fvm.PARDISO_MIN_DOF):
            return fresh(a)
        key = _operator_key(a)
        if key in self.factors:
            lu, _ = self.factors[key]
            self.factors.move_to_end(key)
            self.stats['factor_hits'] += 1
            return fvm._accepted_factor(lu, n)
        size = 4096 * n + 2 * _MIB
        if size > 256 * _MIB or not self.reserve(size):
            return fresh(a)
        while self.factors and (len(self.factors) >= 12 or self.factor_bytes + size > 256 * _MIB):
            lu, cost = self.factors.popitem(last=False)[1]
            fvm._close_factor(lu)
            self.factor_bytes -= cost
            self.bytes -= cost
        lu = fvm.lu_factor(a)
        self.factors[key] = (lu, size)
        self.bytes += size
        self.factor_bytes += size
        return lu


def clear():
    previous = getattr(_worker, 'last', None)
    if previous is not None:
        previous.clear()
        _worker.last = None


def begin(d, enabled):
    key = _geometry_key(d) if enabled else None
    last = getattr(_worker, 'last', None)
    if last is not None and (last.key != key or
            not memory.check_desktop_budget('submodel_cache', memory.process_rss_bytes() + last.bytes)[0]):
        clear()
        last = None
    cache = last or Cache(key)
    if enabled:
        _worker.last = cache
    cache.stats = dict(enabled=enabled, global_hit=False, window_hits=0, factor_hits=0)
    return cache
