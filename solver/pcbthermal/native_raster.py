"""Windows x64 raster operations. No shared state or per-thread matrix copies."""
import ctypes as ct
import os
from pathlib import Path
import sys
from time import perf_counter

import numpy as np

from . import memory


def _array(value, shape, dtype):
    if (not isinstance(value, np.ndarray) or value.shape != shape
            or value.dtype != dtype or not value.flags.aligned):
        raise ValueError('incompatible raster layout')
    return np.ascontiguousarray(value)


def thread_budget(threads, shared_bytes, budget):
    # No per-worker raster copies. Reserve 2 MiB per extra worker for its
    # stack and OpenMP runtime. Do not count the main thread twice.
    if shared_bytes > budget:
        raise MemoryError('raster workspace exceeds budget')
    for n in (8, 4, 2, 1):
        if n <= threads and shared_bytes + (n - 1) * (2 << 20) <= budget:
            return n
    raise ValueError('invalid thread count')


class RasterKernels:
    def __init__(self, lib, threads):
        self.threads = min(8, max(1, int(threads)))
        self.log = {}
        self._run = lib.raster_v2
        self._last_threads = self.threads
        self._ready = 0
        ptr, i, d = ct.c_void_p, ct.c_int, ct.c_double
        self._run.argtypes = [i, i, i, i, d, d, d, d, ptr, ptr, ptr, i, ptr, ptr, i, ptr, ptr, i]
        self._run.restype = i

    def _choose(self, shared):
        budget = memory.desktop_budget_bytes()
        limit = thread_budget(self.threads, shared, budget)
        if limit > self._last_threads:
            # Recover after two consecutive blocks have at least 16 MiB extra.
            enough = shared + ((limit - 1)*2 + 16) * (1 << 20) <= budget
            self._ready = self._ready + 1 if enough else 0
            if self._ready < 2:
                return self._last_threads
        self._ready = 0
        self._last_threads = limit
        return limit

    def _compute(self, topo, mesh, widths):
        start = perf_counter()
        k, ny, nx = int(topo.layers), int(topo.ny), int(topo.nx)
        n = len(mesh.size)
        nf = len(mesh.faces) if widths else 0
        if min(k, ny, nx) <= 0 or max(k, ny, nx, n, nf) >= 2**31:
            raise ValueError('unsupported raster dimensions')
        if not n and not nf:
            return np.zeros((k, 0)) if widths else 0
        scales = (topo.pitch * .001, topo.y_origin * .001, *mesh.pitch)
        if (len(scales) != 4 or not np.isfinite(scales).all() or
                min(scales[0], *scales[2:]) < 1.e-15 or max(map(abs, scales)) > 1.e6):
            raise ValueError('unsupported raster spacing')
        arrays = [topo.labels, topo.blocked_x, topo.blocked_y, mesh.origin, mesh.size]
        if widths:
            arrays.append(mesh.faces)
        copies = sum(a.nbytes for a in arrays if not a.flags.c_contiguous)
        required = memory.process_rss_bytes() + copies + k * nf * 8
        threads = self._choose(required)
        labels = _array(topo.labels, (k, ny, nx), np.int32)
        bx = _array(topo.blocked_x, (k, ny, nx-1), np.bool_)
        by = _array(topo.blocked_y, (k, ny-1, nx), np.bool_)
        origin = _array(mesh.origin, (n, 2), np.int64)
        size = _array(mesh.size, (n,), np.int64)
        if (not n or origin.min() < -2**31 or origin.max() >= 2**31
                or size.min() < 1 or size.max() >= 2**31):
            raise ValueError('unsupported raster coordinates')
        faces = _array(mesh.faces, (nf, 3), np.int64) if widths else None
        out = np.zeros((k, nf), np.float64) if widths else None
        total = 0
        used = []
        length = nf if widths else n
        for first in range(0, length, 65536):
            stop = min(first + 65536, length)
            if first:
                # Unwritten output pages may not yet be resident. Remaining
                # ranges still need their full share of the output allocation.
                remaining = (nf - first)*k*8 if widths else 0
                threads = self._choose(memory.process_rss_bytes() + remaining)
            if not used or threads != used[-1]:
                used.append(threads)
            rc = self._run(threads, k, ny, nx, *scales, labels.ctypes.data, bx.ctypes.data,
                           by.ctypes.data, n if widths else stop-first,
                           origin.ctypes.data if widths else origin[first:].ctypes.data,
                           size.ctypes.data if widths else size[first:].ctypes.data,
                           stop-first if widths else 0, faces[first:].ctypes.data if widths else None,
                           out[:, first:].ctypes.data if widths else None, nf)
            if rc < 0:
                raise ValueError('invalid thermal face index')
            total += rc
        self.log['widths' if widths else 'islands'] = dict(threads=used, seconds=perf_counter()-start)
        return out if widths else total

    def widths(self, topo, mesh):
        return self._compute(topo, mesh, True)

    def islands(self, topo, mesh):
        return self._compute(topo, mesh, False)


def desktop_kernels():
    if (sys.platform != 'win32' or ct.sizeof(ct.c_void_p) != 8 or
            os.getenv('PCB_THERMAL_NATIVE_64BIT') != '1' or not getattr(sys, 'frozen', False)):
        return None
    dll = Path(sys._MEIPASS) / 'amgcl' / 'raster_cpu.dll'
    try:
        return RasterKernels(ct.CDLL(str(dll), winmode=0x1100), os.cpu_count() or 1)
    except (OSError, AttributeError):
        return None
