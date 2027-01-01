"""Worker LRU for verified linear thermal bases, with opt-in local persistence.

The caller scopes the operator digest by training policy, matches port digests,
and publishes only after numerical acceptance. No loads, histories or solver
objects are retained in those snapshots. One separate worker-local slot caches
the last regular board assembly. Only the host may select the trusted private
absolute PCB_THERMAL_ROM_CACHE_DIR. Checksums detect accidental damage.
PCB_THERMAL_ROM_CACHE_MIB and PCB_THERMAL_ROM_DISK_MIB limit the two tiers
to 512 and 1024 MiB by default. Set either to zero to disable that tier.
"""
from collections import OrderedDict
from copy import copy, deepcopy
from dataclasses import dataclass
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import struct
import tempfile
import threading

import numpy as np
import scipy.sparse as sp

from pcbthermal import memory
from thermal_krylov import Basis, _capacities


@dataclass(frozen=True)
class Entry:
    basis: Basis
    ports: tuple[str, ...]
    shifts: tuple[float, ...]


def _canonical(a):
    """Use sorted CSC without mutating a solver's matrix or copying clean CSC."""
    if np.iscomplexobj(a):
        raise ValueError('expected real thermal coefficients')
    x = sp.csc_matrix(a, dtype=np.float64, copy=False)
    if not x.has_canonical_format or not x.data.all():
        x = x.copy()
        x.sum_duplicates()
        x.eliminate_zeros()
    return x


def _update(digest, a, dtype):
    # SciPy chooses index width by matrix size. Convert in bounded chunks.
    for i in range(0, len(a), 1 << 18):
        digest.update(np.ascontiguousarray(a[i:i + (1 << 18)], dtype=dtype))


def operator_key(K, C):
    """Hash the assembled conductances and diagonal capacities, in node order."""
    a = _canonical(K)
    n = a.shape[0]
    if a.shape != (n, n) or np.iscomplexobj(C):
        raise ValueError('incompatible thermal operators')
    c = _capacities(C, n)
    digest = sha256(struct.pack('<QQ', n, a.nnz))
    _update(digest, a.indptr, '<i8')
    _update(digest, a.indices, '<i8')
    _update(digest, a.data, '<f8')
    _update(digest, c, '<f8')
    return digest.hexdigest()


def column_keys(B):
    """Fingerprint each *unit* column, preserving duplicate ports and order."""
    sparse = sp.issparse(B)
    b = _canonical(B) if sparse else np.asarray(B)
    if b.ndim == 1 and not sparse:
        b = b[:, None]
    if np.iscomplexobj(b) or b.ndim != 2:
        raise ValueError('expected real port matrix')
    keys = []
    for j in range(b.shape[1]):
        if sparse:
            start, end = b.indptr[j:j + 2]
            rows, values = b.indices[start:end], b.data[start:end]
        else:
            rows = np.flatnonzero(b[:, j])
            values = b[rows, j]
        digest = sha256(struct.pack('<QQ', b.shape[0], len(rows)))
        _update(digest, rows, '<i8')
        _update(digest, values, '<f8')
        keys.append(digest.hexdigest())
    return tuple(keys)


_MIB = 1 << 20
_MAX_ENTRIES = 16
_HEADER = struct.Struct('<32sdQIII')  # scoped key, validation %, n, rank, ports, shifts
_FILE = re.compile(r'thermal-rom-v1-[0-9a-f]{64}\.rom')
_lock = threading.Lock()
_worker = threading.local()
_lru = OrderedDict()
_stats = {}


def _limit(name, default):
    try:
        return min(4096, max(0, int(os.environ.get(name, default)))) * _MIB
    except ValueError:
        return default * _MIB


def _directory():
    path = Path(os.environ.get('PCB_THERMAL_ROM_CACHE_DIR', ''))
    if path.is_absolute() and not path.anchor.startswith(('\\\\', '//')) and not path.is_symlink():
        return path


def _prune(directory, limit):
    files = []
    for path in directory.iterdir():
        if _FILE.fullmatch(path.name) and not path.is_symlink() and path.is_file():
            stat = path.stat()
            files.append((stat.st_mtime_ns, path, stat.st_size))
    total = sum(size for _, _, size in files)
    for i, (_, path, size) in enumerate(sorted(files)):
        if limit and total <= limit and len(files) - i <= _MAX_ENTRIES:
            break
        path.unlink(missing_ok=True)
        total -= size


def clear(disk=False):
    """Reset this worker. Keep the persistent tier unless explicitly purged."""
    with _lock:
        _worker.regular = None
        _worker.coupled = None
        _lru.clear()
        _stats.update(hits=0, disk_hits=0, misses=0, puts=0, evictions=0, last_hit='miss')
        if disk:
            try:
                directory = _directory()
                if directory:
                    _prune(directory, 0)
            except OSError:
                pass


clear()


def release_basis_cache():
    """Evict only serialized RAM snapshots. Skip a current lookup or publish."""
    # A budget check can call this from inside get() or put() under _lock.
    if not _lock.acquire(blocking=False):
        return 0
    try:
        count = len(_lru)
        _lru.clear()
        _stats['evictions'] += count
        return count
    finally:
        _lock.release()


def _used():
    return sum(sum(map(len, parts)) for parts in _lru.values())


def cache_info():
    with _lock:
        return dict(_stats, entries=len(_lru), bytes=_used())


def _remember(key, parts):
    limit = _limit('PCB_THERMAL_ROM_CACHE_MIB', 512)
    _lru.pop(key, None)
    if sum(map(len, parts)) <= limit:
        _lru[key] = parts
    _trim(limit)
    return key in _lru


def _trim(limit):
    while len(_lru) > _MAX_ENTRIES or _used() > limit:
        _lru.popitem(last=False)
        _stats['evictions'] += 1


def _sizes(n, r, p, s):
    # Fixed little-endian NumPy buffers. Validate all lengths before reading
    # any payload. Neither object dtypes nor file-supplied strides are possible.
    if not (1 <= r <= min(n, 512) and 1 <= p <= 4096 and 1 <= s <= 256):
        raise ValueError('invalid ROM dimensions')
    return 32*p, 8*s, 8*n*r, 8*r*r, 8*r*r


def _reserve(size):
    return memory.check_desktop_budget('thermal_rom_cache', memory.process_rss_bytes() + size + 8*_MIB)[0]


def _encode(key, entry, limit):
    basis = entry.basis
    n, r = basis.V.shape
    p, s = len(entry.ports), len(entry.shifts)
    size = _HEADER.size + sum(_sizes(n, r, p, s))
    if size > limit or not _reserve(size):
        raise ValueError('insufficient cache space')
    arrays = (basis.V, basis.Kr, basis.Cr)
    if basis.Kr.shape != (r, r) or basis.Cr.shape != (r, r) or any(a.dtype != np.float64 for a in arrays):
        raise ValueError('invalid projection')
    if not all(re.fullmatch('[0-9a-f]{64}', port) for port in entry.ports):
        raise ValueError('invalid port digest')
    error = basis.stats.get('validation_error_pct', -1.)
    shifts = np.asarray(entry.shifts, dtype='<f8')
    if shifts.shape != (s,) or ('validation_error_pct' in basis.stats and error < 0):
        raise ValueError('invalid ROM metadata')
    return (_HEADER.pack(key, error, n, r, p, s), bytes.fromhex(''.join(entry.ports)),
            shifts.tobytes(), *(np.asarray(a, dtype='<f8').tobytes(order='F') for a in arrays))


def _decode(parts):
    # Fresh views on immutable bytes: training cannot alter a cached basis.
    header, hashes, shifts, v, k, c = parts
    _, error, _, r, p, _ = _HEADER.unpack(header)
    stats = {} if error == -1 else {'validation_error_pct': error}
    ports = tuple(hashes[32*i:32*(i+1)].hex() for i in range(p))
    matrices = [np.frombuffer(data, '<f8').reshape((-1, r), order='F') for data in (v, k, c)]
    return Entry(Basis(*matrices, stats), ports, tuple(np.frombuffer(shifts, '<f8').tolist()))


def _check(entry):
    v, k, c = entry.basis.V, entry.basis.Kr, entry.basis.Cr
    error = entry.basis.stats.get('validation_error_pct', 0.)
    if not np.isfinite(error) or error < 0:
        raise ValueError('invalid validation error')
    if not all(np.isfinite(a).all() for a in (k, c, entry.shifts)) or min(entry.shifts) < 0:
        raise ValueError('invalid ROM')
    data = v.ravel(order='F')
    for i in range(0, len(data), _MIB):
        if not np.isfinite(data[i:i+_MIB]).all():
            raise ValueError('invalid basis')
    if not np.array_equal(k, k.T) or not np.array_equal(c, c.T):
        raise ValueError('asymmetric projection')
    np.linalg.cholesky(k)
    # Algebraic (massless) nodes are allowed.
    eig = np.linalg.eigvalsh(c)
    if eig[0] < -1e-12 * abs(eig[-1]):
        raise ValueError('negative projected capacity')


def _checksum(parts):
    digest = sha256()
    for part in parts:
        digest.update(part)
    return digest.digest()


def _path(directory, key):
    return directory / ('thermal-rom-v1-' + key.hex() + '.rom')


def _write(directory, key, parts, limit):
    directory.mkdir(mode=0o700, parents=True, exist_ok=True)
    stream = tempfile.NamedTemporaryFile(dir=directory, delete=False)
    try:
        with stream:
            stream.writelines(parts)
            stream.write(_checksum(parts))
        os.replace(stream.name, _path(directory, key))
    finally:
        Path(stream.name).unlink(missing_ok=True)
    _prune(directory, limit)


def _read(directory, key, limit):
    path = _path(directory, key)
    if path.is_symlink() or not path.is_file():
        return None
    with path.open('rb') as stream:
        header = stream.read(_HEADER.size)
        stored_key, _, *shape = _HEADER.unpack(header)
        sizes = _sizes(*shape)
        size = _HEADER.size + sum(sizes) + 32
        if stored_key != key or size > limit or os.fstat(stream.fileno()).st_size != size or not _reserve(size):
            return None
        parts = (header, *(stream.read(n) for n in sizes))
        if stream.read(32) != _checksum(parts):
            return None
    _check(_decode(parts))
    os.utime(path, None)
    return parts


_ERRORS = (OSError, TypeError, ValueError, MemoryError, OverflowError, struct.error, np.linalg.LinAlgError)


def get(key):
    key = sha256(key.encode()).digest()
    with _lock:
        _trim(_limit('PCB_THERMAL_ROM_CACHE_MIB', 512))
        if key in _lru:
            _lru.move_to_end(key)
            _stats['hits'] += 1
            _stats['last_hit'] = 'memory'
            return _decode(_lru[key])
        try:
            directory = _directory()
            limit = _limit('PCB_THERMAL_ROM_DISK_MIB', 1024)
            parts = _read(directory, key, limit) if directory and limit else None
            if parts:
                _remember(key, parts)
                _stats['hits'] += 1
                _stats['disk_hits'] += 1
                _stats['last_hit'] = 'disk'
                return _decode(parts)
        except _ERRORS:
            pass
        _stats['misses'] += 1
        _stats['last_hit'] = 'miss'
        return None


def put(key, entry):
    """Snapshot an accepted basis. Refused reservations and IO errors are nonfatal."""
    key = sha256(key.encode()).digest()
    with _lock:
        try:
            directory = _directory()
            disk = _limit('PCB_THERMAL_ROM_DISK_MIB', 1024) if directory else 0
            parts = _encode(key, entry, max(_limit('PCB_THERMAL_ROM_CACHE_MIB', 512), disk - 32))
            _check(_decode(parts))
            saved = _remember(key, parts)
            if sum(map(len, parts)) + 32 <= disk:
                try:
                    _write(directory, key, parts, disk)
                    saved = True
                except OSError:
                    pass
            if saved:
                _stats['puts'] += 1
            return saved
        except _ERRORS:
            return False


def _regular_key(d):
    # This separate worker-only shortcut avoids re-rasterizing the Gerber
    # and assembling the same FVM board. Every input except watts must match.
    if (os.getenv('PCB_THERMAL_NATIVE_64BIT') != '1' or not d.get('files')
            or d.get('focus') or d.get('auditOnly') or d.get('checkOnly')
            or (d.get('submodel') or {}).get('enabled') or d.get('ecu')
            or (d.get('environment') or {}).get('mode', 'bare') != 'bare'
            or (d.get('nonlinear') or {}).get('enabled')
            or (d.get('nonlinear') or {}).get('deductTimOcclusion')
            or d.get('runMode') not in ('steady', 'pulse')
            or not _limit('PCB_THERMAL_ROM_CACHE_MIB', 512)):
        return None
    rows = d.get('sources') or []
    if any(not isinstance(r, (list, tuple)) or len(r) != 7
           or not isinstance(r[6], (float, int)) or not 0 <= r[6] <= 1000 for r in rows):
        return None
    digest = sha256()
    try:
        geometry = dict(d, sources=[r[:6] for r in rows])
        for chunk in json.JSONEncoder(allow_nan=False).iterencode(geometry):
            digest.update(chunk.encode())
    except (ValueError, TypeError):
        return None
    return digest.digest()


def regular_context(d, factory, check_budget):
    """One regular CAD assembly per desktop worker. No mutable run state."""
    key = _regular_key(d)
    saved = getattr(_worker, 'regular', None)
    _worker.regular = None
    if key is not None and saved and key == saved[0]:
        ctx = saved[1]
        check_budget(ctx['prob'], d, ctx['net'].nl, ctx['nx'], ctx['ny'],
                     isolated_fvm=d['runMode'] == 'steady')
        _worker.regular = saved
        # extend() attaches new package terminals to its network instance.
        view = dict(ctx, info=deepcopy(ctx['info']), net=copy(ctx['net']), notes=list(ctx['notes']))
        for port, row in zip(view['info']['ports'], d['sources']):
            port['power_W'] = float(row[6])
        return view, True
    del saved
    ctx = factory()
    if key is not None:
        reserve = (1024*ctx['net'].K.shape[0] + ctx['Q_unit_board'].nbytes
                   + memory.copper_run_bytes(ctx['prob']) + (16 << 20))
        if reserve <= min(384*_MIB, memory.desktop_budget_bytes()/8) and _reserve(reserve):
            _worker.regular = key, dict(ctx, info=deepcopy(ctx['info']), net=copy(ctx['net']),
                                        notes=list(ctx['notes']))
    return ctx, False


def _setup_limit():
    return min(384*_MIB, _limit('PCB_THERMAL_ROM_CACHE_MIB', 512),
               memory.desktop_budget_bytes()//8)


def coupled_setup(d):
    """Get a private copy of a pristine CPU board, before any Joule state.

    Hash all assembly and validation inputs. Only the main current can vary.
    The circuit, conflict checks, attachments, thermal map and solver handles
    are built afresh on every request. Never deserialize Python objects.
    """
    cfg = d['electrical']
    nl = d.get('nonlinear') or {}
    if (os.getenv('PCB_THERMAL_NATIVE_64BIT') != '1' or not d.get('files')
            or d.get('checkOnly') or d.get('auditOnly') or not _setup_limit()
            or (d.get('submodel') or {}).get('reuse_cache') is False
            or cfg.get('transient_backend', 'cpu') != 'cpu' or cfg.get('auto_cudss')
            or (d.get('environment') or {}).get('mode', 'bare') != 'bare'
            or any(d.get(k) for k in ('packages', 'packagePaths', 'heatsinkBlocks', 'ecu'))
            or (nl.get('enabled') and (nl.get('autoNaturalConv') or
                (nl.get('copperK') or {}).get('enabled') or (nl.get('radiation') or {}).get('enabled')))):
        return None, None
    inputs = dict(d, electrical={k: v for k, v in cfg.items() if k != 'current_A'})
    digest = sha256()
    try:
        for chunk in json.JSONEncoder(allow_nan=False).iterencode(inputs):
            digest.update(chunk.encode())
    except (ValueError, TypeError, MemoryError):
        return None, None
    key = digest.digest()
    cached = getattr(_worker, 'coupled', None)
    _worker.coupled = None
    if cached and key == cached[0] and cached[1] <= _setup_limit() and _reserve(cached[1]):
        try:
            fresh = deepcopy(cached[2])
        except (TypeError, ValueError, MemoryError, RecursionError):
            return None, None
        _worker.coupled = cached
        return key, fresh
    return key, None


def remember_coupled_setup(key, topology, ctx):
    # Raster labels, cuts, contact runs, board matrices and independent mutable
    # arrays in the next working copy. Large assemblies bypass this shortcut.
    estimate = (96*topology.labels.size + 1536*ctx['net'].K.shape[0]
                + ctx['Q_unit_board'].nbytes + (24 << 20))
    if estimate > _setup_limit() or not _reserve(2*estimate):
        return
    try:
        _worker.coupled = key, estimate, deepcopy((topology, ctx))
    except (TypeError, ValueError, MemoryError, RecursionError):
        _worker.coupled = None
