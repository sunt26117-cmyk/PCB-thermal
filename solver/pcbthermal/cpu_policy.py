"""Per-process CPU team limits. Safe to import before NumPy and the BLAS runtimes."""
from functools import lru_cache
import os
import sys


_LIMITS = ('PCB_THERMAL_CPU_THREADS', 'OMP_THREAD_LIMIT', 'OMP_NUM_THREADS',
           'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'BLIS_NUM_THREADS')


def _limits():
    limits = {}
    for key in _LIMITS:
        raw = os.environ.get(key, '')
        if key == 'OMP_NUM_THREADS':
            # OpenMP lists describe nested teams. Our native loops are outermost.
            raw = raw.partition(',')[0]
        try:
            value = int(raw)
        except ValueError:
            continue
        if value > 0:
            limits[key] = value
    return limits


@lru_cache(maxsize=1)
def _windows_api():
    """Reuse the ABI types and function bindings, never the process mask."""
    import ctypes as ct

    class Info(ct.Structure):
        # SYSTEM_LOGICAL_PROCESSOR_INFORMATION has a 16-byte union.
        _fields_ = [('mask', ct.c_size_t), ('relation', ct.c_int), ('reserved', ct.c_uint64*2)]

    api = ct.WinDLL('kernel32.dll', winmode=0x800)
    api.GetCurrentProcess.restype = ct.c_void_p
    api.GetProcessAffinityMask.argtypes = [ct.c_void_p, ct.POINTER(ct.c_size_t), ct.POINTER(ct.c_size_t)]
    api.GetLogicalProcessorInformation.argtypes = [ct.POINTER(Info), ct.POINTER(ct.c_uint32)]
    return api, Info


def _windows_topology():
    """Count physical cores intersecting the process mask, including SMT siblings."""
    import ctypes as ct

    api, info = _windows_api()
    process, system = ct.c_size_t(), ct.c_size_t()
    if not api.GetProcessAffinityMask(api.GetCurrentProcess(), ct.byref(process), ct.byref(system)):
        return None, None, None
    mask = process.value & system.value
    if not mask:
        # Windows can report zero for a process spanning processor groups.
        return None, None, None
    # Both APIs describe the calling processor group. Count only cores
    # available in that group, even when the host has more than 64 CPUs.
    count = mask.bit_count()
    length = ct.c_uint32()
    api.GetLogicalProcessorInformation(None, ct.byref(length))
    if not 0 < length.value <= 1 << 20 or length.value % ct.sizeof(info):
        return count, None, None
    records = (info * (length.value // ct.sizeof(info)))()
    if not api.GetLogicalProcessorInformation(records, ct.byref(length)):
        return count, None, None
    covered = cores = usable = 0
    for entry in records:
        if entry.relation == 0 and entry.mask:  # RelationProcessorCore
            if covered & entry.mask:
                return count, None, None
            covered |= entry.mask
            cores += 1
            usable += bool(entry.mask & mask)
    if covered != system.value:
        return count, None, None
    return count, cores, usable


def _topology():
    try:
        logical = os.cpu_count()
    except (OSError, NotImplementedError):
        logical = None
    affinity = physical = usable = None
    try:
        if sys.platform == 'win32':
            affinity, physical, usable = _windows_topology()
        elif hasattr(os, 'sched_getaffinity'):
            affinity = len(os.sched_getaffinity(0))
    except (AttributeError, OSError, NotImplementedError):
        pass
    if not physical or not affinity:
        # psutil is optional in the browser and may be unavailable at desktop
        # startup. Failure of one probe must not discard an existing CPU mask.
        try:
            import psutil
        except (ImportError, OSError, NotImplementedError):
            pass
        else:
            if not physical:
                try:
                    physical = psutil.cpu_count(logical=False)
                except (psutil.Error, OSError, AttributeError, NotImplementedError, ValueError):
                    pass
            if not affinity:
                try:
                    affinity = len(psutil.Process().cpu_affinity())
                except (psutil.Error, OSError, AttributeError, NotImplementedError, ValueError):
                    pass
    return logical, affinity, physical, usable


def cpu_profile():
    """Current process limits. No runtime thread-pool queries or environment writes."""
    logical, affinity, physical, usable = _topology()
    known_placement = logical or usable
    logical = logical or max(affinity or 1, physical or 1)
    available = min(logical, affinity or logical)
    limits = _limits()
    if not known_placement or not affinity or not physical:
        # An unknown affinity or core count cannot justify a parallel team.
        threads, reason = 1, 'unknown_topology'
    else:
        # Without a core mask, excluding n logical CPUs can hide at most n
        # physical cores. Use that lower bound when SMT placement is unknown.
        usable = usable or max(1, physical - (logical - available))
        candidates = [(8, 'desktop_limit'), (logical, 'logical'), (available, 'affinity'),
                      (physical, 'physical'), (usable, 'affinity_cores')]
        candidates.extend((value, key) for key, value in limits.items())
        threads, reason = min(candidates, key=lambda pair: pair[0])
    raster = next(n for n in (8, 4, 2, 1) if n <= threads)
    return dict(logical=logical, physical=physical, available=available,
                available_physical=usable, threads=threads,
                native_threads=raster if raster >= 4 else 0, raster_threads=raster,
                reason=reason, limits=limits)


def native_library_path(name):
    """Resolve a bundled DLL, or a DLL from an explicitly trusted source-run directory."""
    if (name not in ('amg_cpu.dll', 'raster_cpu.dll') or sys.platform != 'win32'
            or os.getenv('PCB_THERMAL_NATIVE_64BIT') != '1'):
        raise OSError('native Windows x64 required')
    import ctypes as ct
    from pathlib import Path
    import sysconfig

    if ct.sizeof(ct.c_void_p) != 8 or sysconfig.get_platform() != 'win-amd64':
        raise OSError('native Windows x64 required')
    frozen = getattr(sys, 'frozen', False)
    base = getattr(sys, '_MEIPASS', None) if frozen else os.getenv('PCB_THERMAL_AMGCL_ROOT')
    try:
        root = Path(base or '')
        if not root.is_absolute() or '..' in root.parts or (not frozen and root.as_posix().startswith('//')):
            raise ValueError
        root = root.resolve(strict=True)
        if not frozen and root.as_posix().startswith('//'):
            raise ValueError
        if frozen:
            root = root / 'amgcl'
        # Resolve junctions and symlinks before checking containment. Do not
        # search the CWD, PATH, application settings or project directories.
        path = (root / name).resolve(strict=True)
        if path.parent != root or not path.is_file():
            raise ValueError
        return path
    except (OSError, ValueError, RuntimeError, TypeError):
        raise OSError('native CPU library missing or outside trusted directory') from None
