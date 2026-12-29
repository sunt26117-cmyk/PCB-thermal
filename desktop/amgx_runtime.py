"""Desktop-only AMGX opt-in. Never load a CUDA library in the HTTP server."""
import multiprocessing
import os
import struct
import sys
import sysconfig
import threading


def initial_status():
    if not os.environ.get('PCB_THERMAL_AMGX_ROOT'):
        return 'unconfigured'
    if (os.environ.get('PCB_THERMAL_DISABLE_GPU') == '1'
            or os.environ.get('CUDA_VISIBLE_DEVICES', 'auto').strip() in ('', '-1')):
        return 'disabled'
    if (sys.platform != 'win32' or struct.calcsize('P') != 8 or sysconfig.get_platform() != 'win-amd64'
            or os.environ.get('PCB_THERMAL_NATIVE_64BIT') != '1'):
        return 'unsupported'
    return 'pending'


def _self_test():
    # Session validates the trusted root, DLL origins, CUDA/AMGX ABI, NVML,
    # available VRAM and the actual FP64 residual. Exercise a numeric update
    # as well: some builds can load the library but cannot run on this GPU.
    import numpy as np
    import scipy.sparse as sp
    from electrical.amgx_backend import Session

    stats = dict(main=dict(factors=0, refactors=0, reuse=0, max_l1_W=0.))
    line = sp.diags([-1., 2., -1.], [-1, 0, 1], shape=(32, 32))
    matrix = sp.kronsum(line, line, format='csr')
    expected = np.linspace(0.001, 0.002, matrix.shape[0])
    session = Session(stats)
    try:
        for bump in (0., 0.5):
            matrix.setdiag(matrix.diagonal() + bump)
            actual = session.solve(matrix, matrix @ expected)
            if actual.dtype != np.float64 or not np.allclose(actual, expected, rtol=1e-9, atol=1e-12):
                raise RuntimeError('AMGX FP64 self-test mismatch')
    finally:
        session.close()
    if 'cleanup_error' in stats or stats['main']['resetups'] != 1:
        raise RuntimeError('AMGX resetup or cleanup failed')


def _probe_child():
    # Only status codes cross the process boundary. Exceptions may contain
    # local paths or driver information that do not belong in project data.
    from electrical import amgx_backend
    from electrical.cudss_backend import NoRoom
    try:
        amgx_backend.libraries()
    except (OSError, ValueError, RuntimeError):
        raise SystemExit(10)
    try:
        _self_test()
    except NoRoom:
        raise SystemExit(11)
    except Exception:
        raise SystemExit(12)


def _isolated_probe(timeout=30):
    proc = multiprocessing.get_context('spawn').Process(target=_probe_child, daemon=True)
    try:
        proc.start()
        proc.join(timeout)
        if proc.is_alive():
            proc.terminate()
            proc.join(2)
            if proc.is_alive():
                proc.kill()
                proc.join(2)
            return 'timeout'
        return {0: 'ready', 10: 'invalid_runtime', 11: 'no_memory'}.get(proc.exitcode, 'failed')
    finally:
        if not proc.is_alive():
            proc.close()


class RuntimeCheck:
    """One bounded check per server, shared across concurrent tabs."""

    def __init__(self):
        self.status = initial_status()
        self._lock = threading.Lock()

    def capabilities(self):
        status = self.status
        return dict(amgx=status == 'ready', amgx_status=status)

    def check(self):
        with self._lock:
            if self.status in ('pending', 'no_memory', 'timeout'):
                try:
                    self.status = _isolated_probe()
                except (OSError, RuntimeError, ValueError):
                    self.status = 'failed'
            return self.capabilities()
