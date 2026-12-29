"""Small FP64 AMGX adapter checks. --native additionally requires a Windows GPU."""
import argparse
from contextlib import contextmanager
import ctypes as ct
import json
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import spsolve

from electrical import amgx_backend as amgx, transient_backend as policy
from electrical.cudss_backend import NoRoom


def stats(mode='resetup'):
    return dict(amgx_reuse=mode, main=dict(factors=0, refactors=0, reuse=0, max_l1_W=0.))


@contextmanager
def rejects(message):
    try:
        yield
    except RuntimeError as exc:
        assert message in str(exc), str(exc)
    else:
        raise AssertionError('accepted ' + message)


def array(ptr, n, dtype=ct.c_double):
    return np.ctypeslib.as_array((dtype*n).from_address(ptr.value))


class Driver:
    """Model the handles, CSR uploads and solver status at the C API boundary."""
    fail = ''
    status = 0
    corrupt = 0
    index = 2
    room = True
    closed = False

    def __init__(self):
        self.live, self.trace = [], []

    def monitor(self, report, cu):
        assert cu is self
        report.update(device_index=self.index, device_pci_bus_id='0000:03:00.0')
        return self

    def guard(self, extra=0):
        assert not self.closed
        if not self.room:
            raise NoRoom('VRAM')

    def close(self):
        assert not self.live
        self.closed = True

    def cudaRuntimeGetVersion(self, out):
        out._obj.value = 12090
        return 0

    def cudaSetDevice(self, index):
        assert index == self.index
        return 0

    def cudaGetDevice(self, out):
        out._obj.value = self.index
        return 0

    def cudaDeviceGetPCIBusId(self, buf, size, index):
        buf.value = b'0000:03:00.0'
        return 0

    def cudaDeviceSynchronize(self):
        return 0

    def __getattr__(self, name):
        assert name.startswith('AMGX_'), name
        return lambda *args: self.invoke(name[5:], *args)

    def invoke(self, name, *args):
        self.trace.append(name)
        if self.fail == name:
            return 7
        if name == 'get_api_version':
            args[0]._obj.value, args[1]._obj.value = 1, 0
        elif name == 'get_build_info_strings':
            args[0]._obj.value = b'2.5.0'
        elif name.endswith('_create'):
            handle = args[0]._obj
            handle.value = len(self.live) + 1
            self.live.append((name.removesuffix('_create'), handle.value))
            if name == 'resources_create':
                assert args[2:4] == (None, 1) and args[4]._obj.value == self.index
            elif name == 'config_create':
                if self.fail == 'config_parse':
                    return 7  # AMGX allocated the handle before parsing the options.
                self.cfg = json.loads(args[1])
                assert self.cfg['exception_handling'] == 0
            else:
                assert args[2] == 8193
        elif name.endswith('_destroy'):
            assert self.live.pop() == (name.removesuffix('_destroy'), args[0].value)
        elif name == 'matrix_upload_all':
            _, n, nnz, dx, dy, rows, cols, vals, diag = args
            assert (dx, dy, diag) == (1, 1, None)
            self.a = sp.csr_matrix((array(vals, nnz), array(cols, nnz, ct.c_int),
                                    array(rows, n+1, ct.c_int)), shape=(n, n), copy=True)
        elif name == 'matrix_replace_coefficients':
            _, n, nnz, vals, diag = args
            assert (n, nnz, diag) == (self.a.shape[0], self.a.nnz, None)
            self.a.data[:] = array(vals, nnz)
        elif name in ('solver_setup', 'solver_resetup'):
            self.operator = self.a.copy()
        elif name == 'vector_upload':
            self.rhs = array(args[3], args[1]).copy()
        elif name == 'solver_solve_with_0_initial_guess':
            self.y = spsolve(self.operator, self.rhs)
            if self.corrupt:
                self.y[0] += 1.
                self.corrupt -= 1
        elif name == 'solver_get_status':
            args[1]._obj.value = self.status
        elif name == 'solver_get_iterations_number':
            args[1]._obj.value = 3
        elif name == 'vector_download':
            array(args[1], len(self.y))[:] = self.y
        else:
            assert name in ('register_print_callback', 'initialize', 'finalize', 'vector_set_zero')
        return 0


@contextmanager
def emulate(driver=None):
    driver = Driver() if driver is None else driver
    with patch.object(amgx, '_load', return_value=(driver, driver)), \
            patch.object(amgx, 'Monitor', driver.monitor):
        yield driver
    assert driver.closed and 'finalize' == driver.trace[-1] and not driver.live


def equations(mode):
    side = 32
    line = sp.diags([-1., 2., -1.], [-1, 0, 1], shape=(side, side))
    a = sp.kronsum(line, line, format='csr')
    b = np.linspace(0.001, 0.002, side*side)
    report = stats(mode)
    session = amgx.Session(report)
    try:
        for k in range(4):
            # The exact same CSR object changes in place. Exercise an RHS-only
            # update, fresh mass terms and then a return to the original system.
            if k >= 2:
                a.setdiag(a.diagonal() + (0.5 if k == 2 else -0.5))
            rhs = b*(k+1)
            y = session.solve(a, rhs, False)
            np.testing.assert_allclose(y, spsolve(a, rhs), rtol=1e-10, atol=1e-13)
            assert y.dtype == np.float64 and np.linalg.norm(a @ y - rhs, 1) < 1e-10
    finally:
        session.close()
        session.close()
    main = report['main']
    assert 'cleanup_error' not in report, report
    assert (main['factors'], main['refactors'], main['reuse']) == (3, 2, 1)
    assert (main['setups'], main['resetups']) == ((1, 2) if mode == 'resetup' else (3, 0))
    assert main['iterations'] >= main['max_iterations'] > 0
    return report


def check_rejections():
    a, b = sp.eye(8, format='csr'), np.ones(8)
    with rejects('reuse policy'):
        amgx.Session(stats('unexpected'))
    for failure in ('config_create', 'config_parse'):
        with emulate() as driver:
            driver.fail = failure
            report = stats()
            with rejects('AMGX_config_create returned 7'):
                amgx.Session(report)
            cleanup = ['config_destroy'] if failure == 'config_parse' else []
            assert driver.trace[driver.trace.index('config_create')+1:] == cleanup + ['finalize']
            assert 'cleanup_error' not in report
    with emulate() as driver:
        driver.fail = 'vector_create'
        with rejects('AMGX_vector_create'):
            amgx.Session(stats())
    with emulate() as driver:
        session = amgx.Session(stats())
        try:
            with rejects('already active'):
                amgx.Session(stats())
            for bad in (b.astype(np.float32), b[:, None], b*np.inf):
                with rejects('invalid FP64'):
                    session.solve(a, bad)
            with rejects('main equation'):
                session.solve(a, b, True)
            with rejects('non-SPD'):
                session.solve(-a, b)
            driver.corrupt = 1
            np.testing.assert_array_equal(session.solve(a, b), b)
            assert session.main['refinements'] == 1
            with rejects('pattern changed'):
                session.solve(a + sp.diags([1.], [1], shape=a.shape), b)
            driver.room = False
            with rejects('VRAM'):
                session.solve(a, b)
            driver.room = True
            driver.index += 1
            with rejects('device changed'):
                session.solve(a, b)
        finally:
            session.close()
    with emulate() as driver:
        session = amgx.Session(stats())
        try:
            session.solve(a, b)
            driver.fail = 'solver_resetup'
            with rejects('AMGX_solver_resetup'):
                session.solve(2*a, b)
            with rejects('incomplete AMGX update'):
                session.solve(a, b)
        finally:
            session.close()
    for field, value, failure in (('status', 3, 'status 3'), ('corrupt', 3, 'residual rejected'),
                                  ('fail', 'solver_setup', 'AMGX_solver_setup')):
        with emulate() as driver:
            setattr(driver, field, value)
            session = amgx.Session(stats())
            try:
                with rejects(failure):
                    session.solve(a, b)
            finally:
                session.close()
            if field == 'status':
                assert 'vector_download' not in driver.trace


def check_paths():
    for root in ('relative', '//server/share'):
        with patch.dict(os.environ, PCB_THERMAL_AMGX_ROOT=root), rejects('absolute local'):
            amgx.libraries()
    with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ, PCB_THERMAL_AMGX_ROOT=tmp):
        with rejects('runtime missing'):
            amgx.libraries()
        for name in amgx.DLLS:
            (Path(tmp)/name).touch()
        assert all(p.parent == Path(tmp).resolve() for p in amgx.libraries())


def check_policy():
    data = dict(runMode='pulse', electrical=dict(transient_backend='gpu', quadtree_gpu=True,
                quadtree_gpu_extended=True, quadtree_amgx=True, thermal_mode='smart'))
    a, b = sp.eye(100000, format='csr'), np.ones(100000)
    with emulate() as driver, patch.object(policy, 'sys', SimpleNamespace(platform='win32')), \
            patch.dict(os.environ, PCB_THERMAL_NATIVE_64BIT='1', PCB_THERMAL_DISABLE_GPU='0'):
        backend = policy.TransientBackend(data, True, quadtree=True)
        try:
            assert backend.try_gpu(a, b, 0, True) is None and not driver.trace
            x = backend.try_gpu(a, b, 0, False)
            assert x is not None, backend.stats
            np.testing.assert_array_equal(x, b)
            a.data[10] = 2.
            np.testing.assert_array_equal(backend.try_gpu(a, b, 0, False), b/a.diagonal())
            assert backend.stats['main']['resetups'] == 1
            driver.status = 3
            assert backend.try_gpu(a, b, 0, False) is None
            assert 'status 3' in backend.stats['fallback']
            assert driver.closed and backend.session is None and not backend.enabled
            assert (backend.stats['gpu_calls'], backend.stats['cpu_calls']) == (2, 2)
            assert backend.stats['actual'] == 'mixed' and backend.stats['gpu_solver'] == 'amgx'
        finally:
            backend.close()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--native', action='store_true')
    args = parser.parse_args()
    if not __debug__:
        parser.error('Verification requires Python assertions')
    check_paths()
    check_rejections()
    check_policy()
    for mode in ('resetup', 'rebuild'):
        with emulate() as driver:
            equations(mode)
            assert driver.trace.count('matrix_upload_all') == 1
            assert driver.trace.count('matrix_replace_coefficients') == 2
            amg = driver.cfg['solver']['preconditioner']
            assert (amg['structure_reuse_levels'] > 0) == (mode == 'resetup')
            assert amg['presweeps'] == amg['postsweeps']
    print('PASS AMGX adapter emulation, FP64 residual checks, guards and cleanup')
    if args.native:
        for mode in ('resetup', 'rebuild'):
            print(json.dumps(equations(mode), allow_nan=False))
        print('PASS native AMGX FP64, two sessions, 1024 rows')
