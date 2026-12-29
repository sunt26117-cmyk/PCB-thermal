"""Portable checks for opt-in AMGX large-board admission, budgets and same-step fallback."""
import argparse
import math
import os
from types import SimpleNamespace as NS
from unittest.mock import patch

import numpy as np
import scipy.sparse as sp

from electrical import amgx_backend as amgx, transient_backend as policy
from electrical.cudss_backend import MIB, Monitor, NoRoom, vram_limits
from nonlinear_step import PicardStepper
from verify_amgx_backend import Driver, emulate
from verify_gpu_extended import request


class KnownAnswerDriver(Driver):
    """Validate the C calls without storing a second CSR graph or solving on a GPU."""
    allocation_limit = 1800*MIB
    reject_request = None
    row_sum = 1.

    def __init__(self):
        super().__init__()
        self.requested = []

    def guard(self, extra=0):
        super().guard(extra)
        self.requested.append(extra)
        if extra == self.reject_request or extra > self.allocation_limit:
            raise NoRoom('insufficient VRAM headroom')

    def invoke(self, name, *args):
        if name == 'matrix_upload_all':
            _, n, nnz, dx, dy, rows, cols, values, diag = args
            assert n > 0 and nnz >= n and (dx, dy, diag) == (1, 1, None)
            assert rows.value and cols.value and values.value
            self.matrix_shape = n, nnz
        elif name == 'matrix_replace_coefficients':
            _, n, nnz, values, diag = args
            assert (n, nnz) == self.matrix_shape and values.value and diag is None
        elif name == 'solver_solve_with_0_initial_guess':
            self.y = self.rhs / self.row_sum
        elif name not in ('solver_setup', 'solver_resetup'):
            return super().invoke(name, *args)
        self.trace.append(name)
        return 0


def backend(**settings):
    return policy.TransientBackend(request(**settings), True, quadtree=True)


def check_admission():
    opt_in = dict(quadtree_amgx=True, large_board_amgx=True)
    for settings in (dict(quadtree_amgx=True), dict(opt_in, large_board_amgx='true'),
                     dict(large_board_amgx=True), dict(large_board_amgx=True, cudss_refine_reuse=True)):
        for n, nnz in ((700001, 700001), (680000, 6120000)):
            selected = backend(**settings)
            assert selected.max_nodes == 700000 and selected.max_nnz == 6000000
            assert selected.try_gpu(NS(shape=(n, n), nnz=nnz), None, 0, False) is None
            assert selected.stats['fallback'] == 'outside_validated_size_range'
    for settings in (dict(opt_in, quadtree_gpu_extended=False), dict(opt_in, quadtree_gpu=False),
                     dict(opt_in, thermal_mode='region'), dict(opt_in, transient_backend='auto'),
                     dict(opt_in, cudss_refine_reuse=True)):
        selected = backend(**settings)
        assert not selected.enabled and not selected.stats.get('large_board_amgx')
    for n, nnz in ((2000001, 2000001), (1700000, 16000001)):
        selected = backend(**opt_in)
        assert selected.try_gpu(NS(shape=(n, n), nnz=nnz), None, 0, False) is None
        assert selected.stats['fallback'] == 'outside_amgx_large_board_range'
        assert selected.stats['size_rejection'] == dict(nodes=n, nnz=nnz)


def check_memory_limits():
    # Test the actual shared free-VRAM reserve, cap and request margin.
    monitor = Monitor.__new__(Monitor)
    monitor.worker = monitor.failure = None
    monitor.total, monitor.base = 8192*MIB, 6400*MIB
    monitor.low = monitor.base
    monitor.reserve, monitor.budget = vram_limits(monitor.total, monitor.base)
    monitor.sample = lambda: monitor.base - 200*MIB
    assert (monitor.reserve, monitor.budget) == (3072*MIB, 2048*MIB)
    for n in (700000, 900000, 1120000):
        monitor.guard(amgx.large_board_vram_bytes(n, 7*n))
    try:
        monitor.guard(amgx.large_board_vram_bytes(1500000, 10500000))
    except NoRoom:
        pass
    else:
        raise AssertionError('large setup ignored the real monitor cap')
    for n in (700000, 900000, 1120000, 1500000):
        print(f'{n:,} rows, {7*n:,} entries, estimated setup '
              f'{math.ceil(amgx.large_board_vram_bytes(n, 7*n)/MIB):,} MiB GPU and '
              f'{math.ceil(amgx.large_board_host_bytes(n, 7*n)/MIB):,} MiB additional host')
    monitor.total, monitor.base = 4096*MIB, 3456*MIB
    monitor.low = monitor.base
    monitor.reserve, monitor.budget = vram_limits(monitor.total, monitor.base)
    try:
        monitor.guard(amgx.large_board_vram_bytes(900000, 6300000))
    except NoRoom:
        pass
    else:
        raise AssertionError('large setup ignored the lower-capacity device budget')


def check_large_matrix(matrix, *, fail_convergence=False):
    n, nnz = matrix.shape[0], matrix.nnz
    rhs = np.full(n, 0.125)
    selection = dict(quadtree_amgx=True, large_board_amgx=True, cache_gpu_symmetry=True)
    snapshot = dict(stage='quadtree_gpu_host', budget_bytes=1, available_bytes=2, rss_bytes=3)
    selected = backend(**selection)
    with (patch.object(policy, '_session') as create,
          patch.object(policy.memory, 'check_desktop_budget', return_value=(False, snapshot)) as guard):
        assert selected.try_gpu(matrix, rhs, 0, False) is None
        create.assert_not_called()
    assert selected.stats['fallback'] == 'quadtree_host_budget'
    assert selected.stats['host_rejection']['required_bytes'] == int(guard.call_args.args[1])
    assert guard.call_args.args[1] >= amgx.large_board_host_bytes(n, nnz)
    assert not selected.stats['amgx_large_board_active']

    def budget(stage, required):
        cap = 8*1024*MIB
        return required <= cap, dict(stage=stage, required_bytes=int(required), budget_bytes=cap)

    with patch.object(policy.memory, 'check_desktop_budget', side_effect=budget):
        selected = backend(**selection)
        with emulate(KnownAnswerDriver()) as driver:
            driver.reject_request = amgx.large_board_vram_bytes(n, nnz)
            assert selected.try_gpu(matrix, rhs, 0, False) is None
            assert 'insufficient VRAM headroom' in selected.stats['fallback'], selected.stats
            assert selected.stats['amgx_large_vram_rejection']['phase'] == 'setup'
            assert not selected.stats['amgx_large_board_active']
            assert 'matrix_upload_all' not in driver.trace

        data = request(**selection)
        selected = backend(**selection)
        net = NS(mesh=True, iterative=True, K=matrix, boundary=NS(variable=False, law=None))
        with emulate(KnownAnswerDriver()) as driver:
            with PicardStepper(net, None, data, None, {}, tree_backend=selected) as stepper:
                assert selected.try_gpu(matrix, rhs, 0, True) is None and not driver.trace
                try:
                    first = stepper._solve(matrix, rhs, 0, (.01, .5), None, None)
                    np.testing.assert_array_equal(first, rhs)
                    assert driver.matrix_shape == (n, nnz)
                    assert selected.stats['amgx_large_board_active']
                    matrix.data *= 2.
                    driver.row_sum = 2.
                    second = stepper._solve(matrix, rhs, 0, (.02, .5), None, first)
                    np.testing.assert_array_equal(second, rhs/2)
                    assert driver.trace.count('solver_resetup') == 1
                    assert selected.stats['main']['symmetry_hits'] == 2
                    assert selected.stats['main']['max_l1_W'] < 1e-10

                    # The CPU receives the current matrix, RHS and step
                    # parameters even after a live AMGX session rejects it.
                    matrix.data *= 2.
                    if fail_convergence:
                        driver.row_sum = 4.
                        driver.status = 3
                    else:
                        driver.allocation_limit = 128*MIB
                    args = (matrix, rhs, 0, (.04, .5), None, second)
                    with patch.object(stepper, '_cpu_solve', return_value=rhs/4) as cpu:
                        np.testing.assert_array_equal(stepper._solve(*args), rhs/4)
                        cpu.assert_called_once_with(*args)
                    if fail_convergence:
                        assert 'AMGX status 3' in selected.stats['fallback']
                        assert driver.trace.count('matrix_replace_coefficients') == 2
                    else:
                        assert selected.stats['amgx_large_vram_rejection']['phase'] == 'resetup'
                        assert 'insufficient VRAM headroom' in selected.stats['fallback']
                        assert driver.trace.count('matrix_replace_coefficients') == 1
                    assert selected.stats['gpu_calls'] == 2 and selected.stats['cpu_calls'] == 2
                    assert selected.session is None
                finally:
                    selected.close()


def banded(n, radius):
    """A diagonally dominant periodic stencil with exact unit row sums."""
    width = 1 + 2*radius
    row = np.arange(n, dtype=np.int32)
    columns = np.empty((n, width), np.int32)
    for i, offset in enumerate(range(-radius, radius+1)):
        columns[:, i] = (row + offset) % n
    values = np.full((n, width), -1.)
    values[:, radius] = width
    return sp.csr_matrix((values.ravel(), columns.ravel(), np.arange(n+1, dtype=np.int32)*width),
                         shape=(n, n))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--large-csr', action='store_true', help='Also exercise the 6,120,000-entry stencil')
    args = parser.parse_args()
    if not __debug__:
        parser.error('Verification requires Python assertions')
    with (patch.object(policy, 'sys', NS(platform='win32')),
          patch.dict(os.environ, PCB_THERMAL_NATIVE_64BIT='1', PCB_THERMAL_DISABLE_GPU='0')):
        check_admission()
        check_memory_limits()
        check_large_matrix(sp.eye(700001, format='csr'))
        print('PASS simulated 700001-row AMGX admission, preflight and same-step fallback')
        if args.large_csr:
            check_large_matrix(banded(680000, 4), fail_convergence=True)
            print('PASS simulated 6120000-entry AMGX upload, resetup and nonconvergence fallback')


if __name__ == '__main__':
    main()
