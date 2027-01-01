"""Desktop automatic routing, same-RHS recovery and numerical error isolation."""
from contextlib import ExitStack
from copy import deepcopy
import os
from types import SimpleNamespace as NS
from unittest.mock import patch

import numpy as np
from scipy import sparse

import engine
from adaptive import auto_solver, native_amg
from adaptive.boundaries import FrozenFactor
from adaptive.coupled import _choose_fast
from electrical import transient_backend
from pcbthermal import cpu_policy, memory


def request():
    mesh = dict(enabled=True, solver='auto')
    return dict(runMode='pulse', nonlinear={}, adaptive_mesh=mesh,
                electrical=dict(solver_policy='auto_fast', action='coupled', thermal_mode='smart',
                                transient_backend='cpu', auto_cudss=True, large_board_cpu=True,
                                fast_pulse_cpu=True, bordered_amg_cpu=True, adaptive_mesh=mesh))


def choices():
    def plan(n=110000, *, variable=False, border=0, thermal=None, mesh=None, steady=False,
             cg=True, direct=True, **cfg):
        data = request()
        data['electrical'].update(cfg)
        data['adaptive_mesh'].update(mesh or {})
        if steady:
            data['runMode'] = 'steady'
        if border:
            data['environment'] = dict(mode='metal')
        net = NS(K=NS(shape=(n,n)), boundary=NS(variable=variable, law=thermal))
        matrix = NS(shape=(n+border,n+border), nnz=6*n)
        original = deepcopy(data)
        routes = auto_solver.choose(data, net, matrix, border, cg_ok=cg, direct_ok=direct)['routes']
        assert data == original
        return routes

    assert plan(99999) == ['direct', 'cpu_cg']
    assert plan(cg=False) == ['direct']
    assert plan(99999, direct=False) == ['cpu_cg']
    assert set(plan()) == {'amgcl', 'cudss', 'cpu_cg'}
    fixed = NS(variable=False, law=None)
    matrix = NS(shape=(322392,322392), nnz=2191400)
    net = NS(K=matrix, boundary=fixed)
    for duration, steps, first in ((.008,4,'amgcl'), (2.,12,'cudss')):
        data = dict(request(), steps=steps, heat=duration)
        result = auto_solver.choose(data, net, matrix, 0, cg_ok=True, direct_ok=True)
        assert result['routes'][0] == first and result['routes'][-1] == 'cpu_cg'
        assert data['steps'] == steps and data['heat'] == duration
    assert plan(500001) == ['amgcl', 'cpu_cg']
    assert plan(790566, border=3) == ['schur', 'cpu_cg']
    assert plan(790566, variable=True, border=3) == ['block_pcg', 'cpu_cg']
    assert plan(790566, steady=True) == ['amgcl', 'cpu_cg']
    assert plan(790566, steady=True, variable=True) == ['direct', 'cpu_cg']
    assert plan(790566, border=2) == ['direct', 'cpu_cg']
    assert plan(790566, border=3, bordered_amg_cpu=False) == ['direct', 'cpu_cg']
    assert plan(650000, auto_time_step=False) == ['amgcl', 'cpu_cg']
    assert plan(3000001) == ['direct', 'cpu_cg']
    assert plan(variable=True) == ['direct', 'cpu_cg']
    assert plan(thermal=NS(local=False), variable_copper_amg=True) == ['amgcl', 'cpu_cg']
    assert plan(thermal=NS(local=True), variable_copper_amg=True) == ['direct', 'cpu_cg']
    for option in ['net_coarsen', 'load_focus', 'protect_high_loss', 'source_patch_detail']:
        assert 'cudss' not in plan(mesh={option:True})
    for option in ['auto_time_step','reject_over_target','quadtree_amgx','quadtree_gpu_extended']:
        assert 'cudss' not in plan(**{option:True})
    assert plan(fast_pulse_cpu=False) == ['cudss', 'cpu_cg']
    with patch.object(memory, 'check_desktop_budget', return_value=(False, {})):
        assert plan() == ['cudss', 'cpu_cg']
        assert plan(auto_cudss=False) == ['direct', 'cpu_cg']
        assert plan(790566, direct=False, border=3) == ['cpu_cg']
    with patch.object(memory, 'check_desktop_budget', side_effect=lambda stage, cost: (stage != 'amg_auto', {})):
        # Legacy library has no steady certificate, so never use its transient kernel.
        assert plan(790566, direct=False, border=3) == ['cpu_cg']
        with patch.object(native_amg._load_library(), 'solve_diagonal_steady', 1, create=True):
            assert plan(direct=False) == ['cudss', 'diagonal_omp', 'cpu_cg']
            assert plan(790566, direct=False, border=3) == ['diagonal_omp', 'cpu_cg']
            assert plan(790566, direct=False, cpu_opt_out=['fast_pulse_cpu']) == ['cpu_cg']
            assert plan(790566, direct=False, steady=True) == ['cpu_cg']
            assert plan(790566) == ['direct', 'cpu_cg']
    with patch.dict(os.environ, PCB_THERMAL_DISABLE_GPU='1'):
        assert plan() == ['amgcl', 'cpu_cg']
    assert not auto_solver.requested(dict(request(), electrical={'action':'coupled'}))
    print('PASS ordered candidates, size, budget, enclosure, fixed clock and variable K(T) guards')


def recovery(gpu_fails):
    # Inject failures into the real dispatch, with no physical CUDA requirement.
    data = request()
    K = sparse.eye(109662, format='csr')
    rhs = np.linspace(0., 1., K.shape[0])[:,None]
    net = NS(K=K, mesh=True, iterative=False, boundary=NS(variable=False, law=None))
    meta = {}
    assert _choose_fast(data, net, meta, K, 0, True)
    assert meta['auto_plan']['routes'] == ['amgcl','cudss','cpu_cg']
    calls = []

    def reject(*args):
        calls.append('amgcl')
        raise RuntimeError('injected hierarchy failure')

    def attempt(matrix, b, probe):
        assert matrix is K and not probe and np.array_equal(b, rhs[:,0])
        calls.append('gpu')
        if gpu_fails:
            raise RuntimeError('injected CUDA rejection')
        return b.copy()

    def cpu(factor, matrix, b, initial, *, trial):
        assert matrix is K and np.array_equal(b, rhs)
        calls.append('cpu')
        return b.copy()

    def run(d, ctx, observer, backend, clock, stats):
        assert backend.wait_for_native and not clock
        with patch.object(transient_backend, '_session', return_value=NS(solve=attempt,close=lambda:None)), \
                patch.object(native_amg, 'FixedAMG', side_effect=reject), patch.object(FrozenFactor, '_cg_once', cpu):
            factor = FrozenFactor(net, 0)
            factor.native_stats = stats
            assert backend.try_gpu(K, rhs[:,0], 0, True) is None and backend.wait_for_native
            for _ in range(2):
                answer = backend.try_gpu(K, rhs[:,0], 0, False)
                if answer is None:
                    answer = factor.solve(K, rhs, np.zeros(1))
                assert np.array_equal(answer.ravel(), rhs.ravel())
            assert backend.stats['cpu_calls'] + backend.stats['gpu_calls'] == 3
        return backend.stats

    with patch.object(engine, '_solve_prepared', run):
        stats = engine.solve_prepared(data, dict(net=net, joule=object()))
    assert stats['gpu_calls'] == (0 if gpu_fails else 2)
    assert calls == (['amgcl','gpu','cpu','cpu'] if gpu_fails else ['amgcl','gpu','gpu']), calls
    assert net.gpu_retry is None and data == request()
    print('PASS same RHS after rejection:', calls)


def direct_retry():
    K = sparse.diags([1.,2.,3.],format='csr')
    rhs = np.ones((3,1))
    for probe in (True,False):
        net = NS(K=K, iterative=False, boundary=NS(variable=False, law=None),
                 factor=lambda matrix: (_ for _ in ()).throw(MemoryError('allocation')))
        meta = dict(solver='direct')
        assert not _choose_fast(request(), net, meta, K, 0, True)
        factor = FrozenFactor(net, 0)
        factor.is_probe = probe
        assert np.allclose(K @ factor.solve(K, rhs, np.ones(1)), rhs)
        assert net.iterative == (not probe) and meta['solver'] == ('direct' if probe else 'cg')
    net.iterative = False
    for error in (ValueError('singular'), KeyboardInterrupt()):
        with patch.object(FrozenFactor, '_direct', side_effect=error):
            try:
                FrozenFactor(net,0).solve(K, rhs, np.ones(1))
            except (ValueError, KeyboardInterrupt) as caught:
                assert caught is error
            else:
                raise AssertionError('suppressed invalid input or cancellation')
    print('PASS direct-factor error recovery, isolated probe, singular input and cancellation')


if __name__ == '__main__':
    with ExitStack() as stack:
        stack.enter_context(patch.dict(os.environ, PCB_THERMAL_NATIVE_64BIT='1',
                                      PCB_THERMAL_DISABLE_GPU='0', CUDA_VISIBLE_DEVICES='0'))
        # Only simulate Windows in the routing code. threadpoolctl must see the host OS.
        windows = NS(platform='win32', maxsize=2**63-1)
        for module in (transient_backend, auto_solver, engine):
            stack.enter_context(patch.object(module, 'sys', windows))
        assert auto_solver.requested(request())
        stack.enter_context(patch.object(native_amg, 'cpu_profile', return_value=dict(native_threads=8)))
        stack.enter_context(patch.object(cpu_policy, 'cpu_profile', return_value=dict(native_threads=8)))
        stack.enter_context(patch.object(auto_solver, 'large_board_threads', return_value=8))
        stack.enter_context(patch.object(native_amg, '_load_library', return_value=NS(
            solve_current=1,solve_border_current=1,solve_diagonal_short=1,last_kernel_threads=1)))
        stack.enter_context(patch.object(memory, 'check_desktop_budget', return_value=(True, {})))
        choices()
        recovery(False)
        recovery(True)
        direct_retry()
