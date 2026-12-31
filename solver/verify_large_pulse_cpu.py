"""Large CPU pulse routing, current-operator safety, and optional native tests."""
import argparse
from contextlib import closing
import ctypes as ct
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import patch

import numpy as np
from scipy import sparse

import engine
from adaptive import native_amg
from adaptive.boundaries import FrozenFactor
from adaptive.coupled import JacobiCG
from nonlinear_step import PicardStepper
from pcbthermal import memory
from verify_adaptive import coupled_payload


def pulse():
    return dict(runMode='pulse', heat=2., ambient=25., nonlinear={},
                electrical=dict(action='coupled', thermal_mode='smart', transient_backend='cpu',
                                large_board_cpu=True, auto_time_step=True))


def network(matrix):
    return NS(mesh=True, iterative=True, boundary=NS(law=None, variable=False), K=matrix)


def auto_selection():
    observed = dict(threads=8)
    native_amg._observe_team(NS(last_team_threads=lambda: 2), observed)
    assert observed == dict(threads=8)  # legacy validation pass, not a solver kernel
    native_amg._observe_team(NS(last_kernel_threads=lambda: 2), observed, 'amg', 4)
    assert observed == dict(threads=8, actual_threads=2, min_observed_threads=2, team_samples=1,
                            amg_threads=2, amg_samples=1, team_source='preconditioner')
    native_amg._observe_team(NS(), observed)
    assert 'actual_threads' not in observed and observed['team_samples'] == 1
    observed['steady_team_samples'] = 1
    native_amg._observe_team(NS(last_kernel_threads=lambda: 8), observed, 'short', 0)
    assert observed['zero_iterations'] == 1 and 'actual_threads' not in observed
    assert 'short_samples' not in observed
    native_amg._observe_team(NS(last_kernel_threads=lambda: 4), observed, 'short', 1)
    assert observed['main_team_samples'] == 1 and observed['amg_threads'] == 2
    assert observed['main_min_observed_threads'] == observed['main_short_threads'] == 4
    assert 'main_amg_threads' not in observed and 'main_diagonal_threads' not in observed
    native_amg._observe_team(NS(last_kernel_threads=lambda: 8), observed, 'amg', 2)
    assert observed['main_amg_threads'] == 8 and observed['main_amg_samples'] == 1
    assert observed['min_observed_threads'] == 2 and observed['main_min_observed_threads'] == 4
    assert observed['short_threads'] == 4 and observed['short_samples'] == 1
    # The old global scale allowed this unpaired edge past 1e-12*max(abs(A)).
    for value in (0., -0.5):
        matrix = sparse.csr_matrix(([1e15, 2., -1., value, 2.], [0, 1, 2, 1, 2], [0, 1, 3, 5]), shape=(3, 3))
        try:
            native_amg.check_thermal_operator(matrix)
        except native_amg.InvalidThermalOperator:
            pass
        else:
            raise AssertionError('unpaired local edge accepted')
    data = pulse()
    # The original 400 x 400 x 4 copper-grid admission check misses two
    # dielectric rows per XY cell. A switch to regular would lose auto steps.
    keep = native_amg.keep_pulse_grid
    for solver in ('auto', 'cg'):
        assert keep(data, solver, 869664, 960000)
        assert keep(data, solver, 650000, 700000)
        assert not keep(data, solver, 649999, 700000)
        assert not keep(data, solver, 960000, 960000)
        assert not keep(data, solver, 3000001, 4000000)
    assert not keep(data, 'direct', 869664, 960000)
    for extra in (dict(large_board_cpu=False), dict(cpu_opt_out=['fast_pulse_cpu']),
                  dict(transient_backend='gpu'), dict(auto_time_step=False),
                  dict(action='ampacity'), dict(thermal_mode='region'), dict(quadtree_gpu=True)):
        assert not keep(dict(data, electrical=data['electrical'] | extra), 'cg', 869664, 960000)
    candidate = native_amg.prefer_large_pulse
    k = NS(shape=(869664, 869664), nnz=6013702)
    ready = NS(solve_current=True, solve_diagonal_short=True, last_kernel_threads=True)
    with patch.object(native_amg, 'cpu_profile', return_value=dict(threads=2, raster_threads=2)), \
            patch.object(native_amg, '_load_library', return_value=ready) as dll, \
            patch.object(memory, 'check_desktop_budget', return_value=(True, {})) as enough:
        detail = dict(auto_cpu_skip='stale')
        with patch.object(native_amg, 'cpu_profile', return_value=dict(threads=1, reason='OMP_THREAD_LIMIT')):
            assert not candidate(data, k, detail=detail)
            assert detail == dict(auto_cpu_skip='cpu_thread_limit', auto_cpu_limit='OMP_THREAD_LIMIT')
        assert candidate(data, k, detail=detail) and 'auto_cpu_skip' not in detail
        assert 'auto_cpu_limit' not in detail
        assert not candidate(dict(data, electrical=data['electrical'] | dict(auto_time_step=False)),
                             k, detail=detail) and detail['auto_cpu_skip'] == 'manual_time_step'
        for changes in (dict(auto_time_step=False), dict(large_board_cpu=False),
                        dict(transient_backend='gpu'), dict(action='ampacity')):
            assert not candidate(dict(data, electrical=data['electrical'] | changes), k)
        assert not candidate(dict(data, runMode='steady'), k)
        assert not candidate(data, NS(shape=(649999,)*2, nnz=5000000))
        assert not candidate(data, NS(shape=(869664,)*2, nnz=24000001))
        dll.return_value = NS(solve_current=True)
        assert not candidate(data, k, detail=detail) and detail['auto_cpu_skip'] == 'old_library'
        dll.side_effect = OSError('not installed')
        assert not candidate(data, k, detail=detail) and detail['auto_cpu_skip'] == 'load_failed'
        enough.return_value = False, {}
        dll.reset_mock()
        assert not candidate(data, k, detail=detail) and detail['auto_cpu_skip'] == 'memory_budget'
        dll.assert_not_called()
    # A restored CPU-only archive can lack the older fast_pulse_cpu flag.
    # Test the selection on a real small network without allocating 650k rows.
    from electrical.coupling import probe_solver
    from copy import deepcopy
    # Exercise the real cost test, varying only the large-board entry point
    # to keep this desktop regression small. All four copper layers and all
    # three dielectric layers participate in the actual reference row count.
    dense, settings = coupled_payload(True, 'pulse', layers=4)
    dense.update(packages={}, sources=[['Q', 1, 10., 5., 8., 9., .03]])
    settings.update(thermal_mode='smart', transient_backend='cpu', auto_time_step=True,
                    large_board_cpu=True)
    base_dense = probe_solver(deepcopy(dense))
    assert base_dense['mesh'] == 'full_fine' and not base_dense['retained_auto_time_step']
    with patch.object(native_amg, 'LARGE_MIN_ROWS', 1):
        probe = probe_solver(deepcopy(dense))
        assert probe['mesh'] == 'quadtree' and probe['retained_auto_time_step']
        assert .85 <= probe['board_nodes'] / base_dense['board_nodes'] < 1
        settings['auto_time_step'] = False
        assert probe_solver(deepcopy(dense))['mesh'] == 'full_fine'
        settings['auto_time_step'] = True
        dense['sources'][0][4] = 14.
        assert probe_solver(deepcopy(dense))['mesh'] == 'full_fine'
    base, cfg = coupled_payload(True, 'pulse')
    cfg.update(thermal_mode='smart', transient_backend='cpu', auto_time_step=True, large_board_cpu=True)
    cfg['adaptive_mesh']['solver'] = 'auto'
    cfg.pop('fast_pulse_cpu', None)
    with patch.object(native_amg, 'prefer_large_pulse', return_value=True) as prefer:
        assert probe_solver(deepcopy(base))['solver'] == 'cg'
        assert prefer.called
        out = engine.run(deepcopy(base))
        assert out['electrical']['adaptive_mesh']['auto_reason'] == 'large_pulse_amgcl'
        from verify_boundaries import SINK
        for block in (dict(SINK, dynamic=False), dict(SINK, pads=[])):
            prefer.reset_mock()
            probe = probe_solver(deepcopy(dict(base, heatsinkBlocks=[block])))
            assert probe['solver'] == 'cg' and prefer.called
        prefer.reset_mock()
        assert probe_solver(deepcopy(dict(base, heatsinkBlocks=[SINK])))['solver'] == 'direct'
        prefer.assert_not_called()
        cfg['adaptive_mesh']['solver'] = 'direct'
        prefer.reset_mock()
        assert engine.run(deepcopy(base))['electrical']['adaptive_mesh']['solver'] == 'direct'
        prefer.assert_not_called()


def routing():
    data = pulse()
    cfg = data['electrical']
    net = network(None)
    ctx = dict(net=net, joule=object())
    select = engine._large_pulse_stats
    # No large arrays are needed to exercise the production routing boundaries.
    with patch.object(engine, '_solve_prepared', side_effect=lambda *args: args[3:]):
        for n, nnz, legacy in ((650000, 4550000, True), (700000, 6000000, True),
                               (700000, 6000001, False), (700001, 4900007, False),
                               (869664, 6013702, False), (3000000, 24000000, False)):
            net.K = NS(shape=(n, n), nnz=nnz)
            assert native_amg.supported_size(net.K) == legacy
            backend, auto, stats = engine.solve_prepared(data, ctx)
            assert backend is None and auto and stats['step_reuse'] and stats['large_board']
            assert stats['rows'] == n and stats['nnz'] == nnz and stats['chebyshev']
    for n, nnz in ((3000001, 24000000), (869664, 24000001), (650000, 649999)):
        net.K = NS(shape=(n, n), nnz=nnz)
        assert select(data, ctx, None)['fallback'] == 'large_operator_size'
    net.K = NS(shape=(649999, 649999), nnz=4500000)
    assert select(data, ctx, None) is None
    net.K = NS(shape=(869664, 869664), nnz=6013702)
    for count in (1, 2):
        profile = dict(threads=count, native_threads=0, raster_threads=count)
        with patch.object(engine, 'sys', NS(platform='win32')), \
                patch('pcbthermal.cpu_policy.cpu_profile', return_value=profile):
            stats = select(data, ctx, None)
            assert stats['threads'] == (2 if count == 2 else 0)
            assert ('fallback' in stats) == (count == 1)
            assert engine._native_cpu_stats(cfg)['fallback'] == 'cpu_thread_limit'
    assert select(data, ctx, object()) is None and select(data, dict(ctx, joule=None), None) is None
    for change in (dict(cpu_opt_out=['fast_pulse_cpu']), dict(large_board_cpu=False),
                   dict(large_board_cpu=1), dict(action='ampacity'), dict(thermal_mode='region')):
        assert select(dict(data, electrical=dict(cfg, **change)), ctx, None) is None
    for change in (dict(cpu_opt_out=['cpu_chebyshev']), dict(cpu_chebyshev=False)):
        assert not select(dict(data, electrical=dict(cfg, **change)), ctx, None).get('chebyshev')
    manual = dict(cfg, auto_time_step=False)
    fixed = select(dict(data, electrical=manual), ctx, None)
    assert fixed['steady_history'] and fixed['predict_increment'] and not fixed.get('step_reuse')
    for opts in (dict(predict_increment=False), dict(cpu_opt_out=['predict_increment'])):
        selected = select(dict(data, electrical=manual | opts), ctx, None)
        assert selected['steady_history'] and not selected.get('predict_increment')
    for opts in (dict(reject_over_target=True), dict(fast_pulse_reference=True), dict(transient_backend='gpu'),
                 dict(quadtree_gpu=True), dict(cpu_opt_out=['krylov_history'])):
        selected = select(dict(data, electrical=manual | opts), ctx, None)
        assert not selected.get('steady_history') and not selected.get('predict_increment')
    enabled = dict(cfg, krylov_history=True)
    steady = select(data, ctx, None)
    assert steady['steady_history'] and 'krylov_history' not in steady
    assert steady['predict_increment']
    for opts in (dict(predict_increment=False), dict(cpu_opt_out=['predict_increment']),
                 dict(krylov_history=True), dict(reject_over_target=True),
                 dict(fast_pulse_reference=True), dict(transient_backend='gpu')):
        assert not select(dict(data, electrical=cfg | opts), ctx, None).get('predict_increment')
    assert not select(dict(data, electrical=dict(cfg, steady_history=False)), ctx, None).get('steady_history')
    assert select(dict(data, electrical=enabled), ctx, None)['krylov_history']
    for extra in (dict(reject_over_target=True), dict(auto_time_step=False), dict(fast_pulse_reference=True),
                  dict(transient_backend='gpu'), dict(cpu_opt_out=['krylov_history'])):
        assert not select(dict(data, electrical=enabled | extra), ctx, None).get('krylov_history')
        assert not select(dict(data, electrical=enabled | extra), ctx, None).get('steady_history')
    net.boundary.variable = True
    stats = select(data, ctx, None)
    assert stats['changing_boundary'] and not stats.get('step_reuse')
    assert not stats.get('steady_history') and not stats.get('predict_increment')
    net.boundary.variable = False
    data.update(environment=dict(mode='metal'))
    stats = select(data, ctx, None)
    assert stats['schur_border'] == 3 and not stats.get('step_reuse')
    cfg['cpu_opt_out'] = ['bordered_amg_cpu']
    assert not select(data, ctx, None).get('schur_border')
    with closing(FrozenFactor(net, 3)) as factor, patch('adaptive.bordered_amg.FixedBorderedAMG') as factory:
        factor.native_stats = stats
        factory.return_value.setup_s = 0.
        factory.return_value.solve.return_value = ('bordered', 1, 0.)
        assert factor._cg(net.K, None, None) == 'bordered'
    # A compact Schur network may already have released the original CSR.
    net.K = None
    with PicardStepper(net, None, data, None, {}, joule=object()) as stepper:
        assert stepper._cache_adaptive_matrix


class DiagonalLibrary:
    """Small ctypes stand-in. A stale solve returns success with a wrong x."""
    stale = False
    short_status = 1

    @staticmethod
    def array(ptr, n):
        return np.ctypeslib.as_array(ct.cast(ptr, ct.POINTER(ct.c_double)), shape=(n,))

    def create(self, n, rows, cols, values, threads):
        return tuple(self.array(values, n))

    def destroy(self, handle):
        pass

    def solve(self, diagonal, rhs, x):
        self.array(x, len(diagonal))[:] = self.array(rhs, len(diagonal)) / diagonal
        return 1

    def solve_current(self, handle, n, nnz, rows, cols, values, rhs, x):
        assert n == nnz
        return self.solve(handle if self.stale else self.array(values, n), rhs, x)

    def solve_diagonal(self, threads, n, nnz, rows, cols, values, rhs, x):
        assert threads == 2 and n == nnz
        return self.solve(self.array(values, n), rhs, x)

    def solve_diagonal_short(self, *args):
        self.solve_diagonal(*args)
        return self.short_status


def sequence(lib, steps, *, n=64, tridiagonal=False, deny=()):
    K = sparse.diags(np.linspace(2., 3., n), format='csr')
    if tridiagonal:
        K += sparse.diags([-1., -1.], [-1, 1], shape=(n, n), format='csr')
    C = np.linspace(.001, .004, n)
    stats = dict(large_board=True, step_reuse=True, setups=0, calls=0, threads=2,
                 chebyshev=tridiagonal)
    with patch.object(native_amg, 'LARGE_MIN_ROWS', 1), patch.object(native_amg, '_load_library', return_value=lib), \
            patch.object(memory, 'check_desktop_budget', side_effect=lambda stage, size: (stage not in deny, {})), \
            PicardStepper(network(K), None, pulse(), None, {}, joule=object()) as stepper:
        stepper.log['native_amg'] = stats
        for i, (dt, weight) in enumerate(steps):
            matrix = (sparse.diags(C / dt) + weight * K).tocsr()
            expected = np.linspace(.01, .02, n) * (i+1)
            rhs = matrix @ expected
            seed = np.zeros_like(rhs)
            x = stepper._cpu_solve(matrix, rhs, 0, (dt, weight), None, seed)
            assert not seed.any()
            assert np.linalg.norm(rhs - matrix @ x) <= 1.e-10 * (1. + np.linalg.norm(rhs))
            np.testing.assert_allclose(x, expected, atol=1.e-9, rtol=0.)
    return stats


def operators(lib):
    # The window is relative to the original hierarchy, including both endpoints.
    # Changing dt and weight at fixed product still changes the actual matrix.
    steps = [(.01, .5), (.02, .5), (.005, 1.), (.0025, 1.), (.021, .5)]
    stats = sequence(lib, steps, n=4096, tridiagonal=not isinstance(lib, DiagonalLibrary))
    assert stats['setups'] == 2 and stats['reused_time_steps'] == 3 and stats['calls'] == 5, stats
    short = sequence(lib, [(.001, .5)], n=100000)
    assert short['short_calls'] == 1 and short['setups'] == 0 and short['short_iterations'] < 40, short


def estimate_selection():
    k = sparse.diags(np.arange(1., 65.), format='csr')
    lib = DiagonalLibrary()
    stats = dict(threads=2, large_board=True, step_reuse=True, calls=0, setups=0)
    rhs = np.full(k.shape[0], .002)
    with patch.object(native_amg, '_load_library', return_value=lib):
        with closing(native_amg.FixedAMG(k, stats)) as solver:
            stats['estimate_transient'] = True
            solver.solve(k, rhs, None)  # Older library.
            assert 'estimate_calls' not in stats
            lib.solve_estimate_current = lib.solve_current
            solver.solve(k, rhs*.001, None)  # Very small load.
            assert 'estimate_calls' not in stats
            solver.solve(k, rhs, None)
            assert stats['estimate_calls'] == 1
            lib.stale = True
            with np.testing.assert_raises(RuntimeError):
                solver.solve(2*k, rhs, None)  # Independent true-residual check.
            assert stats['estimate_calls'] == 1
            stats['estimate_transient'] = False
            solver.solve(k, rhs, None)
            assert stats['estimate_calls'] == 1


def native_large(lib):
    """Synthetic SPD operator matching the PCB2 size, independent of private geometry."""
    from pcbthermal.cpu_policy import cpu_profile, large_board_threads
    from time import perf_counter
    from sys import platform
    profile = cpu_profile()
    threads = large_board_threads(profile) if platform == 'win32' else 2
    if not threads:
        raise RuntimeError(f'Native multicore acceptance needs two eligible physical cores: {profile}')
    n = 869_664
    K = sparse.diags([-.20, -.10, -.15, 1., -.15, -.10, -.20],
                     [-36636, -336, -1, 0, 1, 336, 36636], shape=(n, n), format='csr')
    assert K.nnz == 6_013_702 and not native_amg.supported_size(K)
    C = np.linspace(.001, .004, n)
    stats = dict(large_board=True, step_reuse=True, calls=0, setups=0, threads=threads,
                 steady_calls=0, steady_team_samples=0, chebyshev=True)
    start = perf_counter()
    worst = 0.
    with patch.object(native_amg, '_load_library', return_value=lib), \
            PicardStepper(network(K), None, pulse(), None, {}, joule=object()) as stepper:
        stepper.log['native_amg'] = stats
        seed = np.zeros(n)
        for i, (dt, weight) in enumerate(((.001, .5), (.01, .5), (.02, .5), (.005, 1.), (.0025, 1.), (.021, .5))):
            matrix = (sparse.diags(C / dt) + weight * K).tocsr()
            expected = .1 + np.sin(np.arange(n)*.031) * (.03 + i*.001)
            rhs = matrix @ expected
            seed = stepper._cpu_solve(matrix, rhs, 0, (dt, weight), None, seed)
            residual = np.linalg.norm(rhs - matrix @ seed)
            assert residual <= 1.e-10 * (1. + np.linalg.norm(rhs))
            worst = max(worst, float(np.max(abs(seed - expected))))
    assert stats['short_calls'] == 1 and stats['setups'] == 2 and stats['calls'] == 5, stats
    assert stats['reused_time_steps'] == 3 and not stats.get('fallback') and worst < 1.e-8, stats
    assert stats['team_samples'] == 6 and stats['min_observed_threads'] == threads, stats
    assert stats['amg_samples'] == 5 and stats['short_samples'] == 1, stats
    assert stats['amg_threads'] == stats['short_threads'] == threads, stats
    print('Synthetic large pulse', K.shape, K.nnz, stats, 'max error', worst,
          'elapsed', perf_counter() - start, 'peak RSS', memory.peak_rss_bytes())


def fallback():
    steps = [(.01, .5), (.02, .5)]
    lib = DiagonalLibrary()
    lib.stale = True
    bad = sequence(lib, steps)
    assert bad['calls'] == 1 and 'solution rejected' in bad['fallback']
    old = NS(create=lib.create, solve=lib.solve, destroy=lib.destroy)
    rebuilt = sequence(old, steps)
    assert rebuilt['calls'] == rebuilt['setups'] == 2 and not rebuilt['step_reuse']
    assert sequence(old, [(.001, .5)], n=100000)['short_unavailable']
    lib.stale = False
    lib.short_status = 40
    retry = sequence(lib, [(.001, .5)], n=100000)
    assert retry['short_retries'] == retry['calls'] == 1
    # After a short PCG rejection the two BE half-steps and the following
    # midpoint have identical dt*weight. Reuse the resulting hierarchy even
    # though all three are under the short-step threshold.
    dt = 2./3060
    startup = [(dt/2, 1.)] * 4 + [(dt, .5)] * 2
    mixed = sequence(lib, startup, n=100000)
    assert mixed['calls'] == 6 and mixed['setups'] == mixed['short_retries'] == 1, mixed
    assert mixed['short_amg_reuses'] == 1 and not mixed.get('fallback')
    tail = sequence(lib, [startup[0], (np.nextafter(dt, 0.), .5), (.75*dt, .5)], n=100000)
    assert tail['setups'] == tail['short_retries'] == 2 and tail['short_amg_reuses'] == 1
    # An unavailable reuse budget must still close the hierarchy and retry
    # this exact midpoint through the ordinary guarded diagonal path.
    denied = sequence(lib, [startup[0], startup[-1]], n=100000, deny={'amg_reuse'})
    assert denied['short_retries'] == denied['memory_pauses'] == denied['diagonal_calls'] == 1
    lib.stale = True
    stale = sequence(lib, [startup[0], startup[-1]], n=100000)
    assert stale['calls'] == 1 and 'solution rejected' in stale['fallback']
    paused = sequence(lib, steps, deny={'amg_reuse'})
    assert paused['calls'] == paused['memory_pauses'] == paused['diagonal_calls'] == 1
    skipped = sequence(lib, steps[:1], deny={'amg_setup', 'diagonal_cg'})
    assert skipped['memory_pauses'] == skipped['diagonal_budget_skips'] == 1 and not skipped['calls']


def refresh_budget():
    """A discretionary refresh must not evict a usable hierarchy under pressure."""
    n = 32
    k = sparse.diags(np.linspace(1., 2., n), format='csr')
    cap, source = np.full(n, .04), np.linspace(.01, .1, n)
    net = network(k)
    net.correction_rhs = lambda state, hanging: np.zeros_like(state)
    ground = k.diagonal()

    def run(denied):
        checks = []
        stats = dict(large_board=True, step_reuse=True, threads=2, calls=0, setups=0,
                     steady_team_samples=0)

        def budget(stage, required):
            checks.append(stage)
            if stage == 'amg_refresh':
                assert required == native_amg.required_bytes(stepper._stage[1]) + 64*n
            return stage not in deny, dict(stage=stage)

        def advance(dt):
            nonlocal state, start
            checks.clear()
            new, _, _ = stepper.advance(state, start, dt, 1.)
            a = sparse.diags(cap/dt) + .5*k
            np.testing.assert_allclose(a @ (new-state), source-k@state, atol=1.e-12, rtol=0.)
            state, start = new, start+dt

        with patch.object(native_amg, 'LARGE_MIN_ROWS', 1), \
                patch.object(native_amg, '_load_library', return_value=DiagonalLibrary()), \
                patch.object(memory, 'process_rss_bytes', return_value=1024), \
                patch.object(memory, 'check_desktop_budget', side_effect=budget), \
                PicardStepper(net, None, pulse(), None, {}, joule=object()) as stepper:
            stepper.system = k, cap, None, ground, 0, None
            stepper._assemble = lambda *_: (k, cap, source, ground, 0, source, None, None, None, None)
            stepper.log['native_amg'] = stats
            state, start, deny = np.zeros(n), 0., set()
            advance(.01)
            owner = stepper.factor.native
            advance(.02)
            assert 'amg_refresh' not in checks and stepper.factor.native is owner
            deny = {'amg_refresh', 'amg_setup'}
            advance(.02)
            assert 'amg_refresh' in checks and 'amg_reuse' in checks and 'amg_setup' not in checks
            assert stepper.factor.native is owner and stats['stage_refresh_deferrals'] == 1
            assert 'fallback' not in stats and 'memory_paused' not in stats
            checks.clear()
            stepper.probe_step(state, start, .02, 1.)
            assert 'amg_refresh' not in checks and stepper.factor.native is owner
            deny = denied
            advance(.02)
            assert 'amg_refresh' in checks
            if 'amg_reuse' in deny:
                assert stats['fallback'] == 'AMGCL reuse budget' and stats['diagonal_calls']
            elif 'amg_setup' in deny:
                assert stats['fallback'] == 'AMGCL host budget' and stats['diagonal_calls']
            else:
                assert stats['stage_refreshes'] == 1 and stats['setups'] == 2
                assert stepper.factor.native is not owner and owner.handle is None
                deny = {'amg_refresh'}
                advance(.05)  # Beyond the 2x window, replacement is mandatory.
                assert 'amg_refresh' not in checks and stats['setups'] == 3

    run(set())
    run({'amg_refresh', 'amg_reuse'})
    run({'amg_setup'})


def fixed_graph():
    from nonlinear_step import _fixed_stage
    k = sparse.diags([-.2, 1., -.2], [-1, 0, 1], shape=(64, 64), format='csr')
    saved = k.copy()
    cap = np.linspace(.001, .004, 64)
    stages = []
    for dt, weight in ((.00033, 1.), (.00066, .5), (.02, .5)):
        stage = _fixed_stage(k, cap, dt, weight)
        assert np.shares_memory(k.indices, stage.indices) and np.shares_memory(k.indptr, stage.indptr)
        assert not stage.indices.flags.writeable and not stage.indptr.flags.writeable
        assert not np.shares_memory(k.data, stage.data)
        for other in stages:
            assert not np.shares_memory(other.data, stage.data)
        stages.append(stage)
        assert (stage != sparse.diags(cap/dt) + weight*k).nnz == 0
    np.testing.assert_array_equal(stages[0].data, 2*stages[1].data)
    assert (k != saved).nnz == 0 and k.indices.flags.writeable and k.indptr.flags.writeable
    assert _fixed_stage(k.tocsc(), cap, .01, .5) is None
    k[5, 5] = 0.
    k.eliminate_zeros()
    assert _fixed_stage(k, cap, .01, .5) is None


def stage_memory():
    """Compare traced allocations for one stage at the upper-budget row/nnz count."""
    import tracemalloc
    from nonlinear_step import _fixed_stage
    n, nnz = 1_826_472, 12_527_380
    if not memory.check_desktop_budget('stage_test', memory.process_rss_bytes()+80*nnz+128*n)[0]:
        raise MemoryError('Insufficient memory for the optional large synthetic assembly')
    k = sparse.diags([-.2, -.1, -.15, 1., -.15, -.1, -.2],
                     [-128409, -552, -1, 0, 1, 552, 128409], shape=(n, n), format='csr')
    assert k.nnz == nnz
    cap = np.linspace(.001, .004, n)
    dt, weight = 2./3060, .5
    peaks = {}
    for label, build in (('original', lambda: (sparse.diags(cap/dt) + weight*k).tocsr()),
                         ('shared', lambda: _fixed_stage(k, cap, dt, weight))):
        tracemalloc.start()
        try:
            stage = build()
            peaks[label] = tracemalloc.get_traced_memory()[1]
        finally:
            tracemalloc.stop()
        if label == 'original':
            ref = stage
        else:
            assert (stage != ref).nnz == 0
            assert np.shares_memory(k.indices, stage.indices) and np.shares_memory(k.indptr, stage.indptr)
    print('Stage assembly', n, nnz, 'traced peak bytes', peaks)


def short_switch(lib):
    """Replay the first PCB2 dt/weight switch on a synthetic stiff SPD line."""
    from nonlinear_step import _fixed_stage
    n, dt = 100_000, 2./3060
    k = sparse.diags([-1., 2.001, -1.], [-1, 0, 1], shape=(n, n), format='csr')
    cap = np.linspace(1.e-5, 2.e-5, n)
    truth = np.random.default_rng(35).normal(0., .1, n)
    real_budget = memory.check_desktop_budget

    def run(discard):
        stats = dict(large_board=True, step_reuse=True, setups=0, calls=0, threads=2,
                     steady_calls=0, steady_team_samples=0, chebyshev=True)

        def budget(stage, required):
            ok, detail = real_budget(stage, required)
            # Deny a second setup and recovery, never grant extra memory.
            if stage in ('amg_setup', 'amg_recovery') and stats['setups']:
                return False, dict(detail, budget_bytes=0)
            return ok, detail

        with patch.object(native_amg, 'LARGE_MIN_ROWS', 1), \
                patch.object(native_amg, '_load_library', return_value=lib), \
                patch.object(memory, 'check_desktop_budget', side_effect=budget), \
                PicardStepper(network(k), None, pulse(), None, {}, joule=object()) as stepper:
            stepper.log['native_amg'] = stats
            worst = 0.
            for i, key in enumerate([(dt/2, 1.)]*4 + [(dt, .5)]*2 + [(2*dt, .5)]):
                if i == 4 and discard:
                    # Control: reproduce the original unconditional disposal
                    # when the new stage still qualified for a short trial.
                    stepper.factor.close()
                a = _fixed_stage(k, cap, *key)
                rhs = a @ truth
                x = stepper._cpu_solve(a, rhs, 0, key, None, None)
                residual = float(np.linalg.norm(rhs-a@x))
                assert residual < 1.e-10*(1+np.linalg.norm(rhs))
                worst = max(worst, residual)
                assert np.max(abs(x-truth)) < 1.e-8
            print('Short switch', 'discard' if discard else 'reuse', 'iterations',
                  stepper.log['cg_iterations'], 'worst residual', worst, 'AMG calls', stats['calls'])
            assert stats['setups'] == 1 and stats['main_team_samples'] == 7
            assert stats['main_min_observed_threads'] == 2
            return stats

    control, current = run(True), run(False)
    assert control['calls'] == 4 and control['main_diagonal_samples'] == 3
    assert control['fallback'] == 'AMGCL host budget'
    assert control['main_setup_budget']['margin_bytes'] < 0 <= current['main_setup_budget']['margin_bytes']
    assert current['calls'] == current['main_amg_samples'] == 7
    assert current['short_retries'] == current['short_amg_reuses'] == 1
    assert 'fallback' not in current and not current.get('diagonal_calls')


class SmallCG:
    """Use the same checked CPU CG as the tiny-board baseline."""
    setup_s = 0.

    def __init__(self, matrix, stats):
        self.changing = bool(stats.get('step_reuse'))
        stats['setups'] += 1

    def solve(self, matrix, rhs, initial):
        solver = JacobiCG(matrix)
        return solver.solve(rhs, initial), solver.iterations, solver.residual

    def solve_with_image(self, matrix, rhs, initial):
        x, it, residual = self.solve(matrix, rhs, initial)
        return x, it, residual, matrix @ x.ravel()

    def close(self):
        pass


def stage_roundoff():
    from adaptive_time import ThermalClock
    start, end, base = 14/255, 30/255, 16/255/12
    for fast, reject in ((True, False), (False, False), (True, True)):
        clock = ThermalClock({}, reject=reject, fast=fast)
        clock.suggested = .0026143790849670404
        t = start
        samples = []
        for dt in clock.intervals(start, end, base, .05):
            samples.append(dt)
            t += dt
            clock.previous_dt = dt
            if len(samples) == 18:
                clock.suggested *= 2
        assert t == end
        if fast and not reject:
            assert len(samples) == 21 and min(samples) > .002
            assert clock.stats['rounded_stage_tails'] == 1
        else:
            assert len(samples) == 22 and 0 < samples[-1] < 1.e-14
        # A genuine short final interval still lands on its own endpoint.
        tiny = ThermalClock({}, fast=fast, reject=reject)
        tiny.suggested = .02
        rounded = []
        for dt in tiny.intervals(0., .02 + 3.21e-11, .02, .02):
            rounded.append(dt)
            tiny.previous_dt = dt
        assert len(rounded) == (1 if fast and not reject else 2)
        assert sum(rounded) == .02 + 3.21e-11
        clock = ThermalClock({}, fast=fast)
        steps = list(clock.intervals(0., .10001, .1, .1))
        assert len(steps) == 2 and abs(steps[-1] - .00001) < 1.e-14


def probe_counts():
    """Short and low-memory probe solves can have a team even without AMG calls."""
    from nonlinear_step import _probe_counts, _record_probe_cpu
    info = dict(cpu_probe_factors=0)
    stats = dict(threads=8, calls=3, setups=1, short_calls=4, team_samples=7, min_observed_threads=4)
    before = _probe_counts(stats)
    stats.update(short_calls=5, team_samples=8)
    _record_probe_cpu(info, stats, before)
    assert info == dict(cpu_probe_factors=0, cpu_probe_native_calls=1, cpu_probe_short_calls=1,
                        cpu_probe_min_threads=4, cpu_probe_team_samples=1)
    before = _probe_counts(stats)
    stats.update(diagonal_calls=2, min_observed_threads=2, team_samples=9, fallback=True, fallback_code='budget')
    _record_probe_cpu(info, stats, before)
    assert info['cpu_probe_team_samples'] == 2 and info['cpu_probe_min_threads'] == 2
    assert info['cpu_probe_native_calls'] == 3 and info['cpu_probe_diagonal_calls'] == 2
    assert info['cpu_probe_fallback'] == 'budget'
    # Rejected native tries and old DLLs must not create thread samples.
    fresh = dict(cpu_probe_factors=0)
    _record_probe_cpu(fresh, dict(setups=1, calls=1, threads=8, short_retries=2), _probe_counts({}))
    assert fresh == dict(cpu_probe_factors=1, cpu_probe_native_calls=1)


def event_cache():
    """An event probe owns its slot and must never poison the accepted DC state."""
    n = 64
    K = sparse.diags(np.linspace(2., 3., n), format='csr')
    connected = NS(_last_voltage=np.ones(4), _last_resistance=np.arange(4), _factor=object(), _fixed=None)
    saved_circuit = vars(connected).copy()
    load = NS(circuit=NS(members=(connected,)), last_power=1., last_drop=2.)
    initial = np.zeros(n)
    with patch.object(native_amg, 'LARGE_MIN_ROWS', 1), patch.object(native_amg, 'FixedAMG', SmallCG), \
            PicardStepper(network(K), None, pulse(), None, {}, joule=load, allow_warm_start=True) as stepper:
        stepper.system = K, np.ones(n), None, None, 0, None
        main = dict(large_board=True, threads=2, calls=0, setups=0)
        stepper.log['native_amg'] = main
        before = main.copy()
        warm = stepper._warm = object()
        main_stage = stepper._stage = ((.08, .5), K)
        stage_key = stepper.factor_scale = main_stage[0]
        factor = stepper.factor = FrozenFactor(stepper.net, 0)
        fail = False

        def trial(state, start, dt, scale, boundary_at, forced, depth, weight):
            assert stepper._probing and stepper._probe_cpu is not main
            connected._last_voltage = connected._last_resistance = connected._factor = connected._fixed = object()
            load.last_power = load.last_drop = 200.
            key = (dt, weight)
            if stepper._stage is None:
                stepper._stage = key, (weight * K + sparse.eye(n, format='csr') / dt)
            mat = stepper._stage[1]
            solution = stepper._cpu_solve(mat, np.full(n, float(scale)), 0, key, None, None)
            if fail:
                raise ValueError('test probe rejection')
            return solution, None, None

        def run(dt, power=1.):
            try:
                return stepper.probe_step(initial, 1., dt, power)
            finally:
                assert all(getattr(connected, attr) is obj for attr, obj in saved_circuit.items())
                assert (load.last_power, load.last_drop) == (1., 2.)
                assert main == before and stepper._warm is warm and stepper.factor is factor
                assert stepper._stage is main_stage and stepper.factor_scale is stage_key

        stepper._step = trial
        with patch.dict('os.environ', PCB_THERMAL_DISABLE_PROBE_CACHE='0'), \
                patch.object(memory, 'check_desktop_budget', return_value=(True, {})):
            first = run(.04)
            old = stepper._probe_slot[2]
            assert old is not factor and old.native is not None
            np.testing.assert_allclose(run(.04, 2.), 2.*first)
            assert stepper._probe_slot[2] is old
            acc = stepper._accelerator.stats
            assert acc['cpu_probe_hits'] == acc['cpu_probe_factors'] == 1
            run(.02)
            assert old.native is None and acc['cpu_probe_factors'] == 2
            stale = stepper._probe_slot[2]
            with patch.object(memory, 'check_desktop_budget', side_effect=lambda stage, size:
                              (stage != 'tree_probe_cache', {})):
                run(.02)
                assert stale.native is None and stepper._probe_slot is None and acc['probe_cache_limited']
            run(.01)
            borrowed = stepper._probe_slot[2]
            fail = True
            with np.testing.assert_raises_regex(ValueError, 'test probe rejection'):
                run(.01)
            assert stepper._probe_slot is None and borrowed.native is None
            fail = False
            run(.04)
            remaining = stepper._probe_slot[2]
    assert remaining.native is None


def changing_operators():
    """An updated K(T) still admits control based on the accepted step."""
    from verify_enclosure import METAL, payload
    for shell in (None, METAL):
        def trial(auto):
            data = payload(True, 'pulse', solver='cg', level=1, enclosure=shell)
            data['electrical'].update(thermal_mode='smart', transient_backend='cpu', auto_time_step=auto)
            if not auto:
                data['steps'] = 12
            result = engine.run(data)
            log = result['nonlinear_log']['transient']
            assert ('auto_time_step' in log) == auto and 'auto_time_step_skipped' not in log
            assert abs(log['max_balance_W']) < 1.e-6 and result['electrical']['resolved']
            assert abs(result['t'][-1]-.7) <= 1.e-12 and np.all(np.diff(result['t']) > 0)
            return [result['electrical']['peak_C'], result['electrical']['max_drop_mV'], result['z'][-1][0][0]]
        np.testing.assert_allclose(trial(True), trial(False), atol=.001, rtol=0.)
    regular, cfg = coupled_payload(False, 'pulse')
    cfg.update(thermal_mode='board', transient_backend='cpu', auto_time_step=True)
    r = engine.run(regular)
    log = r['nonlinear_log']['transient']
    assert 'auto_time_step' not in log and '规则网格' in log['auto_time_step_skipped']


def projection_safety():
    """A rejected guess, memory pressure or new A must never reuse stale Ax."""
    A = sparse.eye(20, format='csr')
    seed = np.zeros((20, 1))
    stats = dict(setups=0)
    with closing(FrozenFactor(network(A), 0)) as factor:
        factor.native = SmallCG(A, stats)
        def checked(matrix, step, power):
            factor.history_step = dict(stage='steady', iteration=step, dt=None, weight=None,
                                       scale=None, start=None)
            rhs = np.full_like(seed, power)
            x, _, _ = factor._fixed_pulse_solve(matrix, rhs, seed, stats)
            assert not seed.any() and np.max(abs(matrix @ x - rhs)) < 1.e-11
        checked(A, 1, 1.)
        checked(A, 2, 2.)
        checked(A, 3, 3.)
        assert stats.get('k_steady_used', 0)
        B = 2. * A
        checked(B, 4, 4.)
        assert factor._history.A is B and not factor._history.history
        checked(B, 5, 5.)
        with patch.object(factor.native, 'solve_with_image', side_effect=RuntimeError('rejected')):
            checked(B, 6, 6.)
        assert stats['krylov_retries'] == 1 and factor._history is None
        stats.pop('krylov_disabled')
        with patch.object(memory, 'check_desktop_budget', return_value=(False, {})):
            checked(A, 7, 7.)
        assert stats['krylov_disabled'] == 'budget' and factor._history is None


def prediction_guards():
    """The midpoint fits A_mid, which differs from the accepted operator."""
    from nonlinear_step import _fixed_seed, _midpoint_seed
    a = sparse.diags([2., 5., 11.], format='csr')
    v = np.array([.5, -.3, .21])
    start = np.array([4., 5., 6.])
    end = start + v
    start.flags.writeable = end.flags.writeable = False
    rhs = .625*(a @ v)
    np.testing.assert_allclose(_midpoint_seed(a, rhs, start, end), .625*v)
    assert _midpoint_seed(a, -rhs, start, end) is None
    assert _midpoint_seed(a, rhs, start, start) is None
    assert _midpoint_seed(a, rhs, start, end[:2]) is None
    assert _midpoint_seed(a, rhs*0., start, end) is None
    history = ((.2*v, .21*v), (.4*v, .42*v))
    np.testing.assert_allclose(_fixed_seed(a, a@(.6*v), .42*v, history, 1), .6*v)
    np.testing.assert_allclose(_fixed_seed(a, a@(.63*v), .6*v, history, 2), .63*v)
    assert _fixed_seed(a, a@(.42*v), .42*v, history, 1) is None
    assert _fixed_seed(a, a@(.6*v), .6*v, history, 2) is None
    assert _fixed_seed(a, rhs, .42*v, history[-1:], 1) is None
    # A third solve is not a substitute for the second correction. Do not
    # extrapolate a third correction across a step that stopped at two.
    first, second = history
    three = (first + (.22*v,), second + (.45*v,))
    np.testing.assert_allclose(_fixed_seed(a, a@(.63*v), .6*v, three, 2), .63*v)
    np.testing.assert_allclose(_fixed_seed(a, a@(.65*v), .6*v, three, 3), .65*v)
    np.testing.assert_allclose(_fixed_seed(a, a@(.63*v), .6*v, (first, three[1]), 3), .63*v)
    assert _fixed_seed(a, a@(.63*v), .6*v, (three[0], second), 3) is None
    with patch.object(sparse.csr_matrix, '__matmul__', side_effect=MemoryError):
        assert _fixed_seed(a, rhs, .42*v, history, 1) is None
        assert _midpoint_seed(a, rhs, start, end) is None


def fixed_schedule_prediction(automatic=False):
    """Over-limit reference, three Picard rounds and a separate pulse crossing."""
    from verify_electrical import fixture

    def solve(*, disabled=False, deny_memory=False):
        data, cfg = fixture()
        data.update(runMode='pulse', height=20., heat=.1, cool=0., steps=4, fields=True,
                    probes=[['P', 1, 10., 5., 1., 1.]])
        data['nonlinear']['tolP'] = 1.e-5
        cfg.update(action='coupled', thermal_mode='smart', transient_backend='cpu', large_board_cpu=True,
                   adaptive_mesh=dict(solver='cg', max_level=1), cell_mm=.5, current_A=9., alpha_per_K=.00393,
                   event_locator='high', rise_limit_K=.5)
        if automatic:
            cfg['auto_time_step'] = True
        if disabled:
            cfg.update(steady_history=False, predict_increment=False)
        check_budget = memory.check_desktop_budget

        def budget(stage, *args, **kwargs):
            if deny_memory and stage in ('pulse_history', 'increment_history'):
                return False, {}
            return check_budget(stage, *args, **kwargs)

        with patch.object(native_amg, 'LARGE_MIN_ROWS', 1), patch.object(native_amg, 'FixedAMG', SmallCG), \
                patch.object(memory, 'check_desktop_budget', budget):
            result = engine.run(data)
        log = result['nonlinear_log']
        pulse = log['transient']
        native = pulse['native_amg']
        assert log['steady_reference']['status'] == 'limit_exceeded'
        assert log['steady_reference']['converged'] and log['steady_reference']['peak_C'] > 175.
        assert not native.get('reference') and bool(native.get('step_reuse')) == automatic
        assert ('auto_time_step' in pulse) == automatic
        assert pulse['max_iterations'] == 3 and not pulse['subdivisions']
        counts = pulse['picard_step_counts']
        assert counts['3'] > 0 and sum(counts.values()) == pulse['steps']
        assert sum(int(k)*n for k, n in counts.items()) == pulse['iterations']
        assert pulse['max_balance_W'] < 1.e-6 and pulse['cg_max_residual_W'] < 1.e-9
        assert bool(pulse['acceleration'].get('cpu_probe_predictions')) == (automatic and not disabled)
        assert pulse['acceleration']['cpu_probe_native_calls'] > 0
        assert result['electrical']['first_exceeded']['method'] == 'brentq_rollback'
        if deny_memory:
            assert native.get('krylov_disabled') == 'budget'
        for key in ('k_steady_used', 'predicted_increments', 'predicted_corrections',
                    'three_round_steps', 'predicted_third'):
            assert bool(native.get(key)) == (not disabled and not deny_memory), key
        return result

    ref = solve(disabled=True)
    predicted = solve()
    assert predicted['cg_iterations'] < ref['cg_iterations']
    baseline = ref['nonlinear_log']['transient']
    assert predicted['nonlinear_log']['transient']['cg_iterations'] < baseline['cg_iterations']
    comparisons = [predicted]
    if not automatic:
        comparisons.append(solve(deny_memory=True))
    for result in comparisons:
        assert result['t'] == ref['t'] and result['verdict'] == ref['verdict']
        assert result['nonlinear_log']['iterations'] == ref['nonlinear_log']['iterations']
        pulse = result['nonlinear_log']['transient']
        for key in ('steps', 'iterations', 'matrix_builds', 'matrix_reuses'):
            assert pulse[key] == baseline[key], key
        for key in ('steady', 'z'):
            np.testing.assert_allclose(result[key], ref[key], atol=1.e-8, rtol=0.)
        for key in ('copper_W', 'max_drop_mV', 'peak_C'):
            np.testing.assert_allclose(result['electrical'][key], ref['electrical'][key], atol=1.e-8, rtol=0.)
        event = result['electrical']['first_exceeded']
        assert abs(event['time_s'] - ref['electrical']['first_exceeded']['time_s']) < 1.e-8


def compact_pad_feedback():
    """Overlapping pads, a temperature table and auxiliary temperature priority."""
    from physics_nonlinear import eval_component_powers
    unit = np.zeros((512, 2))
    unit[[3, 5], 0] = [.25, .75]
    unit[[5, 301], 1] = [.5, .5]
    sources = [[name, 1, 1., 1., 2., 2., 1.] for name in ('A', 'B')]
    models = {'A': dict(kind='power_table', tempNode='Pad', powerTable=[[25., 1.], [150., 3.]]),
              'B': dict(kind='alpha', tempNode='Junction', alpha=.003)}
    weights = engine._pulse_pad_map(unit)
    assert sparse.isspmatrix_csc(weights) and weights.nnz == 4
    for offset in (0., 40.):
        temperature = np.linspace(25., 110., 513) + offset
        def evaluate(w):
            return eval_component_powers(sources, models, temperature, w, {'Tj_B': 512}, 25.)
        powers, feedback, notes = evaluate(weights)
        ref, pads, expected = evaluate(unit)
        np.testing.assert_allclose(feedback, pads, atol=1e-12, rtol=0.)
        assert notes == expected and feedback[1] == temperature[-1]
        np.testing.assert_allclose(weights @ powers, unit @ ref, atol=1e-14, rtol=0.)
        assert abs((weights @ powers).sum()-powers.sum()) < 1e-13
    with patch.object(memory, 'check_desktop_budget', return_value=(False, {})):
        assert engine._pulse_pad_map(unit) is unit
    dense = np.ones((16, 2))/16
    assert engine._pulse_pad_map(dense) is dense


def compact_equivalence(automatic=True):
    from copy import deepcopy
    from adaptive.coupled import CoupledNetwork
    data, cfg = coupled_payload(True, 'pulse')
    data.update(packages={}, heat=.04, cool=0., fields=True)
    cfg.update(thermal_mode='smart', transient_backend='cpu', auto_time_step=automatic, large_board_cpu=True)
    cfg['adaptive_mesh']['solver'] = 'cg'
    with patch.object(native_amg, 'LARGE_MIN_ROWS', 1), patch.object(native_amg, 'FixedAMG', SmallCG):
        with patch.object(CoupledNetwork, 'finalize_fixed_pulse', return_value=None):
            ref = engine.run(deepcopy(data))
            fields = engine.LAST_FIELD_BYTES
        out = engine.run(data)
    log = out['nonlinear_log']['transient']
    stats = log['native_amg']
    assert stats['compact_pulse'] and stats['shared_graph_stages'] == log['matrix_builds']
    assert stats['pad_weights_nnz'] > 0
    assert bool(log.get('auto_time_step')) == automatic
    assert not ref['nonlinear_log']['transient']['native_amg'].get('compact_pulse')
    assert fields and fields == engine.LAST_FIELD_BYTES
    assert out['t'] == ref['t'] and out['electrical']['resolved']
    for name in ('peak_C', 'board_peak_C', 'max_drop_mV', 'copper_W', 'projected_W'):
        assert abs(out['electrical'][name] - ref['electrical'][name]) < 1.e-9, name
    assert log['max_balance_W'] < 1.e-6


def coupled(*, large, fast=False, reject=False, history=False, estimate=False):
    data, cfg = coupled_payload(True, 'pulse')
    data.update(heat=2., cool=2., fields=False, steps=12)
    data['sources'][0][2:4] = [10.13, 5.07]
    cfg.update(thermal_mode='smart', transient_backend='cpu', event_locator='high', rise_limit_K=.5,
               auto_time_step=True, tj_limits_C={'Q': 175.}, large_board_cpu=large,
               fast_auto_step=fast, quick_estimate=estimate, reject_over_target=reject, krylov_history=history)
    cfg['adaptive_mesh']['solver'] = 'cg'
    original, probe = PicardStepper._cpu_solve, PicardStepper.probe_step
    checks = set()
    probes = []

    def solve(self, matrix, rhs, border, key, signature, initial):
        if self._probing:
            assert 'native_amg' not in self.log
            assert not (self._probe_cpu or {}).get('estimate_transient')
        elif key not in checks:
            dt, weight = key
            K, C = self.system[:2]
            assert matrix.format == 'csr' and not border
            assert abs(matrix - (sparse.diags(C / dt) + weight * K)).max() < 1e-13
            checks.add(key)
        return original(self, matrix, rhs, border, key, signature, initial)

    def isolated(self, *args, **kwargs):
        refs = self.log, self._warm, self._stage, self.factor, self.factor_scale, self._fixed_history
        before = self.log.get('native_amg', {}).copy()
        trial = probe(self, *args, **kwargs)
        after = self.log, self._warm, self._stage, self.factor, self.factor_scale, self._fixed_history
        assert all(a is b for a, b in zip(refs, after)) and before == self.log.get('native_amg', {})
        probes.append(1)
        return trial

    with patch.object(native_amg, 'LARGE_MIN_ROWS', 1), patch.object(native_amg, 'FixedAMG', SmallCG), \
            patch.object(PicardStepper, '_cpu_solve', solve), patch.object(PicardStepper, 'probe_step', isolated):
        r = engine.run(data)
    log = r['nonlinear_log']['transient']
    event = r['electrical']['first_exceeded']
    assert len(checks) > 2 and probes and event['method'] == 'brentq_rollback'
    assert 0 < event['time_s'] < 2. and r['electrical']['resolved']
    assert log['acceleration']['gpu_calls'] == 0 and log['acceleration']['actual'] == 'cpu'
    assert max(abs(r['transient_balance_W']), abs(log['max_balance_W'])) < 1.e-6
    assert abs(r['electrical']['projected_W'] - r['electrical']['copper_W']) < 1.e-10
    if large:
        stats = log['native_amg']
        assert not stats.get('compact_pulse')  # This fixture includes a Cauer chain.
        assert bool(stats.get('estimate_transient')) == (fast and estimate and not reject)
        assert stats['large_board'] and stats['calls'] > stats['setups'] and stats['reused_time_steps'] > 0
        if history:
            assert stats.get('k_max_bytes') and 'krylov_disabled' not in stats
        if reject or history:
            assert not stats.get('predict_increment') and not log['acceleration'].get('cpu_probe_predictions')
        elif not fast:
            # Exercise accepted increments and rolling probes, not just dispatch.
            assert stats.get('predicted_increments', 0) > 0 and stats.get('predicted_corrections', 0) > 0
            assert log['acceleration'].get('cpu_probe_predictions', 0) > 0
    else:
        assert 'native_amg' not in log
    clock = log['auto_time_step']
    assert clock['target_K'] == ((.075 if estimate else .025) if fast and not reject else .01)
    assert bool(clock.get('reject_over_target')) == reject
    times = np.asarray(r['t'])
    assert clock['steps'] == len(times)-1 and np.all(np.diff(times) > 0)
    assert min(abs(times-2.)) < 1.e-12 and abs(times[-1]-4.) < 1.e-12
    return times, np.array([event['time_s'], r['transient_board_peak_C'], r['electrical']['peak_C']])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dll', type=Path, help='Optional native OpenMP library')
    parser.add_argument('--stage-memory', action='store_true', help='Run just the 1.83M-row assembly comparison')
    args = parser.parse_args()
    if args.stage_memory:
        stage_memory()
        raise SystemExit(0)
    with patch('electrical.transient_backend._session', side_effect=AssertionError('unexpected GPU session')):
        auto_selection()
        routing()
        operators(DiagonalLibrary())
        refresh_budget()
        fixed_graph()
        compact_pad_feedback()
        compact_equivalence()
        compact_equivalence(automatic=False)
        estimate_selection()
        fallback()
        stage_roundoff()
        projection_safety()
        prediction_guards()
        fixed_schedule_prediction()
        fixed_schedule_prediction(automatic=True)
        changing_operators()
        probe_counts()
        event_cache()
        if args.dll:
            lib = native_amg._bind(ct.CDLL(str(args.dll.resolve(strict=True)), winmode=0x1100))
            operators(lib)
            short_switch(lib)
            native_large(lib)
        reference = coupled(large=False)
        accelerated = coupled(large=True)
        np.testing.assert_allclose(accelerated[0], reference[0], atol=1.e-8, rtol=0.)
        np.testing.assert_allclose(accelerated[1], reference[1], atol=1.e-7, rtol=0.)
        projected = coupled(large=True, history=True)
        np.testing.assert_allclose(projected[0], reference[0], atol=1.e-8, rtol=0.)
        np.testing.assert_allclose(projected[1], reference[1], atol=1.e-7, rtol=0.)
        fast = coupled(large=True, fast=True)
        assert len(fast[0]) <= len(accelerated[0])
        preview = coupled(large=True, fast=True, estimate=True)
        assert len(preview[0]) <= len(fast[0])
        coupled(large=True, fast=True, reject=True, estimate=True)
    print('Large CPU pulse routing, step reuse, fallback and probe isolation passed')
