"""Small Schur solver regressions. Run python -B solver/verify_bordered_amg.py.

The default uses sparse LU for the interior kernel on small quadtree matrices.
Pass --dll <trusted amg_cpu.dll> on Windows to also test both native smoothers.
"""
import argparse
from contextlib import closing
import ctypes
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import splu

import engine
from adaptive import bordered_amg, native_amg
from adaptive.boundaries import FrozenFactor
from nonlinear_step import PicardStepper
from pcbthermal import fvm, memory
from verify_ecu_thermal import housing
from verify_electrical import fixture
from verify_enclosure import PLASTIC


def stats(border):
    return dict(schur_border=border, calls=0, setups=0, threads=1)


class DirectInner:
    """One exact interior solve per call, with observable setup and release."""
    def __init__(self, matrix, log):
        self.matrix = matrix
        self.lu = splu(matrix.tocsc())
        self.setup_s = 0.
        self.close = Mock()
        self.solve = Mock(side_effect=self._solve)
        log['setups'] += 1

    def _solve(self, matrix, rhs, initial):
        assert matrix is self.matrix
        self.close.assert_not_called()
        if initial is not None:
            assert initial.shape == rhs.shape and np.isfinite(initial).all()
        result = self.lu.solve(rhs.ravel()).reshape(rhs.shape)
        return result, 1, float(np.linalg.norm(rhs - matrix @ result))


class SampledInner(DirectInner):
    """Simulate the native sample emitted before a full Schur recovery."""
    def __init__(self, matrix, log):
        super().__init__(matrix, log)
        self.log = log
        self.team = 2
        self.reject_next = False

    def _solve(self, matrix, rhs, initial):
        x, _, residual = super()._solve(matrix, rhs, initial)
        iterations = int(np.any(rhs))
        used = 1 if self.reject_next else self.team
        native_amg._observe_team(SimpleNamespace(last_kernel_threads=lambda: used),
                                 self.log, iterations=iterations)
        if self.reject_next:
            x[0] += 1.
            self.reject_next = False
        return x, iterations, residual

    def solve_with_image(self, matrix, rhs, initial):
        x, it, residual = self.solve(matrix, rhs, initial)
        return x, it, residual, matrix @ x


def check_team_samples():
    for border, columns in ((1, 1), (3, 2)):
        a = np.eye(3 + border) * 4.
        for j in range(columns):
            a[j, 3+j] = a[3+j, j] = -1.
        matrix = sp.csr_matrix(a)
        load = np.ones(len(a))
        log = dict(stats(border), threads=4)
        with patch.object(bordered_amg, 'FixedAMG', SampledInner):
            with closing(bordered_amg.FixedBorderedAMG(matrix, log, border)) as steady:
                assert log['schur_setup_team_samples'] == columns
                assert 'team_samples' not in log and 'actual_threads' not in log
                steady.inner.team = 4
                steady.solve(matrix, load, None)
                assert log['team_samples'] == log['amg_samples'] == 1
                assert log['min_observed_threads'] == log['actual_threads'] == 4
            # The engine retains the accepted steady count across a fresh
            # transient hierarchy. The new setup must not add any main samples.
            log.update(steady_team_samples=log['team_samples'], main_team_samples=0)
            with closing(bordered_amg.FixedBorderedAMG(matrix, log, border)) as pulse:
                assert log['schur_setup_team_samples'] == 2 * columns
                assert log['schur_setup_min_observed_threads'] == 2
                assert log['team_samples'] == 1 and log['main_team_samples'] == 0
                _, it, _ = pulse.solve(matrix, np.zeros_like(load), None)
                assert it == 0 and log['zero_iterations'] == 1 and 'actual_threads' not in log
                assert log['main_team_samples'] == 0 and 'main_amg_threads' not in log
                pulse.inner.reject_next = True
                before = log.copy()
                with np.testing.assert_raises_regex(ValueError, 'residual|balance'):
                    pulse.solve(matrix, load, None)
                assert log == before
                # A failed predicted solve samples one thread. Only the
                # accepted four-thread retry should be visible to the user.
                pulse.history = SimpleNamespace(before=lambda q, seed, step: seed.copy())
                pulse.inner.team = 4
                pulse.inner.reject_next = True
                x, _, _ = pulse.solve(matrix, load, np.zeros_like(load), history_step={'stage':'transient'})
                np.testing.assert_allclose(matrix @ x, load)
                assert log['krylov_retries'] == 1 and log['schur_calls'] == 3
                assert log['team_samples'] == log['amg_samples'] == 2
                assert log['main_amg_samples'] == log['main_team_samples'] == 1
                assert log['actual_threads'] == log['main_amg_threads'] == 4
                assert log['min_observed_threads'] == log['main_min_observed_threads'] == 4
            # Setup may fail after all of its interior solves were successful.
            bad = matrix.copy()
            bad[-border, -border] = .125
            with np.testing.assert_raises(np.linalg.LinAlgError):
                bordered_amg.FixedBorderedAMG(bad, log, border)
            assert log['team_samples'] == 2 and log['main_team_samples'] == 1
            assert log['schur_setup_team_samples'] == 2 * columns


def thermal_matrices(border):
    data, cfg = fixture()
    data.update(runMode='pulse', fields=False, height=16., heat=.01, cool=.002,
                pads=[[1, 9.25, 5., 3., 3., 300.]], probes=[['P', 1, 10., 5., 1., 1.]])
    if border == 1:
        data.update(environment=dict(mode='ecu'), ecu=dict(housing(), offset_mm=[0., 3., 0.]))
    else:
        data.update(environment=dict(PLASTIC, width=22.))
    cfg.update(action='coupled', alpha_per_K=.00393, current_A=1., thermal_mode='smart',
               adaptive_mesh=dict(solver='cg', max_level=1), transient_backend='cpu',
               fast_pulse_cpu=True, bordered_amg_cpu=True)
    captured = {}
    original = FrozenFactor.solve

    def observe(factor, matrix, rhs, signature, initial=None):
        # A small board must stay on ordinary CG even with both switches on.
        assert factor.border == border and matrix.shape[0] < 100_000
        if matrix.format not in captured:
            captured[matrix.format] = matrix, rhs.copy()
        return original(factor, matrix, rhs, signature, initial)

    with patch.object(FrozenFactor, 'solve', observe), patch.object(bordered_amg, 'FixedAMG') as create:
        result = engine.run(data)
        create.assert_not_called()
    log = result['nonlinear_log']['transient']['native_amg']
    assert log['schur_border'] == border and log['calls'] == log['setups'] == 0, log
    assert 'fallback' in log
    assert result['electrical']['resolved'] and set(captured) == {'csc', 'csr'}
    return captured.values()


def check_numerics(matrix, load, border, library):
    reference = splu(matrix.tocsc())
    log = stats(border)
    inner = []

    def make_inner(a, info):
        assert a.shape == (len(load)-border,)*2
        inner.append(DirectInner(a, info))
        return inner[-1]

    with patch.object(bordered_amg, 'FixedAMG', make_inner):
        factor = bordered_amg.FixedBorderedAMG(matrix, log, border)
    with closing(factor):
        kernel, = inner
        # Air and the TIM-to-wall link couple to the PCB. Shell_out only
        # connects through Shell_in and needs no interior setup solve.
        active = 1 if border == 1 else 2
        assert kernel.solve.call_count == active
        changed = -.35 * load.ravel()
        changed[-border:] = np.arange(1, border+1) * .002
        for rhs, seed in ((load, None), (changed, np.linspace(-.1, .2, len(load))),
                          (load, np.full_like(load, .3))):
            saved = rhs.copy()
            previous = None if seed is None else seed.copy()
            x, iterations, residual = factor.solve(matrix, rhs, seed)
            assert x.shape == rhs.shape and iterations > 0
            np.testing.assert_array_equal(rhs, saved)
            if seed is not None:
                np.testing.assert_array_equal(seed, previous)
                # The inner unknown is u=x+Yz.
                B = matrix[:-border, -border:].toarray()
                expected_seed = previous.ravel()[:-border] + kernel.lu.solve(B @ previous.ravel()[-border:])
                np.testing.assert_allclose(kernel.solve.call_args.args[2], expected_seed, atol=1e-12, rtol=0.)
            expected = reference.solve(saved.ravel())
            np.testing.assert_allclose(x.ravel(), expected, atol=1e-8, rtol=0.)
            error = saved.ravel() - matrix @ x.ravel()
            assert np.linalg.norm(error) <= 1e-10*(1 + np.linalg.norm(saved))
            assert abs(error.sum()) < 1e-8
            np.testing.assert_allclose(residual, np.linalg.norm(error), atol=1e-15, rtol=0.)
        assert kernel.solve.call_count == active+3 and log['setups'] == log['schur_setups'] == 1
        assert log['schur_setup_iterations'] == active and log['schur_calls'] == 3
    factor.close()
    kernel.close.assert_called_once()
    print('Schur', matrix.format, 'rows', len(load), 'border', border, 'setup columns', active)
    if library is None:
        return

    with patch.object(native_amg, '_load_library', return_value=library):
        for smoother in (False, True):
            log = dict(stats(border), chebyshev=smoother)
            with closing(bordered_amg.FixedBorderedAMG(matrix, log, border)) as factor:
                seed = None
                for rhs in (load, changed[:, None]):
                    seed, iterations, residual = factor.solve(matrix, rhs, seed)
                    error = rhs - matrix @ seed
                    delta = float(np.max(abs(seed.ravel() - reference.solve(rhs.ravel()))))
                    assert delta < 1e-6 and np.linalg.norm(error) <= 1e-10*(1+np.linalg.norm(rhs))
                    assert abs(error.sum()) < 1e-8
                    print('Native chebyshev', smoother, 'iterations', iterations, 'delta_K', delta,
                          'residual_W', residual, 'balance_W', float(abs(error.sum())))
                assert log['schur_calls'] == 2 and log['schur_setups'] == 1
                assert log.get('chebyshev_setups', 0) == int(smoother), log
                if hasattr(library, 'last_kernel_threads'):
                    assert log['schur_setup_team_samples'] == active
                    assert log['team_samples'] == log['amg_samples'] == log['schur_calls']
                    assert log['min_observed_threads'] == log['schur_setup_min_observed_threads'] == 1


def check_guards():
    matrix = sp.csr_matrix([[2., -1., -1.], [-1., 2., -1.], [-1., -1., 3.]])
    rhs = np.ones(3)
    with patch.object(memory, 'check_desktop_budget', return_value=(False, {})) as budget, \
            patch.object(bordered_amg, 'FixedAMG') as create:
        with np.testing.assert_raises(MemoryError):
            bordered_amg.FixedBorderedAMG(matrix, stats(1), 1)
        assert budget.call_args.args[0] == 'amg_setup'
        create.assert_not_called()

    with patch.object(bordered_amg, 'FixedAMG', DirectInner):
        for row, col in ((0, 0), (0, 2), (2, 2)):
            changed = matrix.copy()
            with closing(bordered_amg.FixedBorderedAMG(changed, stats(1), 1)) as factor:
                changed[row, col] += .1
                if row != col:
                    changed[col, row] += .1
                with np.testing.assert_raises(ValueError):
                    factor.solve(changed, rhs, None)
        asymmetric = matrix.copy()
        asymmetric[-1, 0] += .1
        with np.testing.assert_raises(ValueError):
            bordered_amg.FixedBorderedAMG(asymmetric, stats(1), 1)
        with closing(bordered_amg.FixedBorderedAMG(matrix, stats(1), 1)) as factor:
            for source, initial in ((np.ones((3, 2)), None), (rhs, rhs[:, None]),
                                    (np.array([1., 1., np.nan]), None), (rhs, np.array([0., 0., np.inf]))):
                with np.testing.assert_raises(ValueError):
                    factor.solve(matrix, source, initial)

    # Positive diagonal entries alone cannot rule out a non-SPD Schur block.
    for fail_setup in (False, True):
        bad = matrix.copy()
        kernel = Mock()
        if fail_setup:
            kernel.solve.side_effect = RuntimeError('injected setup error')
        else:
            bad[-1, -1] = 1.
            kernel.solve.side_effect = [(np.array([-1., -1.]), 1, 0.)]
        with patch.object(bordered_amg, 'FixedAMG', return_value=kernel):
            with np.testing.assert_raises((ValueError, RuntimeError, np.linalg.LinAlgError)):
                bordered_amg.FixedBorderedAMG(bad, stats(1), 1)
        kernel.close.assert_called_once()

    # Both interior solves claim success. The first error cancels in the
    # energy sum. The second has L2 norm 9.2e-11 W but imbalance 1.3e-10 W.
    for inaccurate in (np.array([1e-9, -1e-9]), np.full(2, 6.5e-11)):
        kernel = Mock()
        kernel.solve.side_effect = [(np.array([-1., -1.]), 1, 0.), (inaccurate, 1, 0.)]
        with patch.object(bordered_amg, 'FixedAMG', return_value=kernel):
            with closing(bordered_amg.FixedBorderedAMG(matrix, stats(1), 1)) as factor:
                with np.testing.assert_raises_regex(ValueError, 'residual|balance'):
                    factor.solve(matrix, np.zeros(3), None)
        kernel.close.assert_called_once()


def check_eligibility():
    # Only inspect admission. The GPU fallback uses dimensions without any
    # corresponding storage and never opens a CUDA session.
    def selected(mode='plastic', *, variable=False, law=None, blocks=(), **flags):
        cfg = dict(thermal_mode='smart', transient_backend='cpu', fast_pulse_cpu=True)
        cfg.update(flags)
        data = dict(runMode='pulse', electrical=cfg, environment=dict(mode=mode),
                    ecu=dict(enabled=mode == 'ecu'), heatsinkBlocks=blocks)
        net = SimpleNamespace(mesh=True, iterative=True, K=SimpleNamespace(shape=(500001, 500001)),
                              boundary=SimpleNamespace(variable=variable, law=law))
        with patch.object(engine, '_solve_prepared', side_effect=lambda *args: args[-1]), \
                patch('electrical.transient_backend.TransientBackend'):
            log = engine.solve_prepared(data, dict(net=net, joule=object()))
        return (log or {}).get('schur_border')

    assert selected() is None
    for flag in (False, 1, 'true'):
        assert selected(bordered_amg_cpu=flag) is None
        assert selected(bordered_amg_cpu=True, fast_pulse_cpu=flag) is None
    for mode, border in (('metal', 3), ('plastic', 3), ('ecu', 1), ('bare', None)):
        assert selected(mode, bordered_amg_cpu=True) == border
    block = dict(dynamic=True, pads=[[1, 10., 5., 1., 1., 500.]])
    assert selected('bare', blocks=[block]*3, bordered_amg_cpu=True) is None
    for options in (dict(blocks=[block]), dict(variable=True), dict(law=object()),
                    dict(thermal_mode='region'), dict(transient_backend='auto'),
                    dict(transient_backend='gpu', quadtree_gpu=True)):
        assert selected(bordered_amg_cpu=True, **options) is None


def check_fallback():
    # Exercise the large-operator dispatch with both numerical kernels stubbed.
    matrix = SimpleNamespace(shape=(100003, 100003), nnz=500000)
    rhs = np.ones((2, 1))
    native = Mock(setup_s=.1)
    native.solve.side_effect = [(2*rhs, 5, 1e-13), ValueError('injected Schur failure')]
    with patch.object(bordered_amg, 'FixedBorderedAMG', return_value=native) as create, \
            patch.object(FrozenFactor, '_cg_once', return_value=rhs) as cpu:
        with closing(FrozenFactor(SimpleNamespace(iterative=True), 3)) as factor:
            factor.native_stats = stats(1)
            assert factor.solve(matrix, rhs, None) is rhs
            create.assert_not_called()
            factor.native_stats = log = stats(3)
            np.testing.assert_array_equal(factor.solve(matrix, rhs, None), 2*rhs)
            assert factor.cg_iterations == 5 and factor.cg_info['method'] == 'amgcl+schur'
            assert factor.solve(matrix, rhs, None) is rhs
            assert factor.native is None and 'injected' in log['fallback']
            assert factor.solve(matrix, rhs, None) is rhs
            assert log['calls'] == 1 and cpu.call_count == 3
            create.assert_called_once()
        native.close.assert_called_once()

    # Exercise a real CPU fallback on an SPD system with a global air node.
    n = 100000
    b = sp.csr_matrix(np.full((n, 1), -1./n))
    star = sp.bmat([[sp.eye(n), b], [b.T, sp.csr_matrix([[2.]])]], format='csr')
    rhs = np.ones((n+1, 1))
    with closing(FrozenFactor(SimpleNamespace(iterative=True), 1)) as factor, \
            patch.object(bordered_amg, 'FixedBorderedAMG', side_effect=OSError('no DLL')), \
            patch.object(memory, 'desktop_budget_bytes', return_value=2**31):
        factor.native_stats = stats(1)
        answer = factor.solve(star, rhs, None)
        assert factor.cg_info['fallback'] == 'high_degree_border'
        assert factor.cg_info['method'] == 'jacobi'
        assert np.linalg.norm(star @ answer - rhs) < 1e-9
    # No fixed-face cache or main solver stats on a variable event probe.
    with closing(FrozenFactor(SimpleNamespace(iterative=True, _fixed_faces=None), 1)) as probe, \
            patch.object(memory, 'desktop_budget_bytes', return_value=2**31):
        probe._setup_amg(star)
        assert probe.cg_info['fallback'] == 'high_degree_border' and probe.native_stats is None
        probe.cg_info.clear()
        with patch('pyamg.ruge_stuben_solver', side_effect=RuntimeError('normal path')) as build:
            probe._setup_amg(sp.eye(n, format='csr'))
            build.assert_called_once()
            assert probe.cg_info['fallback'] == 'RuntimeError'


def check_border_budget():
    # Disjoint PCB contacts. With the diagonal the three degrees are 5, 4, 3.
    links = sp.csr_matrix((-np.ones(9), (np.arange(9), np.repeat([0, 1, 2], [4, 3, 2]))))
    net = SimpleNamespace(iterative=True)
    rss, fill = 4096, 12*(5**2+4**2+3**2)
    with patch.object(memory, 'process_rss_bytes', return_value=rss), \
            patch.object(memory, 'desktop_budget_bytes') as limit, \
            patch('pyamg.ruge_stuben_solver', side_effect=RuntimeError('setup reached')) as build:
        for fmt in ('csr', 'csc'):
            a = sp.bmat([[2*sp.eye(9), links], [links.T, 6*sp.eye(3)]], format=fmt)
            base = rss + 160*a.nnz + 192*12
            jacobi = rss + 112*12 + (16*a.nnz + 8*13 if fmt == 'csc' else 0)
            for budget, reason in ((base+fill-1, 'high_degree_border'), (jacobi, 'budget')):
                limit.return_value = budget
                with closing(FrozenFactor(net, 3)) as factor:
                    factor._setup_amg(a)
                    info = factor.cg_info
                    assert info['fallback'] == reason and info['border_degree'] == 5
                    assert info['border_fill_bytes'] == fill and info['budget']['required_bytes'] == base+fill
                    assert info['jacobi_budget']['required_bytes'] == jacobi
            limit.return_value = jacobi-1
            with closing(FrozenFactor(net, 3)) as factor:
                with np.testing.assert_raises(memory.MemoryGuardError):
                    factor._setup_amg(a)
                assert not factor.cg_info and factor.preconditioner is None
            build.assert_not_called()
            limit.return_value = base+fill
            with closing(FrozenFactor(net, 3)) as factor:
                factor._setup_amg(a)
                build.assert_called_once()
                build.reset_mock()

        # Synthetic metadata only. Never allocate a large sparse operator.
        degree = 2_000_000_000
        star = SimpleNamespace(format='csr', shape=(degree, degree), nnz=3*degree-2,
                               indptr=np.array([2*degree-2, 3*degree-2], dtype=np.int64))
        limit.return_value = 2**42
        with closing(FrozenFactor(net, 1)) as factor:
            factor._setup_amg(star)
            assert factor.cg_info['fallback'] == 'high_degree_border'
            assert factor.cg_info['border_fill_bytes'] == 12*degree**2 > 2**63
        build.assert_not_called()


def check_warm_start():
    # Two coupled thermal nodes with an exact interior solver. Bypass the
    # size threshold only here to drive the stepper through a real Schur solve.
    net = SimpleNamespace(mesh=True, iterative=True, boundary=SimpleNamespace(variable=False, law=None),
                          correction_rhs=lambda x, _: np.zeros_like(x))
    data = dict(runMode='pulse', ambient=25., nonlinear=dict(maxIter=2),
                electrical=dict(thermal_mode='smart', fast_pulse_cpu=True, bordered_amg_cpu=True))
    k = sp.csr_matrix([[2., -1.], [-1., 2.]])
    power = np.array([1., 0.])
    assembly = k, np.ones(2), power, np.ones(2), 1, power, None, None, None, np.full(2, 25.)
    original = FrozenFactor._cg
    seeds, log = [], stats(1)

    def small_cg(factor, matrix, rhs, initial):
        if stepper._probing:
            assert factor.native_stats is None
            return original(factor, matrix, rhs, initial)
        assert factor.native_stats is log
        if factor.native is None:
            factor.native = bordered_amg.FixedBorderedAMG(matrix, log, factor.border)
        seeds.append(initial.copy())
        return factor.native.solve(matrix, rhs, initial)[0]

    with PicardStepper(net, None, data, None, {}, joule=object(), allow_warm_start=True) as stepper, \
            patch.object(stepper, '_assemble', return_value=assembly), \
            patch.object(FrozenFactor, '_cg', small_cg), patch.object(bordered_amg, 'FixedAMG', DirectInner):
        stepper.log['native_amg'] = log
        first, _, _ = stepper.advance(np.zeros(2), 0., 1., 1.)
        saved, original_factor = stepper._warm, stepper.factor
        probe = stepper.probe_step(first, 1., 1., 1.)
        assert stepper._warm is saved and stepper.factor is original_factor
        seeds.clear()
        second, _, _ = stepper.advance(first, 1., 1., 1.)
        np.testing.assert_array_equal(seeds[0].ravel(), first)
        np.testing.assert_allclose(second, probe, rtol=0., atol=1e-12)
        assert stepper.log['warm_starts'] == log['schur_setups'] == 1
        seeds.clear()
        make_diag = sp.diags
        def checked_diag(*args, **kwargs):
            assert original_factor.native is None
            return make_diag(*args, **kwargs)
        with patch.object(sp, 'diags', checked_diag):
            stepper.advance(second, 2., .5, 1.)
        assert log['schur_setups'] == 2 and original_factor.native is None
        assert not seeds[0].any() and stepper.log['warm_starts'] == 1


def check_fixed_dispatch(border):
    """Require a valid handover and an actual full block entry point."""
    ready = SimpleNamespace(solve_current=True, solve_border_current=True)
    matrix = SimpleNamespace(shape=(870000, 870000), nnz=6000010)
    base = dict(large_board=True, schur_border=border, steady_calls=5, schur_calls=5, calls=5)
    cfg = dict(transient_backend='cpu', auto_time_step=True)
    start = bordered_amg.begin_fixed_pulse
    for edits in (dict(auto_time_step=False), dict(transient_backend='gpu'),
                  dict(cpu_opt_out=['bordered_amg_cpu']), dict(reject_over_target=True),
                  dict(fast_pulse_reference=True)):
        attempted = base.copy()
        with patch.object(native_amg, '_load_library', return_value=ready) as load:
            start(dict(electrical=cfg | edits), matrix, border, attempted)
            assert not load.called and attempted == base
    for edits, lib in (({}, SimpleNamespace(solve_current=True)), ({'calls': 6}, ready),
                       ({'large_board': False}, ready), ({'fallback': 'memory'}, ready),
                       ({'changing_boundary': True}, ready), ({'schur_calls': 4}, ready)):
        attempted = base | edits
        with patch.object(native_amg, '_load_library', return_value=lib):
            start(dict(electrical=cfg), matrix, border, attempted)
            assert attempted == base | edits
    with patch.object(native_amg, '_load_library', side_effect=OSError):
        original = base.copy()
        start(dict(electrical=cfg), matrix, border, original)
        assert original == base
    for disabled in (False, True):
        with patch.object(native_amg, '_load_library', return_value=ready):
            data = dict(electrical=cfg | dict(predict_increment=not disabled))
            pulse = base.copy()
            start(data, matrix, border, pulse)
            assert pulse['fixed_block'] and pulse['step_reuse'] and 'schur_border' not in pulse
            assert pulse['steady_schur_border'] == pulse['block_border'] == border
            assert pulse['block_calls'] == 0 and pulse['schur_calls'] == pulse['steady_calls']
            assert bool(pulse.get('predict_increment')) != disabled
            pulse['block_calls'] = 1
            start(data, matrix, border, pulse)
            assert pulse['block_calls'] == 1


def check_schur_probe(border):
    """Drive real main/probe Picard loops on a tiny fixed enclosure."""
    n = border + 4
    k = sp.diags([-.25, 2., -.25], [-1, 0, 1], shape=(n, n), format='csr')
    capacity, power = np.arange(1., n+1), np.linspace(1., 2., n)
    ground = np.asarray(k.sum(axis=1)).ravel()
    net = SimpleNamespace(mesh=True, iterative=True, K=k[:-border, :-border],
                          boundary=SimpleNamespace(variable=False, law=None),
                          correction_rhs=lambda x, _: np.zeros_like(x))
    data = dict(runMode='pulse', ambient=25., nonlinear=dict(maxIter=2),
                electrical=dict(thermal_mode='smart', transient_backend='cpu', large_board_cpu=True,
                                auto_time_step=True))
    main = dict(stats(border), large_board=True, threads=2, steady_calls=2, calls=2, schur_calls=2)
    denied = set()
    checks = []

    def budget(stage, size):
        checks.append((stage, size))
        return stage not in denied, {}

    def assemble(state, scale, forced):
        return k, capacity, power*scale, ground, border, power*scale, None, None, None, None

    with patch.dict('os.environ', PCB_THERMAL_DISABLE_PROBE_CACHE='0'), \
            patch.object(native_amg, 'LARGE_MIN_ROWS', 1), patch.object(bordered_amg, 'supported_size', return_value=True), \
            patch.object(bordered_amg, 'FixedAMG', SampledInner), patch.object(memory, 'process_rss_bytes', return_value=1234), \
            patch.object(memory, 'check_desktop_budget', side_effect=budget), \
            PicardStepper(net, None, data, None, {}, joule=object(), allow_warm_start=True) as stepper:
        stepper._assemble = assemble
        stepper.system = k, capacity, None, ground, border, None
        stepper.log['native_amg'] = main
        acc = stepper.log['acceleration']
        # The steady prelude alone must not admit the second hierarchy.
        stepper._start_tree_probe(main, (.5, .5))
        assert stepper._probe_cpu is None
        before, _, _ = stepper.advance(np.zeros(n), 0., 1., 1.)
        owner, stage, warm, saved = stepper.factor, stepper._stage, stepper._warm, main.copy()
        assert owner.native is not None and main['schur_calls'] > main['steady_calls']

        def probe(dt=.5, weight=.5, scale=1.):
            try:
                result = stepper.probe_step(before, 1., dt, scale, weight)
                target = before + np.linalg.solve(weight*k.toarray()+np.diag(capacity/dt), scale*power-k@before)
                np.testing.assert_allclose(result, target, rtol=0., atol=1e-11)
            finally:
                assert stepper.factor is owner and owner.native is not None and stepper._stage is stage
                assert stepper._warm is warm and stepper._probe_cpu is None and main == saved

        checks.clear()
        probe()
        first = stepper._probe_slot[2]
        assert first is not owner and first.native is not owner.native and first.native_stats is not main
        assert first.native_stats['schur_border'] == border and stepper._probe_slot[1] is not stage[1]
        assert checks[0][0] == 'schur_probe_setup' and checks[0][1] > bordered_amg.required_bytes(k, border)
        checks.clear()
        probe(scale=1.5)
        assert checks[0][0] == 'tree_probe_cache' and not any(s == 'schur_probe_setup' for s, _ in checks)
        assert stepper._probe_slot[2] is first and acc['cpu_probe_hits'] == acc['cpu_probe_factors'] == 1
        assert acc['cpu_probe_min_threads'] == 2
        assert acc['cpu_probe_team_samples'] == acc['cpu_probe_native_calls'] == first.native_stats['schur_calls']
        probe(weight=1.)
        assert first.native is None and acc['cpu_probe_factors'] == 2
        second = stepper._probe_slot[2]
        probe(dt=.25, weight=1.)
        assert second.native is None and acc['cpu_probe_factors'] == 3
        borrowed = stepper._probe_slot[2]
        calls = acc['cpu_probe_native_calls']
        denied.add('tree_probe_cache')
        probe(dt=.25, weight=1.)
        assert borrowed.native is None and stepper._probe_slot is None and acc['probe_cache_limited']
        denied.clear()
        denied.add('schur_probe_setup')
        probe()
        assert stepper._probe_slot is None and acc['cpu_probe_fallback'] == 'budget'
        assert acc['cpu_probe_native_calls'] == calls and acc['cpu_probe_factors'] == 3
        denied.clear()
        probe()
        rejected = stepper._probe_slot[2]
        rejected.native.inner.reject_next = True
        probe()
        assert rejected.native is None and stepper._probe_slot is None and 'fallback' not in main
        probe()
        last = stepper._probe_slot[2]
    assert owner.native is last.native is None


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dll', type=Path)
    args = parser.parse_args()
    library = None
    if args.dll:
        library = native_amg._bind(ctypes.CDLL(str(args.dll.resolve(strict=True)), winmode=0x1100))
    with fvm.mkl_threads(1):
        check_team_samples()
        check_eligibility()
        check_fallback()
        check_border_budget()
        check_guards()
        check_warm_start()
        for count in (1, 3):
            check_fixed_dispatch(count)
            check_schur_probe(count)
            for system, source in thermal_matrices(count):
                check_numerics(system, source, count, library)
    print('Bordered AMG verification passed')
