"""Exercise adaptive CPU memory recovery without exhausting workstation RAM.

Use --dll PATH --probe-only for the small two-thread probe regressions.
"""
import argparse
from contextlib import closing
import ctypes
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from scipy import sparse
from adaptive import native_amg
from adaptive.boundaries import FrozenFactor
from pcbthermal import memory
from pcbthermal.native_raster import thread_budget


def run(lib, border):
    n = 100000
    a = sparse.diags([-1., 4., -1.], [-1, 0, 1], shape=(n, n), format='csr')
    if border:
        b = sparse.coo_matrix(([-.125]*border, (np.arange(border), np.arange(border))),
                              shape=(n, border)).tocsr()
        a = sparse.bmat([[a, b], [b.T, 2.*sparse.eye(border)]], format='csr')
    exact = np.cos(np.arange(n+border) * .01) + 1.
    rhs = a @ exact
    stats = dict(threads=8, calls=0, setups=0, chebyshev=True)
    if border:
        stats['schur_border'] = border
    phases = []
    real = memory.check_desktop_budget
    def check(stage, required):
        ok, details = real(stage, required)
        if low and stage in ('amg_reuse', 'amg_recovery'):
            return False, dict(details, budget_bytes=0)
        return ok, details
    with patch.object(native_amg, '_load_library', return_value=lib), \
            patch.object(memory, 'check_desktop_budget', side_effect=check), \
            closing(FrozenFactor(SimpleNamespace(iterative=True), border)) as f:
        f.native_stats = stats
        err = 0.
        for low in (False, True, False, True, False, False, False):
            x = f.solve(a, rhs, None)
            phases.append(f.native is not None)
            err = max(err, float(np.max(abs(x-exact))))
            assert np.linalg.norm(rhs - a@x) < 1.e-10 * (1 + np.linalg.norm(rhs))
            if f.native is not None:
                assert f.preconditioner is None
        assert phases == [True, False, False, False, False, True, True], (phases, stats)
        assert err < 1e-8 and stats['memory_pauses'] == stats['memory_resumes'] == 1
        assert 'fallback' not in stats and stats['setups'] == 2
        print('PASS border', border, 'native', phases, 'max K error', err, 'setups', stats['setups'])


def transient_recovery(lib):
    # Exercise the actual adaptive dispatch. Force only budget denials, never
    # grant allocations when the workstation's real budget check says no.
    n = 100000
    a = sparse.diags([-1., 3., -1.], [-1, 0, 1], shape=(n, n), format='csr')
    exact = 1. + np.sin(np.arange(n)*.017)
    stats = dict(threads=8, calls=0, setups=0, variable_copper=True)
    methods = []
    budget = memory.check_desktop_budget
    def check(stage, required):
        ok, info = budget(stage, required)
        if stage in deny:
            return False, dict(info, budget_bytes=0)
        return ok, info
    with patch.object(native_amg, '_load_library', return_value=lib), \
            patch.object(memory, 'check_desktop_budget', side_effect=check), \
            closing(FrozenFactor(SimpleNamespace(iterative=True), 0)) as f, \
            patch.object(f, '_cg_once', side_effect=AssertionError('unexpected serial fallback')):
        f.native_stats = stats
        f.transient_copper = True
        for step, deny in enumerate(((), ('amg_reuse',), ('amg_recovery',), (), ())):
            # Each call sees a distinct current matrix and nonzero seed.
            matrix = a + sparse.eye(n, format='csr') * (.01*step)
            rhs = matrix @ exact
            x = f.solve(matrix, rhs[:, None], None, exact[:, None]*.1)
            methods.append(f.cg_info['method'])
            assert np.max(abs(x.ravel()-exact)) < 1.e-8
            assert np.linalg.norm(rhs-matrix @ x.ravel()) < 1.e-10*(1+np.linalg.norm(rhs))
        assert methods == ['amgcl', 'diagonal_omp', 'diagonal_omp', 'diagonal_omp', 'amgcl']
        assert stats['diagonal_calls'] == 3 and stats['memory_resumes'] == 1
        assert not stats.get('diagonal_active') and not stats.get('fallback')
        deny = ('diagonal_cg',)
        try:
            native_amg.solve_diagonal(a, rhs, None, 8)
        except MemoryError:
            pass
        else:
            raise AssertionError('diagonal workspace must respect the guard')
        print('PASS changing copper', methods, 'budget denial and recovery')


def probe_recovery(lib, border, *, changing=False, schur=False):
    """A historical pressure pause must not permanently disable event PCG."""
    from adaptive import bordered_amg
    from nonlinear_step import PicardStepper

    line = sparse.diags([-1., 2.25, -1.], [-1, 0, 1], shape=(24, 24))
    board = sparse.kronsum(line, line, format='csr')
    n = board.shape[0]
    k = board
    if border:
        b = sparse.csr_matrix((np.full(n, -.0004), (np.arange(n), np.arange(n) % border)),
                              shape=(n, border))
        k = sparse.bmat([[board, b], [b.T, sparse.eye(border)]], format='csr')
    # Give changing-boundary probes their own numerical operator.
    trial = k + .05*sparse.eye(n+border, format='csr') if changing else k
    cap, power = np.full(n+border, .01), np.linspace(.1, 1., n+border)
    net = SimpleNamespace(mesh=True, iterative=True, K=board,
                          boundary=SimpleNamespace(law=None, variable=changing),
                          correction_rhs=lambda x, _: np.zeros_like(x))
    data = dict(runMode='pulse', ambient=25., nonlinear=dict(maxIter=3),
                electrical=dict(action='coupled', thermal_mode='smart', transient_backend='cpu',
                                large_board_cpu=True, auto_time_step=True))
    main = dict(large_board=True, threads=2, calls=0, setups=0, steady_calls=0,
                steady_team_samples=0, changing_boundary=changing)
    if schur:
        main.update(schur_border=border)
    elif border:
        main.update(block_border=border, block_calls=0, fixed_block=not changing, step_reuse=not changing)
    deny, checked = set(), []
    budget = memory.check_desktop_budget

    def check(stage, size):
        checked.append(stage)
        ok, info = budget(stage, size)
        return (False, dict(info, budget_bytes=0)) if stage in deny else (ok, info)

    def assemble(state, scale, forced):
        a = trial if stepper._probing else k
        return a, cap, power, a.sum(axis=1).A1, border, power, None, None, None, None

    def probe(before):
        checked.clear()
        owner, saved = stepper.factor, main.copy()
        # Require fresh evidence for each isolated budget refusal.
        info.pop('cpu_probe_fallback', None)
        after = stepper.probe_step(before, .3, .05, 1.)
        rhs = power - trial @ before
        residual = (sparse.diags(cap/.05) + .5*trial) @ (after-before) - rhs
        assert np.linalg.norm(residual) <= 1.e-10*(1+np.linalg.norm(rhs))
        assert main == saved and stepper.factor is owner and stepper._probe_cpu is None
        return info.get('cpu_probe_native_calls', 0)

    # Bypass the board size threshold only. All real memory and DLL checks
    # still run, and the probe must be independent of the main-step factor.
    with patch.dict('os.environ', PCB_THERMAL_DISABLE_PROBE_CACHE='0'), \
            patch.object(native_amg, 'LARGE_MIN_ROWS', 1), \
            patch.object(bordered_amg, 'supported_size', return_value=True), \
            patch.object(native_amg, '_load_library', return_value=lib), \
            patch.object(memory, 'check_desktop_budget', side_effect=check), \
            PicardStepper(net, None, data, None, {}, joule=object(), allow_warm_start=True) as stepper:
        stepper._assemble = assemble
        stepper.system = k, cap, None, None, border, None
        stepper.log['native_amg'] = main
        info = stepper.log['acceleration']
        state, _, _ = stepper.advance(np.zeros(n+border), 0., .1, 1.)
        first = probe(state)
        assert first and stepper._probe_slot is not None
        previous = stepper._probe_slot[2]
        deny.update(('amg_reuse', 'amg_recovery'))
        state, _, _ = stepper.advance(state, .1, .1, 1.)
        assert main['memory_paused'] and main['memory_pauses'] == 1
        assert probe(state) == first and info['cpu_probe_fallback'] == 'budget'
        assert previous.native is None and stepper._probe_slot is None

        deny.clear()
        state, _, _ = stepper.advance(state, .2, .1, 1.)
        assert main['memory_resumes'] == main['memory_pauses'] == 1
        assert not any(main.get(key) for key in ('memory_paused', 'memory_retry', 'fallback'))
        count = probe(state)
        assert count > first and info['cpu_probe_min_threads'] == 2 and 'cpu_probe_fallback' not in info
        assert 'amg_setup' in checked and stepper._probe_slot[2] is not stepper.factor
        if border and not changing:
            assert ('schur_probe_setup' if schur else 'block_probe_setup') in checked
        cached = stepper._probe_slot[2]
        count2 = probe(state)
        assert count2 > count and stepper._probe_slot[2] is cached and info['cpu_probe_hits'] == 1
        deny.add('tree_probe_cache')
        assert probe(state) == count2 and info['cpu_probe_fallback'] == 'budget'
        assert cached.native is None and stepper._probe_slot is None and 'amg_setup' not in checked
        # With no old slot, the identical denial occurs only after a new
        # successful native solve. It limits caching, not this solve.
        info.pop('probe_cache_limited', None)
        count3 = probe(state)
        assert count3 > count2 and info['probe_cache_limited'] and 'cpu_probe_fallback' not in info
        assert stepper._probe_slot is None
        deny.clear()
        if border and not changing:
            deny.add('schur_probe_setup' if schur else 'block_probe_setup')
            assert probe(state) == count3 and info['cpu_probe_fallback'] == 'budget'
            assert stepper._probe_slot is None and 'amg_setup' not in checked
        deny.clear()
        # A provisional retry is not a successful main recovery yet.
        main['memory_retry'] = True
        assert probe(state) == count3 and info['cpu_probe_fallback'] == 'budget'
        assert stepper._probe_slot is None and 'amg_setup' not in checked
    print('PASS probe recovery', border, 'changing', changing, 'Schur', schur, 'native calls', count3)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--dll', type=Path, required=True)
    parser.add_argument('--probe-only', action='store_true')
    args = parser.parse_args()
    lib = native_amg._bind(ctypes.CDLL(str(args.dll.resolve(strict=True)), winmode=0x1100))
    if args.probe_only or hasattr(lib, 'solve_border_current'):
        probe_recovery(lib, 1)
        probe_recovery(lib, 3, schur=True)
        probe_recovery(lib, 3, changing=True)
        probe_recovery(lib, 0, changing=True)
    if args.probe_only:
        raise SystemExit(0)
    assert [thread_budget(8, 100, 100 + (m << 20)) for m in (16, 7, 2, 0)] == [8, 4, 2, 1]
    try:
        thread_budget(8, 101, 100)
    except MemoryError:
        pass
    else:
        raise AssertionError('must not waive the shared memory limit')
    for border in (0, 1, 3):
        run(lib, border)
    if hasattr(lib, 'solve_diagonal'):
        transient_recovery(lib)
