"""Validate the bordered PCG ABI, changing thermal matrices and event probes.

Run with --dll PATH to a locally built amg_cpu library. Add --coupled for
fixed and changing enclosure pulses, --large for a 650,003-row operator.
"""
import argparse
import ctypes as ct
from pathlib import Path

import numpy as np
from scipy import sparse


def bind(path):
    lib = ct.CDLL(str(path.resolve(strict=True)), winmode=0x1100)
    ptr, integer = ct.c_void_p, ct.c_int
    for create in (lib.create, lib.create_chebyshev):
        create.argtypes, create.restype = [integer, ptr, ptr, ptr, integer], ptr
    lib.destroy.argtypes, lib.destroy.restype = [ptr], None
    lib.solve_current.argtypes = [ptr, integer, integer, ptr, ptr, ptr, ptr, ptr]
    lib.solve_border_current.argtypes = [ptr, integer, integer, integer, ptr, ptr, ptr, ptr, ptr]
    for observe in (lib.last_kernel_threads, lib.last_team_threads):
        observe.argtypes, observe.restype = [], integer
    return lib


def canonical(matrix):
    a = matrix.tocsr()
    a.sum_duplicates()
    a.sort_indices()
    assert a.indptr.dtype == a.indices.dtype == np.int32 and a.dtype == np.float64
    return a


def buffers(a):
    return a.indptr, a.indices, a.data


def addresses(*arrays):
    return [a.ctypes.data for a in arrays]


def board():
    line = sparse.diags([-1., 2., -1.], [-1, 0, 1], shape=(24, 24))
    return canonical(sparse.kronsum(line, .45*line)+sparse.diags(np.linspace(.3, .8, 24**2)))


def coupled(base, border, step):
    """SPD by construction. A positive board block plus passive links and mass."""
    n = base.shape[0]
    i, j = np.arange(n)[:, None], np.arange(border)
    g = .002 + .004*np.cos(.1*i+j+.3*step)**2
    if step:
        g[::7, 0] = 0.  # Different border sparsity and PCB coefficients on the next call.
    k = base*(1.+.07*step) + sparse.diags(g.sum(axis=1)+.05*step)
    d = np.diag(.4+g.sum(axis=0))+(.2+.04*step)*(border*np.eye(border)-np.ones((border, border)))
    return canonical(sparse.bmat([[k, sparse.csr_matrix(-g)], [sparse.csr_matrix(-g.T), sparse.csr_matrix(d)]]))


def check_team(lib, expected):
    observed = (lib.last_kernel_threads(), lib.last_team_threads())
    assert observed == (expected, expected), (observed, expected)


def solve(lib, handle, border, a, b, initial, truth, threads):
    x = initial.copy()
    before = [v.tobytes() for v in (*buffers(a), b)]
    args = handle, border, len(b), a.nnz, *addresses(*buffers(a), b, x)
    it = lib.solve_border_current(*args)
    assert 0 < it < 5000, it
    check_team(lib, threads)
    assert np.linalg.norm(a@x-b) <= 1.e-10*(1.+np.linalg.norm(b))
    np.testing.assert_allclose(x, truth, rtol=1.e-9, atol=1.e-9)
    # An exact initial guess must not publish a stale OpenMP observation.
    x[:] = truth
    assert lib.solve_border_current(*args) == 0
    check_team(lib, 0)
    assert before == [v.tobytes() for v in (*buffers(a), b)]
    return it


def invalid_inputs(lib, handle, base):
    a = coupled(base, 3, 0)
    n, m = a.shape[0], base.shape[0]
    b, x = np.zeros(n), np.zeros(n)
    prefix = [handle, 3, n, a.nnz]
    good = prefix+addresses(*buffers(a), b, x)

    def reject(args, code):
        original = [v.tobytes() for v in (*buffers(a), b, x)]
        result = lib.solve_border_current(*args)
        assert result == code, (result, code)
        check_team(lib, 0)
        assert original == [v.tobytes() for v in (*buffers(a), b, x)]

    def wrong(index, value, code=-1):
        args = good.copy()
        args[index] = value
        reject(args, code)

    for i in (0, 4, 5, 6, 7, 8):
        wrong(i, None)
        wrong(i, good[i]+1)  # Misalignment must fail before dereferencing.
        wrong(i, -8)         # Aligned address with a wrapping end.
    for i in (4, 5, 6, 7, 8):
        wrong(i, handle)
    wrong(0, good[7])
    for border in (-1, 0, 2, 4):
        wrong(1, border)
    for rows in (0, 3, 3_000_001):
        wrong(2, rows)
    wrong(2, n-1, -4)
    wrong(3, n-1)
    wrong(3, 24_000_001)
    for address in (handle, *good[4:8], b.ctypes.data+8):
        wrong(8, address)

    def mutate(values, index, value, code=-5):
        old = values[index]
        try:
            values[index] = value
            reject(good, code)
        finally:
            values[index] = old

    for index, value in ((0, 1), (1, -1), (m+1, a.indptr[m]), (n, a.nnz+1)):
        mutate(a.indptr, index, value, -4)
    for row in (0, m):
        k = a.indptr[row]
        mutate(a.indices, k, -1)
        mutate(a.indices, k, n)
        mutate(a.indices, k+1, a.indices[k])
        mutate(a.data, k, np.nan)
        mutate(b, row, np.inf)
        mutate(x, row, np.nan)
    # One-sided changes in the PCB, either coupling orientation and D itself.
    # A very large unrelated diagonal must not hide a missing mirror.
    a.data[-1] = 1.e18
    for i, j in ((0, 1), (0, m), (m, 0), (m, m+1)):
        k = a.indptr[i]+np.searchsorted(a.indices[a.indptr[i]:a.indptr[i+1]], j)
        assert a.indices[k] == j and a.data[k] != 0.
        mutate(a.data, k, 0.)
        mutate(a.data, k, a.data[k]*(1.+1.e-10))
    # Explicit missing mirrors can represent mathematical zeros. Two
    # unmatched nonzeros can balance the counts but must fail the pair test.
    diag = sparse.block_diag((base, sparse.eye(3)), format='coo')
    for upper, lower in ((0., 0.), (0., .1), (.1, 0.), (.1, .1)):
        one_sided = canonical(sparse.coo_matrix((np.r_[diag.data, upper, lower],
                              (np.r_[diag.row, 0, m], np.r_[diag.col, m, 1])), shape=(n, n)))
        assert one_sided.nnz == diag.nnz+2
        args = [handle, 3, n, one_sided.nnz, *addresses(*buffers(one_sided), b, x)]
        if not (upper or lower):
            assert lib.solve_border_current(*args) == 0
            check_team(lib, 0)
        else:
            reject(args, -5)
    for d in (np.array([[0.]]), np.array([[-.1]]),
              np.array([[2., 2., 0.], [2., 2., 0.], [0., 0., 1.]]),
              np.array([[1., 2., 0.], [2., 1., 0.], [0., 0., 1.]])):
        bad = canonical(sparse.block_diag((base, d)))
        # Even a zero RHS cannot bypass the small-block Cholesky guard.
        reject([handle, len(d), bad.shape[0], bad.nnz, *addresses(*buffers(bad), b, x)], -5)


def run(lib, create, threads):
    base = board()
    n = base.shape[0]
    handle = create(n, *addresses(*buffers(base)), threads)
    assert handle
    try:
        iterations = []
        for width in (1, 3):
            initial = np.zeros(n+width)
            for step in (0, 1):
                a = coupled(base, width, step)
                truth = np.sin(.12*np.arange(n+width)+step)+.3
                iterations.append(solve(lib, handle, width, a, a@truth, initial, truth, threads))
                initial = truth
            # A pure macro load in a decoupled system converges in one step
            # only with the current exact D solve. Include a non-DD SPD block.
            l = np.array([[1., 0., 0.], [-1.5, 1., 0.], [.65, -.25, .95]])[:width, :width]
            for d in (l@l.T, l@l.T+np.diag(np.arange(1., width+1))):
                a = canonical(sparse.block_diag((base, d)))
                b = np.r_[np.zeros(n), np.arange(1., width+1)]
                truth = np.r_[np.zeros(n), np.linalg.solve(d, b[n:])]
                assert solve(lib, handle, width, a, b, np.zeros_like(b), truth, threads) == 1
        invalid_inputs(lib, handle, base)
        # Rejections must release the lease and leave the original PCB hierarchy intact.
        b, x = base@np.ones(n), np.zeros(n)
        assert 0 < lib.solve_current(handle, n, base.nnz, *addresses(*buffers(base), b, x)) < 5000
        check_team(lib, threads)
        np.testing.assert_allclose(x, 1., atol=1.e-9, rtol=0.)
        print(create.__name__, threads, 'threads, bordered iterations', iterations)
    finally:
        lib.destroy(handle)


def large_operator(library):
    """Exercise the actual production size gate with high-degree air and shell rows."""
    from contextlib import closing
    from unittest.mock import patch
    from adaptive import native_amg

    n = 650000
    board = sparse.diags([-.12, -.15, 1., -.15, -.12], [-500, -1, 0, 1, 500], shape=(n, n))
    row = np.arange(n)
    g = sparse.csr_matrix((1.e-5 + 4.e-6*(row % 2), (row, row % 2)), shape=(n, 3))
    # Each full operator is a positive board with passive surface contacts.
    def current(f):
        b = g * f
        k = board + sparse.diags(np.asarray(b.sum(axis=1)).ravel())
        d = np.diag(1. + np.asarray(b.sum(axis=0)).ravel()) + .12*(3*np.eye(3)-1.)
        return canonical(sparse.bmat([[k, -b], [-b.T, sparse.csr_matrix(d)]]))

    truth = .08*np.sin(np.arange(n+3)*.02)
    stats = dict(threads=2, large_board=True, block_border=3, changing_boundary=True,
                 calls=0, setups=0, chebyshev=True)
    with patch.object(native_amg, '_load_library', return_value=native_amg._bind(library)):
        with closing(native_amg.FixedAMG(current(1.), stats, border=3)) as holder:
            for f in (1., 1.28, .67):
                a = current(f)
                b = a @ truth
                x, it, residual = holder.solve(a, b, None)
                error = abs(x-truth).max()
                assert error < 1.e-8 and residual <= 1.e-10*(1.+np.linalg.norm(b))
                assert it > 0 and stats['actual_threads'] == 2
                print('Large enclosure', a.shape[0], a.nnz, 'iterations', it, 'error K', error,
                      'residual W', residual, 'team', stats['actual_threads'])
            assert stats['block_calls'] == 3 and stats['setups'] == 1


def check_storage_guards(library):
    """Bad rows are fatal, not a reason to retry the same matrix with Python CG."""
    from contextlib import closing
    from unittest.mock import patch
    from adaptive import native_amg

    a = coupled(board(), 1, 0)
    stats = dict(threads=2, large_board=True, block_border=1, changing_boundary=True,
                 calls=0, setups=0)
    with patch.object(native_amg, '_load_library', return_value=native_amg._bind(library)):
        with np.testing.assert_raises(ValueError):
            native_amg.FixedAMG(a, dict(stats, changing_boundary='yes'), border=1)
        with closing(native_amg.FixedAMG(a, stats, border=1)) as holder:
            rhs = np.ones(a.shape[0])
            # A structurally valid CSR with an empty row reaches the native guard.
            empty = a.copy()
            empty.data[:empty.indptr[1]] = 0.
            empty.eliminate_zeros()
            broken = a.tocsc()
            broken.indices[0] = a.shape[0]
            for invalid in (empty, broken):
                with np.testing.assert_raises(native_amg.InvalidThermalOperator):
                    holder.solve(invalid, rhs, None)
            x, _, _ = holder.solve(a, rhs, None)
            assert np.linalg.norm(rhs-a@x) < 1.e-10*(1.+np.linalg.norm(rhs))


def enclosure_pulse(border):
    """The same PCB, thermal contact and electrical ports for both CPU routes."""
    from verify_bordered_amg import fixture, housing
    from verify_enclosure import PLASTIC

    data, cfg = fixture()
    data.update(runMode='pulse', fields=True, height=16., heat=.02, cool=.01,
                pads=[[1, 9.25, 5., 3., 3., 300.]], probes=[['P', 1, 10., 5., 1., 1.]])
    if border == 1:
        data.update(environment=dict(mode='ecu'), ecu=dict(housing(), offset_mm=[0., 3., 0.]))
    else:
        data.update(environment=dict(PLASTIC, width=22.))
    cfg.update(action='coupled', alpha_per_K=.00393, current_A=2., thermal_mode='smart',
               adaptive_mesh=dict(solver='cg', max_level=1), transient_backend='cpu',
               fast_pulse_cpu=False, large_board_cpu=False, auto_time_step=True)
    return data, cfg


def check_pulses(library):
    """Exercise real pulse and event routes on small one- and three-node enclosures."""
    from copy import deepcopy
    import sys
    from types import SimpleNamespace
    from unittest.mock import patch
    import engine
    from adaptive import native_amg, bordered_amg
    from electrical.coupling import probe_solver
    from verify_enclosure import COPPER, NONLINEAR
    from nonlinear_step import PicardStepper
    from pcbthermal import memory

    original, probe = engine._native_cpu_stats, PicardStepper.probe_step
    budget = memory.check_desktop_budget

    def no_direct(stage, size):
        # The desktop probe always resets the solver to auto. Reproduce an
        # out-of-budget direct factor without bypassing AMG's own guard.
        ok, info = budget(stage, size)
        return ok and stage != 'pre_direct_factor', info

    def cpu(*args, **kw):
        stats = original(*args, **kw)
        if sys.platform != 'win32':
            stats.update(threads=2)
        return stats

    def isolated(self, *args, **kw):
        main, seen = self.factor, self.log.get('native_amg', {}).copy()
        x = probe(self, *args, **kw)
        assert self.factor is main and self.log.get('native_amg', {}) == seen
        if self._probe_slot is not None:
            assert self._probe_slot[1] is None and self._probe_slot[2] is not main
        return x

    for border in (1, 3):
        data, cfg = enclosure_pulse(border)
        data['nonlinear'] = dict(NONLINEAR, copperK=dict(COPPER, level=2))
        ref = engine.run(deepcopy(data))
        cfg['large_board_cpu'] = True
        cfg['adaptive_mesh']['solver'] = 'auto'
        cfg.pop('fast_pulse_cpu')
        profile = native_amg.cpu_profile() if sys.platform == 'win32' else dict(threads=2, raster_threads=2)
        with patch.object(native_amg, 'LARGE_MIN_ROWS', 1), \
                patch.object(native_amg, 'cpu_profile', return_value=profile), \
                patch.object(bordered_amg, 'supported_size', return_value=True), \
                patch.object(native_amg, '_load_library', return_value=native_amg._bind(library)), \
                patch.object(engine, '_native_cpu_stats', cpu), patch.object(PicardStepper, 'probe_step', isolated):
            with patch.object(memory, 'check_desktop_budget', no_direct):
                meta = probe_solver(deepcopy(data))
            assert meta['solver'] == 'cg' and meta['budget_fallback'] == 'cg'
            assert meta['block_border'] == border and not meta['schur_border']
            assert meta['block_required_bytes'] > meta['amgcl_required_bytes'] and meta['block_budget_ok']
            # Also cover a PC with enough direct-solver memory. A legacy
            # library, explicit opt-out or block budget refusal keeps direct.
            legacy = SimpleNamespace(solve_current=True, solve_diagonal_short=True, last_kernel_threads=True)
            with patch.object(native_amg, '_load_library', return_value=legacy):
                old = probe_solver(deepcopy(data))
                assert old['solver'] == 'direct' and old['auto_cpu_skip'] == 'old_library'
            # Refuse the real live admission call, not the reporting-only
            # block_required_bytes helper. All other allocation gates remain live.
            growth = memory.check_desktop_growth
            denied = []
            def no_amg_auto(stage, extra_bytes, **kw):
                ok, snapshot = growth(stage, extra_bytes, **kw)
                if stage == 'amg_auto':
                    denied.append(extra_bytes)
                    return False, snapshot
                return ok, snapshot
            with patch.object(memory, 'check_desktop_growth', side_effect=no_amg_auto):
                tight = probe_solver(deepcopy(data))
            assert denied and all(x > 0 for x in denied), 'AMG admission refusal was not exercised'
            assert tight['solver'] == 'direct' and tight['auto_cpu_skip'] == 'memory_budget', {
                key:tight.get(key) for key in ('solver','auto_cpu_skip','auto_reason')}
            cfg['bordered_amg_cpu'] = False
            assert probe_solver(deepcopy(data))['solver'] == 'direct'
            cfg.pop('bordered_amg_cpu')
            auto = probe_solver(deepcopy(data))
            assert auto['solver'] == 'cg' and auto['block_border'] == border
            assert auto['auto_reason'] == 'large_pulse_amgcl' and not auto['budget_fallback']
            result = engine.run(deepcopy(data))
        assert ref['electrical']['resolved'] and result['electrical']['resolved']
        selected = result['electrical']['adaptive_mesh']
        assert selected['auto_block_border'] == border and selected['solver'] == 'cg'
        assert selected['auto_reason'] == auto['auto_reason'] and not selected.get('auto_cpu_skip')
        log = result['nonlinear_log']['transient']
        stats, accel = log['native_amg'], log['acceleration']
        assert stats['variable_copper'] and stats['changing_boundary'] and stats['block_border'] == border
        assert not stats.get('fallback') and stats['block_calls'] == stats['calls'] > stats['steady_calls'] > 0
        assert stats['main_min_observed_threads'] >= 2 and accel['cpu_probe_native_calls'] > 0
        assert not accel.get('cpu_probe_fallback') and not log.get('matrix_reuses')
        assert abs(log['max_balance_W']) < 1.e-8
        np.testing.assert_array_equal(result['t'], ref['t'])
        error = abs(result['transient_board_peak_C']-ref['transient_board_peak_C'])
        assert error < 1.e-7
        for key in ('copper_W', 'projected_W', 'max_drop_mV', 'peak_C'):
            np.testing.assert_allclose(result['electrical'][key], ref['electrical'][key], rtol=0., atol=1.e-7)
        print('Changing pulse', border, 'calls', stats['calls'], 'probes', accel['cpu_probe_native_calls'],
              'peak difference K', error, 'balance W', log['max_balance_W'])


def check_fixed_pulses(library):
    """Verify steady Schur, main block PCG and isolated event block PCG separately."""
    from collections import Counter
    from copy import deepcopy
    from unittest.mock import patch
    import engine
    from adaptive import native_amg, bordered_amg
    from adaptive.boundaries import FrozenFactor
    from nonlinear_step import PicardStepper

    cpu, solve, probe = engine._native_cpu_stats, FrozenFactor.solve, PicardStepper.probe_step

    def two_threads(*args, **kw):
        stats = cpu(*args, **kw)
        assert stats['threads'] >= 2, stats
        stats['threads'] = 2
        return stats

    def observe(factor, matrix, rhs, *args, **kw):
        nonlocal cooling_solves
        stats = factor.native_stats
        prior, short = stats.get('team_samples', 0), stats.get('short_calls', 0)
        x = solve(factor, matrix, rhs, *args, **kw)
        assert factor.border == border and not stats.get('fallback'), (factor.border, border, stats)
        assert np.linalg.norm(rhs - matrix @ x) <= 1.e-10*(1.+np.linalg.norm(rhs))
        if 'steady_calls' not in stats and owner is None:
            phase = 'steady'
            assert stats['schur_border'] == border and factor.cg_info['method'] == 'amgcl+schur'
        else:
            phase = 'main' if owner is None else 'probe'
            assert stats['fixed_block'] and stats['step_reuse'] and stats['block_border'] == border
            assert not stats.get('schur_border')
            if stats.get('short_calls', 0) == short+1:
                phase += '_short'
                assert factor.short_step and 0 < factor.mass_reference <= 5.e-4
                # These cooling midpoints have no usable AMG coarsening. All
                # six physical solves per enclosure must stay on native PCG.
                if owner is not None and abs(factor.mass_reference*4800.-1.) < 1.e-12:
                    assert np.all(2*matrix.diagonal() > abs(matrix).sum(axis=1).A1)
                    assert stats['team_samples'] == prior+1
                    cooling_solves += 1
            else:
                assert factor.cg_info['method'] == 'amgcl+block'
                assert factor.native is not None and (owner is None or factor.native is not owner.native)
            if owner is not None:
                assert factor is not owner and stats is not owner.native_stats
        calls[phase] += 1
        if stats.get('team_samples', 0) > prior:
            assert stats['team_samples'] == prior+1 and stats['actual_threads'] == 2
            check_team(library, 2)
            samples[phase] += 1
        return x

    def isolated(self, before, start, dt, scale, weight=.5, **kw):
        nonlocal owner
        if abs(dt*weight*4800.-1.) < 1.e-12:
            assert start >= data['heat']-1.e-12 and not np.any(scale) and kw.get('midpoint_end') is not None
        owner = self.factor
        stage, warm, seen = self._stage, self._warm, deepcopy(self.log['native_amg'])
        try:
            x = probe(self, before, start, dt, scale, weight, **kw)
            assert self.factor is owner and self._stage is stage and self._warm is warm
            assert self.log['native_amg'] == seen and self._probe_cpu is None
            return x
        finally:
            owner = None

    for border in (1, 3):
        data, cfg = enclosure_pulse(border)
        # A finite voltage limit forces midpoint checks during powered steps.
        cfg.update(event_locator='high', drop_limit_mV=1000.)
        ref = engine.run(deepcopy(data))
        fields = np.frombuffer(engine.LAST_FIELD_BYTES, dtype='<f4').copy()
        cfg['large_board_cpu'] = True
        calls, samples, owner, cooling_solves = Counter(), Counter(), None, 0
        # Bypass only the minimum board size. Use the production thread check,
        # memory admission and actual native kernels on both transient routes.
        with patch.object(native_amg, 'LARGE_MIN_ROWS', 1), \
                patch.object(bordered_amg, 'supported_size', return_value=True), \
                patch.object(native_amg, '_load_library', return_value=native_amg._bind(library)), \
                patch.object(engine, '_native_cpu_stats', two_threads), \
                patch.object(FrozenFactor, 'solve', observe), patch.object(PicardStepper, 'probe_step', isolated):
            result = engine.run(deepcopy(data))
        log = result['nonlinear_log']['transient']
        stats, accel = log['native_amg'], log['acceleration']
        assert stats['steady_schur_border'] == stats['block_border'] == border
        assert stats['steady_calls'] == stats['schur_calls'] == calls['steady'] > 0
        assert stats['block_calls'] == stats['calls'] - stats['steady_calls'] == calls['main'] > 0
        assert stats['short_calls'] == calls['main_short'] > 0 and cooling_solves == 6
        assert stats['steady_team_samples'] == samples['steady'] > 0
        assert stats['main_amg_samples'] == samples['main'] > 0
        assert stats['main_short_samples'] == samples['main_short'] > 0
        assert stats['main_team_samples'] == samples['main'] + samples['main_short']
        assert stats['team_samples'] == samples['steady'] + stats['main_team_samples']
        assert stats['main_min_observed_threads'] == accel['cpu_probe_min_threads'] == 2
        assert samples['probe'] > 0 and samples['probe_short'] > 0
        assert accel['cpu_probe_team_samples'] == samples['probe'] + samples['probe_short']
        assert accel['cpu_probe_short_calls'] == calls['probe_short'] > 0
        assert accel['cpu_probe_native_calls'] == calls['probe'] + calls['probe_short']
        assert not accel.get('cpu_probe_fallback') and not stats.get('fallback') and not accel.get('gpu_calls')
        assert log['matrix_reuses'] > 0 and abs(log['max_balance_W']) < 1.e-8
        assert ref['electrical']['resolved'] and result['electrical']['resolved']
        for key in ('substeps_accepted', 'exceeded', 'first_exceeded'):
            assert result['electrical'][key] == ref['electrical'][key]
        np.testing.assert_array_equal(result['t'], ref['t'])
        for key in ('z', 'aux', 'transient_board_peak_C'):
            np.testing.assert_allclose(result[key], ref[key], rtol=0., atol=1.e-7)
        assert fields.size and result['fields_meta'] == ref['fields_meta']
        np.testing.assert_allclose(np.frombuffer(engine.LAST_FIELD_BYTES, dtype='<f4'), fields,
                                   rtol=0., atol=1.e-6)
        for key in ('copper_W', 'projected_W', 'max_drop_mV', 'peak_C'):
            np.testing.assert_allclose(result['electrical'][key], ref['electrical'][key], rtol=0., atol=1.e-7)
        print('Fixed pulse', border, 'calls', dict(calls), '2-thread samples', dict(samples),
              'short cooling midpoint solves', cooling_solves,
              'peak difference K', abs(result['transient_board_peak_C']-ref['transient_board_peak_C']),
              'balance W', log['max_balance_W'])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dll', required=True, type=Path)
    parser.add_argument('--coupled', action='store_true')
    parser.add_argument('--large', action='store_true')
    args = parser.parse_args()
    library = bind(args.dll)
    for team in (1, 2):
        for factory in (library.create, library.create_chebyshev):
            run(library, factory, team)
    if args.coupled:
        check_storage_guards(library)
        check_pulses(library)
        check_fixed_pulses(library)
    if args.large:
        large_operator(library)
