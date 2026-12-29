"""Tiny iterative quadtree. No native DLL or large production board required."""
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np

import engine
import pulse_reference
from adaptive import coupled
from adaptive.boundaries import FrozenFactor
from adaptive.coupled import CGNotConverged
from nonlinear_step import PicardStepper
from verify_electrical import fixture


def case(flag=None, *, source=False, **options):
    data, cfg = fixture()
    data.update(runMode='pulse', heat=.05, cool=.01, height=20., steps=4,
                probes=[['P', 1, 10., 5., 1., 1.]])
    if source:
        data['sources'] = [['Q', 1, 10., 5., 1., 1., .1]]
    cfg.update(action='coupled', thermal_mode='smart', adaptive_mesh=dict(solver='cg', max_level=1),
               transient_backend='cpu', fast_pulse_cpu=True, current_A=1., alpha_per_K=.00393)
    if flag is not None:
        cfg['fast_pulse_reference'] = flag
    cfg.update(options)
    result = engine.run(data)
    assert result['electrical']['thermal_mesh'] == 'quadtree'
    assert result['electrical']['resolved']
    return result


def reference(r):
    return r['nonlinear_log']['transient'].get('native_amg', {}).get('reference')


def compare(a, b, *, retry=False):
    first, second = a['nonlinear_log'], b['nonlinear_log']
    assert first['steady_reference']['status'] == second['steady_reference']['status']
    for key in ('steps', 'iterations', 'subdivisions'):
        assert first['transient'][key] == second['transient'][key]
    assert a['verdict'] == b['verdict']
    assert a['t'] == b['t']
    np.testing.assert_allclose(a['z'], b['z'], rtol=1e-8, atol=1e-10)
    for key in ('peak_C', 'history', 'max_drop_mV', 'copper_W'):
        np.testing.assert_allclose(a['electrical'][key], b['electrical'][key], rtol=1e-8, atol=1e-10)
    if retry:
        assert second['iterations'] == first['iterations']
        assert not reference(b)['accepted'] and reference(b)['retry_reason']
        assert any('重算' in s for s in b['notes'])
        np.testing.assert_allclose(a['steady'], b['steady'], rtol=1e-9, atol=1e-9)
    else:
        assert second['iterations'] < first['iterations']
        assert reference(b)['accepted'] and second['balance_pct'] <= .1
        np.testing.assert_allclose(a['steady'], b['steady'], rtol=0, atol=.02)
    print('reference iterations', first['iterations'], second['iterations'], reference(b),
          'transient peak', b['electrical']['peak_C'])


def verify():
    base = case()
    assert reference(base) is None
    for flag in (False, 'true', 1):
        assert reference(case(flag)) is None
    assert reference(case(True, source=True)) is None
    assert reference(case(True, fast_pulse_cpu=False)) is None

    # Exercise real temperature-dependent DC solves. The accelerated trial may
    # replace its cache entries, but the cold-start circuit must stay intact.
    original = pulse_reference.try_reference
    def watch(initial, power, config, ambient, step, check, load, stats):
        c = load.circuit
        saved = c._factor, c._last_voltage, c._last_resistance, load.last_power, load.last_drop
        voltage, resistance = c._last_voltage.copy(), c._last_resistance.copy()
        result = original(initial, power, config, ambient, step, check, load, stats)
        assert load.circuit is c and saved[0] is c._factor
        assert saved[1] is c._last_voltage and saved[2] is c._last_resistance
        assert saved[3:] == (load.last_power, load.last_drop)
        np.testing.assert_array_equal(c._last_resistance, resistance)
        np.testing.assert_array_equal(c._last_voltage, voltage)
        assert not initial.any()
        return result

    with patch.object(pulse_reference, 'try_reference', watch):
        compare(base, case(True))
        for options in (dict(rise_limit_K=1.5), dict(current_A=3., alpha_per_K=.015),
                        dict(current_A=5., alpha_per_K=0.)):
            compare(case(**options), case(True, **options), retry=True)

        # Interrupt the second solve, after DC has already populated the private
        # transient-temperature caches. Retry must use a new factor and zero seed.
        solve = FrozenFactor.solve
        seen = []
        def inject(factor, matrix, rhs, signature, initial=None):
            if len(seen) < 3:
                seen.append((factor, initial.copy()))
                if len(seen) == 2:
                    raise CGNotConverged('bad test residual')
            return solve(factor, matrix, rhs, signature, initial)

        with patch.object(FrozenFactor, 'solve', inject):
            fallback = case(True)
        assert 'residual' in reference(fallback)['retry_reason']
        assert seen[0][0] is seen[1][0] and seen[2][0] is not seen[1][0]
        assert seen[1][1].any() and not seen[2][1].any()
        compare(base, fallback, retry=True)


def verify_steady_sweeps():
    try:
        from pyamg.gallery import poisson
    except ImportError:
        print('PyAMG unavailable, skipping steady V-cycle regression')
        return

    matrix = poisson((8, 8), format='csr')
    net = SimpleNamespace(iterative=True)
    rhs = np.linspace(.1, 1., matrix.shape[0])
    initial = np.full_like(rhs, .05)

    baseline = FrozenFactor(net, 0)
    baseline._setup_amg(matrix)
    assert baseline.cg_info.get('method') == 'amg'
    reference = baseline.solve(matrix, rhs, None, initial)

    steady = FrozenFactor(net, 0)
    steady.steady_sweeps = True
    steady._setup_amg(matrix)
    assert steady.cg_info.get('smoother') == 'forward_backward'
    eye = np.eye(matrix.shape[0])
    cycle = np.column_stack([steady.preconditioner @ e for e in eye])
    np.testing.assert_allclose(cycle, cycle.T, rtol=0., atol=1e-14)
    np.linalg.cholesky(cycle)

    def check_solution(factor, solution):
        residual = np.linalg.norm(rhs - matrix @ solution)
        assert residual <= 1e-10 * (1 + np.linalg.norm(rhs))
        np.testing.assert_allclose(factor.cg_residual, residual, rtol=1e-12, atol=1e-14)
        np.testing.assert_allclose(solution, reference, rtol=1e-9, atol=1e-10)
        return residual

    reference_residual = check_solution(baseline, reference)
    steady_residual = check_solution(steady, steady.solve(matrix, rhs, None, initial))

    # Exercise the solve/rebuild path on the same matrix below the production
    # AMG row threshold. Both the original and retry hierarchies are real.
    cg_once = FrozenFactor._cg_once
    cg = coupled.cg
    runs = []
    failing = FrozenFactor(net, 0)
    failing.steady_sweeps = True

    def enable_small_amg(factor, operator, load, guess, *, trial):
        if not trial and not factor.cg_info:
            factor._setup_amg(operator)
        return cg_once(factor, operator, load, guess, trial=trial)

    def inject(operator, load, *, x0, M, **kwargs):
        assert operator is matrix and load is rhs and x0 is initial
        runs.append((failing.cg_info.get('smoother'), M))
        if len(runs) == 1:
            # Successful CG status with an inaccurate vector must still fail
            # the independent residual check and rebuild the default cycle.
            return x0.copy(), 0
        return cg(operator, load, x0=x0, M=M, **kwargs)

    with patch.object(FrozenFactor, '_cg_once', enable_small_amg):
        with patch.object(coupled, 'cg', inject):
            retry = failing.solve(matrix, rhs, None, initial)
        assert [mode for mode, _ in runs] == ['forward_backward', None]
        assert runs[0][1] is not runs[1][1] and runs[1][1] is failing.preconditioner
        assert failing.retries == 1 and not failing.steady_sweeps
        assert failing.cg_info.get('method') == 'amg'
        retry_residual = check_solution(failing, retry)

        short = FrozenFactor(net, 0)
        short.short_step = True
        short.steady_sweeps = True
        check_solution(short, short.solve(matrix, rhs, None, initial))
        assert short.short_step and short.preconditioner is None

    # The assembled copper pulse enables the option on its steady factor only.
    from verify_copper_update import pulse_case
    steady_calls, transient_calls = [], []
    thermal_solve = FrozenFactor.solve
    transient_solve = PicardStepper._cpu_solve

    def watch_factor(factor, *args, **kwargs):
        if not transient_calls:
            steady_calls.append(factor.steady_sweeps)
        return thermal_solve(factor, *args, **kwargs)

    def watch_transient(stepper, *args, **kwargs):
        transient_calls.append(stepper._probing)
        result = transient_solve(stepper, *args, **kwargs)
        assert stepper.factor is not None and not stepper.factor.steady_sweeps
        return result

    with patch.object(FrozenFactor, 'solve', watch_factor):
        with patch.object(PicardStepper, '_cpu_solve', watch_transient):
            result = engine.run(pulse_case())
    assert result['electrical']['resolved'] and steady_calls and all(steady_calls)
    assert set(transient_calls) == {False, True}
    print('Steady V-cycle SPD, true residuals (original, new, retry)',
          reference_residual, steady_residual, retry_residual)


if __name__ == '__main__':
    verify()
    verify_steady_sweeps()
    print('Fast reference guards and cold retry passed')
