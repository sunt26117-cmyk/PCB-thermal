"""Tiny iterative quadtree. No native DLL or large production board required."""
from unittest.mock import patch
import numpy as np

import engine
import pulse_reference
from adaptive.boundaries import FrozenFactor
from adaptive.coupled import CGNotConverged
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


if __name__ == '__main__':
    verify()
    print('Fast reference guards and cold retry passed')
