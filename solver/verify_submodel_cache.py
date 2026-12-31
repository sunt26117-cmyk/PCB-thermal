"""Offline regression checks for the desktop thermal submodel cache."""
from copy import deepcopy
from unittest.mock import patch

import numpy as np

import submodel
import submodel_cache
from pcbthermal import fvm, memory
from verify_submodel import _base_payload


def _case(mode='steady'):
    d = _base_payload(width=28, height=20, cu=(35, 35), cell=2, run_mode=mode,
                      heat=0.1, cool=0.05, steps=4, ambient=24.)
    d['sources'] = [['Q1', 1, 14., 10., 2., 2., 0.25]]
    d['probes'] = [['T1', 1, 14., 10., 1., 1.]]
    d['submodel'] = dict(reuse_cache=True, cpu_solver='direct', window_strategy='fixed')
    return d


def _solve(d, fine=1.):
    return submodel.run_submodel(d, margin_mm=3., fine_cell_mm=fine)


def _miss(result, enabled=True):
    stats = result['perf']['cache']
    assert stats['enabled'] is enabled and not stats['global_hit'], stats
    assert stats['window_hits'] == 0 and stats['factor_hits'] == 0, stats


def _compare(warm, cold):
    # Compare the actual solution vectors, not just rounded UI summaries.
    for scope in ('_global_res', '_local_res'):
        for field in ('steady_full', 'end_full', 'steady_probes', 't', 'probes_t'):
            np.testing.assert_allclose(warm[scope][field], cold[scope][field],
                                       rtol=1e-11, atol=1e-11, err_msg=f'{scope}.{field}')
        if 'heat_end_full' in cold[scope]:
            np.testing.assert_allclose(warm[scope]['heat_end_full'], cold[scope]['heat_end_full'],
                                       rtol=1e-11, atol=1e-11)
    for key in ('max_steady_board_C', 'max_end_board_C'):
        assert warm[key] == cold[key]
    for key in ('local_W', 'global_W'):
        np.testing.assert_allclose([step[key] for step in warm['q_cut_history']],
                                   [step[key] for step in cold['q_cut_history']],
                                   rtol=1e-11, atol=1e-11)


def _loads(mode):
    submodel_cache.clear()
    initial = _case(mode)
    first = _solve(initial)
    _miss(first)
    changed = deepcopy(initial)
    changed.update(ambient=30., heat=0.12, cool=0.06)
    changed['sources'][0][6] = 0.35
    warm = _solve(changed)
    stats = warm['perf']['cache']
    assert stats['global_hit'] and stats['window_hits'] == 1, stats
    if mode == 'steady':
        assert stats['factor_hits'] > 0, stats
    else:
        np.testing.assert_allclose(warm['_local_res']['t'][-1], changed['heat'] + changed['cool'])
    assert warm['_sub_ctx']['prob'].board.ambient == changed['ambient']
    assert warm['_sub_ctx']['d']['sources'][0][6] == changed['sources'][0][6]
    assert first['max_end_board_C'] != warm['max_end_board_C']
    _miss(first)  # The next run must not overwrite a previous result's counters.
    disabled = deepcopy(changed)
    disabled['submodel']['reuse_cache'] = False
    cold = _solve(disabled)
    _miss(cold, enabled=False)
    _compare(warm, cold)
    _miss(_solve(changed))  # Disabling reuse evicts cached data.


def _invalidation():
    submodel_cache.clear()
    base = _case()
    for change in (dict(cu=[70, 35]), dict(top=18.),
                   dict(sources=[['Q1', 1, 15., 10., 2., 2., 0.25]]),
                   dict(nonlinear=dict(enabled=True, copperK=dict(enabled=True)))):
        _miss(_solve(base))
        altered = dict(base, **change)
        result = _solve(altered)
        _miss(result)
    assert result['local_picard']['converged']
    # The nonlinear solve mutates network coefficients. Reuse its pristine
    # snapshot at a different operating point and check against a cold run.
    changed = deepcopy(altered)
    changed['ambient'] = 30.
    changed['sources'][0][6] = 0.35
    warm = _solve(changed)
    stats = warm['perf']['cache']
    assert stats['global_hit'] and stats['window_hits'] == 1, stats
    changed['submodel']['reuse_cache'] = False
    _compare(warm, _solve(changed))

    _miss(_solve(base))
    # The fine spacing is a call argument, independent of the coarse model.
    refined = _solve(base, fine=0.5)
    stats = refined['perf']['cache']
    assert stats['global_hit'] and not stats['window_hits'] and not stats['factor_hits'], stats
    _compare(refined, _solve(dict(base, submodel=dict(base['submodel'], reuse_cache=False)), fine=0.5))


def _hybrid_review():
    """Changing only postprocessing must reuse the original thermal models."""
    import engine
    submodel_cache.clear()
    d = _case()
    d['submodel'].update(enabled=True, smart_mesh=True, fine_cell_mm=.5, margin_mm=6.)
    fast = submodel.run_submodel_ui(dict(d, hybrid_quality='fast'))
    _miss(fast)
    original = engine.LAST_FIELD_BYTES
    assert original and fast['auto_hybrid']['active'], fast['auto_hybrid']['reason']
    fine = submodel.run_submodel_ui(dict(d, hybrid_quality='fine'))
    stats = fine['perf']['cache']
    assert stats['global_hit'] and stats['window_hits'] == 1 and stats['factor_hits'] > 0, stats
    assert engine.LAST_FIELD_BYTES == original
    a, b = [result['auto_hybrid']['windows'][0] for result in (fast, fine)]
    assert a['quality']['preset'] == 'fast' and b['quality']['preset'] == 'fine'
    assert a['pitch_mm'] > b['pitch_mm'] and a['thermal_nodes'] < b['thermal_nodes']
    off = submodel.run_submodel_ui(dict(d, auto_hybrid=False, hybrid_peak_A=15.))
    assert off['perf']['cache']['global_hit'] and off['perf']['cache']['window_hits'] == 1
    assert 'auto_hybrid' not in off and engine.LAST_FIELD_BYTES == original
    cold = submodel.run_submodel_ui(dict(d, submodel=dict(d['submodel'], reuse_cache=False),
                                        hybrid_quality='fine'))
    _miss(cold, enabled=False)
    assert engine.LAST_FIELD_BYTES == original
    np.testing.assert_allclose(cold['auto_hybrid']['windows'][0]['thermal']['temperature_C'],
                               b['thermal']['temperature_C'], atol=1.e-10, rtol=1.e-11)


def _cleanup():
    submodel_cache.clear()
    d = _case()
    _miss(_solve(d))
    cache = submodel_cache._worker.last
    factors = [factor for factor, _ in cache.factors.values()]
    assert factors and cache.windows and cache.global_net is not None
    with patch.object(fvm, '_close_factor', wraps=fvm._close_factor) as close, \
            patch.object(submodel, '_run_global_coarse_pass', side_effect=RuntimeError('test failure')):
        with np.testing.assert_raises_regex(RuntimeError, 'test failure'):
            _solve(d)
    for factor in factors:
        assert any(call.args[0] is factor for call in close.call_args_list)
    assert not cache.factors and not cache.windows and cache.global_net is None
    assert cache.bytes == cache.factor_bytes == 0 and submodel_cache._worker.last is None
    reference = _solve(d)
    _miss(reference)
    original = memory.check_desktop_budget

    def no_cache_space(stage, *args, **kwargs):
        if stage == 'submodel_cache':
            return False, {}
        return original(stage, *args, **kwargs)

    with patch.object(memory, 'check_desktop_budget', no_cache_space):
        limited = _solve(d)
        _miss(limited)
        _compare(limited, reference)
    _miss(_solve(d))  # Refused reservations must not remain live.
    with patch.object(submodel, '_NATIVE_64', False):
        _miss(_solve(d), enabled=False)
    _miss(_solve(d))


def test_submodel_cache():
    with patch.object(submodel, '_NATIVE_64', True):
        try:
            _loads('steady')
            _loads('pulse')
            _invalidation()
            _hybrid_review()
            _cleanup()
        finally:
            submodel_cache.clear()


if __name__ == '__main__':
    test_submodel_cache()
    print('Thermal submodel cache checks passed')
