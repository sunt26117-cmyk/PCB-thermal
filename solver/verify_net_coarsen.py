"""End-to-end regression for opt-in smart-grid coarsening on labelled Gerber copper.

Run with python -B solver/verify_net_coarsen.py. Uses a small two-layer board.
"""
from copy import deepcopy
import os
from unittest.mock import patch

if __name__ == '__main__':
    os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
    os.environ.setdefault('MKL_NUM_THREADS', '1')

import numpy as np

import engine
from adaptive import net_coarsen
from electrical import coupling
from electrical.dc import Circuit
from signal_integrity.geometry import build
from verify_submodel import _base_payload, _gerber_rect, _make_outline_gerber, _wrap_gerber


def flash(net, x, y):
    return f'%TO.N,{net}*%\nX{round(x*10000)}Y{round(y*10000)}D03*\n%TD*%'


def fixture():
    width, height = 38.4, 19.2
    d = _base_payload(width=width, height=height, cu=[35, 35], cell=1.6,
                      heat=.25, cool=0., steps=4)
    top = [_gerber_rect(1., 2.25, 8.4, 3.75), flash('LOAD', 2., 3.)]
    for index, x in enumerate((13.15, 20.75, 28.35)):
        top.extend([_gerber_rect(x, 2.05, x+5.1, 16.95), flash(f'IDLE{index}', x+1., 5.)])
    bottom = [_gerber_rect(.55, .55, 37.85, 18.65), flash('PLANE', 12., 4.)]
    d.update(rasterMM=.1, layers=2, fields=False,
             edge=dict(name='board.gko', text=_make_outline_gerber(
                 [(0, 0), (width, 0), (width, height), (0, height)])),
             files=[dict(name='top.gtl', text=_wrap_gerber(top)),
                    dict(name='bottom.gbl', text=_wrap_gerber(bottom))],
             sources=[['Q', 1, 4., 3., .8, .8, .15]],
             probes=[['Rail', 1, 4., 3., .4, .4], ['Far', 1, 30., 8., .4, .4]])
    d['electrical'] = dict(enabled=True, action='coupled', thermal_mode='smart',
                           transient_backend='cpu', pixel_mm=.1, cell_mm=.2, maps=False,
                           current_A=6., alpha_per_K=.00393,
                           ports=[dict(layer=1, x_mm=x, y_mm=3., w_mm=.4, h_mm=1.)
                                  for x in (1.6, 7.8)],
                           adaptive_mesh=dict(enabled=True, solver='cg', max_level=2,
                                              max_extra_level=2, halo=2, source_edge_detail=True))
    return d


def compare_support(before, after):
    """Sum each original leaf into its new parent on the shared integer lattice."""
    old, old_links, old_projection = before
    new, new_links, new_projection = after
    owner = np.full(new.shape, -1, dtype=np.intp)
    for index, ((x, y), size) in enumerate(zip(new.origin, new.size)):
        owner[y:y+size, x:x+size] = index
    parent = owner[old.origin[:, 1], old.origin[:, 0]]
    counts = np.bincount(parent)
    assert len(counts) == len(new.size) and set(counts) == {1, 4}
    np.testing.assert_array_equal(old.size * np.where(counts[parent] == 4, 2, 1), new.size[parent])
    for values, expected in ((old_links.capacity, new_links.capacity),
                             (old_links.vertical, new_links.vertical)):
        for a, b in zip(values, expected, strict=True):
            np.testing.assert_allclose(np.bincount(parent, weights=a), b, atol=1e-14, rtol=1e-10)
    from scipy.sparse import csr_matrix
    n = len(new.size)
    ids = (np.arange(len(new_links.capacity))[:, None] * n + parent).ravel()
    contraction = csr_matrix((np.ones(len(ids)), (ids, np.arange(len(ids)))),
                             shape=(new_links.capacity.size, old_links.capacity.size))
    assert abs(contraction @ old_projection - new_projection).max() < 1e-12

    def widths(mesh, mapping, links):
        a, b = mapping[mesh.faces[:, 0]], mapping[mesh.faces[:, 1]]
        used = a != b
        pair = np.minimum(a[used], b[used]), np.maximum(a[used], b[used])
        for layer in links.copper_width:
            yield csr_matrix((layer[used], pair), shape=(n, n))

    for a, b in zip(widths(old, parent, old_links), widths(new, np.arange(n), new_links), strict=True):
        assert abs(a - b).max() < 1e-13


MERGE_FLAGS = ('load_focus', 'balanced_focus', 'net_coarsen')


def assert_plain_retry(run):
    assert run.call_count == 2, run.call_count
    mesh = run.call_args_list[1].args[0]['electrical']['adaptive_mesh']
    assert all(mesh.get(flag) is False for flag in MERGE_FLAGS), mesh


def check_review_routes(trial, baseline, reference, merged):
    """Exercise retry selection without repeating expensive reference solves."""
    impl = coupling._run_electrical_impl

    def reference_on_retry(request, **kwargs):
        if run.call_count == 1:
            return impl(request, **kwargs)
        return deepcopy(reference)

    # Introduce a temperature jump in one accepted candidate state seen by the
    # indicator. The reporter and thermal solver retain their original states.
    observe = net_coarsen.observe

    def one_hot_step(net, after):
        i, j, scale, status = net.mesh.merge_watch
        if status['samples'] == 0:
            sample = after.copy()
            sample[i[0]] = after[j[0]] + 2./scale[0]
            observe(net, sample)
            assert status['needs_review']
        else:
            observe(net, after)

    with patch.object(net_coarsen, 'observe', one_hot_step), patch.object(
            coupling, '_run_electrical_impl', side_effect=reference_on_retry) as run:
        reviewed = engine.run(trial)['electrical']
        assert_plain_retry(run)
    decision = reviewed['adaptive_mesh']['net_coarsen']
    assert decision['active'] is False and decision['max_indicator_K'] >= 1.
    assert reviewed['peak_C'] == reference['electrical']['peak_C']

    # load_focus wins admission when both options were requested. A voltage
    # margin review must disable the other option too when rebuilding.
    both = deepcopy(trial)
    both['electrical']['adaptive_mesh'].update(load_focus=True, balanced_focus=True)
    both['electrical']['drop_limit_mV'] = merged['electrical']['max_drop_mV'] * 1.005
    focused = deepcopy(merged)
    focused['electrical']['adaptive_mesh'].update(load_focus={'active': True},
                                                  net_coarsen={'active': False})
    with patch.object(coupling, '_run_electrical_impl', side_effect=[focused, deepcopy(reference)]) as run:
        result = engine.run(both)['electrical']
        assert_plain_retry(run)
    assert result['adaptive_mesh']['load_focus']['active'] is False

    # Fail after production admission and before a solve. Only an active,
    # nonconvergent candidate gets a plain reference solve.
    failure = ValueError('测试未收敛')
    with patch.object(engine, 'solve_prepared', side_effect=failure), patch.object(
            coupling, '_run_electrical_impl', side_effect=reference_on_retry) as run:
        result = engine.run(trial)['electrical']
        assert_plain_retry(run)
    assert result['adaptive_mesh']['net_coarsen']['active'] is False

    for request, error in ((baseline, failure), (trial, ValueError('熔断：未收敛')),
                           (trial, KeyboardInterrupt()), (trial, ValueError('配置无效'))):
        with patch.object(engine, 'solve_prepared', side_effect=error), patch.object(
                coupling, '_run_electrical_impl', wraps=impl) as run:
            try:
                engine.run(request)
            except type(error) as caught:
                assert caught is error
            else:
                raise AssertionError(f'expected {error!r} to propagate')
            assert run.call_count == 1


def verify():
    baseline = fixture()
    assert set(build(baseline)['nets']) == {'LOAD', 'IDLE0', 'IDLE1', 'IDLE2', 'PLANE'}
    trial = deepcopy(baseline)
    trial['electrical']['adaptive_mesh']['net_coarsen'] = True
    default = coupling.probe_solver(baseline)
    assert not (default.get('net_coarsen') or {}).get('active')
    disabled = deepcopy(baseline)
    disabled['electrical']['adaptive_mesh']['net_coarsen'] = False
    explicit_off = coupling.probe_solver(disabled)
    assert default['overlay'] == explicit_off['overlay'] and default['nnz'] == explicit_off['nnz']
    candidate = coupling.probe_solver(trial)
    assert candidate['net_coarsen']['active'], candidate.get('net_coarsen')
    assert candidate['nodes'] < default['nodes']
    for flag in ('load_focus', 'balanced_focus', 'source_patch_detail', 'via_refine_indices'):
        conflict = deepcopy(trial)
        if flag == 'via_refine_indices':
            conflict['vias'] = [[24., 8., .3]]
            conflict['electrical']['adaptive_mesh'][flag] = [0]
        else:
            conflict['electrical']['adaptive_mesh'][flag] = True
        diag = coupling.probe_solver(conflict)['net_coarsen']
        assert not diag['active'] and diag['reason'], (flag, diag)

    # With ordinary copper edges only, this board actually refines one extra level.
    shallow = deepcopy(trial)
    shallow['electrical']['adaptive_mesh']['source_edge_detail'] = False
    with patch.object(net_coarsen, 'coarsen', wraps=net_coarsen.coarsen) as contract:
        shallow_report = coupling.probe_solver(shallow)
        assert shallow_report['net_coarsen']['active'], shallow_report['net_coarsen']
        assert contract.call_args.args[1].extra_level == 1

    snapshots = []
    original = Circuit.map_to_heat

    def capture(circuit, net):
        original(circuit, net)
        snapshots.append((net.mesh, net.links, circuit.mapping))

    observed = []
    accepted = []
    observe = net_coarsen.observe
    accept = coupling.ExceedanceTracker.on_accept

    def record_watch(net, state):
        observed.append(id(state))
        return observe(net, state)

    def record_accept(tracker, stepper, before, after, *args, **kwargs):
        accepted.append(id(after))
        return accept(tracker, stepper, before, after, *args, **kwargs)

    with patch.object(Circuit, 'map_to_heat', capture):
        before = engine.run(baseline)
        with patch.object(net_coarsen, 'observe', record_watch), patch.object(
                coupling.ExceedanceTracker, 'on_accept', record_accept):
            after = engine.run(trial)
    assert accepted == observed and len(accepted) > 1, (len(accepted), len(observed))
    assert len(accepted) == after['electrical']['adaptive_mesh']['net_coarsen']['samples']
    compare_support(*snapshots)
    old, new = before['electrical'], after['electrical']
    assert new['adaptive_mesh']['net_coarsen']['active']
    assert new['performance']['thermal_nodes'] < old['performance']['thermal_nodes']
    assert old['nodes'] == new['nodes']
    for result in (before, after):
        e = result['electrical']
        assert e['resolved'] and not e['exceeded'] and e['first_exceeded'] is None
        assert result['transient_board_peak_C'] > baseline['ambient']
        assert abs(result['transient_balance_W']) < 1e-6
        assert abs(e['projected_W'] - e['copper_W']) < 1e-8
        assert abs(e['power_error_W']) < 1e-8 and abs(e['kcl_error_A']) < 1e-7
    np.testing.assert_allclose(after['t'], before['t'], rtol=0., atol=1e-12)
    np.testing.assert_allclose(after['z'], before['z'], rtol=0., atol=1.)
    np.testing.assert_allclose(after['transient_board_peak_C'], before['transient_board_peak_C'],
                               rtol=0., atol=1.)
    for key in ('max_drop_mV', 'effective_mOhm', 'copper_W'):
        np.testing.assert_allclose(new[key], old[key], rtol=.01, atol=0.)

    check_review_routes(trial, baseline, before, after)

    # A voltage limit within 1% of the trial triggers review even without a crossing.
    trial['electrical']['drop_limit_mV'] = new['max_drop_mV'] * 1.005
    with patch.object(coupling, '_run_electrical_impl', wraps=coupling._run_electrical_impl) as run:
        reviewed = engine.run(trial)['electrical']
    assert_plain_retry(run)
    assert run.call_args_list[0].args[0]['electrical']['adaptive_mesh']['net_coarsen'] is True
    assert not run.call_args_list[1].args[0]['electrical']['adaptive_mesh'].get('net_coarsen')
    diag = reviewed['adaptive_mesh']['net_coarsen']
    assert not diag['active'] and diag['reason']
    assert reviewed['resolved'] and not reviewed['exceeded']
    assert reviewed['performance']['thermal_nodes'] == old['performance']['thermal_nodes']
    np.testing.assert_allclose(reviewed['peak_C'], old['peak_C'], atol=1e-8, rtol=1e-10)
    print('PASS Gerber net coarsening, compatibility gates, heat, power, probes and near-limit rerun',
          old['performance']['thermal_nodes'], '->', new['performance']['thermal_nodes'])


if __name__ == '__main__':
    verify()
