"""Verify solver/progress.py guarantees, task routing, sub_state nesting, and numerical invariance."""
import json
import sys
import time
from unittest.mock import patch

import numpy as np

import engine
import progress
import submodel
from verify_adaptive import coupled_payload
from verify_submodel import _base_payload


def test_stdlib_only_and_payload_size():
    import ast
    from pathlib import Path
    src = Path(progress.__file__).read_text(encoding='utf-8')
    tree = ast.parse(src)
    imports = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imports.add(alias.name.split('.')[0])
        elif isinstance(node, ast.ImportFrom) and node.module:
            imports.add(node.module.split('.')[0])
    forbidden = {'psutil', 'ctypes', 'numpy', 'scipy', 'pypardiso', 'shapely', 'torch', 'cupy'}
    assert not (imports & forbidden), f'progress.py imported forbidden modules: {imports & forbidden}'
    assert imports <= sys.stdlib_module_names, f'Non-stdlib imports: {imports - sys.stdlib_module_names}'
    print('stdlib_only_ok', sorted(imports), flush=True)


def test_throttle_and_substate_stack():
    events = []
    with progress.progress_scope(events.append, job_id='j1', min_interval_s=0.25):
        with progress.task_scope('et_transient'):
            assert events[-1]['task_type'] == 'et_transient'
            assert events[-1]['phase_total'] == 6
            assert events[-1]['phase_index'] == 1
            # Phase transition bypasses throttle immediately
            assert progress.enter_phase('transient')
            assert events[-1]['phase_index'] == 5
            before_burst = len(events)
            for k in range(20):
                progress.update(sim_time_s=0.01 * k, sim_time_total_s=1.0, accepted_steps=k)
            # Inside tight loop < 250ms, at most 1 throttled update emitted
            assert len(events) - before_burst <= 1, f'throttle failed: {len(events) - before_burst}'
            # Wait past throttle window and confirm update goes through
            time.sleep(0.28)
            progress.update(sim_time_s=0.5, sim_time_total_s=1.0, accepted_steps=50)
            assert events[-1]['sim_time_s'] == 0.5
            # Nested sub_state_scope restores cleanly on normal and exceptional exit
            with progress.sub_state_scope('越限探测 / 局部回退复核'):
                assert events[-1]['sub_state'] == '越限探测 / 局部回退复核'
                try:
                    with progress.sub_state_scope('内部子状态'):
                        assert events[-1]['sub_state'] == '内部子状态'
                        raise RuntimeError('boom')
                except RuntimeError:
                    pass
                assert events[-1]['sub_state'] == '越限探测 / 局部回退复核'
            assert events[-1]['sub_state'] is None
            # Outer task plan cannot be overwritten by inner task_scope
            with progress.task_scope('thermal_steady'):
                assert events[-1]['task_type'] == 'et_transient'
                assert events[-1]['phase_total'] == 6
    # Outside scope: no-op
    assert not progress.is_active()
    count_after = len(events)
    progress.update(sim_time_s=0.9)
    assert len(events) == count_after
    # All payloads must be compact scalar JSON < 1 KB
    for ev in events:
        encoded = json.dumps(ev, ensure_ascii=False).encode('utf-8')
        assert len(encoded) < 1024, f'payload too large: {len(encoded)} bytes'
    print('throttle_and_stack_ok', len(events), flush=True)


def test_task_routing_and_invariance():
    # 1. Pure thermal steady (3 phases)
    d_st = _base_payload(cell=2.0, cu=[35, 35], steps=4)
    d_st.update(runMode='steady', sources=[['Q', 1, 50, 40, 6, 6, 2]], probes=[['P', 1, 50, 40, 1, 1]])
    ev_st = []
    with progress.progress_scope(ev_st.append, job_id='t_st', min_interval_s=0.0):
        r_st = engine.run(d_st)
    assert {e['task_type'] for e in ev_st} == {'thermal_steady'}
    assert ev_st[0]['phase_total'] == 3
    assert [e['phase_id'] for e in ev_st if e['phase_id']]
    assert r_st['verdict'] in ('pass', 'exceeded')

    # 2. Pure thermal transient (4 phases)
    d_tr = _base_payload(cell=2.0, cu=[35, 35], steps=6)
    d_tr.update(runMode='pulse', heat=1.0, cool=0.5,
                sources=[['Q', 1, 50, 40, 6, 6, 2]], probes=[['P', 1, 50, 40, 1, 1]])
    ev_tr = []
    with progress.progress_scope(ev_tr.append, job_id='t_tr', min_interval_s=0.0):
        r_tr = engine.run(d_tr)
    assert {e['task_type'] for e in ev_tr} == {'thermal_transient'}
    assert ev_tr[0]['phase_total'] == 4
    assert any(e['phase_id'] == 'steady_ref' for e in ev_tr)
    assert any(e['phase_id'] == 'transient' and (e.get('accepted_steps') or 0) > 0 for e in ev_tr)
    assert r_tr['transient_balance_W'] < 1e-6

    # 3. Preview
    ev_pv = []
    with progress.progress_scope(ev_pv.append, job_id='pv', min_interval_s=0.0):
        engine.run(d_st, preview=True)
    assert {e['task_type'] for e in ev_pv} == {'preview'}

    # 4. Electrothermal steady (5 phases, NOT thermal plan)
    d_ets, _ = coupled_payload(False, 'steady', cell=0.5)
    ev_ets = []
    with progress.progress_scope(ev_ets.append, job_id='et_s', min_interval_s=0.0):
        r_ets = engine.run(d_ets)
    assert {e['task_type'] for e in ev_ets} == {'et_steady'}
    assert ev_ets[0]['phase_total'] == 5
    assert r_ets['electrical']['resolved']

    # Adaptive quadtree reports its real linear solver, not just the global CPU label.
    d_ad, _ = coupled_payload(True, 'steady', cell=0.25)
    ev_ad = []
    with progress.progress_scope(ev_ad.append, job_id='ad', min_interval_s=0.0):
        r_ad = engine.run(d_ad)
    assert r_ad['electrical']['resolved']
    assert any(e.get('adaptive_solver') == 'direct' for e in ev_ad), 'direct adaptive solver not reported'
    assert any(e.get('direct_est_mb') is not None for e in ev_ad), 'direct estimate not reported'

    d_cg, cfg_cg = coupled_payload(True, 'steady', cell=0.25)
    cfg_cg['adaptive_mesh']['solver'] = 'cg'
    ev_cg = []
    with progress.progress_scope(ev_cg.append, job_id='adcg', min_interval_s=0.0):
        r_cg = engine.run(d_cg)
    assert r_cg['electrical']['resolved']
    cg_events = [e for e in ev_cg if e.get('adaptive_solver') in ('cg+amg', 'cg+jacobi')]
    assert cg_events, 'adaptive CG solver not reported'
    assert any((e.get('cg_iterations') or 0) > 0 for e in cg_events), 'CG iterations not reported'
    assert any(e.get('cg_residual_W') is not None for e in cg_events), 'CG residual not reported'

    # 5. Electrothermal transient (6 phases + probe_step nested sub_state + numerical invariance)
    d_ett, cfg_ett = coupled_payload(False, 'pulse', cell=0.5)
    cfg_ett['rise_limit_K'] = 1.0  # Trigger event probe rollback inside transient phase
    cfg_ett['event_locator'] = 'fast'
    ref = engine.run(d_ett)
    ev_ett = []
    with progress.progress_scope(ev_ett.append, job_id='et_t', min_interval_s=0.0):
        got = engine.run(d_ett)
    assert {e['task_type'] for e in ev_ett} == {'et_transient'}
    assert ev_ett[0]['phase_total'] == 6
    assert any(e['phase_id'] == 'pre_steady' for e in ev_ett)
    assert any(e['phase_id'] == 'transient' for e in ev_ett)
    assert any(e['phase_id'] == 'transient' and e['sub_state'] == '越限探测 / 局部回退复核' for e in ev_ett), \
        'Expected probe_step nested sub_state during transient phase'
    assert ev_ett[-1]['sub_state'] is None, 'sub_state was not restored after probe_step'
    assert got['electrical']['peak_C'] == ref['electrical']['peak_C']
    np.testing.assert_allclose(got['t'], ref['t'], atol=1e-12, rtol=0)
    np.testing.assert_allclose(got['z'], ref['z'], atol=1e-12, rtol=0)
    assert got['transient_balance_W'] == ref['transient_balance_W']
    assert got['verdict'] == ref['verdict']

    # 6. Faulty callback must not alter result or raise
    def boom(_payload):
        raise RuntimeError('broken progress pipe')

    with progress.progress_scope(boom, job_id='boom', min_interval_s=0.0):
        got_boom = engine.run(d_ett)
    assert got_boom['electrical']['peak_C'] == ref['electrical']['peak_C']
    assert got_boom['transient_balance_W'] == ref['transient_balance_W']

    # 7. DC (3 phases)
    d_dc, cfg_dc = coupled_payload(False, 'steady', cell=0.5)
    cfg_dc['action'] = 'dc'
    ev_dc = []
    with progress.progress_scope(ev_dc.append, job_id='dc', min_interval_s=0.0):
        r_dc = engine.run(d_dc)
    assert {e['task_type'] for e in ev_dc} == {'dc'}
    assert ev_dc[0]['phase_total'] == 3
    assert 'effective_mOhm' in r_dc['electrical']

    # 8. Ampacity keeps outer generic plan locked across multiple evaluate() trials
    d_amp, cfg_amp = coupled_payload(False, 'steady', cell=0.5)
    cfg_amp['action'] = 'ampacity'
    cfg_amp['rise_limit_K'] = 25.0
    cfg_amp['search'] = dict(max_A=120.0, tol_A=2.0, max_trials=6)
    ev_amp = []
    with progress.progress_scope(ev_amp.append, job_id='amp', min_interval_s=0.0):
        r_amp = engine.run(d_amp)
    assert {e['task_type'] for e in ev_amp} == {'ampacity'}
    assert {e['phase_index'] for e in ev_amp} == {1}
    assert {e['phase_total'] for e in ev_amp} == {1}
    assert r_amp['electrical']['performance']['trial_count'] >= 2, r_amp['electrical']['ampacity']

    # 9. Submodel routing: pure thermal -> 'submodel'; electrical enabled -> 'et_*'
    d_sub_th = _base_payload(cell=2.0, cu=[35, 35], steps=4)
    d_sub_th.update(runMode='steady', sources=[['Q', 1, 50, 40, 6, 6, 2]],
                    probes=[['P', 1, 50, 40, 1, 1]],
                    submodel=dict(enabled=True, margin_mm=10.0, fine_cell_mm=1.0, window_strategy='fixed'))
    ev_sub_th = []
    with progress.progress_scope(ev_sub_th.append, job_id='sub_th', min_interval_s=0.0):
        submodel.run_submodel_ui(d_sub_th)
    assert {e['task_type'] for e in ev_sub_th} == {'submodel'}

    d_sub_et, _ = coupled_payload(False, 'steady', cell=0.5)
    d_sub_et['submodel'] = dict(enabled=True, fine_cell_mm=0.5)
    ev_sub_et = []
    with progress.progress_scope(ev_sub_et.append, job_id='sub_et', min_interval_s=0.0):
        submodel.run_submodel_ui(d_sub_et)
    assert {e['task_type'] for e in ev_sub_et} == {'et_steady'}
    assert ev_sub_et[0]['phase_total'] == 5

    # Payload size check on all real events
    for ev in ev_st + ev_tr + ev_pv + ev_ets + ev_ett + ev_dc + ev_amp + ev_sub_th + ev_sub_et + ev_ad + ev_cg:
        raw = json.dumps(ev, ensure_ascii=False).encode('utf-8')
        assert len(raw) < 1024, f'oversized payload ({len(raw)}B): {ev}'

    # Backend claim sanity: steady solve must not falsely claim GPU when auto requested
    d_gpu, cfg_gpu = coupled_payload(False, 'steady', cell=0.5)
    cfg_gpu['transient_backend'] = 'auto'
    ev_gpu = []
    with progress.progress_scope(ev_gpu.append, job_id='gpu_chk', min_interval_s=0.0):
        engine.run(d_gpu)
    assert all(e.get('actual_backend') != 'gpu' for e in ev_gpu), 'Steady solve falsely claimed GPU active'

    print('routing_invariance_ok', flush=True)


if __name__ == '__main__':
    test_stdlib_only_and_payload_size()
    test_throttle_and_substate_stack()
    test_task_routing_and_invariance()
    print('PROGRESS_VERIFY_OK')
