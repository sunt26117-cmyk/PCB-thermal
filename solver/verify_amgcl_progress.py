"""Lightweight AMGCL status tests. No board, desktop server or numerical solve."""
from contextlib import nullcontext
import json
from pathlib import Path
import sys
import time
from types import SimpleNamespace as NS
from unittest.mock import patch

import engine
import progress
from adaptive import boundaries, native_amg

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from desktop import app_desktop as desktop


def check_route():
    net = NS(iterative=True, boundary=NS(variable=False, law=None))
    cfg = dict(thermal_mode='smart', transient_backend='cpu')
    data = dict(runMode='pulse', electrical=cfg)

    def reason(stats=None, border=0):
        return engine._amgcl_reason(data, net, object(), None, stats, border)

    assert 'CPU 多核' in reason()
    cfg['transient_backend'] = 'auto'
    assert '自动后端' in reason()
    cfg['transient_backend'] = 'gpu'
    assert reason() is None
    cfg.update(transient_backend='cpu', fast_pulse_cpu=True)
    net.boundary.variable = True
    assert '热边界' in reason()
    net.boundary.law = object()
    assert '热边界' in reason() and '铜热导率' in reason()
    net.boundary.variable = False
    assert '铜热导率' in reason()
    net.boundary.law = None
    assert reason({}) is None
    assert '外壳多核加速' in reason({}, 3)
    assert 'GPU 超规模' in reason(dict(gpu_size_fallback=True), 3)
    cfg['bordered_amg_cpu'] = True
    assert '配置' in reason({}, 2)
    assert '规模' in reason(dict(schur_border=3, fallback='size'), 3)
    assert reason(dict(schur_border=3), 3) is None
    assert reason(dict(schur_border=1), 1) is None
    cfg['fast_pulse_cpu'] = False
    for joule, observer in ((None, None), (object(), object())):
        assert engine._amgcl_reason(data, net, joule, observer, None, 0) is None
    net.iterative = False
    assert reason() is None
    cfg.update(large_board_cpu=True, adaptive_mesh={'solver': 'auto'})
    net.K = NS(shape=(650000, 650000), nnz=4550000)
    net.auto_cpu_skip = 'load_failed'
    assert '直接法' in reason() and '运行库' in reason()
    net.auto_cpu_skip = 'memory_budget'
    assert '预算' in reason()
    cfg['adaptive_mesh']['solver'] = 'direct'
    assert '已选直接法' in reason() and '预算' not in reason()
    cfg['transient_backend'] = 'gpu'
    assert reason() is None
    cfg['transient_backend'] = 'cpu'
    cfg['cpu_opt_out'] = ['fast_pulse_cpu']
    assert reason() is None
    net.iterative = True
    data['runMode'] = 'steady'
    assert reason() is None


def check_factors():
    # Mock both numerical backends. Exercise only routing and progress hooks.
    events = []
    matrix = NS(shape=(100000, 100000), nnz=200000)
    with progress.progress_scope(events.append, min_interval_s=0), progress.task_scope('et_transient'), \
            patch.object(boundaries.fvm, 'mkl_threads', return_value=nullcontext()), \
            patch.object(boundaries.memory, 'check_desktop_budget', return_value=(True, {})), \
            patch.object(native_amg, 'FixedAMG') as native, \
            patch.object(boundaries.FrozenFactor, '_cg_once', return_value='cpu') as cpu:
        progress.enter_phase('pre_steady')
        progress.emit_now(adaptive_solver='cg', actual_backend='cpu')
        factor = boundaries.FrozenFactor(NS(), 0)
        factor.native_stats = dict(threads=8, calls=0)
        for rows, nnz in ((99999, 1), (700001, 1), (100000, 6000001)):
            assert factor._cg(NS(shape=(rows, rows), nnz=nnz), None, None) == 'cpu'
            assert '规模' in events[-1]['amgcl_reason']
        assert not native.called and cpu.call_count == 3
        assert 'fallback' not in factor.native_stats
        native.return_value.solve.return_value = ('native', 4, 0.)
        assert factor._cg(matrix, None, None) == 'native'
        assert events[-1]['adaptive_solver'] == 'cg+amgcl'
        assert events[-1]['amgcl_reason'] is None
        native.return_value.solve.side_effect = RuntimeError('AMGCL solution rejected (15)')
        assert factor._cg(matrix, None, None) == 'cpu'
        assert '校验' in events[-1]['amgcl_reason']
        assert factor.native_stats['fallback'].startswith('AMGCL solution rejected')
        factor.native_stats = dict(threads=8, calls=0)
        native.side_effect = MemoryError('AMGCL host budget')
        assert factor._cg(matrix, None, None) == 'cpu'
        assert '预算' in events[-1]['amgcl_reason']
        count = native.call_count
        assert factor._cg(matrix, None, None) == 'cpu' and native.call_count == count
        assert '密钥路径' not in boundaries._amgcl_failure(OSError('密钥路径'))
        assert '运行异常' in boundaries._amgcl_failure(RuntimeError('unknown'))
        assert '建层' in boundaries._amgcl_failure(RuntimeError('AMGCL hierarchy rejected'))
        factor.close()


def check_native_failures():
    # A failed native call must retry this same RHS, retain a safe reason, and
    # leave a genuinely invalid operator fatal. No hierarchy is constructed.
    matrix = NS(shape=(869664, 869664), nnz=6013702)
    rhs, initial = object(), object()
    events = []
    with progress.progress_scope(events.append, min_interval_s=0), progress.task_scope('et_transient'), \
            patch.object(boundaries.fvm, 'mkl_threads', return_value=nullcontext()), \
            patch.object(native_amg, 'FixedAMG') as native, \
            patch.object(boundaries.FrozenFactor, '_cg_once', return_value='retry') as cpu:
        progress.enter_phase('transient')
        progress.emit_now(adaptive_solver='cg', actual_backend='cpu')
        factor = boundaries.FrozenFactor(NS(iterative=True), 0)
        for error, code, label in (
                (RuntimeError('AMGCL solve rejected (-6)'), 'true_residual', '真实残差'),
                (RuntimeError('AMGCL solve rejected (-2)'), 'convergence', '迭代上限'),
                (RuntimeError('AMGCL hierarchy rejected'), 'hierarchy', '建层失败'),
                (OSError(r'C:\Users\private\amg_cpu.dll'), 'native_library', '运行库')):
            factor.native_stats = stats = dict(threads=8, calls=0, large_board=True)
            native.return_value.solve.side_effect = error
            assert factor._cg(matrix, rhs, initial) == 'retry'
            cpu.assert_called_with(matrix, rhs, initial, trial=False)
            assert stats['fallback_code'] == code and label in events[-1]['amgcl_reason']
            assert 'private' not in json.dumps([stats, events[-1]])
            assert 'team_samples' not in stats

        factor.native_stats = dict(threads=8, calls=0, large_board=True)
        native.return_value.solve.side_effect = native_amg.InvalidThermalOperator('invalid thermal operator')
        cpu.reset_mock()
        try:
            factor._cg(matrix, rhs, initial)
        except native_amg.InvalidThermalOperator:
            pass
        else:
            raise AssertionError('An invalid operator must not fall back')
        cpu.assert_not_called()

        # A live 8 -> 4 limit still permits 4 on a future handle. It is
        # distinct from a host that had fewer than two cores at admission.
        factor.native_stats = stats = dict(threads=8, calls=0, large_board=True,
                                           cpu=dict(threads=8, reason='desktop_limit'))
        progress.emit_now(adaptive_solver='cg+amgcl', native_threads=8)
        with patch.object(native_amg, 'sys', NS(platform='win32')), \
                patch.object(native_amg, 'cpu_profile', return_value=dict(threads=4, reason='affinity')):
            native.return_value.solve.side_effect = lambda *_: native_amg._check_threads(8)
            assert factor._cg(matrix, rhs, initial) == 'retry'
            native_amg._check_threads(4)
        assert stats['fallback'] == 'cpu_thread_limit' and stats['fallback_code'] == 'thread_limit_changed'
        assert stats['thread_limit'] == dict(requested=8, available=4, reason='affinity')
        assert stats['cpu']['threads'] == 8 and 'actual_threads' not in stats
        assert events[-1].get('native_threads') is None
        text = events[-1]['amgcl_reason']
        assert '请求 8 线程' in text and '当前上限 4 线程' in text and '重新计算' in text
        assert len(json.dumps(events[-1], ensure_ascii=False).encode()) < 1024
        factor.close()


def check_variable_enclosure():
    data = dict(runMode='pulse', electrical=dict(thermal_mode='smart', transient_backend='cpu',
                                                 large_board_cpu=True, auto_time_step=True))
    net = NS(iterative=True, mesh=object(), K=NS(shape=(869664, 869664), nnz=6013702))
    ctx = dict(net=net, joule=object())
    with patch('pcbthermal.cpu_policy.cpu_profile', return_value=dict(native_threads=4)):
        for variable, law in ((True, None), (False, object()), (True, object())):
            net.boundary = NS(variable=variable, law=law)
            assert 'fallback' not in engine._large_pulse_stats(data, ctx, None)
            enclosed = dict(data, environment=dict(mode='metal'))
            stats = engine._large_pulse_stats(enclosed, ctx, None)
            assert stats['fallback'] == 'schur_variable_operator' and 'schur_border' not in stats
            live = engine._amgcl_reason(enclosed, net, ctx['joule'], None, stats, 3)
            assert '固定热边界和铜热导率' in live and '未勾选' not in live
        net.boundary = NS(variable=False, law=None)
        assert engine._large_pulse_stats(enclosed, ctx, None)['schur_border'] == 3


def check_desktop():
    events = []
    job = '00000000-0000-0000-0000-000000000000'
    status = desktop._new_active_progress(job, 'run', 'CPU')
    reason = 'AMGCL 回退，内存预算不足'
    with progress.progress_scope(events.append, job, 0), progress.task_scope('et_transient'):
        progress.enter_phase('pre_steady')
        progress.emit_now(adaptive_solver='cg', actual_backend='cpu', amgcl_reason=reason)
        progress.emit_now(adaptive_solver='cg+jacobi', adaptive_fallback='complexity', cg_iterations=120,
                          thermal_mesh='quadtree', requested_backend='cpu', cg_residual_W=0.00123456789123123,
                          direct_est_mb=5412.83, direct_budget_mb=2171.53, picard_iteration=12)
        progress.enter_phase('transient')
        progress.emit_now(frames_done=2, frames_total=6, sim_time_s=0.2345678901234,
                          sim_time_total_s=5, accepted_steps=100)
        assert events[-1]['amgcl_reason'] == reason
        with progress.sub_state_scope('越限探测'):
            assert events[-1]['amgcl_reason'] is None
        assert events[-1]['amgcl_reason'] == reason
        progress.emit_now(actual_backend='gpu')
        assert events[-1]['amgcl_reason'] is None
        progress.emit_now(actual_backend='cpu')
        for event in events:
            assert len(json.dumps(event, ensure_ascii=False).encode()) < 1024
            desktop._apply_progress_payload(status, event, time.monotonic())
        for view in (desktop._serialize_active_progress(status, time.monotonic()),
                     desktop._finalize_progress(status, 'done', None, 1234)):
            assert view['amgcl_reason'] == reason and view['adaptive_fallback'] == 'complexity'
            assert view['fallback_reason'] is None and view['fallback_label'] is None
            assert len(view['phases']) == 6 and view['phases'][3]['status'] == 'done'
        progress.emit_now(adaptive_solver='cg+amgcl+schur', amgcl_reason=None, adaptive_fallback=None)
        assert len(json.dumps(events[-1], ensure_ascii=False).encode()) < 1024
        desktop._apply_progress_payload(status, events[-1], time.monotonic())
        assert status['amgcl_reason'] is None and status['adaptive_fallback'] is None
    with progress.progress_scope(events.append), progress.task_scope('et_transient'):
        progress.emit_now(adaptive_solver='cg')
        assert events[-1]['amgcl_reason'] is None


if __name__ == '__main__':
    check_route()
    check_factors()
    check_native_failures()
    check_variable_enclosure()
    check_desktop()
    print('PASS amgcl progress, mocked routing, runtime failures, desktop status and archive')
