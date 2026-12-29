"""Check scaling attribution and fail-closed pulse comparisons without DLLs."""
from copy import deepcopy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

if __package__:
    from . import benchmark_cpu as cpu
else:
    import benchmark_cpu as cpu
import benchmark_bldc_pulse as bench


def check_environment():
    with patch.object(cpu, 'WINDOWS', False):
        assert cpu.runtime_environment() == 'portable'
    api = Mock(ArgumentError=cpu.ctypes.ArgumentError)
    with patch.object(cpu, 'WINDOWS', True), patch.object(cpu, 'ctypes', api):
        lookup = api.WinDLL.return_value.GetProcAddress
        lookup.return_value = 123
        assert cpu.runtime_environment() == 'wine'
        lookup.assert_called_once_with(api.WinDLL.return_value._handle, b'wine_get_version')
        lookup.return_value = None
        api.get_last_error.return_value = 127
        assert cpu.runtime_environment() == 'windows'
        api.get_last_error.return_value = 5
        assert cpu.runtime_environment() == 'unknown'
        api.WinDLL.side_effect = OSError('unavailable')
        assert cpu.runtime_environment() == 'unknown'


def check_summary():
    def row(n, name, seconds):
        direct = name == 'MKL-Pardiso'
        return dict(route='direct' if direct else 'iterative', backend=name, threads=n,
                    status='passed', wall_s=seconds, runtime_environment='windows',
                    thread_configuration={'affinity': list(range(8))},
                    dll_sha256={'amg_cpu.dll': 'a'*64, 'mkl_rt.2.dll': 'b'*64},
                    mkl_file='mkl_rt.2.dll', mkl_pool_limit=n,
                    max_error_K=0., residual_scaled=0., mean_active_cores=1.)

    records = [row(1, 'amg', 7), row(2, 'amg', 6), row(4, 'amgcl', 4), row(8, 'amgcl', 2)]
    direct = [row(1, 'MKL-Pardiso', 6), row(4, 'MKL-Pardiso', 2)]
    with patch.object(cpu, 'ENVIRONMENT', 'windows'):
        groups = cpu.summarize(records*2, 2)
        assert all('speedup' not in r for r in groups[:3])
        assert groups[3]['speedup'] == 2. and groups[3]['reference_threads'] == 4
        assert cpu.measured_choices(groups)['amgcl']['threads'] == 8
        near = [records[2], dict(records[3], wall_s=3.9)]
        assert cpu.measured_choices(cpu.summarize(near*2, 2))['amgcl']['threads'] == 4
        assert not cpu.measured_choices(cpu.summarize(near+records[2:], 2))
        for change in (dict(fallback='runtime failure'), dict(dll_sha256={'amg_cpu.dll': 'changed'}),
                       dict(status='failed'), dict(backend='amg')):
            altered = [*records[:-1], dict(records[-1], **change)]
            assert 'speedup' not in cpu.summarize(records + altered, 2)[-1]
        assert cpu.summarize(direct*2, 2)[1]['speedup'] == 3.
        rss = [dict(direct[0], peak_rss_bytes=n) for n in (115, 125)]
        assert cpu.summarize(rss, 2)[0]['max_peak_rss_bytes'] == 125
        for pair in (records[2:], direct):
            missing = [dict(runtime_environment='wine'), dict(runtime_environment='unknown'),
                       dict(thread_configuration={'affinity': None}), dict(dll_sha256={})]
            if pair is direct:
                missing += [dict(mkl_pool_limit=None), dict(mkl_pool_limit=2), dict(mkl_file=None)]
            for change in missing:
                for i in (0, 1):
                    altered = pair.copy()
                    altered[i] = dict(pair[i], **change)
                    groups = cpu.summarize(altered*2, 2)
                    assert all(r['status'] == 'passed' and 'speedup' not in r for r in groups)
                    assert groups[1]['median_s'] == 2 and groups[1]['scaling_excluded']
            changed = [pair[0], dict(pair[1], thread_configuration={'affinity': [1, 2, 3, 4]})]
            assert 'speedup' not in cpu.summarize(changed*2, 2)[1]
    for env in ('portable', 'wine', 'unknown'):
        with patch.object(cpu, 'ENVIRONMENT', env):
            groups = cpu.summarize((direct + records)*2, 2)
            assert all(r['status'] == 'passed' and 'speedup' not in r for r in groups)
            assert not cpu.measured_choices(groups)


def check_load_focus():
    args = SimpleNamespace(smoke=False, request=None, board=None, load_focus=False)
    with patch.object(bench, 'reconstructed', side_effect=lambda: dict(electrical=dict(adaptive_mesh={}))):
        assert 'load_focus' not in cpu.pulse_input(args, bench)['electrical']['adaptive_mesh']
        args.load_focus = True
        assert cpu.pulse_input(args, bench)['electrical']['adaptive_mesh']['load_focus'] is True


def check_large_pulse():
    # Real SciPy reference and independent FP64 checks on a tiny SPD network.
    from scipy import sparse
    matrix = sparse.diags([-.2, 1., -.2], [-1, 0, 1], shape=(64, 64), format='csr')
    baseline = dict(threads=1)
    cpu.large_sequence(baseline, bench, matrix)
    assert baseline['backend'] == 'scipy-jacobi' and 'native' not in baseline
    assert len(baseline['stages']) == 6 and baseline['cg_iterations'] > 0
    assert baseline['residual_scaled'] <= 1.e-10 and baseline['max_error_K'] <= 1.e-7
    with patch.object(bench.memory, 'check_desktop_budget', return_value=(False, {})), \
            patch.object(sparse, 'diags', side_effect=AssertionError('Allocated before admission')):
        try:
            cpu.large_sample(dict(threads=1), bench)
        except RuntimeError as exc:
            assert 'budget' in str(exc)
        else:
            raise AssertionError('Skipped large pulse memory guard')

    # Synthetic report records exercise attribution only, not kernel execution.
    def record(team):
        row = dict(baseline, threads=team, route='large_pulse', nodes=cpu.LARGE_ROWS, nnz=cpu.LARGE_NNZ,
                   status='passed', runtime_environment='windows', mean_active_cores=1.,
                   dll_sha256={'amg_cpu.dll': 'a'*64})
        if team > 1:
            row.update(backend='amgcl+short_omp', native=dict(
                large_board=True, step_reuse=True, threads=team, team_source='preconditioner',
                min_observed_threads=team, amg_threads=team, short_threads=team, team_samples=6,
                amg_samples=5, short_samples=1, calls=5, short_calls=1, setups=2,
                chebyshev_setups=2, reused_time_steps=3))
            row['stages'] = [dict(stage, phase=key[2], observed_threads=team)
                             for stage, key in zip(baseline['stages'], cpu.LARGE_STEPS)]
        return row

    with patch.object(cpu, 'ENVIRONMENT', 'windows'):
        for teams in ([1, 2], [1, 2, 4, 8]):
            rows = [record(team) for team in teams] * 3
            report = dict(case='large_pulse', status='passed', teams=teams, repeats=3, samples=rows)
            assert cpu.large_pulse_verdict(report) is None
            table = cpu.summarize(rows, 3)
            assert all('speedup' not in r and r['samples'] == 3 for r in table)
            assert [r['min_observed_threads'] for r in table[1:]] == teams[1:]
            text = cpu.readout(dict(report, summary=table, large_pulse_verified=True,
                                    profile=dict(threads=teams[-1], available_physical=teams[-1]),
                                    runtime_environment='windows'))
            assert '实测最低 2 线程' in text and '大板脉冲多核验证通过' in text
        assert cpu.large_pulse_verdict(dict(report, teams=[1], samples=[record(1)]*3))
        for change in (dict(runtime_environment='wine'), dict(backend='amg'), dict(dll_sha256={}),
                       dict(fallback='memory'), dict(stages=[]), dict(native={}), dict(nodes=100000)):
            assert cpu.large_pulse_verdict(dict(report, samples=rows[:-1]+[dict(rows[-1], **change)]))
        for change in (dict(team_samples=5), dict(min_observed_threads=1), dict(amg_threads=4),
                       dict(reused_time_steps=2), dict(short_samples=0), dict(memory_pauses=1),
                       dict(fallback='failed'), dict(chebyshev_fallback='missing')):
            bad = dict(rows[-1], native=dict(rows[-1]['native'], **change))
            assert cpu.large_pulse_verdict(dict(report, samples=rows[:-1]+[bad]))
        for change in (dict(residual_scaled=1.e-8), dict(max_error_K=1.e-4),
                       dict(observed_threads=1), dict(phase='setup'), dict(dt_s=.002)):
            bad = deepcopy(rows[-1])
            bad['stages'][0].update(change)
            assert cpu.large_pulse_verdict(dict(report, samples=rows[:-1]+[bad]))


def check_pulse(folder):
    raw = {k+'_0': np.ones(3) for k in ('powered', 'time', 'accepted', 'probes', 'aux')}
    old, new = folder/'0.json', folder/'1.json'
    data = folder/'0.npz'
    np.savez(data, **raw)
    base = dict(input_sha256='fixed', meshes=[{'nodes': 3}], field_layouts=[{}], runs=[{}],
                metrics=dict.fromkeys(bench.METRIC_LIMITS, 0.),
                field_data=dict(file=data.name, sha256=bench.fingerprint(data)))
    base['metrics'].update(substeps_accepted=3, exceeded=False, first_exceeded=None)
    old.write_text(json.dumps(base), encoding='utf8')
    cpu.compare_pulse(bench, base, old, old)
    assert base['max_error_K'] == 0.
    for key in ('mesh', 'projection', 'accepted_0', 'powered_0'):
        candidate = deepcopy(base)
        if key == 'mesh':
            candidate['meshes'][0]['nodes'] = 4
        elif key == 'projection':
            candidate['metrics']['projected_W'] = 1.e-8
        else:
            changed = new.with_suffix('.npz')
            np.savez(changed, **{**raw, key: raw[key]+.001})
            candidate['field_data'] = dict(file=changed.name, sha256=bench.fingerprint(changed))
        try:
            cpu.compare_pulse(bench, candidate, new, old)
        except RuntimeError as exc:
            assert key.lower() in str(exc).lower()
        else:
            raise AssertionError(f'Failed to reject modified {key}')


if __name__ == '__main__':
    check_environment()
    check_summary()
    check_large_pulse()
    check_load_focus()
    with TemporaryDirectory() as tmp:
        check_pulse(Path(tmp))
    print('CPU scaling and pulse acceptance checks passed')
