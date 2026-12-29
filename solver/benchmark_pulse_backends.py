"""Compare opt-in desktop backends on the same reconstructed 8 A, 5 s VIN pulse.

Run one measurement per fresh process. --compare checks both reports, their
adjacent NPZ files and the input fingerprints without running a new solve.
Only the measurement harness stops on GPU fallback. Normal solves retry on CPU.
"""
import argparse
from contextlib import ExitStack, contextmanager
import ctypes
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import platform
import sys
from unittest.mock import patch

import numpy as np
import scipy

import benchmark_bldc_pulse as bench
from electrical.cudss_backend import _pci_id
from pcbthermal import memory
from verify_gpu_devices import verify_vram_stats
from verify_gpu_extended import NativeFallback, fixture, stop_on_gpu_fallback


ROUTES = ('cpu4', 'cpu8', 'gpu', 'amgx', 'amgx-rebuild')
ROUTE_FLAGS = ('quadtree_amgx', 'amgx_reuse', 'cudss_refine_reuse')
HOST_GUARDS = ('quadtree_gpu_host', 'gpu_symmetry_index')


def case(route, pattern, refine, mirror=False):
    if route not in ROUTES or (refine and route != 'gpu'):
        raise ValueError('Use --refine only with --route gpu')
    cpu = route.startswith('cpu')
    d = fixture(True, not cpu)
    cfg = d['electrical']
    if cpu:
        cfg.update(fast_pulse_cpu=True, variable_copper_amg=True)
    if route.startswith('amgx'):
        cfg.update(quadtree_amgx=True, amgx_reuse='rebuild' if route.endswith('rebuild') else 'resetup')
    if pattern:
        cfg['reuse_thermal_pattern'] = True
    if refine:
        cfg['cudss_refine_reuse'] = True
    if mirror:
        if cpu:
            raise ValueError('--mirror requires a GPU')
        cfg['cache_gpu_symmetry'] = True
    return d


def physical_case_sha256(data):
    cfg = {key: value for key, value in data['electrical'].items() if key not in ROUTE_FLAGS}
    return bench.digest(dict(data, electrical=cfg))


@contextmanager
def observe_host_budgets(report):
    original = memory.check_desktop_budget
    records = report['host_budgets'] = {}

    def check(stage, required_bytes, **kwargs):
        ok, snapshot = original(stage, required_bytes, **kwargs)
        if stage in HOST_GUARDS:
            row = records.setdefault(stage, dict(checks=0, rejections=0, max_required_bytes=0))
            row['checks'] += 1
            row['rejections'] += not ok
            row['max_required_bytes'] = max(row['max_required_bytes'], snapshot['required_bytes'])
            headroom = snapshot['budget_bytes'] - snapshot['required_bytes']
            if 'tightest' not in row or headroom < row['min_headroom_bytes']:
                row.update(tightest=snapshot, min_headroom_bytes=headroom)
        return ok, snapshot

    with patch.object(memory, 'check_desktop_budget', check):
        yield


def validate_windows(r):
    """Require current hardware evidence on top of the usual pulse checks."""
    assert r.get('native_windows_x64') is True and r['platform'].startswith('Windows-'), 'Windows x64 capture required'
    assert r['route'] in ('gpu', 'amgx', 'amgx-rebuild'), 'A GPU route is required'
    assert r['source_sha256'] and r['tc'], 'Missing source or thread evidence'
    for key in ('wall_s', 'cpu_s', 'peak_rss_bytes', 'peak_commit_bytes'):
        value = r[key]
        assert type(value) in (int, float) and math.isfinite(value) and value > 0, f'Invalid {key}'
    s = r['transient']['acceleration']
    assert not any(key in s for key in ('fallback', 'cleanup_error', 'host_rejection')), 'GPU fallback or cleanup failure'
    assert s['actual'] == 'gpu' and s['cpu_calls'] == 0, 'Unexpected CPU solve on the fixed no-crossing board'
    assert s['requested'] == 'gpu' and s['max_nodes'] == 700000, 'Unexpected GPU admission policy'
    assert r['metrics']['exceeded'] is False and r['metrics']['first_exceeded'] is None, 'Unexpected crossing on the fixed board'
    assert s['device_selection'] == 'explicit' and s['device_index'] == r['requested_device'], 'Explicit CUDA ordinal not used'
    assert _pci_id(s['device_pci_bus_id']) == s['device_pci_bus_id'] and s['device_name'], 'Missing physical GPU identity'
    for key in ('total_mib', 'reserve_mib', 'budget_mib', 'start_free_mib', 'min_free_mib', 'observed_delta_mib'):
        assert type(s[key]) is int, f'Missing or invalid GPU memory evidence for {key}'
    assert s.get('cudss_refine_reuse', False) == (r['route'] == 'gpu'), 'Wrong cuDSS reuse policy'
    assert s['cache_gpu_symmetry'] is True and r['transient']['pattern_reuse']['active'] is True, 'Shared optimizations were not active'
    if r['route'].startswith('amgx'):
        assert s['amgx_version'] == '2.5.0', 'Unexpected AMGX version'
    for stage in HOST_GUARDS:
        row = r['host_budgets'][stage]
        tight = row['tightest']
        expected_checks = s['gpu_calls'] if stage == 'quadtree_gpu_host' else 1
        assert row['checks'] == expected_checks and row['rejections'] == 0, f'Unexpected host checks for {stage}'
        estimated_bytes = tight['required_bytes']
        assert (tight['stage'] == stage and 0 < estimated_bytes <= row['max_required_bytes']
                and tight['budget_bytes'] - estimated_bytes == row['min_headroom_bytes'] >= 0), f'Invalid host budget for {stage}'
    assert r['host_budgets']['quadtree_gpu_host']['max_required_bytes'] == s['host_required_bytes'], 'Host allocation estimate changed'
    expected = case(r['route'], True, r['route'] == 'gpu', True)
    assert r['physical_case_sha256'] == physical_case_sha256(expected), 'Input fingerprint changed'


def validate(r):
    s = r['transient']
    route = r['route']
    stats = s['acceleration']
    pattern = s.get('pattern_reuse')
    refine = stats.get('cudss_refine_reuse', False)
    # Verify every aspect of the input, including the artwork and flags. This
    # also catches an experiment silently stripped by parsing or admission.
    mirror = stats.get('cache_gpu_symmetry', False)
    assert r['case_sha'] == bench.digest(case(route, pattern is not None, refine, mirror))
    if mirror:
        assert stats['main'].get('symmetry_hits', 0) > 0
    assert r['status'] == 'measured' and r['metrics']['resolved']
    assert len(r['runs']) == len(r['meshes']) == 1
    trial, = r['runs'][0]['trials']
    mesh, = r['meshes']
    assert (mesh['nodes'], mesh['nnz']) == (637882, 4451486)
    assert s['steps'] == trial['accepted_steps'] == r['metrics']['substeps_accepted'] == 109
    assert s['iterations'] == trial['transient_iterations']
    assert trial['acceleration'] == stats
    assert r['metrics']['sample_s'] == 5. and r['metrics']['thermal_mesh'] == 'quadtree'
    assert trial['current_A'] == 8. and r['refinement']['load_focus']['active'] is True
    assert trial['matrix_builds'] == trial['transient_iterations'] and not trial['matrix_reuses']
    metrics = r['metrics']
    assert metrics['exceeded'] == bool(metrics['first_exceeded'])
    assert abs(metrics['balance_W']) < 1e-8 and abs(metrics['max_step_balance_W']) < 1e-8
    assert abs(s['max_balance_W']) < 1e-8 and abs(metrics['copper_W'] - metrics['projected_W']) <= 1e-12
    if pattern is not None:
        assert pattern['active'] and pattern['builds'] == 1 and 'fallback' not in pattern
        assert pattern['updates'] == trial['transient_iterations'] > 0
    if route.startswith('cpu'):
        assert bench.check_backend(r) and r['native']['requested_threads'] == int(route[-1])
        assert not stats['gpu_calls'] and stats['actual'] == 'cpu'
        return
    verify_vram_stats(stats)
    assert stats['gpu_calls'] == trial['steady_iterations'] + trial['transient_iterations'] > 0
    assert stats['experimental_extended'] and stats['variable_copper']
    assert bool(stats['cpu_calls']) == bool(trial['event_probes'])
    assert stats.get('gpu_solver', 'cudss') == ('amgx' if route.startswith('amgx') else 'cudss')
    assert stats['actual'] == ('mixed' if stats['cpu_calls'] else 'gpu')
    assert not stats['probe']['factors'] and not stats['probe']['reuse']
    assert stats['actual'] in ('gpu', 'mixed') and not stats.get('fallback') and not stats.get('cleanup_error')
    m = stats['main']
    for key in ('max_l1_W', 'max_balance_W', 'max_scaled_residual'):
        assert 0 <= m[key] < 1e-10
    assert m['factors'] + m['reuse'] + m.get('refinement_accepted', 0) == stats['gpu_calls']
    if refine:
        assert m.get('refinement_accepted', 0) > 0 and m['max_refinement_K'] < 1e-9
    if route.startswith('amgx'):
        assert stats['gpu_solver'] == 'amgx' and stats['amgx_mode'] == 'dDDI'
        assert stats['amgx_reuse'] == ('resetup' if route == 'amgx' else 'rebuild')
        assert m['setups'] + m['resetups'] == m['factors'] and m['iterations'] > 0
        assert (m['resetups'] > 0) == (route == 'amgx')


def validate_fields(r, path):
    """Reject even a pair of identically truncated captures for this fixed VIN case."""
    name = r['field_data']['file']
    if Path(name).name != name or bench.fingerprint(path.with_name(name)) != r['field_data']['sha256']:
        raise ValueError('Invalid comparison data')
    with np.load(path.with_name(name), allow_pickle=False) as fields:
        powered, accepted = fields['powered_0'], fields['accepted_0']
        display, time = fields['display_0'], fields['time_0']
        assert powered.shape == (r['meshes'][0]['nodes'],) and powered.dtype == np.float64
        assert accepted.shape == (r['metrics']['substeps_accepted'], 4)
        assert accepted.dtype == time.dtype == np.float64
        assert accepted[0, 0] == 0. and np.all(accepted[:, 1] > 0.)
        assert np.all(accepted[:, 2] == 1.)
        assert np.all(accepted[:2, 3] == 1.) and np.all(accepted[2:, 3] == .5)
        ends = accepted[:, 0] + accepted[:, 1]
        np.testing.assert_allclose(accepted[1:, 0], ends[:-1], rtol=0., atol=1e-12)
        assert time.shape == (109,) and time[0] == 0. and abs(time[-1]-5.) < 1e-12
        np.testing.assert_allclose(time[1:], ends[1:], rtol=0., atol=1e-12)
        layout = r['field_layouts'][0]['layout']
        assert display.shape == tuple(layout[k] for k in ('moments', 'cases', 'layers', 'ny', 'nx'))
        assert display.shape == (2, 1, 4, 50, 50)
        assert display.dtype == np.dtype(layout['dtype']) == np.float32
        assert display.nbytes == r['fields_bytes'] and sha256(display.tobytes()).hexdigest() == r['fields_sha256']


def compare(left, right, *, windows_native=False):
    a, b = (json.loads(path.read_bytes()) for path in (left, right))
    for r, path in ((a, left), (b, right)):
        if windows_native:
            validate_windows(r)
        validate(r)
        validate_fields(r, path)
    for key in ('platform', 'python', 'numpy', 'scipy', 'cpu'):
        assert a[key] == b[key], key
    for key in ('topology_sha256', 'nodes', 'nnz', 'faces', 'leaves', 'extra_level'):
        assert a['meshes'][0][key] == b['meshes'][0][key], key
    if windows_native:
        for key in ('source_sha256', 'physical_case_sha256', 'requested_device', 'tc'):
            assert a[key] == b[key], f'Different {key}'
        for key in ('device_pci_bus_id', 'device_name', 'total_mib'):
            assert a['transient']['acceleration'][key] == b['transient']['acceleration'][key], f'Different GPU {key}'
    report = dict(status='unverified', passed=False, issues=[], routes=[a['route'], b['route']],
                  case_sha=[a['case_sha'], b['case_sha']], wall_s=[a['wall_s'], b['wall_s']],
                  peak_rss_bytes=[a['peak_rss_bytes'], b['peak_rss_bytes']])
    report = bench.compare_results(a, b, left, right, report, [])
    issues = report['issues']
    x, y = (np.asarray(r['history'], dtype=float) for r in (a, b))
    # The startup interval has two accepted BE half steps. Electrical
    # samples follow the output clock, excluding t=0, not the substep clock.
    times = report.get('field_differences', {}).get('time_0', {}).get('samples', 0)
    if (x.shape != y.shape or times < 2 or x.shape != (times - 1, 3)
            or not np.isfinite(x).all() or not np.isfinite(y).all()):
        issues.append('Missing or invalid electrical history')
    else:
        for r, path, values in ((a, left, x), (b, right, y)):
            with np.load(path.with_name(r['field_data']['file']), allow_pickle=False) as fields:
                if not np.allclose(fields['time_0'][1:], values[:, 0], rtol=0., atol=1e-10):
                    issues.append('History timestamps do not match the output clock')
        delta = np.abs(x-y).max(axis=0)
        report['max_history_delta'] = dict(zip(('time_s', 'power_W', 'drop_mV'), delta.tolist()))
        if np.any(delta > [1e-10, 1e-7, 1e-7]):
            issues.append('Electrical history changed')
    e1, e2 = (r['metrics']['first_exceeded'] for r in (a, b))
    if e1 and e2 and any(e1.get(k) != e2.get(k) for k in ('layer', 'x_mm', 'y_mm', 'method')):
        issues.append('Limit crossing location or method changed')
    report['metric_limits'] = dict(report['metric_limits'], balance_W=1e-8, max_step_balance_W=1e-8)
    for key in ('peak_C', 'max_drop_mV', 'copper_W', 'first_exceeded_s'):
        report['metric_limits'][key] = 1e-7
        if report['absolute_delta'].get(key, 0.) > 1e-7:
            issues.append('GPU parity threshold exceeded for ' + key)
    if not report.get('field_differences', {}).get('display_0'):
        issues.append('Missing display field')
    for key, field in report.get('field_differences', {}).items():
        limit = 1e-10 if key.startswith(('time_', 'accepted_')) else 1e-5
        field['limit'] = limit
        if not math.isfinite(field['max_abs']) or field['max_abs'] > limit:
            issues.append('GPU parity threshold exceeded for ' + key)
    if issues:
        report.update(status='failed', passed=False)
        for key in ('wall_ratio', 'cpu_ratio'):
            report.pop(key, None)
    return report


def run(args):
    cpu = args.route.startswith('cpu')
    if cpu != bool(args.native_dir):
        raise ValueError('Provide --native-dir for CPU measurements only')
    data = case(args.route, args.pattern, args.refine, args.mirror)
    report = dict(route=args.route, status='incomplete', platform=platform.platform(),
                  python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__,
                  case_sha=bench.digest(data), cpu=bench.cpu_model(), tc=bench.thread_configuration())
    if args.windows_native:
        report.update(native_windows_x64=True, physical_case_sha256=physical_case_sha256(data),
                      requested_device=int(os.environ['PCB_THERMAL_GPU_DEVICE']))
    root = Path(__file__).resolve().parent
    report['source_sha256'] = bench.digest({p.relative_to(root).as_posix(): bench.fingerprint(p)
                                            for p in root.rglob('*.py')})
    files = args.report.with_suffix('.npz')
    if files.exists():
        raise FileExistsError(files)
    try:
        with ExitStack() as stack:
            if not cpu:
                stack.enter_context(stop_on_gpu_fallback())
            if args.windows_native:
                stack.enter_context(observe_host_budgets(report))
            report.update(bench.measure(data, args.native_dir, int(args.route[-1]) if cpu else 4,
                                        fields_path=files, diagnostics=True))
        report['status'] = 'measured'
        validate(report)
        if args.windows_native:
            validate_windows(report)
    except NativeFallback as exc:
        report.update(status='fallback', stopped_before_cpu_retry=True, acceleration=exc.args[0])
    except AssertionError as exc:
        report.update(status='unverified', reason=str(exc) or 'Backend or output checks failed')
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument('--route', choices=ROUTES)
    group.add_argument('--compare', type=Path, nargs=2, metavar=('BASE', 'TEST'))
    parser.add_argument('--pattern', action='store_true')
    parser.add_argument('--refine', action='store_true')
    parser.add_argument('--mirror', action='store_true')
    parser.add_argument('--report', type=Path, required=True)
    parser.add_argument('--native-dir', type=Path)
    parser.add_argument('--windows-native', action='store_true',
                        help='Require Windows x64 repeated-GPU benchmark evidence')
    args = parser.parse_args()
    if not __debug__:
        parser.error('Run without -O')
    if args.compare and (args.pattern or args.refine or args.mirror or args.native_dir):
        parser.error('Measurements and comparison use separate processes')
    if args.windows_native and args.route:
        if (sys.platform != 'win32' or ctypes.sizeof(ctypes.c_void_p) != 8
                or platform.machine().lower() not in ('amd64', 'x86_64')):
            parser.error('--windows-native requires a Windows x64 interpreter')
        dev = os.getenv('PCB_THERMAL_GPU_DEVICE', '')
        if (os.getenv('PCB_THERMAL_NATIVE_64BIT') != '1' or os.getenv('PCB_THERMAL_DISABLE_GPU') == '1'
                or not (dev.isascii() and dev.isdecimal())):
            parser.error('--windows-native requires an enabled native GPU and an explicit CUDA ordinal')
        if args.route not in ('gpu', 'amgx', 'amgx-rebuild') or not (args.pattern and args.mirror and (args.refine == (args.route == 'gpu'))):
            parser.error('--windows-native requires --pattern --mirror and cuDSS-only --refine')
    if args.report.suffix != '.json' or args.report.exists():
        parser.error('Choose a fresh .json path')
    if args.compare:
        try:
            report = compare(*args.compare, windows_native=args.windows_native)
        except (ValueError, AssertionError, KeyError, OSError, TypeError, IndexError) as exc:
            report = dict(status='failed', passed=False, issues=[
                str(exc)[:500] or 'Invalid input, backend, timing or archived field data'])
    else:
        report = run(args)
    with args.report.open('x', encoding='utf-8') as f:
        json.dump(report, f, indent=2, ensure_ascii=False, allow_nan=False,
                  default=lambda v: v.tolist() if isinstance(v, np.ndarray) else v.item())
    print(args.report, report['status'], report.get('wall_s'), report.get('issues', ''))
    return 0 if report['status'] in ('measured', 'passed') else 2


if __name__ == '__main__':
    sys.exit(main())
